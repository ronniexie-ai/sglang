"""SM90 Hopper Gluon HeadPack N=64 (`b3_hp_n64_w16_bk256_sb_co`) prefill index scorer (Wave 20).

Lazily imported ONLY when BOTH ``SGLANG_OPT_H200_P_INDEXER_K128=1`` AND
``SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64=1`` are activated on a verified raw
``"NVIDIA H200"`` 132-SM SM90 Prefill worker (never imported when OFF, on D1
decode, mix, encoder, ROCm, or non-H200 hardware).

Numeric semantics:
  - Bitwise identical to Wave 19 ``k128_rs_fp32`` (packs 2 consecutive heads x
    32 rows into ``N=64`` WGMMA ``m64n64k32`` and unpacks in-thread via
    ``gl.split`` in exact sequential head order ``h = 0..31`` with FP32 ReLU
    and FP32 FMA accumulation).
  - NOT bitwise identical to stock ``sm90_fp8_prefill_keys_major`` / tiled
    (which round per-head dot products and weighted per-head products to BF16
    before accumulation).
  - Independent target-hardware compilation, resource (registers / spills /
    shared memory), accuracy, and top-k recall acceptance are required on the
    deployment toolchain before enabling in production.

Design reference (single-GPU H200 Batch 20a ``tym-7`` microbenchmark,
historical design evidence only, not self-certification of this patch):
  - Observed 128/128 regs, 0 B stack/local spills, 217 KiB (BF16) / 201 KiB
    (FP32) dynamic SMEM, bitwise exact vs W19 ``k128_rs_fp32`` (both BF16 &
    FP32), FP64 recall@2048 = 0.999619, up to 1,118.6 TFLOPS.

Invariants:
  - ``PACK_H=2`` (``N=64``, 16 head groups), ``D=128``, ``BLOCK_R=32``,
    ``BLOCK_K=256``, 2-stage TMA K pipeline, 16 warps, single-buffered WGMMA,
    FP32 ``w_smem``, coalesced ``o_smem`` store for BF16 / direct store for
    FP32, clean row-block barrier, persistent 2D ``(row_block, key_tile)``
    schedule with ``int64`` offsets through 1M keys.
  - Prefix-only contract: scores ``[0, clamp(lens[r], 0, L))`` and ALWAYS fills
    all complementary invisible tiles and padded stride tails with ``-inf``.
  - Leaves ``sm90_fp8_prefill_keys_major.py`` and all 28 protected JSONs
    100% unmodified.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_HEAD_DIM

W20_BLOCK_R = 32
W20_BLOCK_K = 256
W20_STAGES = 2
W20_NUM_WARPS = 16
W20_HEADS = 32
W20_PACK_H = 2


@triton.jit(do_not_specialize=["B", "L", "n_row_blocks"])
def _w20_visible_tile_prefix_kernel(
    lens_ptr,
    prefix_ptr,
    B,
    L,
    n_row_blocks,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """prefix[rb] = total visible key tiles across row blocks 0..rb-1."""
    offs_c = tl.arange(0, CHUNK)
    offs_r = tl.arange(0, BLOCK_R)
    tl.store(prefix_ptr, 0)
    carry = tl.zeros([], dtype=tl.int32)
    for c0 in range(0, n_row_blocks, CHUNK):
        rbs = c0 + offs_c
        rows = rbs[:, None] * BLOCK_R + offs_r[None, :]
        lens = tl.load(lens_ptr + rows, mask=rows < B, other=0)
        vis = tl.maximum(tl.minimum(tl.max(lens, axis=1), L), 0)
        tiles = ((vis + BLOCK_K - 1) // BLOCK_K).to(tl.int32)
        tiles = tl.where(rbs < n_row_blocks, tiles, 0)
        tl.store(
            prefix_ptr + 1 + rbs,
            tl.cumsum(tiles, axis=0) + carry,
            mask=rbs < n_row_blocks,
        )
        carry += tl.sum(tiles, axis=0)


@gluon.jit
def _w20_last_row_block_at(
    prefix_ptr, n_row_blocks, v, n_key_tiles, INVISIBLE: gl.constexpr
):
    """Rightmost row block whose tile range begins at or before v."""
    lo = 0
    hi = n_row_blocks
    while hi - lo > 1:
        mid = (lo + hi) // 2
        start = gl.load(prefix_ptr + mid)
        if INVISIBLE:
            start = mid * n_key_tiles - start
        right = start <= v
        lo = gl.where(right, mid, lo)
        hi = gl.where(right, hi, mid)
    return lo


@gluon.jit
def _w20_prefetch_keys(
    k_desc,
    k_bar,
    k_smem,
    prefix_ptr,
    n_row_blocks,
    n_key_tiles,
    v,
    stage,
    p_lo,
    p_hi,
    BLOCK_K: gl.constexpr,
    D: gl.constexpr,
):
    if v >= p_hi:
        rb = _w20_last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
        p_lo = gl.load(prefix_ptr + rb)
        p_hi = gl.load(prefix_ptr + rb + 1)
    mbarrier.expect(k_bar.index(stage), BLOCK_K * D)
    tma.async_copy_global_to_shared(
        k_desc, [(v - p_lo) * BLOCK_K, 0], k_bar.index(stage), k_smem.index(stage)
    )
    return p_lo, p_hi


@gluon.jit
def _w20_fill_invisible_tiles(
    prefix_ptr,
    out_ptr,
    B,
    OUT_L,
    n_row_blocks,
    n_key_tiles,
    n_vis_tiles,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    num_warps: gl.constexpr,
    OUT_BF16: gl.constexpr,
):
    """Unconditionally write -inf to every invisible tile and stride tail up to OUT_L."""
    if OUT_BF16:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [2, 16], [num_warps, 1], [1, 0]
        )
    else:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [1, 32], [num_warps, 1], [1, 0]
        )
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    n_inv = n_row_blocks * n_key_tiles - n_vis_tiles
    u0 = (pid.to(gl.int64) * n_inv // grid).to(gl.int32)
    u1 = ((pid.to(gl.int64) + 1) * n_inv // grid).to(gl.int32)
    offs_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    offs_k0 = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, layout))
    if OUT_BF16:
        neg_inf = gl.full([BLOCK_R, BLOCK_K], float("-inf"), gl.bfloat16, layout=layout)
    else:
        neg_inf = gl.full([BLOCK_R, BLOCK_K], float("-inf"), gl.float32, layout=layout)
    rb = 0
    lo = 0
    hi = 0
    first_kt = 0
    for u in range(u0, u1):
        if u >= hi:
            rb = _w20_last_row_block_at(prefix_ptr, n_row_blocks, u, n_key_tiles, True)
            vis_lo = gl.load(prefix_ptr + rb)
            first_kt = gl.load(prefix_ptr + rb + 1) - vis_lo
            lo = rb * n_key_tiles - vis_lo
            hi = lo + n_key_tiles - first_kt
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = (first_kt + u - lo) * BLOCK_K + offs_k0
        ptrs = out_ptr + offs_r.to(gl.int64)[:, None] * OUT_L + offs_k[None, :]
        gl.store(ptrs, neg_inf, mask=(offs_r < B)[:, None] & (offs_k < OUT_L)[None, :])


@gluon.jit
def _w20_split_first_head_n64(s, BLOCK_K: gl.constexpr):
    """Extract [BLOCK_K, 32] accumulator layout from [BLOCK_K, 64] N=64 MMA tile."""
    s0, _ = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 32]), [0, 2, 1]))
    return s0


@gluon.jit
def _w20_epilogue_pack2_fp32(acc, s, w_grp, BLOCK_K: gl.constexpr):
    """Pure in-thread register unpack + sequential FP32 ReLU-FMA (h0 then h1)."""
    w_f32, _ = gl.broadcast(w_grp[None, :], s)
    s0, s1 = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 32]), [0, 2, 1]))
    w0, w1 = gl.split(gl.permute(gl.reshape(w_f32, [BLOCK_K, 2, 32]), [0, 2, 1]))
    acc = gl.fma(gl.maximum(s0, 0.0, propagate_nan=tl.PropagateNan.ALL), w0, acc)
    return gl.fma(gl.maximum(s1, 0.0, propagate_nan=tl.PropagateNan.ALL), w1, acc)


@gluon.jit
def _w20_load_row_block_pack2(
    q_desc,
    q_bar,
    q_smem,
    w_ptr,
    w_smem,
    lens_ptr,
    B,
    L,
    stride_wb,
    rb,
    q_phase,
    offs_r0,
    offs_w,
    H: gl.constexpr,
    D: gl.constexpr,
    BLOCK_R: gl.constexpr,
    PACK_H: gl.constexpr,
):
    """Load clamped visible lengths, FP32 head weights, and PACK_H=2 packed Q into SMEM."""
    offs_r = rb * BLOCK_R + offs_r0
    n_vis = gl.maximum(
        gl.minimum(gl.load(lens_ptr + offs_r, mask=offs_r < B, other=0), L), 0
    )
    offs_wr = rb * BLOCK_R + offs_w % BLOCK_R
    w_blk = gl.load(
        w_ptr + offs_wr.to(gl.int64) * stride_wb + offs_w // BLOCK_R,
        mask=offs_wr < B,
        other=0.0,
    )
    w_smem.store(w_blk.to(gl.float32))
    mbarrier.expect(q_bar, H * BLOCK_R * D)
    N_GROUPS: gl.constexpr = H // PACK_H
    for g in gl.static_range(N_GROUPS):
        q_grp = q_smem.index(g)
        for s in gl.static_range(PACK_H):
            tma.async_copy_global_to_shared(
                q_desc,
                [rb * BLOCK_R, (g * PACK_H + s) * D],
                q_bar,
                q_grp.slice(s * BLOCK_R, BLOCK_R, dim=0),
            )
    mbarrier.wait(q_bar, q_phase)
    return n_vis


@gluon.jit
def _w20_score_tile_sb_pack2(
    k_reg,
    q_smem,
    w_smem,
    hz,
    a,
    acc_zero,
    H: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    PACK_H: gl.constexpr,
    col_layout: gl.constexpr,
):
    """Single-buffered HeadPack N=64 K=128 RS WGMMA loop (exact h=0..31 order)."""
    N_GROUPS: gl.constexpr = H // PACK_H
    GRP_N: gl.constexpr = PACK_H * BLOCK_R
    acc = acc_zero
    for g in gl.static_range(0, N_GROUPS):
        a = warpgroup_mma(
            k_reg,
            q_smem.index(hz + g).permute((1, 0)),
            a,
            use_acc=False,
            is_async=True,
        )
        w_g = w_smem.slice(g * GRP_N, GRP_N).load(col_layout)
        a = warpgroup_mma_wait(0, deps=[a])
        acc = _w20_epilogue_pack2_fp32(acc, a, w_g, BLOCK_K)
    return acc, a


@gluon.jit(do_not_specialize=["B", "L", "n_row_blocks", "n_key_tiles"])
def _w20_km_headpack_n64_sb_co_kernel(
    q_desc,  # [B, H * D] e4m3, block [32, D]
    k_desc,  # [L, D] e4m3, block [BLOCK_K, D]
    w_ptr,  # [B, H] bf16
    lens_ptr,  # [B] int64
    prefix_ptr,  # [n_row_blocks + 1] int32
    out_ptr,  # [B, OUT_L] bf16 or fp32
    B,
    L,
    OUT_L,
    stride_wb,
    n_row_blocks,
    n_key_tiles,
    H: gl.constexpr,
    D: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    num_warps: gl.constexpr,
    PACK_H: gl.constexpr,
    USE_COALESCED_STORE: gl.constexpr,
    OUT_BF16: gl.constexpr,
):
    """Persistent 2D SM90 HeadPack N=64 single-buffered scorer (b3_hp_n64_w16_bk256_sb_co)."""
    N_GROUPS: gl.constexpr = H // PACK_H
    GRP_N: gl.constexpr = PACK_H * BLOCK_R
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, GRP_N, 32]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=4
    )
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    w_layout: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])

    q_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [N_GROUPS, GRP_N, D], q_desc.layout
    )
    k_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [STAGES, BLOCK_K, D], k_desc.layout
    )
    w_smem = gl.allocate_shared_memory(
        gl.float32, [H * BLOCK_R], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )

    if USE_COALESCED_STORE:
        if OUT_BF16:
            o_smem = gl.allocate_shared_memory(
                gl.bfloat16,
                [BLOCK_R, BLOCK_K],
                gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
            )
        else:
            o_smem = gl.allocate_shared_memory(
                gl.float32,
                [BLOCK_R, BLOCK_K],
                gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
            )

    q_bar = mbarrier.allocate_mbarrier()
    k_bar = mbarrier.allocate_mbarrier(batch=STAGES)
    mbarrier.init(q_bar, count=1)
    for s in gl.static_range(STAGES):
        mbarrier.init(k_bar.index(s), count=1)

    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    n_vis_tiles = gl.load(prefix_ptr + n_row_blocks)
    v0 = (pid.to(gl.int64) * n_vis_tiles // grid).to(gl.int32)
    v1 = ((pid.to(gl.int64) + 1) * n_vis_tiles // grid).to(gl.int32)
    p_lo = 0
    p_hi = 0
    for s in gl.static_range(STAGES):
        if v0 + s < v1:
            p_lo, p_hi = _w20_prefetch_keys(
                k_desc,
                k_bar,
                k_smem,
                prefix_ptr,
                n_row_blocks,
                n_key_tiles,
                v0 + s,
                s,
                p_lo,
                p_hi,
                BLOCK_K,
                D,
            )

    c0 = gl.zeros([BLOCK_K, GRP_N], gl.float32, layout=mma_layout)
    acc_zero = _w20_split_first_head_n64(c0, BLOCK_K)
    ACC_L: gl.constexpr = acc_zero.type.layout
    row_acc_layout: gl.constexpr = gl.SliceLayout(0, ACC_L)
    key_acc_layout: gl.constexpr = gl.SliceLayout(1, ACC_L)
    offs_r0 = gl.arange(0, BLOCK_R, layout=row_acc_layout)
    offs_k0 = gl.arange(0, BLOCK_K, layout=key_acc_layout)
    offs_w = gl.arange(0, H * BLOCK_R, layout=w_layout)

    if USE_COALESCED_STORE:
        if OUT_BF16:
            co_layout: gl.constexpr = gl.BlockedLayout(
                [1, 8], [2, 16], [num_warps, 1], [1, 0]
            )
        else:
            co_layout: gl.constexpr = gl.BlockedLayout(
                [1, 4], [1, 32], [num_warps, 1], [1, 0]
            )
        co_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, co_layout))
        co_k0 = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, co_layout))

    rb = 0
    lo = 0
    hi = 0
    q_phase = 0
    n_vis = gl.zeros([BLOCK_R], gl.int64, layout=row_acc_layout)
    for v in range(v0, v1):
        if v >= hi:
            if v > v0:
                gl.barrier()
            rb = _w20_last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
            lo = gl.load(prefix_ptr + rb)
            hi = gl.load(prefix_ptr + rb + 1)
            n_vis = _w20_load_row_block_pack2(
                q_desc,
                q_bar,
                q_smem,
                w_ptr,
                w_smem,
                lens_ptr,
                B,
                L,
                stride_wb,
                rb,
                q_phase,
                offs_r0,
                offs_w,
                H,
                D,
                BLOCK_R,
                PACK_H,
            )
            q_phase ^= 1
            gl.barrier()

        j = v - v0
        stage = j % STAGES
        mbarrier.wait(k_bar.index(stage), (j // STAGES) & 1)
        k_tile = k_smem.index(stage)
        hz = gl.minimum(v, 0)
        k_reg = k_tile.load(a_layout)
        gl.barrier()
        if v + STAGES < v1:
            p_lo, p_hi = _w20_prefetch_keys(
                k_desc,
                k_bar,
                k_smem,
                prefix_ptr,
                n_row_blocks,
                n_key_tiles,
                v + STAGES,
                stage,
                p_lo,
                p_hi,
                BLOCK_K,
                D,
            )
        acc, c0 = _w20_score_tile_sb_pack2(
            k_reg,
            q_smem,
            w_smem,
            hz,
            c0,
            acc_zero,
            H,
            BLOCK_R,
            BLOCK_K,
            PACK_H,
            col_layout,
        )

        key_base = (v - lo) * BLOCK_K
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = key_base + offs_k0
        if OUT_BF16:
            neg_inf_bf16 = gl.full(
                [BLOCK_K, BLOCK_R], float("-inf"), gl.bfloat16, layout=ACC_L
            )
            logit = gl.where(
                offs_k.to(gl.int64)[:, None] < n_vis[None, :],
                acc.to(gl.bfloat16),
                neg_inf_bf16,
            )
        else:
            logit = acc.to(gl.bfloat16).to(gl.float32)
            logit = gl.where(
                offs_k.to(gl.int64)[:, None] < n_vis[None, :], logit, float("-inf")
            )

        if USE_COALESCED_STORE:
            o_smem.store(gl.permute(logit, (1, 0)))
            gl.barrier()
            val_co = o_smem.load(co_layout)
            gl.barrier()
            co_r = rb * BLOCK_R + co_r0
            co_k = key_base + co_k0
            ptrs_co = (
                out_ptr + co_r.to(gl.int64)[:, None] * OUT_L + co_k[None, :]
            )
            gl.store(
                ptrs_co,
                val_co,
                mask=(co_r < B)[:, None] & (co_k < OUT_L)[None, :],
            )
        else:
            ptrs = out_ptr + offs_r.to(gl.int64)[None, :] * OUT_L + offs_k[:, None]
            gl.store(
                ptrs, logit, mask=(offs_r < B)[None, :] & (offs_k < OUT_L)[:, None]
            )

    mbarrier.invalidate(q_bar)
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(k_bar.index(s))
    _w20_fill_invisible_tiles(
        prefix_ptr,
        out_ptr,
        B,
        OUT_L,
        n_row_blocks,
        n_key_tiles,
        n_vis_tiles,
        BLOCK_R,
        BLOCK_K,
        num_warps,
        OUT_BF16,
    )


def launch_w20_headpack_n64(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    prefix: torch.Tensor,
    *,
    num_sms: int,
) -> None:
    """Launch the ``b3_hp_n64_w16_bk256_sb_co`` HeadPack N=64 Gluon scorer."""
    rows, heads, dim = q.shape
    width = keys.shape[0]
    out_width = out.stride(0)
    assert heads == W20_HEADS and dim == INDEX_HEAD_DIM
    n_row_blocks = triton.cdiv(rows, W20_BLOCK_R)
    n_key_tiles = triton.cdiv(out_width, W20_BLOCK_K)
    assert prefix.numel() >= n_row_blocks + 1

    _w20_visible_tile_prefix_kernel[(1,)](
        lens,
        prefix,
        rows,
        width,
        n_row_blocks,
        BLOCK_R=W20_BLOCK_R,
        BLOCK_K=W20_BLOCK_K,
        CHUNK=256,
    )

    q_layout = gl.NVMMASharedLayout.get_default_for(
        [W20_BLOCK_R, dim], gl.float8e4nv
    )
    k_layout = gl.NVMMASharedLayout.get_default_for(
        [W20_BLOCK_K, dim], gl.float8e4nv
    )
    q_desc = TensorDescriptor.from_tensor(
        q.view(rows, heads * dim), [W20_BLOCK_R, dim], q_layout
    )
    k_desc = TensorDescriptor.from_tensor(keys, [W20_BLOCK_K, dim], k_layout)

    out_bf16 = out.dtype == torch.bfloat16
    # Coalesced o_smem [32, 256] BF16 (16 KiB -> 217 KiB total SMEM <= 228 KiB);
    # direct store for FP32 (201 KiB total SMEM, avoiding 32 KiB FP32 o_smem overflow).
    use_coalesced_store = out_bf16
    grid = (min(max(1, n_row_blocks * n_key_tiles), num_sms),)
    _w20_km_headpack_n64_sb_co_kernel[grid](
        q_desc,
        k_desc,
        weights,
        lens,
        prefix,
        out,
        rows,
        width,
        out_width,
        weights.stride(0),
        n_row_blocks,
        n_key_tiles,
        H=heads,
        D=dim,
        BLOCK_R=W20_BLOCK_R,
        BLOCK_K=W20_BLOCK_K,
        STAGES=W20_STAGES,
        num_warps=W20_NUM_WARPS,
        PACK_H=W20_PACK_H,
        USE_COALESCED_STORE=use_coalesced_store,
        OUT_BF16=out_bf16,
    )
