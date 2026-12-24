"""SM90 Hopper Gluon `k128_rs_fp32` prefill index scorer (Wave 19).

Lazily imported ONLY when ``SGLANG_OPT_H200_P_INDEXER_K128=1`` is activated on a
verified H200 SM90 Prefill worker (never imported on default-OFF, D1 decode,
ROCm, or non-H200 hardware).

Numeric semantics (NOT bitwise identical to stock ``keys_major`` / tiled):
  - Stock ``sm90_fp8_prefill_keys_major`` and tiled kernels round per-head dot
    products and weighted per-head products to BF16 before accumulation.
  - This variant intentionally keeps per-head ReLU and weighted FMA accumulation
    in FP32 across all 32 heads before final BF16 output rounding (and widens
    BF16 -> FP32 when storing FP32 outputs).
  - Explicit target-hardware compilation, resource (registers / spills / shared
    memory), score accuracy, and top-k recall acceptance are required on the
    deployment toolchain before enabling in production.

Design reference (single-GPU H200 Batch 19b microbenchmark, historical design
evidence only, not self-certification of this patch):
  - Observed 128 regs, 0 B stack/local spills, FP64 recall@2048 = 0.997425 vs
    stock 0.997307, NRMSE = 0.001660 vs stock 0.001862, up to 1,018.9 TFLOPS.

Invariants:
  - D=128 chained WGMMA, ``BLOCK_R=32`` rows, ``BLOCK_K=256`` keys, 2-stage
    TMA K pipeline, 16 warps, persistent 2D ``(row_block, key_tile)`` schedule.
  - Prefix-only contract: scores ``[0, clamp(lens[r], 0, L))`` and ALWAYS fills
    all complementary invisible tiles and padded stride tails with ``-inf``
    (``skip_invisible_fill`` is intentionally absent; ragged BF16 top-k reads
    tail entries past ``lens[r]`` on unaligned shapes).
  - Leaves ``sm90_fp8_prefill_keys_major.py`` and all ``dsv41_sm90.json``
    entries 100% unmodified.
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

W19_BLOCK_R = 32
W19_BLOCK_K = 256
W19_STAGES = 2
W19_NUM_WARPS = 16
W19_HEADS = 32


@triton.jit(do_not_specialize=["B", "L", "n_row_blocks"])
def _w19_visible_tile_prefix_kernel(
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
def _w19_last_row_block_at(
    prefix_ptr, n_row_blocks, v, n_key_tiles, INVISIBLE: gl.constexpr
):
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
def _w19_prefetch_keys(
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
        rb = _w19_last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
        p_lo = gl.load(prefix_ptr + rb)
        p_hi = gl.load(prefix_ptr + rb + 1)
    mbarrier.expect(k_bar.index(stage), BLOCK_K * D)
    tma.async_copy_global_to_shared(
        k_desc, [(v - p_lo) * BLOCK_K, 0], k_bar.index(stage), k_smem.index(stage)
    )
    return p_lo, p_hi


@gluon.jit
def _w19_fill_invisible_tiles(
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
    """Unconditionally write -inf to every invisible tile up to OUT_L."""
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
            rb = _w19_last_row_block_at(prefix_ptr, n_row_blocks, u, n_key_tiles, True)
            vis_lo = gl.load(prefix_ptr + rb)
            first_kt = gl.load(prefix_ptr + rb + 1) - vis_lo
            lo = rb * n_key_tiles - vis_lo
            hi = lo + n_key_tiles - first_kt
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = (first_kt + u - lo) * BLOCK_K + offs_k0
        ptrs = out_ptr + offs_r.to(gl.int64)[:, None] * OUT_L + offs_k[None, :]
        gl.store(ptrs, neg_inf, mask=(offs_r < B)[:, None] & (offs_k < OUT_L)[None, :])


@gluon.jit
def _w19_epilogue_fp32(acc, s, w):
    """Per-head FP32 ReLU + FMA accumulate (NaN-preserving, 0 XU, 0 INT32 ALU)."""
    w_f32, _ = gl.broadcast(w.to(gl.float32)[None, :], s)
    return gl.fma(gl.maximum(s, 0.0, propagate_nan=tl.PropagateNan.ALL), w_f32, acc)


@gluon.jit
def _w19_load_row_block_heads(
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
):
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
    w_smem.store(w_blk)
    mbarrier.expect(q_bar, H * BLOCK_R * D)
    for h in gl.static_range(H):
        tma.async_copy_global_to_shared(
            q_desc, [rb * BLOCK_R, h * D], q_bar, q_smem.index(h)
        )
    mbarrier.wait(q_bar, q_phase)
    return n_vis


@gluon.jit
def _w19_score_tile_k128_rs_fp32(
    k_reg,
    q_smem,
    w_smem,
    hz,
    a,
    b,
    H: gl.constexpr,
    BLOCK_R: gl.constexpr,
    row_layout: gl.constexpr,
):
    """Chained K=128 RS double-buffered head loop (1 async WGMMA/head, 0 phis)."""
    acc = gl.zeros(a.shape, gl.float32, layout=a.type.layout)
    a = warpgroup_mma(
        k_reg, q_smem.index(hz).permute((1, 0)), a, use_acc=False, is_async=True
    )
    for h in gl.static_range(0, H - 2, 2):
        b = warpgroup_mma(
            k_reg,
            q_smem.index(hz + h + 1).permute((1, 0)),
            b,
            use_acc=False,
            is_async=True,
        )
        w = w_smem.slice(h * BLOCK_R, BLOCK_R).load(row_layout)
        a = warpgroup_mma_wait(1, deps=[a])
        acc = _w19_epilogue_fp32(acc, a, w)

        a = warpgroup_mma(
            k_reg,
            q_smem.index(hz + h + 2).permute((1, 0)),
            a,
            use_acc=False,
            is_async=True,
        )
        w = w_smem.slice((h + 1) * BLOCK_R, BLOCK_R).load(row_layout)
        b = warpgroup_mma_wait(1, deps=[b])
        acc = _w19_epilogue_fp32(acc, b, w)

    b = warpgroup_mma(
        k_reg,
        q_smem.index(hz + H - 1).permute((1, 0)),
        b,
        use_acc=False,
        is_async=True,
    )
    w = w_smem.slice((H - 2) * BLOCK_R, BLOCK_R).load(row_layout)
    a = warpgroup_mma_wait(1, deps=[a])
    acc = _w19_epilogue_fp32(acc, a, w)

    w = w_smem.slice((H - 1) * BLOCK_R, BLOCK_R).load(row_layout)
    b = warpgroup_mma_wait(0, deps=[b])
    acc = _w19_epilogue_fp32(acc, b, w)
    return acc, a, b


@gluon.jit(do_not_specialize=["B", "L", "n_row_blocks", "n_key_tiles"])
def _w19_km_k128_rs_fp32_kernel(
    q_desc,  # [B, H * D] e4m3, block [BLOCK_R, D]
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
    OUT_BF16: gl.constexpr,
):
    """Persistent 2D SM90 K=128 RS FP32-epilogue prefill index scorer (non-bitwise vs stock)."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BLOCK_R, 32]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=4
    )
    key_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    row_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    w_layout: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [H, BLOCK_R, D], q_desc.layout)
    k_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [STAGES, BLOCK_K, D], k_desc.layout
    )
    w_smem = gl.allocate_shared_memory(
        gl.bfloat16, [H * BLOCK_R], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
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
            p_lo, p_hi = _w19_prefetch_keys(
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

    c0 = gl.zeros([BLOCK_K, BLOCK_R], gl.float32, layout=mma_layout)
    c1 = c0
    offs_r0 = gl.arange(0, BLOCK_R, layout=row_layout)
    offs_k0 = gl.arange(0, BLOCK_K, layout=key_layout)
    offs_w = gl.arange(0, H * BLOCK_R, layout=w_layout)
    rb = 0
    lo = 0
    hi = 0
    q_phase = 0
    n_vis = gl.zeros([BLOCK_R], gl.int64, layout=row_layout)
    for v in range(v0, v1):
        if v >= hi:
            rb = _w19_last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
            lo = gl.load(prefix_ptr + rb)
            hi = gl.load(prefix_ptr + rb + 1)
            n_vis = _w19_load_row_block_heads(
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
            p_lo, p_hi = _w19_prefetch_keys(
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
        acc, c0, c1 = _w19_score_tile_k128_rs_fp32(
            k_reg,
            q_smem,
            w_smem,
            hz,
            c0,
            c1,
            H,
            BLOCK_R,
            row_layout,
        )
        gl.barrier()

        offs_r = rb * BLOCK_R + offs_r0
        offs_k = (v - lo) * BLOCK_K + offs_k0
        if OUT_BF16:
            neg_inf_bf16 = gl.full(
                [BLOCK_K, BLOCK_R], float("-inf"), gl.bfloat16, layout=mma_layout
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
        ptrs = out_ptr + offs_r.to(gl.int64)[None, :] * OUT_L + offs_k[:, None]
        gl.store(ptrs, logit, mask=(offs_r < B)[None, :] & (offs_k < OUT_L)[:, None])

    mbarrier.invalidate(q_bar)
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(k_bar.index(s))
    _w19_fill_invisible_tiles(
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


def launch_w19_k128_rs_fp32(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    prefix: torch.Tensor,
    *,
    num_sms: int,
) -> None:
    """Launch the ``k128_rs_fp32`` Gluon scorer (unconditional invisible-tile fill)."""
    rows, heads, dim = q.shape
    width = keys.shape[0]
    out_width = out.stride(0)
    assert heads == W19_HEADS and dim == INDEX_HEAD_DIM
    n_row_blocks = triton.cdiv(rows, W19_BLOCK_R)
    n_key_tiles = triton.cdiv(out_width, W19_BLOCK_K)

    _w19_visible_tile_prefix_kernel[(1,)](
        lens,
        prefix,
        rows,
        width,
        n_row_blocks,
        BLOCK_R=W19_BLOCK_R,
        BLOCK_K=W19_BLOCK_K,
        CHUNK=256,
    )

    q_layout = gl.NVMMASharedLayout.get_default_for(
        [W19_BLOCK_R, dim], gl.float8e4nv
    )
    k_layout = gl.NVMMASharedLayout.get_default_for(
        [W19_BLOCK_K, dim], gl.float8e4nv
    )
    q_desc = TensorDescriptor.from_tensor(
        q.view(rows, heads * dim), [W19_BLOCK_R, dim], q_layout
    )
    k_desc = TensorDescriptor.from_tensor(keys, [W19_BLOCK_K, dim], k_layout)

    grid = (min(max(1, n_row_blocks * n_key_tiles), num_sms),)
    _w19_km_k128_rs_fp32_kernel[grid](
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
        BLOCK_R=W19_BLOCK_R,
        BLOCK_K=W19_BLOCK_K,
        STAGES=W19_STAGES,
        num_warps=W19_NUM_WARPS,
        OUT_BF16=(out.dtype == torch.bfloat16),
    )
