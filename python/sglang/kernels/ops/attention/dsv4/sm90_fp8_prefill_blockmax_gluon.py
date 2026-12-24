"""SM90 Hopper Gluon HeadPack N=128 / N=64 BF16 scorers with zero-extra-SMEM `block_max[B, ceil(L/64)]` emission (Wave 22 #70).

Lazily imported ONLY when ``SGLANG_OPT_H200_P_BLOCKMAX_TOPK=1`` (along with its
prerequisites) is activated on a verified raw ``"NVIDIA H200"`` 132-SM SM90
Prefill worker (never imported when OFF, on D1 decode, mix, encoder, ROCm, or
non-H200 hardware).

Numeric semantics:
  - Scores ``out`` are 100% bitwise identical to ``#68 HeadPack N=128``,
    ``#67 HeadPack N=64``, and ``#64 W19 k128_rs_fp32`` (sequential ``h=0..31``
    FP32 ReLU + FP32 FMA accumulation before BF16 output rounding).
  - ``block_max[b, blk]`` is 100% bitwise identical to
    ``F.pad(out, (0, (-L) % 64), value=-inf).unflatten(-1, (-1, 64)).amax(dim=-1)``
    with strict ``PropagateNan.ALL`` semantics (any NaN in a 64-key block
    propagates into ``block_max`` so downstream Pigeonhole pruning triggers
    zero-sync full-scan fallback without dropping elements).
  - Prefix-only contract: scores ``[0, clamp(lens[r], 0, L))`` and ALWAYS fills
    all complementary invisible score tiles AND invisible ``block_max`` entries
    with ``-inf``.

Historical single-GPU H200 design reference (Batch 22b ``tym-7`` GPU 0, not
self-certification of this patch; independent target-hardware resource,
accuracy, and recall acceptance are required before rollout):
  - ``c3_hp_n128_bmax`` (BF16): 254 regs, 0/0 B stack/local spills, 176,152 B SMEM.
  - ``p67_hp_n64_bmax`` (BF16): 128 regs, 0/0 B stack/local spills, 217,112 B SMEM.
  - Zero edits to ``sm90_fp8_prefill_keys_major.py``, ``sm90_fp8_prefill_headpack_n64_gluon.py``,
    ``sm90_fp8_prefill_headpack_n128_gluon.py``, or any protected JSON.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_HEAD_DIM

W22_BM_BLOCK_KEYS = 64
W22_BM_BLOCK_R = 32
W22_BM_HEADS = 32
W22_BM_STAGES = 2

W22_BM_N128_BLOCK_K = 128
W22_BM_N128_NUM_WARPS = 8
W22_BM_N128_PACK_H = 4

W22_BM_N64_BLOCK_K = 256
W22_BM_N64_NUM_WARPS = 16
W22_BM_N64_PACK_H = 2


@triton.jit(do_not_specialize=["B", "L", "n_row_blocks"])
def _w22_bm_visible_tile_prefix_kernel(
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
def _w22_bm_max_nan(a, b):
    """NaN-propagating elementwise maximum preserving input element dtype (BF16/FP32)."""
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL).to(a.dtype)


@gluon.jit
def _w22_bm_last_row_block_at(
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
def _w22_bm_prefetch_keys(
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
        rb = _w22_bm_last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
        p_lo = gl.load(prefix_ptr + rb)
        p_hi = gl.load(prefix_ptr + rb + 1)
    mbarrier.expect(k_bar.index(stage), BLOCK_K * D)
    tma.async_copy_global_to_shared(
        k_desc, [(v - p_lo) * BLOCK_K, 0], k_bar.index(stage), k_smem.index(stage)
    )
    return p_lo, p_hi


@gluon.jit
def _w22_bm_fill_invisible_tiles(
    prefix_ptr,
    out_ptr,
    bmax_ptr,
    B,
    OUT_L,
    N_BLOCKS,
    BMAX_STRIDE,
    n_row_blocks,
    n_key_tiles,
    n_vis_tiles,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Unconditionally write -inf to every invisible BF16 score tile AND block_max entry."""
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [2, 16], [num_warps, 1], [1, 0]
    )
    N_SUB: gl.constexpr = BLOCK_K // 64
    bm_inv_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [16, 2], [num_warps, 1], [1, 0]
    )
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    n_inv = n_row_blocks * n_key_tiles - n_vis_tiles
    u0 = (pid.to(gl.int64) * n_inv // grid).to(gl.int32)
    u1 = ((pid.to(gl.int64) + 1) * n_inv // grid).to(gl.int32)
    offs_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    offs_k0 = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, layout))
    neg_inf = gl.full([BLOCK_R, BLOCK_K], float("-inf"), gl.bfloat16, layout=layout)
    bm_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, bm_inv_layout))
    bm_c0 = gl.arange(0, N_SUB, layout=gl.SliceLayout(0, bm_inv_layout))
    bm_neg = gl.full([BLOCK_R, N_SUB], float("-inf"), gl.bfloat16, layout=bm_inv_layout)
    rb = 0
    lo = 0
    hi = 0
    first_kt = 0
    for u in range(u0, u1):
        if u >= hi:
            rb = _w22_bm_last_row_block_at(
                prefix_ptr, n_row_blocks, u, n_key_tiles, True
            )
            vis_lo = gl.load(prefix_ptr + rb)
            first_kt = gl.load(prefix_ptr + rb + 1) - vis_lo
            lo = rb * n_key_tiles - vis_lo
            hi = lo + n_key_tiles - first_kt
        kt = first_kt + u - lo
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = kt * BLOCK_K + offs_k0
        ptrs = out_ptr + offs_r.to(gl.int64)[:, None] * OUT_L + offs_k[None, :]
        gl.store(ptrs, neg_inf, mask=(offs_r < B)[:, None] & (offs_k < OUT_L)[None, :])
        bm_r = rb * BLOCK_R + bm_r0
        bm_c = kt * N_SUB + bm_c0
        bm_ptrs = bmax_ptr + bm_r.to(gl.int64)[:, None] * BMAX_STRIDE + bm_c[None, :]
        gl.store(
            bm_ptrs, bm_neg, mask=(bm_r < B)[:, None] & (bm_c < N_BLOCKS)[None, :]
        )


@gluon.jit
def _w22_bm_split_first_head(s, PACK_H: gl.constexpr, BLOCK_K: gl.constexpr):
    if PACK_H == 2:
        s0, _ = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 32]), [0, 2, 1]))
        return s0
    else:
        s01, _ = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 64]), [0, 2, 1]))
        s0, _ = gl.split(gl.permute(gl.reshape(s01, [BLOCK_K, 2, 32]), [0, 2, 1]))
        return s0


@gluon.jit
def _w22_bm_load_row_block(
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
    H: gl.constexpr,
    D: gl.constexpr,
    BLOCK_R: gl.constexpr,
    PACK_H: gl.constexpr,
    row_acc_layout: gl.constexpr,
    w_layout: gl.constexpr,
    NVIS_INT32: gl.constexpr,
):
    offs_r0 = gl.arange(0, BLOCK_R, layout=row_acc_layout)
    offs_r = rb * BLOCK_R + offs_r0
    n_vis_clamped = gl.maximum(
        gl.minimum(gl.load(lens_ptr + offs_r, mask=offs_r < B, other=0), L), 0
    )
    if NVIS_INT32:
        n_vis = n_vis_clamped.to(gl.int32)
    else:
        n_vis = n_vis_clamped
    offs_w = gl.arange(0, H * BLOCK_R, layout=w_layout)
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
def _w22_bm_epilogue_pack4_diet(
    acc,
    s,
    w_smem,
    g: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    row_acc_layout: gl.constexpr,
):
    s01, s23 = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 64]), [0, 2, 1]))
    s0, s1 = gl.split(gl.permute(gl.reshape(s01, [BLOCK_K, 2, 32]), [0, 2, 1]))
    w0_v = w_smem.slice((g * 4 + 0) * BLOCK_R, BLOCK_R).load(row_acc_layout)
    w0, _ = gl.broadcast(w0_v[None, :], s0)
    acc = gl.fma(gl.maximum(s0, 0.0, propagate_nan=tl.PropagateNan.ALL), w0, acc)
    w1_v = w_smem.slice((g * 4 + 1) * BLOCK_R, BLOCK_R).load(row_acc_layout)
    w1, _ = gl.broadcast(w1_v[None, :], s1)
    acc = gl.fma(gl.maximum(s1, 0.0, propagate_nan=tl.PropagateNan.ALL), w1, acc)
    s2, s3 = gl.split(gl.permute(gl.reshape(s23, [BLOCK_K, 2, 32]), [0, 2, 1]))
    w2_v = w_smem.slice((g * 4 + 2) * BLOCK_R, BLOCK_R).load(row_acc_layout)
    w2, _ = gl.broadcast(w2_v[None, :], s2)
    acc = gl.fma(gl.maximum(s2, 0.0, propagate_nan=tl.PropagateNan.ALL), w2, acc)
    w3_v = w_smem.slice((g * 4 + 3) * BLOCK_R, BLOCK_R).load(row_acc_layout)
    w3, _ = gl.broadcast(w3_v[None, :], s3)
    return gl.fma(gl.maximum(s3, 0.0, propagate_nan=tl.PropagateNan.ALL), w3, acc)


@gluon.jit
def _w22_bm_score_tile_db_pack4_diet(
    k_reg,
    q_smem,
    w_smem,
    hz,
    H: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_K: gl.constexpr,
    PACK_H: gl.constexpr,
    mma_layout: gl.constexpr,
    acc_layout: gl.constexpr,
    row_acc_layout: gl.constexpr,
):
    N_GROUPS: gl.constexpr = H // PACK_H
    GRP_N: gl.constexpr = PACK_H * BLOCK_R
    acc = gl.zeros([BLOCK_K, BLOCK_R], gl.float32, layout=acc_layout)
    a = gl.zeros([BLOCK_K, GRP_N], gl.float32, layout=mma_layout)
    b = a
    a = warpgroup_mma(
        k_reg, q_smem.index(hz).permute((1, 0)), a, use_acc=False, is_async=True
    )
    for g in gl.static_range(0, N_GROUPS - 2, 2):
        b = warpgroup_mma(
            k_reg,
            q_smem.index(hz + g + 1).permute((1, 0)),
            b,
            use_acc=False,
            is_async=True,
        )
        a = warpgroup_mma_wait(1, deps=[a])
        acc = _w22_bm_epilogue_pack4_diet(
            acc, a, w_smem, g, BLOCK_R, BLOCK_K, row_acc_layout
        )
        a = warpgroup_mma(
            k_reg,
            q_smem.index(hz + g + 2).permute((1, 0)),
            a,
            use_acc=False,
            is_async=True,
        )
        b = warpgroup_mma_wait(1, deps=[b])
        acc = _w22_bm_epilogue_pack4_diet(
            acc, b, w_smem, g + 1, BLOCK_R, BLOCK_K, row_acc_layout
        )
    b = warpgroup_mma(
        k_reg,
        q_smem.index(hz + N_GROUPS - 1).permute((1, 0)),
        b,
        use_acc=False,
        is_async=True,
    )
    a = warpgroup_mma_wait(1, deps=[a])
    acc = _w22_bm_epilogue_pack4_diet(
        acc, a, w_smem, N_GROUPS - 2, BLOCK_R, BLOCK_K, row_acc_layout
    )
    b = warpgroup_mma_wait(0, deps=[b])
    acc = _w22_bm_epilogue_pack4_diet(
        acc, b, w_smem, N_GROUPS - 1, BLOCK_R, BLOCK_K, row_acc_layout
    )
    return acc


@gluon.jit(
    do_not_specialize=["B", "L", "N_BLOCKS", "BMAX_STRIDE", "n_row_blocks", "n_key_tiles"]
)
def _w22_km_headpack_n128_bmax_bf16_kernel(
    q_desc,
    k_desc,
    out_desc,
    w_ptr,
    lens_ptr,
    prefix_ptr,
    out_ptr,
    bmax_ptr,
    B,
    L,
    OUT_L,
    N_BLOCKS,
    BMAX_STRIDE,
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
):
    """Persistent 2D SM90 HeadPack N=128 BF16 TMA scorer + zero-extra-SMEM `block_max`."""
    N_GROUPS: gl.constexpr = H // PACK_H
    GRP_N: gl.constexpr = PACK_H * BLOCK_R
    N_SUB: gl.constexpr = BLOCK_K // 64
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, GRP_N, 32]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=4
    )
    w_layout: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])

    _tmp_c0 = gl.zeros([BLOCK_K, GRP_N], gl.float32, layout=mma_layout)
    _tmp_acc = _w22_bm_split_first_head(_tmp_c0, PACK_H, BLOCK_K)
    ACC_L: gl.constexpr = _tmp_acc.type.layout
    row_acc_layout: gl.constexpr = gl.SliceLayout(0, ACC_L)
    key_acc_layout: gl.constexpr = gl.SliceLayout(1, ACC_L)

    bm_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [2, 16], [num_warps, 1], [1, 0]
    )
    _tmp_bm_in = gl.zeros([BLOCK_R, BLOCK_K], gl.bfloat16, layout=bm_load_layout)
    _tmp_bmax = gl.reduce(
        gl.reshape(_tmp_bm_in, [BLOCK_R, N_SUB, 64]), 2, _w22_bm_max_nan
    )
    BM_OUT_L: gl.constexpr = _tmp_bmax.type.layout
    bm_r_layout: gl.constexpr = gl.SliceLayout(1, BM_OUT_L)
    bm_c_layout: gl.constexpr = gl.SliceLayout(0, BM_OUT_L)

    q_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [N_GROUPS, GRP_N, D], q_desc.layout
    )
    k_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [STAGES, BLOCK_K, D], k_desc.layout
    )
    w_smem = gl.allocate_shared_memory(
        gl.float32, [H * BLOCK_R], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    o_smem = gl.allocate_shared_memory(
        gl.bfloat16, [BLOCK_R, BLOCK_K], out_desc.layout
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
            p_lo, p_hi = _w22_bm_prefetch_keys(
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

    rb = 0
    lo = 0
    hi = 0
    q_phase = 0
    n_vis = gl.zeros([BLOCK_R], gl.int32, layout=row_acc_layout)
    for v in range(v0, v1):
        if v >= hi:
            if v > v0:
                gl.barrier()
            rb = _w22_bm_last_row_block_at(
                prefix_ptr, n_row_blocks, v, n_key_tiles, False
            )
            lo = gl.load(prefix_ptr + rb)
            hi = gl.load(prefix_ptr + rb + 1)
            n_vis = _w22_bm_load_row_block(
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
                H,
                D,
                BLOCK_R,
                PACK_H,
                row_acc_layout,
                w_layout,
                True,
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
            p_lo, p_hi = _w22_bm_prefetch_keys(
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

        acc = _w22_bm_score_tile_db_pack4_diet(
            k_reg,
            q_smem,
            w_smem,
            hz,
            H,
            BLOCK_R,
            BLOCK_K,
            PACK_H,
            mma_layout,
            ACC_L,
            row_acc_layout,
        )

        key_base = (v - lo) * BLOCK_K
        offs_k = key_base + gl.arange(0, BLOCK_K, layout=key_acc_layout)
        neg_inf_bf16 = gl.full(
            [BLOCK_K, BLOCK_R], float("-inf"), gl.bfloat16, layout=ACC_L
        )
        logit = gl.where(
            offs_k[:, None] < n_vis[None, :], acc.to(gl.bfloat16), neg_inf_bf16
        )

        if v > v0:
            tma.store_wait(0)
            gl.barrier()
        o_smem.store(gl.permute(logit, (1, 0)))
        fence_async_shared()
        gl.barrier()
        tma.async_copy_shared_to_global(
            out_desc, [rb * BLOCK_R, key_base], o_smem
        )
        # Overlaps with async TMA store; zero extra SMEM and zero extra barrier.
        val_bm = o_smem.load(bm_load_layout)
        bmax = gl.reduce(
            gl.reshape(val_bm, [BLOCK_R, N_SUB, 64]), 2, _w22_bm_max_nan
        )
        bm_r = rb * BLOCK_R + gl.arange(0, BLOCK_R, layout=bm_r_layout)
        bm_c = (v - lo) * N_SUB + gl.arange(0, N_SUB, layout=bm_c_layout)
        bm_ptrs = bmax_ptr + bm_r.to(gl.int64)[:, None] * BMAX_STRIDE + bm_c[None, :]
        gl.store(
            bm_ptrs, bmax, mask=(bm_r < B)[:, None] & (bm_c < N_BLOCKS)[None, :]
        )

    if v1 > v0:
        tma.store_wait(0)
        gl.barrier()

    mbarrier.invalidate(q_bar)
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(k_bar.index(s))
    _w22_bm_fill_invisible_tiles(
        prefix_ptr,
        out_ptr,
        bmax_ptr,
        B,
        OUT_L,
        N_BLOCKS,
        BMAX_STRIDE,
        n_row_blocks,
        n_key_tiles,
        n_vis_tiles,
        BLOCK_R,
        BLOCK_K,
        num_warps,
    )


@gluon.jit
def _w22_bm_p67_epilogue_pack2(acc, s, w_grp, BLOCK_K: gl.constexpr):
    w_f32, _ = gl.broadcast(w_grp[None, :], s)
    s0, s1 = gl.split(gl.permute(gl.reshape(s, [BLOCK_K, 2, 32]), [0, 2, 1]))
    w0, w1 = gl.split(gl.permute(gl.reshape(w_f32, [BLOCK_K, 2, 32]), [0, 2, 1]))
    acc = gl.fma(gl.maximum(s0, 0.0, propagate_nan=tl.PropagateNan.ALL), w0, acc)
    return gl.fma(gl.maximum(s1, 0.0, propagate_nan=tl.PropagateNan.ALL), w1, acc)


@gluon.jit(
    do_not_specialize=["B", "L", "N_BLOCKS", "BMAX_STRIDE", "n_row_blocks", "n_key_tiles"]
)
def _w22_km_headpack_n64_bmax_bf16_kernel(
    q_desc,
    k_desc,
    w_ptr,
    lens_ptr,
    prefix_ptr,
    out_ptr,
    bmax_ptr,
    B,
    L,
    OUT_L,
    N_BLOCKS,
    BMAX_STRIDE,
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
):
    """Persistent 2D SM90 HeadPack N=64 BF16 coalesced scorer + zero-extra-SMEM `block_max`."""
    N_GROUPS: gl.constexpr = H // PACK_H
    GRP_N: gl.constexpr = PACK_H * BLOCK_R
    N_SUB: gl.constexpr = BLOCK_K // 64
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
    o_smem = gl.allocate_shared_memory(
        gl.bfloat16,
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
            p_lo, p_hi = _w22_bm_prefetch_keys(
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
    acc_zero = _w22_bm_split_first_head(c0, PACK_H, BLOCK_K)
    ACC_L: gl.constexpr = acc_zero.type.layout
    row_acc_layout: gl.constexpr = gl.SliceLayout(0, ACC_L)
    key_acc_layout: gl.constexpr = gl.SliceLayout(1, ACC_L)
    offs_k0 = gl.arange(0, BLOCK_K, layout=key_acc_layout)

    co_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [2, 16], [num_warps, 1], [1, 0]
    )
    co_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, co_layout))
    co_k0 = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, co_layout))
    _tmp_co = gl.zeros([BLOCK_R, BLOCK_K], gl.bfloat16, layout=co_layout)
    _tmp_bm_co = gl.reduce(
        gl.reshape(_tmp_co, [BLOCK_R, N_SUB, 64]), 2, _w22_bm_max_nan
    )
    BM_CO_L: gl.constexpr = _tmp_bm_co.type.layout
    bm_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, BM_CO_L))
    bm_c0 = gl.arange(0, N_SUB, layout=gl.SliceLayout(0, BM_CO_L))

    rb = 0
    lo = 0
    hi = 0
    q_phase = 0
    n_vis = gl.zeros([BLOCK_R], gl.int64, layout=row_acc_layout)
    for v in range(v0, v1):
        if v >= hi:
            if v > v0:
                gl.barrier()
            rb = _w22_bm_last_row_block_at(
                prefix_ptr, n_row_blocks, v, n_key_tiles, False
            )
            lo = gl.load(prefix_ptr + rb)
            hi = gl.load(prefix_ptr + rb + 1)
            n_vis = _w22_bm_load_row_block(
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
                H,
                D,
                BLOCK_R,
                PACK_H,
                row_acc_layout,
                w_layout,
                False,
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
            p_lo, p_hi = _w22_bm_prefetch_keys(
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
        acc = acc_zero
        for g in gl.static_range(0, N_GROUPS):
            c0 = warpgroup_mma(
                k_reg,
                q_smem.index(hz + g).permute((1, 0)),
                c0,
                use_acc=False,
                is_async=True,
            )
            w_g = w_smem.slice(g * GRP_N, GRP_N).load(col_layout)
            c0 = warpgroup_mma_wait(0, deps=[c0])
            acc = _w22_bm_p67_epilogue_pack2(acc, c0, w_g, BLOCK_K)

        key_base = (v - lo) * BLOCK_K
        offs_k = key_base + offs_k0
        neg_inf_bf16 = gl.full(
            [BLOCK_K, BLOCK_R], float("-inf"), gl.bfloat16, layout=ACC_L
        )
        logit = gl.where(
            offs_k.to(gl.int64)[:, None] < n_vis[None, :],
            acc.to(gl.bfloat16),
            neg_inf_bf16,
        )

        o_smem.store(gl.permute(logit, (1, 0)))
        gl.barrier()
        val_co = o_smem.load(co_layout)
        gl.barrier()
        co_r = rb * BLOCK_R + co_r0
        co_k = key_base + co_k0
        ptrs_co = out_ptr + co_r.to(gl.int64)[:, None] * OUT_L + co_k[None, :]
        gl.store(ptrs_co, val_co, mask=(co_r < B)[:, None] & (co_k < OUT_L)[None, :])

        bmax = gl.reduce(
            gl.reshape(val_co, [BLOCK_R, N_SUB, 64]), 2, _w22_bm_max_nan
        )
        bm_r = rb * BLOCK_R + bm_r0
        bm_c = (v - lo) * N_SUB + bm_c0
        bm_ptrs = bmax_ptr + bm_r.to(gl.int64)[:, None] * BMAX_STRIDE + bm_c[None, :]
        gl.store(
            bm_ptrs, bmax, mask=(bm_r < B)[:, None] & (bm_c < N_BLOCKS)[None, :]
        )

    mbarrier.invalidate(q_bar)
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(k_bar.index(s))
    _w22_bm_fill_invisible_tiles(
        prefix_ptr,
        out_ptr,
        bmax_ptr,
        B,
        OUT_L,
        N_BLOCKS,
        BMAX_STRIDE,
        n_row_blocks,
        n_key_tiles,
        n_vis_tiles,
        BLOCK_R,
        BLOCK_K,
        num_warps,
    )


def launch_w22_headpack_n128_bmax(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    block_max: torch.Tensor,
    prefix: torch.Tensor,
    *,
    num_sms: int,
) -> None:
    """Launch ``c3_hp_n128_w8_bk128_db_tma_diet`` BF16 scorer + ``block_max``."""
    rows, heads, dim = q.shape
    width = keys.shape[0]
    out_width = out.stride(0)
    assert out.dtype == torch.bfloat16 and block_max.dtype == torch.bfloat16
    assert heads == W22_BM_HEADS and dim == INDEX_HEAD_DIM
    n_row_blocks = triton.cdiv(rows, W22_BM_BLOCK_R)
    n_key_tiles = triton.cdiv(out_width, W22_BM_N128_BLOCK_K)
    n_blocks = triton.cdiv(width, W22_BM_BLOCK_KEYS)
    assert prefix.numel() >= n_row_blocks + 1
    assert block_max.shape[0] == rows and block_max.shape[1] >= n_blocks

    _w22_bm_visible_tile_prefix_kernel[(1,)](
        lens,
        prefix,
        rows,
        width,
        n_row_blocks,
        BLOCK_R=W22_BM_BLOCK_R,
        BLOCK_K=W22_BM_N128_BLOCK_K,
        CHUNK=256,
    )

    q_layout = gl.NVMMASharedLayout.get_default_for(
        [W22_BM_BLOCK_R, dim], gl.float8e4nv
    )
    k_layout = gl.NVMMASharedLayout.get_default_for(
        [W22_BM_N128_BLOCK_K, dim], gl.float8e4nv
    )
    o_layout = gl.NVMMASharedLayout.get_default_for(
        [W22_BM_BLOCK_R, W22_BM_N128_BLOCK_K], gl.bfloat16
    )
    q_desc = TensorDescriptor.from_tensor(
        q.view(rows, heads * dim), [W22_BM_BLOCK_R, dim], q_layout
    )
    k_desc = TensorDescriptor.from_tensor(
        keys, [W22_BM_N128_BLOCK_K, dim], k_layout
    )
    out_backing = out.as_strided((rows, out_width), (out_width, 1))
    out_desc = TensorDescriptor.from_tensor(
        out_backing, [W22_BM_BLOCK_R, W22_BM_N128_BLOCK_K], o_layout
    )
    grid = (min(max(1, n_row_blocks * n_key_tiles), num_sms),)
    _w22_km_headpack_n128_bmax_bf16_kernel[grid](
        q_desc,
        k_desc,
        out_desc,
        weights,
        lens,
        prefix,
        out,
        block_max,
        rows,
        width,
        out_width,
        n_blocks,
        block_max.stride(0),
        weights.stride(0),
        n_row_blocks,
        n_key_tiles,
        H=heads,
        D=dim,
        BLOCK_R=W22_BM_BLOCK_R,
        BLOCK_K=W22_BM_N128_BLOCK_K,
        STAGES=W22_BM_STAGES,
        num_warps=W22_BM_N128_NUM_WARPS,
        PACK_H=W22_BM_N128_PACK_H,
    )


def launch_w22_headpack_n64_bmax(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    block_max: torch.Tensor,
    prefix: torch.Tensor,
    *,
    num_sms: int,
) -> None:
    """Launch ``b3_hp_n64_w16_bk256_sb_co`` BF16 scorer + ``block_max``."""
    rows, heads, dim = q.shape
    width = keys.shape[0]
    out_width = out.stride(0)
    assert out.dtype == torch.bfloat16 and block_max.dtype == torch.bfloat16
    assert heads == W22_BM_HEADS and dim == INDEX_HEAD_DIM
    n_row_blocks = triton.cdiv(rows, W22_BM_BLOCK_R)
    n_key_tiles = triton.cdiv(out_width, W22_BM_N64_BLOCK_K)
    n_blocks = triton.cdiv(width, W22_BM_BLOCK_KEYS)
    assert prefix.numel() >= n_row_blocks + 1
    assert block_max.shape[0] == rows and block_max.shape[1] >= n_blocks

    _w22_bm_visible_tile_prefix_kernel[(1,)](
        lens,
        prefix,
        rows,
        width,
        n_row_blocks,
        BLOCK_R=W22_BM_BLOCK_R,
        BLOCK_K=W22_BM_N64_BLOCK_K,
        CHUNK=256,
    )

    q_layout = gl.NVMMASharedLayout.get_default_for(
        [W22_BM_BLOCK_R, dim], gl.float8e4nv
    )
    k_layout = gl.NVMMASharedLayout.get_default_for(
        [W22_BM_N64_BLOCK_K, dim], gl.float8e4nv
    )
    q_desc = TensorDescriptor.from_tensor(
        q.view(rows, heads * dim), [W22_BM_BLOCK_R, dim], q_layout
    )
    k_desc = TensorDescriptor.from_tensor(
        keys, [W22_BM_N64_BLOCK_K, dim], k_layout
    )
    grid = (min(max(1, n_row_blocks * n_key_tiles), num_sms),)
    _w22_km_headpack_n64_bmax_bf16_kernel[grid](
        q_desc,
        k_desc,
        weights,
        lens,
        prefix,
        out,
        block_max,
        rows,
        width,
        out_width,
        n_blocks,
        block_max.stride(0),
        weights.stride(0),
        n_row_blocks,
        n_key_tiles,
        H=heads,
        D=dim,
        BLOCK_R=W22_BM_BLOCK_R,
        BLOCK_K=W22_BM_N64_BLOCK_K,
        STAGES=W22_BM_STAGES,
        num_warps=W22_BM_N64_NUM_WARPS,
        PACK_H=W22_BM_N64_PACK_H,
    )
