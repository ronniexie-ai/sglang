"""Wave 19 H200 SM90 D1-only Decode FP4 Indexer V2 Gluon Kernels (`G1a` + `C3@L8`).

Strictly lazy-imported by ``sm90_fp4_indexer_v2.py`` ONLY when
``SGLANG_OPT_H200_D1_INDEXER_V2=1`` passes startup TP consensus on verified
``NVIDIA H200`` (132-SM SM90) Decode workers (0 Triton/Gluon import when OFF
or on Prefill / Mix / Encoder / non-H200).

Numeric semantics (NOT bitwise identical to frozen ``#51`` BF16x2 epilogue):
  - Replaces ``#51``'s ``_relu_weight_bf16x2`` (5-PTX XU BF16x2 rounding) with
    pure FP32 ``gl.maximum(acc, 0.0, propagate_nan=ALL) * w_f32`` and FP32
    head reduction, matching FP64 more closely (Batch 19d H200 silicon:
    NRMSE improves by -0.00013 to -0.00022 vs ``#51``; NaN propagated
    faithfully per IEEE-754).
  - Both kernels are 100% deterministic (zero atomics, fixed CTA-to-tile
    schedule, strict FP32 score output, zero TopK changes, zero extra
    persistent HBM).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
)

W19_D1_HEADS = 32
W19_D1_INDEX_HEAD_DIM = 128
W19_D1_GROUP_SIZE = 6
W19_D1_BLOCK_K = 64
W19_D1_CANDIDATE_BLOCK_SIZE = 64
W19_D1_GROUPED_MAXNREG = 168
W19_D1_CAND_MAXNREG = 128
W19_D1_CAND_MIN_LANES = 8
W19_D1_CAND_MIN_CTAS = 1536


def compute_w19_d1_grouped_lanes(
    B: int, L: int, *, num_sms: int = 132
) -> tuple[int, int]:
    """Compute wave-aligned `(groups, lanes)` for Grouped `G1a` on H200.

    At `maxnreg=168`, H200 runs 3 CTAs/SM -> `wave_ctas = 3 * num_sms` (396).
    Uses 2 full waves (792 CTAs) for `groups >= 40` (`BS=64 -> ln=12`,
    `BS=56 -> ln=14`) and 1 full wave (396 CTAs) for `groups < 40`
    (`BS=32 -> ln=12`, `BS=1 -> ln=min(max_tiles, 396)`), yielding 96-100%
    SM wave fill across every CUDA graph batch size `BS=1..64`.
    """
    groups = (B + W19_D1_GROUP_SIZE - 1) // W19_D1_GROUP_SIZE
    max_tiles = (L + W19_D1_BLOCK_K - 1) // W19_D1_BLOCK_K
    wave_ctas = max(1, 3 * int(num_sms))
    target_wave = (2 * wave_ctas) if groups >= 40 else wave_ctas
    lanes = max(1, min(max_tiles, target_wave // max(1, groups)))
    return groups, lanes


def compute_w19_d1_cand_lanes(B: int, L: int) -> int:
    """Compute `lanes` for Candidate `C3@L8` (`ln=8` for `BS=32..64`, SM-filling for small `BS`)."""
    max_tiles = (L + W19_D1_BLOCK_K - 1) // W19_D1_BLOCK_K
    min_for_sms = (W19_D1_CAND_MIN_CTAS + max(1, B) - 1) // max(1, B)
    return max(1, min(max_tiles, max(W19_D1_CAND_MIN_LANES, min_for_sms)))


@gluon.jit
def _prmt_i32(a, b, sel):
    return gl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a, b, sel],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _max_nan(a, b):
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def _or_i32(a, b):
    return a | b


@gluon.jit
def _relu_weight_fp32(acc, w_f32):
    return gl.maximum(acc, 0.0, propagate_nan=tl.PropagateNan.ALL) * w_f32


@gluon.jit
def _head_sum_pair_fp32(s, BLOCK_K: gl.constexpr):
    x = gl.reshape(s, [BLOCK_K, 2, 2, 2, 4, 2])
    x = gl.permute(x, [0, 1, 2, 4, 5, 3])
    x0, x1 = gl.split(x)
    x0 = gl.permute(x0, [0, 1, 3, 4, 2])
    x1 = gl.permute(x1, [0, 1, 3, 4, 2])
    h0, h2 = gl.split(x0)
    h1, h3 = gl.split(x1)
    partial = ((h0 + h1) + h2) + h3
    even, odd = gl.split(partial)
    even = gl.sum(gl.sum(gl.reshape(even, [BLOCK_K, 2, 2, 2]), axis=2), axis=2)
    odd = gl.sum(gl.sum(gl.reshape(odd, [BLOCK_K, 2, 2, 2]), axis=2), axis=2)
    return even + odd


@gluon.jit
def _head_sum_single_fp32(s, BLOCK_K: gl.constexpr):
    x = gl.reshape(s, [BLOCK_K, 2, 2, 4, 2])
    x = gl.permute(x, [0, 1, 3, 4, 2])
    x0, x1 = gl.split(x)
    x0 = gl.permute(x0, [0, 2, 3, 1])
    x1 = gl.permute(x1, [0, 2, 3, 1])
    h0, h2 = gl.split(x0)
    h1, h3 = gl.split(x1)
    partial = ((h0 + h1) + h2) + h3
    even, odd = gl.split(partial)
    even = gl.sum(gl.sum(gl.reshape(even, [BLOCK_K, 2, 2]), axis=1), axis=1)
    odd = gl.sum(gl.sum(gl.reshape(odd, [BLOCK_K, 2, 2]), axis=1), axis=1)
    return even + odd


@gluon.jit
def _tile_slots_grouped_i32(
    slots_ptr,
    req,
    tile,
    visible,
    stride_slots,
    RATIO: gl.constexpr,
    LOG2_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    key_l: gl.constexpr,
):
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    stride_slots_i64 = stride_slots.to(gl.int64)
    valid = (keys < visible) & (keys.to(gl.int64) * RATIO < stride_slots_i64)
    safe_keys = gl.where(valid, keys, 0).to(gl.int64)
    slot = gl.load(
        slots_ptr + req * stride_slots_i64 + safe_keys * RATIO, mask=valid, other=-1
    ).to(gl.int32)
    valid_s = valid & (slot >= 0)
    phys = slot >> LOG2_RATIO
    return gl.where(valid_s, phys, -1), valid_s


@gluon.jit
def _tile_slots_cand_scalar_block_i32(
    slots_ptr,
    blocks_row,
    req,
    tile,
    count,
    num_cand_blocks,
    stride_slots,
    COMPRESS_RATIO: gl.constexpr,
    LOG2_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE_C: gl.constexpr,
    BLOCK_K: gl.constexpr,
    key_l: gl.constexpr,
):
    gl.static_assert(BLOCK_K == CANDIDATE_BLOCK_SIZE_C)
    in_blk_range = tile < num_cand_blocks
    block = gl.load(
        blocks_row + tile.to(gl.int64), mask=in_blk_range, other=-1
    ).to(gl.int32)
    blk_ok = in_blk_range & (block >= 0)
    safe_blk = gl.where(blk_ok, block, 0).to(gl.int64)
    lane_offs = gl.arange(0, BLOCK_K, layout=key_l)
    cols = tile * BLOCK_K + lane_offs
    logical = safe_blk * CANDIDATE_BLOCK_SIZE_C + lane_offs.to(gl.int64)
    stride_slots_i64 = stride_slots.to(gl.int64)
    valid_b = blk_ok & (cols < count) & (logical * COMPRESS_RATIO < stride_slots_i64)
    safe_logical = gl.where(valid_b, logical, 0)
    slot = gl.load(
        slots_ptr + req * stride_slots_i64 + safe_logical * COMPRESS_RATIO,
        mask=valid_b,
        other=-1,
    ).to(gl.int32)
    valid_s = valid_b & (slot >= 0)
    phys = slot >> LOG2_RATIO
    return gl.where(valid_s, phys, -1), valid_s


@gluon.jit
def _tile_payload_words_p2(
    table_w_ptr,
    table_u8_ptr,
    slot,
    valid,
    row_stride_w,
    row_stride_b,
    LOG2_PAGE: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    L3_W: gl.constexpr,
):
    PAGE_MASK: gl.constexpr = PAGE_SIZE - 1
    valid_slot = valid & (slot >= 0)
    safe_slot = gl.where(valid_slot, slot, 0)
    page = (safe_slot >> LOG2_PAGE).to(gl.int64)
    off = (safe_slot & PAGE_MASK).to(gl.int64)
    page_base_w = page * row_stride_w.to(gl.int64)
    page_base_b = page * row_stride_b.to(gl.int64)
    blk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3_W)))
    word = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3_W)))
    cols_w = gl.expand_dims(gl.expand_dims(blk * 4, 0), 2) + gl.expand_dims(
        gl.expand_dims(word, 0), 1
    )
    row_w = gl.expand_dims(gl.expand_dims(page_base_w + off * 16, 1), 2)
    payload_w = gl.load(
        table_w_ptr + row_w + cols_w.to(gl.int64),
        mask=gl.expand_dims(gl.expand_dims(valid_slot, 1), 2),
        other=0,
    )
    scale_row = gl.expand_dims(page_base_b + PAGE_SIZE * 64 + off * 4, 1)
    scales = gl.load(
        table_u8_ptr + scale_row + gl.expand_dims(blk.to(gl.int64), 0),
        mask=gl.expand_dims(valid_slot, 1),
        other=127,
    )
    return payload_w, scales


@gluon.jit
def _decode_tile_fp8_lut_l3(
    payload_w, scales, lut_pos_ptr, BLOCK_K: gl.constexpr, L3_W: gl.constexpr
):
    s_i32 = scales.to(gl.int32)
    pos_lo = gl.broadcast(
        gl.expand_dims(gl.load(lut_pos_ptr + s_i32 * 2), 2), payload_w
    )[0]
    pos_hi = gl.broadcast(
        gl.expand_dims(gl.load(lut_pos_ptr + s_i32 * 2 + 1), 2), payload_w
    )[0]
    sgn_tbl = gl.full([BLOCK_K, 4, 4], 0x8000, gl.int32, layout=L3_W)
    zero_tbl = gl.zeros([BLOCK_K, 4, 4], gl.int32, layout=L3_W)
    lo16 = payload_w & 0xFFFF
    hi16 = (payload_w >> 16) & 0xFFFF
    lo4 = _prmt_i32(pos_lo, pos_hi, lo16 & 0x7777) | _prmt_i32(
        sgn_tbl, zero_tbl, (lo16 >> 3) & 0x1111
    )
    hi4 = _prmt_i32(pos_lo, pos_hi, hi16 & 0x7777) | _prmt_i32(
        sgn_tbl, zero_tbl, (hi16 >> 3) & 0x1111
    )
    w8 = gl.join(lo4, hi4)
    b0 = (w8 & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b1 = ((w8 >> 8) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b2 = ((w8 >> 16) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b3 = ((w8 >> 24) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    even = gl.join(b0, b2)
    odd = gl.join(b1, b3)
    quad = gl.join(even, odd)
    return gl.reshape(quad, [BLOCK_K, 128])


@gluon.jit
def _fused_quant_grouped_q_to_smem(
    q_bf16_ptr,
    q_smem,
    first,
    B,
    stride_qrow,
):
    q_reg_l: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    q_rows = gl.arange(0, 64, layout=gl.SliceLayout(1, q_reg_l))
    q_cols = gl.arange(0, 128, layout=gl.SliceLayout(0, q_reg_l))
    total_qrows = B * 32
    for p in gl.static_range(3):
        qr = (first + 2 * p) * 32 + q_rows
        q_bf16 = gl.load(
            q_bf16_ptr
            + gl.expand_dims(qr.to(gl.int64) * stride_qrow.to(gl.int64), 1)
            + gl.expand_dims(q_cols.to(gl.int64), 0),
            mask=gl.expand_dims(qr < total_qrows, 1),
            other=0.0,
        ).to(gl.float32)
        is_nan = q_bf16 != q_bf16
        q_clamped = gl.minimum(gl.maximum(q_bf16, -448.0), 448.0)
        q_fp8 = gl.where(is_nan, float("nan"), q_clamped).to(gl.float8e4nv)
        q_smem.index(p).store(q_fp8)
    fence_async_shared()
    gl.barrier()


@gluon.jit
def _store_pair_bf16w_i32wbs_fp32(
    acc,
    w_pair_bf16,
    n_even,
    n_odd,
    valid_k_ep,
    out_ptr,
    block_scores_ptr,
    row0,
    rows_left,
    tile,
    L,
    num_blocks,
    stride_out,
    stride_block_scores,
    cap_i32,
    is_last_tile,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    w_pair_f32 = w_pair_bf16.to(gl.float32)
    s = _relu_weight_fp32(acc, gl.broadcast(gl.expand_dims(w_pair_f32, 0), acc)[0])
    logit = _head_sum_pair_fp32(s, BLOCK_K)
    LL: gl.constexpr = logit.type.layout
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, LL))
    pair = gl.arange(0, 2, layout=gl.SliceLayout(0, LL))
    live = pair < rows_left
    n_vis = gl.where(pair == 0, n_even, n_odd)
    valid_k_ll = gl.convert_layout(valid_k_ep, gl.SliceLayout(1, LL))
    key_valid = (
        gl.expand_dims(keys, 1) < gl.expand_dims(n_vis, 0)
    ) & gl.expand_dims(valid_k_ll, 1)
    logit = gl.where(key_valid, logit, float("-inf"))
    row = gl.expand_dims((row0 + pair).to(gl.int64), 0)
    gl.store(
        out_ptr
        + row * stride_out.to(gl.int64)
        + gl.expand_dims(keys.to(gl.int64), 1),
        logit,
        mask=gl.expand_dims(live, 0) & gl.expand_dims(keys < L, 1),
    )
    if WRITE_BLOCK_SCORES:
        blocks_per_tile: gl.constexpr = BLOCK_K // CANDIDATE_BLOCK_SIZE
        maxima = gl.reduce(
            gl.reshape(logit, [blocks_per_tile, CANDIDATE_BLOCK_SIZE, 2]), 1, _max_nan
        )
        BL: gl.constexpr = maxima.type.layout
        blocks = tile * blocks_per_tile + gl.arange(
            0, blocks_per_tile, layout=gl.SliceLayout(1, BL)
        )
        pair_b = gl.arange(0, 2, layout=gl.SliceLayout(0, BL))
        if is_last_tile:
            block_has_valid = (
                gl.reduce(
                    gl.reshape(
                        key_valid.to(gl.int32),
                        [blocks_per_tile, CANDIDATE_BLOCK_SIZE, 2],
                    ),
                    1,
                    _or_i32,
                )
                != 0
            )
            n_vis_b = gl.where(pair_b == 0, n_even, n_odd)
            ne_b = gl.minimum(n_vis_b, cap_i32)
            last_b = (ne_b - 1) // CANDIDATE_BLOCK_SIZE
            maxima = gl.where(
                block_has_valid
                & gl.expand_dims(ne_b > 0, 0)
                & (gl.expand_dims(blocks, 1) == gl.expand_dims(last_b, 0)),
                float("inf"),
                maxima,
            )
        gl.store(
            block_scores_ptr
            + gl.expand_dims((row0 + pair_b).to(gl.int64), 0)
            * stride_block_scores.to(gl.int64)
            + gl.expand_dims(blocks.to(gl.int64), 1),
            maxima,
            mask=gl.expand_dims(pair_b < rows_left, 0)
            & gl.expand_dims(blocks < num_blocks, 1),
        )


@gluon.jit(
    do_not_specialize=[
        "B",
        "L",
        "num_blocks",
        "stride_slots",
        "stride_out",
        "stride_block_scores",
    ]
)
def _w19_d1_grouped_g1a_kernel(
    q_bf16_ptr,
    w_ptr,
    slots_ptr,
    req_ptr,
    lens_ptr,
    table_u8_ptr,
    table_w_ptr,
    lut_pos_ptr,
    out_ptr,
    block_scores_ptr,
    B,
    L,
    num_blocks,
    row_stride_b,
    row_stride_w,
    stride_qrow,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    LOG2_RATIO: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    LOG2_PAGE: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    """Production `G1a_bf16w_i32wbs_r168` Grouped D1 Decode FP4 Indexer kernel."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
    )
    L3_W: gl.constexpr = gl.BlockedLayout([1, 1, 4], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3_W))
    group_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [64, 128], gl.float8e4nv
    )
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.float8e4nv
    )

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [3, 64, 128], q_layout)
    k_smem_0 = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_K, 128], k_layout)

    first = gl.program_id(0) * 6
    lane = gl.program_id(1)
    stride = gl.num_programs(1)

    offs_g = gl.arange(0, 8, layout=group_l)
    in_group = (offs_g < 6) & (first + offs_g < B)
    first_i64 = first.to(gl.int64)
    offs_g_i64 = offs_g.to(gl.int64)
    group_req = gl.load(req_ptr + first_i64 + offs_g_i64, mask=in_group, other=-1)
    req = gl.load(req_ptr + first_i64)
    mixed = gl.max(gl.where(in_group & (group_req != req), 1, 0), axis=0)
    num_rows = gl.minimum(B - first, 6)
    visible = gl.load(lens_ptr + first_i64 + offs_g_i64, mask=in_group, other=0)
    visible = gl.max(gl.minimum(gl.maximum(visible, 0), L), axis=0).to(gl.int32)
    visible = gl.where((mixed == 0) & (req >= 0), visible, 0)
    req = gl.where(req >= 0, req, 0).to(gl.int64)

    n0 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 0, mask=0 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n1 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 1, mask=1 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n2 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 2, mask=2 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n3 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 3, mask=3 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n4 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 4, mask=4 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n5 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first_i64 + 5, mask=5 < num_rows, other=0), 0), L
    ).to(gl.int32)

    l_i32 = gl.maximum(L, 0).to(gl.int32)
    max_t = gl.maximum(gl.cdiv(L, BLOCK_K), 0).to(gl.int32)
    cap_i32 = l_i32
    t_last_min = max_t
    t_last_max = -1
    if WRITE_BLOCK_SCORES:
        max_slot_keys = (
            gl.maximum(stride_slots.to(gl.int64), 0) + COMPRESS_RATIO - 1
        ) // COMPRESS_RATIO
        cap_i32 = gl.minimum(l_i32.to(gl.int64), max_slot_keys).to(gl.int32)
        bpt: gl.constexpr = BLOCK_K // CANDIDATE_BLOCK_SIZE
        ne0 = gl.minimum(n0, cap_i32)
        ne1 = gl.minimum(n1, cap_i32)
        ne2 = gl.minimum(n2, cap_i32)
        ne3 = gl.minimum(n3, cap_i32)
        ne4 = gl.minimum(n4, cap_i32)
        ne5 = gl.minimum(n5, cap_i32)
        t0 = ((ne0 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        t1 = ((ne1 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        t2 = ((ne2 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        t3 = ((ne3 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        t4 = ((ne4 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        t5 = ((ne5 - 1) // CANDIDATE_BLOCK_SIZE) // bpt
        hi0 = gl.where((ne0 > 0) & (0 < num_rows), t0, -1)
        hi1 = gl.where((ne1 > 0) & (1 < num_rows), t1, -1)
        hi2 = gl.where((ne2 > 0) & (2 < num_rows), t2, -1)
        hi3 = gl.where((ne3 > 0) & (3 < num_rows), t3, -1)
        hi4 = gl.where((ne4 > 0) & (4 < num_rows), t4, -1)
        hi5 = gl.where((ne5 > 0) & (5 < num_rows), t5, -1)
        lo0 = gl.where((ne0 > 0) & (0 < num_rows), t0, max_t)
        lo1 = gl.where((ne1 > 0) & (1 < num_rows), t1, max_t)
        lo2 = gl.where((ne2 > 0) & (2 < num_rows), t2, max_t)
        lo3 = gl.where((ne3 > 0) & (3 < num_rows), t3, max_t)
        lo4 = gl.where((ne4 > 0) & (4 < num_rows), t4, max_t)
        lo5 = gl.where((ne5 > 0) & (5 < num_rows), t5, max_t)
        t_last_min = gl.minimum(
            gl.minimum(lo0, lo1), gl.minimum(gl.minimum(lo2, lo3), gl.minimum(lo4, lo5))
        )
        t_last_max = gl.maximum(
            gl.maximum(hi0, hi1), gl.maximum(gl.maximum(hi2, hi3), gl.maximum(hi4, hi5))
        )

    w_cols = gl.arange(0, 64, layout=gl.SliceLayout(0, mma_layout))
    w_row_off = w_cols // 32
    w_h_i64 = (w_cols % 32).to(gl.int64)
    stride_wb_i64 = stride_wb.to(gl.int64)
    w0 = gl.load(
        w_ptr + (first + 0 + w_row_off).to(gl.int64) * stride_wb_i64 + w_h_i64,
        mask=w_row_off < num_rows,
        other=0.0,
    )
    w1 = gl.load(
        w_ptr + (first + 2 + w_row_off).to(gl.int64) * stride_wb_i64 + w_h_i64,
        mask=(2 + w_row_off) < num_rows,
        other=0.0,
    )
    w2 = gl.load(
        w_ptr + (first + 4 + w_row_off).to(gl.int64) * stride_wb_i64 + w_h_i64,
        mask=(4 + w_row_off) < num_rows,
        other=0.0,
    )

    _fused_quant_grouped_q_to_smem(q_bf16_ptr, q_smem, first, B, stride_qrow)

    n_tiles = gl.cdiv(visible, BLOCK_K)
    tiles_per_lane = gl.cdiv(n_tiles, stride)
    t_begin = lane * tiles_per_lane
    t_end = gl.minimum(t_begin + tiles_per_lane, n_tiles)

    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)

    if t_begin < t_end:
        slot, valid = _tile_slots_grouped_i32(
            slots_ptr,
            req,
            t_begin,
            visible,
            stride_slots,
            COMPRESS_RATIO,
            LOG2_RATIO,
            BLOCK_K,
            key_l,
        )
        valid_cur = valid
        payload, scales = _tile_payload_words_p2(
            table_w_ptr,
            table_u8_ptr,
            slot,
            valid,
            row_stride_w,
            row_stride_b,
            LOG2_PAGE,
            PAGE_SIZE,
            L3_W,
        )
        slot, valid = _tile_slots_grouped_i32(
            slots_ptr,
            req,
            t_begin + 1,
            visible,
            stride_slots,
            COMPRESS_RATIO,
            LOG2_RATIO,
            BLOCK_K,
            key_l,
        )
        valid_next = valid

        for tile in range(t_begin, t_end):
            k_tile = _decode_tile_fp8_lut_l3(
                payload, scales, lut_pos_ptr, BLOCK_K, L3_W
            )
            payload, scales = _tile_payload_words_p2(
                table_w_ptr,
                table_u8_ptr,
                slot,
                valid,
                row_stride_w,
                row_stride_b,
                LOG2_PAGE,
                PAGE_SIZE,
                L3_W,
            )
            slot, valid = _tile_slots_grouped_i32(
                slots_ptr,
                req,
                tile + 2,
                visible,
                stride_slots,
                COMPRESS_RATIO,
                LOG2_RATIO,
                BLOCK_K,
                key_l,
            )
            gl.barrier()
            k_smem_0.store(k_tile)
            fence_async_shared()
            gl.barrier()

            p0 = warpgroup_mma(
                k_smem_0,
                q_smem.index(0).permute((1, 0)),
                acc_a,
                use_acc=False,
                is_async=True,
            )
            p1 = warpgroup_mma(
                k_smem_0,
                q_smem.index(1).permute((1, 0)),
                acc_b,
                use_acc=False,
                is_async=True,
            )
            is_lt = (tile >= t_last_min) & (tile <= t_last_max)
            acc_a = warpgroup_mma_wait(1, deps=[p0])
            _store_pair_bf16w_i32wbs_fp32(
                acc_a,
                w0,
                n0,
                n1,
                valid_cur,
                out_ptr,
                block_scores_ptr,
                first + 0,
                num_rows,
                tile,
                L,
                num_blocks,
                stride_out,
                stride_block_scores,
                cap_i32,
                is_lt,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
            )
            p2 = warpgroup_mma(
                k_smem_0,
                q_smem.index(2).permute((1, 0)),
                acc_a,
                use_acc=False,
                is_async=True,
            )
            acc_b = warpgroup_mma_wait(1, deps=[p1])
            if 2 < num_rows:
                _store_pair_bf16w_i32wbs_fp32(
                    acc_b,
                    w1,
                    n2,
                    n3,
                    valid_cur,
                    out_ptr,
                    block_scores_ptr,
                    first + 2,
                    num_rows - 2,
                    tile,
                    L,
                    num_blocks,
                    stride_out,
                    stride_block_scores,
                    cap_i32,
                    is_lt,
                    BLOCK_K,
                    WRITE_BLOCK_SCORES,
                    CANDIDATE_BLOCK_SIZE,
                )
            acc_a = warpgroup_mma_wait(0, deps=[p2])
            if 4 < num_rows:
                _store_pair_bf16w_i32wbs_fp32(
                    acc_a,
                    w2,
                    n4,
                    n5,
                    valid_cur,
                    out_ptr,
                    block_scores_ptr,
                    first + 4,
                    num_rows - 4,
                    tile,
                    L,
                    num_blocks,
                    stride_out,
                    stride_block_scores,
                    cap_i32,
                    is_lt,
                    BLOCK_K,
                    WRITE_BLOCK_SCORES,
                    CANDIDATE_BLOCK_SIZE,
                )
            valid_cur = valid_next
            valid_next = valid


@gluon.jit
def _store_cand_tile_fp32(
    acc,
    w_f32,
    valid_k_ep,
    out_row_ptr,
    tile,
    count,
    L,
    BLOCK_K: gl.constexpr,
):
    s = _relu_weight_fp32(acc, w_f32)
    logit = _head_sum_single_fp32(s, BLOCK_K)
    LL: gl.constexpr = logit.type.layout
    cols = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=LL)
    valid_k_ll = gl.convert_layout(valid_k_ep, LL)
    logit = gl.where((cols < count) & valid_k_ll, logit, float("-inf"))
    gl.store(out_row_ptr + cols.to(gl.int64), logit, mask=cols < L)


@gluon.jit(
    do_not_specialize=[
        "B",
        "L",
        "num_cand_blocks",
        "stride_slots",
        "stride_blocks",
        "stride_out",
    ]
)
def _w19_d1_cand_c3_kernel(
    q_bf16_ptr,
    w_ptr,
    slots_ptr,
    req_ptr,
    blocks_ptr,
    counts_ptr,
    table_u8_ptr,
    table_w_ptr,
    lut_pos_ptr,
    out_ptr,
    B,
    L,
    num_cand_blocks,
    row_stride_b,
    row_stride_w,
    stride_qrow,
    stride_wb,
    stride_slots,
    stride_blocks,
    stride_out,
    COMPRESS_RATIO: gl.constexpr,
    LOG2_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE_C: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    LOG2_PAGE: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Production `C3_rs_ldg128_0smem_fp32` Candidate D1 Decode FP4 Indexer kernel."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 32]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=4
    )
    l3_rs_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [8, 0, 0]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
        warp_bases=[[16, 0, 0], [32, 0, 0]],
        block_bases=[],
        shape=[64, 4, 4],
    )
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, l3_rs_layout))
    q_reg_l: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    q_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [32, 128], gl.float8e4nv
    )

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [32, 128], q_smem_layout)

    row = gl.program_id(0)
    row_i64 = row.to(gl.int64)
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    req_raw = gl.load(req_ptr + row_i64)
    count_raw = gl.load(counts_ptr + row_i64)
    count = gl.minimum(gl.maximum(count_raw, 0), L).to(gl.int32)
    count = gl.where(req_raw >= 0, count, 0)
    req = gl.where(req_raw >= 0, req_raw, 0).to(gl.int64)
    blocks_row = blocks_ptr + row_i64 * stride_blocks.to(gl.int64)
    out_row_ptr = out_ptr + row_i64 * stride_out.to(gl.int64)

    n_tiles = gl.cdiv(count, BLOCK_K)
    tiles_per_lane = gl.cdiv(n_tiles, stride)
    t_begin = lane * tiles_per_lane
    t_end = gl.minimum(t_begin + tiles_per_lane, n_tiles)

    if t_begin < t_end:
        q_rows = gl.arange(0, 32, layout=gl.SliceLayout(1, q_reg_l))
        q_cols = gl.arange(0, 128, layout=gl.SliceLayout(0, q_reg_l))
        q_row_i32 = row * 32 + q_rows
        q_bf16 = gl.load(
            q_bf16_ptr
            + gl.expand_dims(q_row_i32.to(gl.int64) * stride_qrow.to(gl.int64), 1)
            + gl.expand_dims(q_cols.to(gl.int64), 0),
            mask=gl.expand_dims(q_row_i32 < B * 32, 1),
            other=0.0,
        ).to(gl.float32)
        is_nan = q_bf16 != q_bf16
        q_clamped = gl.minimum(gl.maximum(q_bf16, -448.0), 448.0)
        q_smem.store(gl.where(is_nan, float("nan"), q_clamped).to(gl.float8e4nv))
        fence_async_shared()
        gl.barrier()

        cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mma_layout))
        w_1d = gl.load(
            w_ptr + row_i64 * stride_wb.to(gl.int64) + cols.to(gl.int64)
        ).to(gl.float32)
        acc_a = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)
        acc_b = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)
        w_f32 = gl.broadcast(gl.expand_dims(w_1d, 0), acc_a)[0]

        slot, valid = _tile_slots_cand_scalar_block_i32(
            slots_ptr,
            blocks_row,
            req,
            t_begin,
            count,
            num_cand_blocks,
            stride_slots,
            COMPRESS_RATIO,
            LOG2_RATIO,
            CANDIDATE_BLOCK_SIZE_C,
            BLOCK_K,
            key_l,
        )
        valid_cur = valid
        payload, scales = _tile_payload_words_p2(
            table_w_ptr,
            table_u8_ptr,
            slot,
            valid,
            row_stride_w,
            row_stride_b,
            LOG2_PAGE,
            PAGE_SIZE,
            l3_rs_layout,
        )
        slot, valid = _tile_slots_cand_scalar_block_i32(
            slots_ptr,
            blocks_row,
            req,
            t_begin + 1,
            count,
            num_cand_blocks,
            stride_slots,
            COMPRESS_RATIO,
            LOG2_RATIO,
            CANDIDATE_BLOCK_SIZE_C,
            BLOCK_K,
            key_l,
        )
        valid_next = valid

        k_reg = gl.convert_layout(
            _decode_tile_fp8_lut_l3(
                payload, scales, lut_pos_ptr, BLOCK_K, l3_rs_layout
            ),
            a_layout,
        )
        if t_begin + 1 < t_end:
            payload, scales = _tile_payload_words_p2(
                table_w_ptr,
                table_u8_ptr,
                slot,
                valid,
                row_stride_w,
                row_stride_b,
                LOG2_PAGE,
                PAGE_SIZE,
                l3_rs_layout,
            )
            slot, valid = _tile_slots_cand_scalar_block_i32(
                slots_ptr,
                blocks_row,
                req,
                t_begin + 2,
                count,
                num_cand_blocks,
                stride_slots,
                COMPRESS_RATIO,
                LOG2_RATIO,
                CANDIDATE_BLOCK_SIZE_C,
                BLOCK_K,
                key_l,
            )

        p_a = warpgroup_mma(
            k_reg, q_smem.permute((1, 0)), acc_a, use_acc=False, is_async=True
        )

        tile = t_begin
        while tile + 1 < t_end:
            k_reg = gl.convert_layout(
                _decode_tile_fp8_lut_l3(
                    payload, scales, lut_pos_ptr, BLOCK_K, l3_rs_layout
                ),
                a_layout,
            )
            p_b = warpgroup_mma(
                k_reg, q_smem.permute((1, 0)), acc_b, use_acc=False, is_async=True
            )
            acc_a = warpgroup_mma_wait(1, deps=[p_a])
            _store_cand_tile_fp32(
                acc_a, w_f32, valid_cur, out_row_ptr, tile, count, L, BLOCK_K
            )
            valid_cur = valid_next
            valid_next = valid

            if tile + 2 < t_end:
                payload, scales = _tile_payload_words_p2(
                    table_w_ptr,
                    table_u8_ptr,
                    slot,
                    valid,
                    row_stride_w,
                    row_stride_b,
                    LOG2_PAGE,
                    PAGE_SIZE,
                    l3_rs_layout,
                )
                slot, valid = _tile_slots_cand_scalar_block_i32(
                    slots_ptr,
                    blocks_row,
                    req,
                    tile + 3,
                    count,
                    num_cand_blocks,
                    stride_slots,
                    COMPRESS_RATIO,
                    LOG2_RATIO,
                    CANDIDATE_BLOCK_SIZE_C,
                    BLOCK_K,
                    key_l,
                )
                k_reg = gl.convert_layout(
                    _decode_tile_fp8_lut_l3(
                        payload, scales, lut_pos_ptr, BLOCK_K, l3_rs_layout
                    ),
                    a_layout,
                )
                p_a = warpgroup_mma(
                    k_reg, q_smem.permute((1, 0)), acc_a, use_acc=False, is_async=True
                )
                acc_b = warpgroup_mma_wait(1, deps=[p_b])
                _store_cand_tile_fp32(
                    acc_b, w_f32, valid_cur, out_row_ptr, tile + 1, count, L, BLOCK_K
                )
                valid_cur = valid_next
                valid_next = valid
                if tile + 3 < t_end:
                    payload, scales = _tile_payload_words_p2(
                        table_w_ptr,
                        table_u8_ptr,
                        slot,
                        valid,
                        row_stride_w,
                        row_stride_b,
                        LOG2_PAGE,
                        PAGE_SIZE,
                        l3_rs_layout,
                    )
                    slot, valid = _tile_slots_cand_scalar_block_i32(
                        slots_ptr,
                        blocks_row,
                        req,
                        tile + 4,
                        count,
                        num_cand_blocks,
                        stride_slots,
                        COMPRESS_RATIO,
                        LOG2_RATIO,
                        CANDIDATE_BLOCK_SIZE_C,
                        BLOCK_K,
                        key_l,
                    )
                tile += 2
            else:
                acc_b = warpgroup_mma_wait(0, deps=[p_b])
                _store_cand_tile_fp32(
                    acc_b, w_f32, valid_cur, out_row_ptr, tile + 1, count, L, BLOCK_K
                )
                tile += 2

        if tile < t_end:
            acc_a = warpgroup_mma_wait(0, deps=[p_a])
            _store_cand_tile_fp32(
                acc_a, w_f32, valid_cur, out_row_ptr, tile, count, L, BLOCK_K
            )


def launch_w19_d1_grouped_g1a(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    lut_pos: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    block_scores: Optional[torch.Tensor],
    *,
    compress_ratio: int,
    write_block_scores: bool,
    candidate_block_size: int,
    num_sms: int = 132,
) -> Any:
    """Zero-alloc, zero-host-sync CUDA-Graph-safe launcher for Grouped `G1a`."""
    B = int(q.shape[0])
    L = int(out.shape[1])
    if B == 0 or L == 0:
        return None
    log2_page = page_size.bit_length() - 1
    log2_ratio = 1 if compress_ratio == 2 else 0
    q_bf16_2d = q.view(B * W19_D1_HEADS, W19_D1_INDEX_HEAD_DIM)
    table_w = table.view(torch.int32)
    groups, lanes = compute_w19_d1_grouped_lanes(B, L, num_sms=num_sms)
    cbs = candidate_block_size if write_block_scores else 1
    bs_t = block_scores if write_block_scores and block_scores is not None else out
    num_blocks = (
        min(int(bs_t.shape[1]), (L + cbs - 1) // cbs) if write_block_scores else 0
    )

    return _w19_d1_grouped_g1a_kernel[(groups, lanes)](
        q_bf16_2d,
        weights,
        slots,
        req_indices,
        lens,
        table,
        table_w,
        lut_pos,
        out,
        bs_t,
        B,
        L,
        num_blocks,
        int(table.stride(0)),
        int(table_w.stride(0)),
        int(q_bf16_2d.stride(0)),
        int(weights.stride(0)),
        int(slots.stride(0)),
        int(out.stride(0)),
        int(bs_t.stride(0)),
        COMPRESS_RATIO=compress_ratio,
        LOG2_RATIO=log2_ratio,
        PAGE_SIZE=page_size,
        LOG2_PAGE=log2_page,
        BLOCK_K=W19_D1_BLOCK_K,
        WRITE_BLOCK_SCORES=write_block_scores,
        CANDIDATE_BLOCK_SIZE=cbs,
        num_warps=4,
        maxnreg=W19_D1_GROUPED_MAXNREG,
    )


def launch_w19_d1_cand_c3(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    lut_pos: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    candidate_block_size: int,
) -> Any:
    """Zero-alloc, zero-host-sync CUDA-Graph-safe launcher for Candidate `C3@L8`."""
    B = int(q.shape[0])
    L = int(out.shape[1])
    if B == 0 or L == 0:
        return None
    log2_page = page_size.bit_length() - 1
    log2_ratio = 1 if compress_ratio == 2 else 0
    q_bf16_2d = q.view(B * W19_D1_HEADS, W19_D1_INDEX_HEAD_DIM)
    table_w = table.view(torch.int32)
    lanes = compute_w19_d1_cand_lanes(B, L)

    return _w19_d1_cand_c3_kernel[(B, lanes)](
        q_bf16_2d,
        weights,
        slots,
        req_indices,
        candidate_blocks,
        counts,
        table,
        table_w,
        lut_pos,
        out,
        B,
        L,
        int(candidate_blocks.shape[1]),
        int(table.stride(0)),
        int(table_w.stride(0)),
        int(q_bf16_2d.stride(0)),
        int(weights.stride(0)),
        int(slots.stride(0)),
        int(candidate_blocks.stride(0)),
        int(out.stride(0)),
        COMPRESS_RATIO=compress_ratio,
        LOG2_RATIO=log2_ratio,
        CANDIDATE_BLOCK_SIZE_C=candidate_block_size,
        PAGE_SIZE=page_size,
        LOG2_PAGE=log2_page,
        BLOCK_K=W19_D1_BLOCK_K,
        num_warps=4,
        maxnreg=W19_D1_CAND_MAXNREG,
    )
