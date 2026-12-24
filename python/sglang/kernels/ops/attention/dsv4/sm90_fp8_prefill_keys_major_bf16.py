"""Direct BF16-output sibling kernel for Hopper keys-major prefill index scoring.

Standalone module so stock ``_keys_major_scores_kernel`` in
``sm90_fp8_prefill_keys_major.py`` (and all 4 ``dsv41_sm90.json`` JIT manifest
entries) remain 100% unmodified.

Writes ``acc.to(gl.bfloat16)`` directly to HBM (bit-for-bit identical to the
BF16 value rounded by stock ``acc.to(gl.bfloat16).to(gl.float32)``), cutting
score-buffer HBM writes and downstream ``topk_v2_bf16`` HBM reads in half.
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_HEAD_DIM
from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
    BLOCK_KEYS,
    BLOCK_ROWS,
    NUM_WARPS,
    STAGES,
    _last_row_block_at,
    _load_row_block,
    _prefetch_keys,
    _score_tile,
    _visible_tile_prefix_kernel,
    keys_major_scores_supported,
)


@gluon.jit
def _fill_invisible_tiles_bf16(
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
):
    """-inf for invisible tiles in BF16 with 16-byte STG.E.128 stores."""
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [num_warps, 1], [1, 0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    n_inv = n_row_blocks * n_key_tiles - n_vis_tiles
    u0 = (pid.to(gl.int64) * n_inv // grid).to(gl.int32)
    u1 = ((pid.to(gl.int64) + 1) * n_inv // grid).to(gl.int32)
    offs_r0 = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    offs_k0 = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, layout))
    neg_inf = gl.full([BLOCK_R, BLOCK_K], float("-inf"), gl.bfloat16, layout=layout)
    rb = 0
    lo = 0
    hi = 0
    first_kt = 0
    for u in range(u0, u1):
        if u >= hi:
            rb = _last_row_block_at(prefix_ptr, n_row_blocks, u, n_key_tiles, True)
            vis_lo = gl.load(prefix_ptr + rb)
            first_kt = gl.load(prefix_ptr + rb + 1) - vis_lo
            lo = rb * n_key_tiles - vis_lo
            hi = lo + n_key_tiles - first_kt
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = (first_kt + u - lo) * BLOCK_K + offs_k0
        ptrs = out_ptr + offs_r.to(gl.int64)[:, None] * OUT_L + offs_k[None, :]
        gl.store(ptrs, neg_inf, mask=(offs_r < B)[:, None] & (offs_k < OUT_L)[None, :])


@gluon.jit(do_not_specialize=["B", "L", "n_row_blocks", "n_key_tiles"])
def _keys_major_scores_bf16_kernel(
    q_desc,  # [B, H * D] e4m3, block [BLOCK_R, D]
    k_desc,  # [L, D] e4m3, block [BLOCK_K, D]
    w_ptr,  # [B, H] bf16
    lens_ptr,  # [B] int64
    prefix_ptr,  # [n_row_blocks + 1] int32
    out_ptr,  # [B, OUT_L] bf16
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
):
    """Stock-schedule keys-major scorer storing exact BF16 scores directly."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BLOCK_R, 32]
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
            p_lo, p_hi = _prefetch_keys(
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

    a0 = gl.zeros([BLOCK_K, BLOCK_R], gl.float32, layout=mma_layout)
    a1 = a0
    a2 = a0
    a3 = a0
    b0 = a0
    b1 = a0
    b2 = a0
    b3 = a0
    offs_r0 = gl.arange(0, BLOCK_R, layout=row_layout)
    offs_k0 = gl.arange(0, BLOCK_K, layout=key_layout)
    offs_w = gl.arange(0, H * BLOCK_R, layout=w_layout)
    neg_inf_bf16 = gl.full(
        [BLOCK_K, BLOCK_R], float("-inf"), gl.bfloat16, layout=mma_layout
    )
    rb = 0
    lo = 0
    hi = 0
    q_phase = 0
    n_vis = gl.zeros([BLOCK_R], gl.int64, layout=row_layout)
    for v in range(v0, v1):
        if v >= hi:
            rb = _last_row_block_at(prefix_ptr, n_row_blocks, v, n_key_tiles, False)
            lo = gl.load(prefix_ptr + rb)
            hi = gl.load(prefix_ptr + rb + 1)
            n_vis = _load_row_block(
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
        acc, a0, a1, a2, a3, b0, b1, b2, b3 = _score_tile(
            k_tile,
            q_smem,
            w_smem,
            hz,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            H,
            BLOCK_R,
            row_layout,
        )
        gl.barrier()
        if v + STAGES < v1:
            p_lo, p_hi = _prefetch_keys(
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
        offs_r = rb * BLOCK_R + offs_r0
        offs_k = (v - lo) * BLOCK_K + offs_k0
        logit = gl.where(
            offs_k[:, None] < n_vis[None, :], acc.to(gl.bfloat16), neg_inf_bf16
        )
        ptrs = out_ptr + offs_r.to(gl.int64)[None, :] * OUT_L + offs_k[:, None]
        gl.store(ptrs, logit, mask=(offs_r < B)[None, :] & (offs_k < OUT_L)[:, None])

    mbarrier.invalidate(q_bar)
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(k_bar.index(s))
    _fill_invisible_tiles_bf16(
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
    )


_num_sms_bf16 = {}


def keys_major_scores_bf16(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    grid_size: int = 0,
) -> None:
    """Write exact BF16 scores into ``out`` [rows, width] (row stride % 8 == 0)."""
    assert out.dtype == torch.bfloat16 and out.stride(1) == 1
    rows, heads, dim = q.shape
    width = keys.shape[0]
    out_width = out.stride(0)
    n_row_blocks = triton.cdiv(rows, BLOCK_ROWS)
    n_key_tiles = triton.cdiv(out_width, BLOCK_KEYS)
    prefix = torch.empty(n_row_blocks + 1, dtype=torch.int32, device=q.device)
    _visible_tile_prefix_kernel[(1,)](
        lens,
        prefix,
        rows,
        width,
        n_row_blocks,
        BLOCK_R=BLOCK_ROWS,
        BLOCK_K=BLOCK_KEYS,
        CHUNK=256,
    )
    q_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_ROWS, dim], gl.float8e4nv)
    k_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_KEYS, dim], gl.float8e4nv)
    q_desc = TensorDescriptor.from_tensor(
        q.view(rows, heads * dim), [BLOCK_ROWS, dim], q_layout
    )
    k_desc = TensorDescriptor.from_tensor(keys, [BLOCK_KEYS, dim], k_layout)
    if grid_size <= 0:
        device = q.device.index
        if device not in _num_sms_bf16:
            _num_sms_bf16[device] = torch.cuda.get_device_properties(
                device
            ).multi_processor_count
        grid_size = _num_sms_bf16[device]
    _keys_major_scores_bf16_kernel[(min(n_row_blocks * n_key_tiles, grid_size),)](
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
        BLOCK_R=BLOCK_ROWS,
        BLOCK_K=BLOCK_KEYS,
        STAGES=STAGES,
        num_warps=NUM_WARPS,
    )


def prewarm_keys_major_scores_bf16(device: torch.device, heads: int) -> None:
    """Prewarm BF16 keys-major scorer (and active lossless variant if stacked)."""
    from sglang.kernels.ops.attention.dsv4 import sm90_fp8_prefill_keys_major as km

    active_variant = getattr(km, "active_lossless_variant", lambda: "off")()
    block_k = 256 if active_variant.startswith("w16_bk256") else BLOCK_KEYS
    rows, width = BLOCK_ROWS + 1, block_k + 1
    q = torch.zeros(
        (rows, heads, INDEX_HEAD_DIM), device=device, dtype=torch.float8_e4m3fn
    )
    keys = torch.zeros(
        (width, INDEX_HEAD_DIM), device=device, dtype=torch.float8_e4m3fn
    )
    if not keys_major_scores_supported(q, keys):
        return
    weights = torch.ones((rows, heads), device=device, dtype=torch.bfloat16)
    lengths = torch.full((rows + 1,), width, device=device, dtype=torch.int64)
    for out_width in (triton.cdiv(width, 16) * 16, triton.cdiv(width, 8) * 8):
        out = torch.empty((rows, out_width), device=device, dtype=torch.bfloat16)
        for offset in (0, 1):
            if active_variant != "off":
                km.keys_major_scores(
                    q, weights, keys, lengths[offset : offset + rows], out
                )
            else:
                keys_major_scores_bf16(
                    q, weights, keys, lengths[offset : offset + rows], out
                )
    torch.cuda.synchronize(device)
