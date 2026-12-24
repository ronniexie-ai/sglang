"""Inverse RoPE + per-32 FP8 rounding of the DeepSeek-V4.1 wo_a input, in one launch.

For ``o`` = the attention output's real heads [T, H, 512] (rope in the last 64,
possibly a strided view of the head-padded buffer), each function is bitwise

    fused_rope_inplace(o[..., -64:], None, freqs_cis, positions, inverse=True)

followed by ``fp8_block32_quant_mn_major(o.view(T, G, -1))`` (the ``quant`` forms)
or ``fp8_block32_quant_dequant`` (the ``qdq`` forms). The rotation repeats
deepseek_rope_kernel's inverse with NVCC's contraction (first product fused,
second rounded) and rounds to bf16; 32-value blocks never cross a head since
512 % 32 == 0. Unlike the replaced kernels they leave ``o`` unmodified. The
per-head form runs one program per (row, head); the ``rows`` form handles four
heads per program, for prefill-sized row counts.
"""

from functools import lru_cache
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.dsv4_fast_triton_launch import (
    FastTritonKernelCache,
    cached_validated_env,
    device_index_of,
    fast_launch_active,
    int_spec,
    is_current_stream_capturing,
    ptr_spec,
)
from sglang.kernels.ops.quantization.fp8_block32_qdq import mn_major_scale_buffer

_WO_A_ROPE_QUANT_COALESCED_FAST_CACHE = FastTritonKernelCache(
    "_wo_a_rope_quant_rows_coalesced_kernel"
)

# Columns per program of the rows kernel: 2048 (four heads) with 2 warps, the
# fastest on H20-3e at 4096 rows x 64 heads, within noise of 4096.
_ROWS_BLOCK = 2048


@triton.jit
def _wo_a_rope_qdq_kernel(
    X,
    F,
    POS,
    Y,
    S,
    SX_T,
    SX_H,
    S_T,
    H: tl.constexpr,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    GROUP: tl.constexpr,
    QUANT: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    NB: tl.constexpr = D // GROUP
    r = tl.arange(0, NB)[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    base = X + row * SX_T + head * SX_H
    value = tl.load(base + r).to(tl.float32)
    partner = tl.load(base + (r ^ 1)).to(tl.float32)
    position = tl.load(POS + row)
    is_rope = r >= D - ROPE
    pair = (r - (D - ROPE)) // 2
    cos = tl.load(F + position * ROPE + pair * 2, is_rope, 0)
    sin = tl.load(F + position * ROPE + pair * 2 + 1, is_rope, 0)
    # deepseek_rope_kernel, inverse: real = xr*c + xi*s, imag = xi*c - xr*s.
    real = tl.fma(value, cos, partner * sin)  # even r: value = xr, partner = xi
    # IEEE negation: Triton's unary minus is 0 - x and would turn -0 into +0.
    imag = tl.fma(value, cos, (partner * sin) * -1.0)  # odd r: value = xi
    rotated = tl.where((r & 1) == 0, real, imag).to(tl.bfloat16).to(tl.float32)
    x = tl.where(is_rope, rotated, value)
    amax = tl.maximum(tl.max(tl.abs(x), 1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.div_rn(x, scale[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    if QUANT:
        tl.store(Y + row * (H * D) + head * D + r, q)
        tl.store(S + (head * NB + tl.arange(0, NB)) * S_T + row, scale)
    else:
        y = q.to(tl.float32) * scale[:, None]
        tl.store(Y + row * (H * D) + head * D + r, y.to(tl.bfloat16))


def can_use_wo_a_rope_quant(
    o: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> bool:
    return (
        o.is_cuda
        and o.dim() == 3
        and o.shape[2] == 512
        and o.dtype == torch.bfloat16
        and o.stride(2) == 1
        and o.stride(1) == 512
        and freqs_cis.dtype == torch.complex64
        and freqs_cis.is_contiguous()
        and freqs_cis.shape[1] == 32
        and positions.shape == (o.shape[0],)
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
    )


def _launch_per_head(o, freqs_cis, positions, out, scale, *, quant: bool) -> None:
    t, h, d = o.shape
    _wo_a_rope_qdq_kernel[(t, h)](
        o,
        torch.view_as_real(freqs_cis),
        positions,
        out,
        scale,
        o.stride(0),
        o.stride(1),
        scale.stride(1) if quant else 0,
        H=h,
        D=d,
        ROPE=64,
        GROUP=32,
        QUANT=quant,
        num_warps=4,
    )


def wo_a_rope_qdq(
    o: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """o [T, H, 512] bf16 -> contiguous rounded bf16 [T, H * 512]."""
    assert can_use_wo_a_rope_quant(o, freqs_cis, positions)
    t, h, d = o.shape
    out = torch.empty((t, h * d), dtype=o.dtype, device=o.device)
    if t and h:
        _launch_per_head(o, freqs_cis, positions, out, out, quant=False)
    return out


def wo_a_rope_quant_block32(
    o: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """o [T, H, 512] bf16 -> (e4m3 [T, H * 512], fp32 MN-major scales [T, H * 16])."""
    assert can_use_wo_a_rope_quant(o, freqs_cis, positions)
    t, h, d = o.shape
    out = torch.empty((t, h * d), dtype=torch.float8_e4m3fn, device=o.device)
    scale = mn_major_scale_buffer(t, h * d // 32, o.device)
    if t and h:
        _launch_per_head(o, freqs_cis, positions, out, scale, quant=True)
    return out, scale


@triton.jit
def _block32_quant_store(x, Y, S, row, blocks, offsets, N: tl.constexpr, S_T, store):
    # The quotient by the exact reciprocal of the power-of-two scale: bitwise div_rn.
    amax = tl.maximum(tl.max(tl.abs(x), 1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    recip = tl.div_rn(tl.full(scale.shape, 1.0, tl.float32), scale)
    q = tl.minimum(tl.maximum(x * recip[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Y + row * N + offsets, q, store[:, None])
    tl.store(S + blocks * S_T + row, scale, store)


@triton.jit
def _block32_qdq_store(x, Y, row, offsets, N: tl.constexpr, store):
    amax = tl.maximum(tl.max(tl.abs(x), 1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.div_rn(x, scale[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    y = q.to(tl.float32) * scale[:, None]
    tl.store(Y + row * N + offsets, y.to(tl.bfloat16), store[:, None])


@triton.jit
def _wo_a_rope_quant_rows_kernel(
    X,
    F,
    POS,
    Y,
    S,
    SX_T,
    S_T,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    DEQUANT: tl.constexpr,
):
    row, chunk = tl.program_id(0), tl.program_id(1)
    NB: tl.constexpr = BLOCK // 32
    HEADS: tl.constexpr = BLOCK // 512
    blocks = chunk * NB + tl.arange(0, NB)
    cols = tl.arange(0, 32)
    offsets = blocks[:, None] * 32 + cols[None, :]
    x = tl.load(X + row * SX_T + offsets).to(tl.float32)
    # Blocks 14 and 15 of every 512-wide head hold its rope columns; they are
    # quantized from the rotated values below.
    if DEQUANT:
        _block32_qdq_store(x, Y, row, offsets, N, (blocks % 16) < 14)
    else:
        _block32_quant_store(x, Y, S, row, blocks, offsets, N, S_T, (blocks % 16) < 14)
    rope = tl.arange(0, HEADS * 2)
    rope_blocks = chunk * NB + (rope // 2) * 16 + 14 + (rope % 2)
    rope_offsets = rope_blocks[:, None] * 32 + cols[None, :]
    value = tl.load(X + row * SX_T + rope_offsets).to(tl.float32)
    partner = tl.load(X + row * SX_T + (rope_offsets ^ 1)).to(tl.float32)
    position = tl.load(POS + row)
    pair = ((rope_offsets % 512) - 448) // 2
    cos = tl.load(F + position * 64 + pair * 2)
    sin = tl.load(F + position * 64 + pair * 2 + 1)
    # The expressions of _wo_a_rope_qdq_kernel.
    real = tl.fma(value, cos, partner * sin)
    imag = tl.fma(value, cos, (partner * sin) * -1.0)
    rotated = tl.where((cols[None, :] & 1) == 0, real, imag)
    rotated = rotated.to(tl.bfloat16).to(tl.float32)
    if DEQUANT:
        _block32_qdq_store(rotated, Y, row, rope_offsets, N, rope_blocks >= 0)
    else:
        _block32_quant_store(
            rotated, Y, S, row, rope_blocks, rope_offsets, N, S_T, rope_blocks >= 0
        )


def can_use_wo_a_rope_quant_rows(
    o: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> bool:
    return o.shape[1] % (_ROWS_BLOCK // 512) == 0 and can_use_wo_a_rope_quant(
        o, freqs_cis, positions
    )


# Opt-in H200 132-SM SM90 coalesced multi-row profiles for wo_a_rope_quant_block32_rows:
# (BLOCK_M, BLOCK_H, num_warps). Tiling BLOCK_M >= 8 consecutive rows per CTA writes
# MN-major scales S[block * S_T + row] contiguously along rows instead of 1-row
# strided 4B stores, keeping exact arithmetic parity with _wo_a_rope_quant_rows_kernel.
# Note: align(M, 4) guarantees 16B scale-column alignment across all shapes (32B/64B
# full-sector alignment on M % 8 == 0 / M % 16 == 0).
_H200_WO_A_ROPE_QUANT_PROFILES = {
    "bm8_h1": (8, 1, 4),
    "bm8_h2": (8, 2, 4),
    "bm16_h1": (16, 1, 4),
    "bm16_h2": (16, 2, 8),
}
_H200_WO_A_ROPE_QUANT_MIN_ROWS = 512
H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV = (
    "SGLANG_OPT_H200_D1_WOA_ROPE_QUANT_COALESCED_ALL_M"
)
# Batch 13 Wave A tym-7 H200 silicon-verified coalesced bm8_h1 (8, 1, 4) wins
# +6.4%..+10.9% conservative across T=192..384 (100% bitwise + Graph PASS).
# T >= 64 gives >= 512 CTAs (3.88 waves on 132 SMs, H=64) while keeping tiny
# T < 64 (e.g., S2 C=1 T=6) on stock so SM utilization never underfills.
_H200_D1_WO_A_ROPE_QUANT_MIN_ROWS = 64
_H200_D1_WO_A_ROPE_QUANT_DEFAULT_MODE = "bm8_h1"
_H200_D1_BOOL_TRUE = frozenset(("1", "true", "yes", "on"))
_H200_D1_BOOL_FALSE = frozenset(("", "0", "false", "no", "off", "none"))
_H200_D1_UNSET = object()


def _resolve_h200_wo_a_rope_quant_mode(override: object = _H200_D1_UNSET) -> str:
    """Validate and parse SGLANG_OPT_H200_WO_A_ROPE_QUANT_MODE (global fail-fast)."""
    raw_val = (
        os.environ.get("SGLANG_OPT_H200_WO_A_ROPE_QUANT_MODE", "")
        if override is _H200_D1_UNSET
        else ("" if override is None else str(override))
    )
    raw = raw_val.strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return "off"
    if raw not in _H200_WO_A_ROPE_QUANT_PROFILES:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_WO_A_ROPE_QUANT_MODE={raw!r}; expected one of "
            f"'off', {', '.join(sorted(_H200_WO_A_ROPE_QUANT_PROFILES))}"
        )
    return raw


def _resolve_h200_d1_wo_a_rope_quant_all_m(override: object = _H200_D1_UNSET) -> bool:
    """Validate and parse SGLANG_OPT_H200_D1_WOA_ROPE_QUANT_COALESCED_ALL_M."""
    raw_val = (
        os.environ.get(H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV, "")
        if override is _H200_D1_UNSET
        else ("" if override is None else str(override))
    )
    raw = raw_val.strip().lower()
    if raw in _H200_D1_BOOL_FALSE:
        return False
    if raw in _H200_D1_BOOL_TRUE:
        return True
    raise ValueError(
        f"Invalid {H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV}={raw!r}; expected one of "
        "'0', '1', 'false', 'true', 'off', 'on', 'no', 'yes'."
    )


def _is_dsv41_decode_role() -> bool:
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role

    try:
        return dsv41_sm90_role() == "decode"
    except RuntimeError:
        return False


def validate_h200_wo_a_rope_quant_config(
    *,
    mode_override: object = _H200_D1_UNSET,
    all_m_override: object = _H200_D1_UNSET,
) -> str:
    """Explicit config validation entry point for startup or unit tests."""
    if (
        mode_override is _H200_D1_UNSET
        and all_m_override is _H200_D1_UNSET
        and fast_launch_active()
    ):
        mode = cached_validated_env(
            "wo_a_rope_quant_mode", _resolve_h200_wo_a_rope_quant_mode
        )
        cached_validated_env(
            "wo_a_rope_quant_d1_all_m", _resolve_h200_d1_wo_a_rope_quant_all_m
        )
        return mode
    mode = _resolve_h200_wo_a_rope_quant_mode(mode_override)
    _resolve_h200_d1_wo_a_rope_quant_all_m(all_m_override)
    return mode


@lru_cache(maxsize=None)
def _is_h200_132sm_sm90_device_index(device_index: int) -> bool:
    if device_index < 0 or not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(device_index)
        name = str(getattr(props, "name", "") or "")
        sm_count = int(getattr(props, "multi_processor_count", 0))
        major = getattr(props, "major", None)
        minor = getattr(props, "minor", None)
        if major is None or minor is None:
            return False
        cap = (int(major), int(minor))
    except Exception:
        return False
    return (
        "NVIDIA H200" in name
        and "NVL" not in name.upper()
        and sm_count == 132
        and cap == (9, 0)
    )


def _is_h200_132sm_sm90(device: torch.device) -> bool:
    if getattr(device, "type", None) != "cuda":
        return False
    idx = device.index
    if idx is None:
        try:
            idx = torch.cuda.current_device()
        except Exception:
            return False
    return _is_h200_132sm_sm90_device_index(int(idx))


@triton.jit
def _block32_quant_store_coalesced(
    x,
    Y,
    S,
    rows,
    row_mask,
    blocks,
    offsets,
    N: tl.constexpr,
    S_T,
    block_mask,
):
    # Matches _block32_quant_store arithmetic while writing [BLOCK_M, NB] scales
    # transposed so contiguous rows are the inner (stride-1) dimension in S.
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    recip = tl.div_rn(tl.full(scale.shape, 1.0, tl.float32), scale)
    q = tl.minimum(tl.maximum(x * recip[:, :, None], -448.0), 448.0).to(tl.float8e4nv)
    y_mask = row_mask[:, None, None] & block_mask[None, :, None]
    tl.store(Y + rows[:, None, None] * N + offsets[None, :, :], q, mask=y_mask)
    s_mask = block_mask[:, None] & row_mask[None, :]
    tl.store(
        S + blocks[:, None].to(tl.int64) * S_T + rows[None, :],
        tl.trans(scale),
        mask=s_mask,
    )


@triton.jit
def _wo_a_rope_quant_rows_coalesced_kernel(
    X,
    F,
    POS,
    Y,
    S,
    T,
    SX_T,
    S_T,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < T
    chunk = tl.program_id(1)
    NB: tl.constexpr = BLOCK_H * 16
    blocks = chunk * NB + tl.arange(0, NB)
    cols = tl.arange(0, 32)
    offsets = blocks[:, None] * 32 + cols[None, :]

    x = tl.load(
        X + rows[:, None, None] * SX_T + offsets[None, :, :],
        mask=row_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    _block32_quant_store_coalesced(
        x, Y, S, rows, row_mask, blocks, offsets, N, S_T, (blocks % 16) < 14
    )

    rope = tl.arange(0, BLOCK_H * 2)
    rope_blocks = chunk * NB + (rope // 2) * 16 + 14 + (rope % 2)
    rope_offsets = rope_blocks[:, None] * 32 + cols[None, :]
    value = tl.load(
        X + rows[:, None, None] * SX_T + rope_offsets[None, :, :],
        mask=row_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    partner = tl.load(
        X + rows[:, None, None] * SX_T + (rope_offsets ^ 1)[None, :, :],
        mask=row_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    position = tl.load(POS + rows, mask=row_mask, other=0).to(tl.int64)
    pair = ((rope_offsets % 512) - 448) // 2
    cos = tl.load(
        F + position[:, None, None] * 64 + pair[None, :, :] * 2,
        mask=row_mask[:, None, None],
        other=0.0,
    )
    sin = tl.load(
        F + position[:, None, None] * 64 + pair[None, :, :] * 2 + 1,
        mask=row_mask[:, None, None],
        other=0.0,
    )
    real = tl.fma(value, cos, partner * sin)
    imag = tl.fma(value, cos, (partner * sin) * -1.0)
    rotated = tl.where((cols[None, None, :] & 1) == 0, real, imag)
    rotated = rotated.to(tl.bfloat16).to(tl.float32)
    _block32_quant_store_coalesced(
        rotated,
        Y,
        S,
        rows,
        row_mask,
        rope_blocks,
        rope_offsets,
        N,
        S_T,
        rope_blocks >= 0,
    )


def _select_h200_wo_a_rope_quant_cfg(
    t: int, h: int, device: torch.device, *, dequant: bool
) -> Optional[Tuple[int, int, int]]:
    """Select coalesced sibling config with unified fail-fast & strict isolation.

    Dispatch contract (strictly ordered):
      1. Validate both env whitelists first (invalid values ALWAYS fail fast
         with ValueError regardless of T, H, dequant, role, or device).
      2. Both OFF -> return None immediately without probing CUDA device properties.
      3. Non-H200 / non-132-SM / non-SM90 device -> return None (fallback stock).
      4. dequant=True -> None; on D1 decode with ALL_M=1 uses T >= 64 (defaulting
         profile to 'bm8_h1' when MODE is unset), otherwise keeps T >= 512 so
         Prefill is 100% unaffected even if ALL_M=1 is exported globally.
      5. H % block_h != 0 -> None.
    """
    if fast_launch_active():
        mode = cached_validated_env(
            "wo_a_rope_quant_mode", _resolve_h200_wo_a_rope_quant_mode
        )
        d1_all_m = cached_validated_env(
            "wo_a_rope_quant_d1_all_m", _resolve_h200_d1_wo_a_rope_quant_all_m
        )
    else:
        mode = _resolve_h200_wo_a_rope_quant_mode()
        d1_all_m = _resolve_h200_d1_wo_a_rope_quant_all_m()
    if mode == "off" and not d1_all_m:
        return None
    if not _is_h200_132sm_sm90(device):
        return None
    if dequant:
        return None
    use_d1_decode = d1_all_m and _is_dsv41_decode_role()
    effective_mode = (
        mode
        if mode != "off"
        else (_H200_D1_WO_A_ROPE_QUANT_DEFAULT_MODE if use_d1_decode else "off")
    )
    if effective_mode == "off":
        return None
    min_rows = (
        _H200_D1_WO_A_ROPE_QUANT_MIN_ROWS
        if use_d1_decode
        else _H200_WO_A_ROPE_QUANT_MIN_ROWS
    )
    if t < min_rows:
        return None
    block_m, block_h, num_warps = _H200_WO_A_ROPE_QUANT_PROFILES[effective_mode]
    if h % block_h != 0:
        return None
    return block_m, block_h, num_warps


def _launch_rows(o, freqs_cis, positions, out, scale, *, dequant: bool) -> None:
    t, h, d = o.shape
    n = h * d
    coalesced_cfg = _select_h200_wo_a_rope_quant_cfg(t, h, o.device, dequant=dequant)
    if coalesced_cfg is not None:
        block_m, block_h, num_warps = coalesced_cfg
        freqs_real = torch.view_as_real(freqs_cis)
        if fast_launch_active():
            dev = device_index_of(o)
            if dev >= 0:
                grid = ((t + block_m - 1) // block_m, h // block_h)
                sx_t = o.stride(0)
                s_t = scale.stride(1)
                params = (
                    o,
                    freqs_real,
                    positions,
                    out,
                    scale,
                    t,
                    sx_t,
                    s_t,
                    n,
                    block_m,
                    block_h,
                )
                key = (
                    dev,
                    ptr_spec(o, dev),
                    ptr_spec(freqs_real, dev),
                    ptr_spec(positions, dev),
                    ptr_spec(out, dev),
                    ptr_spec(scale, dev),
                    int_spec(t),
                    int_spec(sx_t),
                    int_spec(s_t),
                    n,
                    block_m,
                    block_h,
                    num_warps,
                )
                if _WO_A_ROPE_QUANT_COALESCED_FAST_CACHE.try_launch(
                    grid, dev, key, params
                ):
                    return
                capturing = is_current_stream_capturing()
                compiled = _wo_a_rope_quant_rows_coalesced_kernel[grid](
                    o,
                    freqs_real,
                    positions,
                    out,
                    scale,
                    t,
                    sx_t,
                    s_t,
                    N=n,
                    BLOCK_M=block_m,
                    BLOCK_H=block_h,
                    num_warps=num_warps,
                )
                _WO_A_ROPE_QUANT_COALESCED_FAST_CACHE.record(
                    _wo_a_rope_quant_rows_coalesced_kernel,
                    dev,
                    key,
                    params,
                    compiled,
                    capturing,
                )
                return
        _wo_a_rope_quant_rows_coalesced_kernel[(triton.cdiv(t, block_m), h // block_h)](
            o,
            freqs_real,
            positions,
            out,
            scale,
            t,
            o.stride(0),
            scale.stride(1),
            N=n,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return
    _wo_a_rope_quant_rows_kernel[(t, n // _ROWS_BLOCK)](
        o,
        torch.view_as_real(freqs_cis),
        positions,
        out,
        scale,
        o.stride(0),
        0 if dequant else scale.stride(1),
        N=n,
        BLOCK=_ROWS_BLOCK,
        DEQUANT=dequant,
        num_warps=2,
    )


# Exact power-of-two FP32 scale emitted by _block32_quant_store for an all-zero
# row (amax floor = 1e-4 -> ceil_pow2(1e-4 / 448.0) = 2**-22, bits 0x34800000).
WO_A_BLOCK32_ZERO_ROW_SCALE: float = float(2.0**-22)
_INT32_INDEX_LIMIT: int = 1 << 31


def _tensor_byte_span(tensor: torch.Tensor) -> Optional[Tuple[int, int]]:
    """Conservative half-open live byte span ``[start, end)`` for ``tensor``."""
    if tensor.numel() == 0:
        return None
    elem_size = (
        int(tensor.element_size())
        if hasattr(tensor, "element_size")
        else int(getattr(tensor.dtype, "itemsize", 0))
    )
    if elem_size <= 0:
        raise ValueError(
            f"Unsupported tensor dtype element size for {getattr(tensor, 'dtype', None)!r}"
        )
    min_off = 0
    max_off = 0
    for dim_size, dim_stride in zip(tensor.shape, tensor.stride()):
        if dim_size > 1:
            span = (int(dim_size) - 1) * int(dim_stride)
            if span >= 0:
                max_off += span
            else:
                min_off += span
    base = int(tensor.data_ptr())
    return base + min_off * elem_size, base + (max_off + 1) * elem_size


def _spans_overlap(
    a: Optional[Tuple[int, int]], b: Optional[Tuple[int, int]]
) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def wo_a_rope_quant_block32_rows(
    o: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``wo_a_rope_quant_block32`` for many rows; H must be a multiple of 4.

    Optional pre-allocated ``out`` ([T, H * 512] float8_e4m3fn contiguous) and
    ``scale`` ([T, H * 16] float32 MN-major with stride(0) == 1, stride(1) >= T,
    and stride(1) % 4 == 0, such as a prefix slice ``buf[:T]`` of a bucket-sized
    ``mn_major_scale_buffer``) allow writing directly into fixed-address graph
    bridge tensors without copying ``o``. Pre-allocated destinations must be
    byte-range disjoint from each other and from ``o``, ``freqs_cis``, and
    ``positions``, and all device index spans must remain strictly below 2**31.
    """
    validate_h200_wo_a_rope_quant_config()
    assert can_use_wo_a_rope_quant_rows(o, freqs_cis, positions)
    t, h, d = o.shape
    n = h * d
    n_blocks = n // 32
    if (out is None) != (scale is None):
        raise ValueError(
            "out and scale must either both be provided or both be None"
        )
    if t > 0:
        sx_t = int(o.stride(0))
        if (
            t >= _INT32_INDEX_LIMIT
            or n >= _INT32_INDEX_LIMIT
            or t * n >= _INT32_INDEX_LIMIT
            or sx_t < 0
            or sx_t >= _INT32_INDEX_LIMIT
            or (t - 1) * sx_t + n >= _INT32_INDEX_LIMIT
            or int(freqs_cis.shape[0]) * 64 >= _INT32_INDEX_LIMIT
        ):
            raise ValueError(
                "wo_a_rope_quant_block32_rows input/output index span exceeds "
                f"int32 kernel limit (T={t}, N={n}, sx_t={sx_t}, "
                f"freqs_rows={freqs_cis.shape[0]})"
            )
    if out is None:
        if t > 0 and n_blocks > 0:
            s_t_alloc = ((t + 3) // 4) * 4
            if (
                s_t_alloc >= _INT32_INDEX_LIMIT
                or n_blocks * s_t_alloc >= _INT32_INDEX_LIMIT
                or (n_blocks - 1) * s_t_alloc + (t - 1) >= _INT32_INDEX_LIMIT
            ):
                raise ValueError(
                    "wo_a_rope_quant_block32_rows scale index span exceeds "
                    f"int32 kernel limit (T={t}, n_blocks={n_blocks}, s_t={s_t_alloc})"
                )
        out = torch.empty((t, n), dtype=torch.float8_e4m3fn, device=o.device)
        scale = mn_major_scale_buffer(t, n_blocks, o.device)
    else:
        assert scale is not None
        if (
            not isinstance(out, torch.Tensor)
            or not isinstance(scale, torch.Tensor)
            or out.device != o.device
            or scale.device != o.device
            or out.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32
            or tuple(out.shape) != (t, n)
            or not out.is_contiguous()
            or tuple(scale.shape) != (t, n_blocks)
            or scale.stride(0) != 1
            or scale.stride(1) < t
            or (t > 0 and scale.stride(1) % 4 != 0)
            or (
                t > 0
                and out.is_cuda
                and int(out.data_ptr()) % 16 != 0
            )
            or (
                t > 0
                and scale.is_cuda
                and int(scale.data_ptr()) % 16 != 0
            )
        ):
            raise ValueError(
                "Invalid pre-allocated wo_a_rope_quant_block32_rows buffers: "
                f"out=(shape={getattr(out, 'shape', None)}, dtype={getattr(out, 'dtype', None)}, "
                f"contig={getattr(out, 'is_contiguous', lambda: False)()}), "
                f"scale=(shape={getattr(scale, 'shape', None)}, dtype={getattr(scale, 'dtype', None)}, "
                f"strides={getattr(scale, 'stride', lambda: None)()}), "
                f"expected T={t}, N={n}, n_blocks={n_blocks}"
            )
        if t > 0 and n_blocks > 0:
            s_t = int(scale.stride(1))
            if (
                s_t >= _INT32_INDEX_LIMIT
                or n_blocks * s_t >= _INT32_INDEX_LIMIT
                or (n_blocks - 1) * s_t + (t - 1) >= _INT32_INDEX_LIMIT
            ):
                raise ValueError(
                    "Pre-allocated wo_a_rope_quant_block32_rows scale index span "
                    f"exceeds int32 kernel limit (T={t}, n_blocks={n_blocks}, s_t={s_t})"
                )
        if t > 0:
            out_span = _tensor_byte_span(out)
            scale_span = _tensor_byte_span(scale)
            input_spans = (
                _tensor_byte_span(o),
                _tensor_byte_span(freqs_cis),
                _tensor_byte_span(positions),
            )
            if _spans_overlap(out_span, scale_span) or any(
                _spans_overlap(dst_span, src_span)
                for dst_span in (out_span, scale_span)
                for src_span in input_spans
            ):
                raise ValueError(
                    "Pre-allocated wo_a_rope_quant_block32_rows destinations must "
                    "not overlap each other or live input tensors (o, freqs_cis, positions)"
                )
    if t:
        _launch_rows(o, freqs_cis, positions, out, scale, dequant=False)
    return out, scale


def wo_a_rope_qdq_rows(
    o: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """``wo_a_rope_qdq`` with four heads per program; H must be a multiple of 4."""
    validate_h200_wo_a_rope_quant_config()
    assert can_use_wo_a_rope_quant_rows(o, freqs_cis, positions)
    t, h, d = o.shape
    out = torch.empty((t, h * d), dtype=o.dtype, device=o.device)
    if t:
        _launch_rows(o, freqs_cis, positions, out, out, dequant=True)
    return out
