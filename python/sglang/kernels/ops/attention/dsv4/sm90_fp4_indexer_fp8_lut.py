"""Hopper SM90 FP8 E4M3 Paged-FP4-LUT Split-K WGMMA for D1 Decode Grouped Indexer.

Batch 12 H200 silicon winners (Grouped layers ONLY; Candidate layers stay on
stock BF16 ``fp4_index_logits_candidates_wgmma``):
  - ``mode="k128"``: 1-stage dbuf1 LUT + chained K=128 FP8 WGMMA
    (``BLOCK_K=64``, ``num_warps=4``, ``maxnreg=128``, 32 KiB SMEM).
    Batch 12 H200: BS=56 +1.14 ms/step (+36.8% on 128K, +53.1% on 3x64K),
    BS=64 +1.30 ms/step, 0 B persistent HBM (+2 KiB per-device LUT constant),
    ``graph_ok=True``. Numerics: Hopper FP8 WGMMA uses low-precision internal
    partial accumulation across the 4 K=32 slices (Batch 12 synthetic FP4-grid
    measured ``nrmse=0.00078``, ``recall@2048=0.999786``,
    ``bs_recall@256=0.999674``); requires full-model quality verification on
    silicon before promotion.
  - ``mode="k32_exact"``: 2-stage dbuf2 LUT + four independent K=32 FP8 WGMMA
    dots summed in canonical FP32 order ``((p0 + p1) + p2) + p3``
    (``BLOCK_K=64``, ``num_warps=4``, ``maxnreg=168``, 40 KiB SMEM).
    Batch 12 H200: BS=56 +0.27 ms/step, BS=64 +0.31 ms/step, ``graph_ok=True``.
    Numerics: bit-identical to stock ``_grouped_wgmma_kernel`` whenever queries
    and scaled FP4 keys lie on the exact E4M3FN representable grid within
    ``[-448, 448]`` (Batch 12 synthetic FP4-grid measured ``max_abs=0.0``,
    ``nrmse=0.0``, ``recall@2048=1.0``, ``bs_recall@256=1.0``); inputs outside
    exact E4M3FN range experience E4M3FN rounding/clamping.

Note: 2-stage ``dbuf2`` is intentionally restricted to ``k32_exact`` only
(Batch 12 observed ``ptxas`` crash on ``dbuf2 + K32_EXACT=False``).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

HEADS = 32
INDEX_HEAD_DIM = 128
FP8_E4M3_MAX = 448.0
_GROUP_SIZE = 6
_BLOCK_K = 64
_K128_MAXNREG = 128
_K128_0SPILL_MAXNREG = 168
_K32_EXACT_MAXNREG = 168
_CAND_K128_MAXNREG = 144
_CAND_K32_EXACT_MAXNREG = 128
_H200_132SM_COUNT = 132
_ALLOWED_CANDIDATE_BLOCK_SIZES = frozenset((1, 2, 4, 8, 16, 32, 64))

D1_INDEXER_FP8_LUT_ENV = "SGLANG_OPT_H200_D1_INDEXER_FP8_LUT"
ALLOWED_D1_INDEXER_FP8_LUT_MODES = frozenset(("off", "k128", "k32_exact"))
D1_INDEXER_CAND_LUT_ENV = "SGLANG_OPT_H200_D1_INDEXER_CAND_LUT"
ALLOWED_D1_INDEXER_CAND_LUT_MODES = frozenset(("off", "k128", "k32_exact"))
D1_INDEXER_GROUPED_0SPILL_ENV = "SGLANG_OPT_H200_D1_INDEXER_GROUPED_0SPILL"
_BOOL_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_BOOL_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

HAS_TORCH = False
HAS_GLUON = False

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]


class _StubNamespace:
    constexpr = Any

    def __getattr__(self, name: str) -> Any:
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _dec(fn: Any) -> Any:
            return fn

        return _dec


try:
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

    HAS_GLUON = True
except Exception:
    triton = _StubNamespace()  # type: ignore[assignment]
    tl = _StubNamespace()  # type: ignore[assignment]
    gluon = _StubNamespace()  # type: ignore[assignment]
    gl = _StubNamespace()  # type: ignore[assignment]
    fence_async_shared = None  # type: ignore[assignment]
    mbarrier = None  # type: ignore[assignment]
    tma = None  # type: ignore[assignment]
    warpgroup_mma = None  # type: ignore[assignment]
    warpgroup_mma_wait = None  # type: ignore[assignment]
    TensorDescriptor = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Strict switch parsing, SM90 (9, 0) gate, and pure-Python E4M3FN LUT builder
# ---------------------------------------------------------------------------


def parse_d1_indexer_fp8_lut_mode(raw: Any) -> str:
    """Strictly parse and validate ``SGLANG_OPT_H200_D1_INDEXER_FP8_LUT``.

    Returns one of ``"off"``, ``"k128"``, ``"k32_exact"``.
    ``None`` and empty string ``""`` map to ``"off"``; whitespace-only
    non-empty strings, non-strings (including bool/int), and unknown tokens
    raise ``ValueError`` (fail-fast).
    """
    if raw is None:
        return "off"
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"{D1_INDEXER_FP8_LUT_ENV} must be a string in "
            f"{sorted(ALLOWED_D1_INDEXER_FP8_LUT_MODES)}, got {raw!r}"
        )
    if raw == "":
        return "off"
    normalized = raw.strip().lower()
    if normalized not in ALLOWED_D1_INDEXER_FP8_LUT_MODES:
        raise ValueError(
            f"Invalid {D1_INDEXER_FP8_LUT_ENV}={raw!r}; expected one of "
            f"{sorted(ALLOWED_D1_INDEXER_FP8_LUT_MODES)}"
        )
    return normalized


def active_d1_indexer_fp8_lut_mode() -> str:
    """Read and strictly validate the active grouped FP8 LUT mode from env."""
    return parse_d1_indexer_fp8_lut_mode(os.getenv(D1_INDEXER_FP8_LUT_ENV, ""))


def parse_d1_indexer_cand_lut_mode(raw: Any) -> str:
    """Strictly parse and validate ``SGLANG_OPT_H200_D1_INDEXER_CAND_LUT``.

    Returns one of ``"off"``, ``"k128"``, ``"k32_exact"``.
    ``None`` and empty string ``""`` map to ``"off"``; whitespace-only
    non-empty strings, non-strings (including bool/int), and unknown tokens
    raise ``ValueError`` (fail-fast).
    """
    if raw is None:
        return "off"
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"{D1_INDEXER_CAND_LUT_ENV} must be a string in "
            f"{sorted(ALLOWED_D1_INDEXER_CAND_LUT_MODES)}, got {raw!r}"
        )
    if raw == "":
        return "off"
    normalized = raw.strip().lower()
    if normalized not in ALLOWED_D1_INDEXER_CAND_LUT_MODES:
        raise ValueError(
            f"Invalid {D1_INDEXER_CAND_LUT_ENV}={raw!r}; expected one of "
            f"{sorted(ALLOWED_D1_INDEXER_CAND_LUT_MODES)}"
        )
    return normalized


def active_d1_indexer_cand_lut_mode() -> str:
    """Read and strictly validate the active Wave 12 candidate FP8 LUT mode."""
    return parse_d1_indexer_cand_lut_mode(os.getenv(D1_INDEXER_CAND_LUT_ENV, ""))


def parse_d1_indexer_grouped_0spill(raw: Any) -> bool:
    """Strictly parse and validate ``SGLANG_OPT_H200_D1_INDEXER_GROUPED_0SPILL``.

    ``None`` and ``""`` map to ``False``; explicit false/true strings map to
    ``False``/``True``; whitespace-only non-empty strings, non-strings, and
    unknown tokens fail-fast with ``ValueError``.
    """
    if raw is None:
        return False
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"{D1_INDEXER_GROUPED_0SPILL_ENV} must be a string in "
            f"{sorted(_BOOL_FALSE_VALUES | _BOOL_TRUE_VALUES)}, got {raw!r}"
        )
    if raw == "":
        return False
    normalized = raw.strip().lower()
    if normalized in _BOOL_FALSE_VALUES:
        return False
    if normalized in _BOOL_TRUE_VALUES:
        return True
    raise ValueError(
        f"Invalid {D1_INDEXER_GROUPED_0SPILL_ENV}={raw!r}; expected one of "
        f"{sorted(_BOOL_FALSE_VALUES | _BOOL_TRUE_VALUES)}"
    )


def active_d1_indexer_grouped_0spill() -> bool:
    """Read and strictly validate the Wave 12 grouped 0-spill r168 switch."""
    return parse_d1_indexer_grouped_0spill(
        os.getenv(D1_INDEXER_GROUPED_0SPILL_ENV, "")
    )


_LUT_POS_CACHE: Dict[Tuple[str, Optional[int]], Any] = {}
_SM90_DEVICE_CACHE: Dict[Tuple[str, Optional[int]], bool] = {}
_H200_132SM_DEVICE_CACHE: Dict[Tuple[str, Optional[int]], bool] = {}
_W12_PRECOMPILED_KEYS: set[Tuple[Optional[int], str, bool, int]] = set()


def _reset_caches_for_testing() -> None:
    """Clear per-device LUT, SM90/H200 capability, and precompile caches (tests only)."""
    _LUT_POS_CACHE.clear()
    _SM90_DEVICE_CACHE.clear()
    _H200_132SM_DEVICE_CACHE.clear()
    _W12_PRECOMPILED_KEYS.clear()


def _device_cache_key(device: Any) -> Tuple[str, Optional[int]]:
    dev_type = getattr(device, "type", None)
    dev_index = getattr(device, "index", None)
    if dev_type == "cuda" and dev_index is None and HAS_TORCH and torch is not None:
        try:
            dev_index = int(torch.cuda.current_device())
        except Exception:
            dev_index = None
    return (str(dev_type), dev_index)


def is_sm90_cuda_device(device: Any) -> bool:
    """Return True iff ``device`` is an NVIDIA Hopper SM90 (9, 0) CUDA GPU."""
    if not HAS_TORCH or torch is None or device is None:
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    if getattr(getattr(torch, "version", None), "hip", None) is not None:
        return False
    key = _device_cache_key(device)
    cached = _SM90_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(device)
            ok = tuple(cap) == (9, 0)
    except Exception:
        ok = False
    _SM90_DEVICE_CACHE[key] = ok
    return ok


def is_h200_132sm_sm90_device(device: Any) -> bool:
    """Return True iff ``device`` is a verified NVIDIA H200 SXM (132-SM, non-NVL, SM90)."""
    if not HAS_TORCH or torch is None or device is None:
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    if getattr(getattr(torch, "version", None), "hip", None) is not None:
        return False
    key = _device_cache_key(device)
    cached = _H200_132SM_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device)
            name = str(getattr(props, "name", "") or "")
            sm_count = int(getattr(props, "multi_processor_count", 0))
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            if major is not None and minor is not None:
                cap = (int(major), int(minor))
            else:
                cap = tuple(torch.cuda.get_device_capability(device))
            ok = (
                "NVIDIA H200" in name
                and "NVL" not in name.upper()
                and sm_count == _H200_132SM_COUNT
                and cap == (9, 0)
            )
    except Exception:
        ok = False
    _H200_132SM_DEVICE_CACHE[key] = ok
    return ok


def is_w12_d1_decode_indexer_runtime_eligible(*, forward_batch: Any = None) -> bool:
    """Strict fail-closed runtime scope guard for Wave 12 H200 D1 FP32 indexer kernels.

    Active ONLY when ALL hold:
      - ``dsv41_sm90_role() == "decode"`` and ``dsv41_sm90_on("indexer")``
        (excludes prefill, mix, encoder, unset, and disabled indexer)
      - non-CP / non-DCP (``attn_cp_size <= 1`` and ``not dcp_enabled``;
        and if ``forward_batch`` is supplied, ``not is_cp_active(forward_batch)``)
      - decode / target_verify / idle batch only (``not is_extend_in_batch``;
        and if ``forward_batch`` is supplied, ``forward_mode`` in decode/target_verify/idle)
      - non-deterministic and non-batch-invariant inference

    Imports stay outside any exception handler so missing symbols fail loudly
    rather than silently disabling Wave 12 kernels; only unpublished runtime
    context state (``ValueError`` / ``RuntimeError``) fails closed.
    """
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
    from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

    if dsv41_sm90_role() != "decode" or not dsv41_sm90_on("indexer"):
        return False
    if is_batch_invariant_mode_enabled():
        return False
    try:
        exec_cfg = get_exec()
        parallel = get_parallel()
        fwd_flags = get_forward()
    except (ValueError, RuntimeError):
        return False
    if getattr(
        getattr(exec_cfg, "deterministic", None),
        "enable_deterministic_inference",
        False,
    ):
        return False
    if int(getattr(parallel, "attn_cp_size", 1)) > 1:
        return False
    if bool(getattr(parallel, "dcp_enabled", False)):
        return False
    if bool(getattr(fwd_flags, "is_extend_in_batch", False)):
        return False
    if forward_batch is not None:
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not (
            mode.is_decode() or mode.is_target_verify() or mode.is_idle()
        ):
            return False
        if is_cp_active(forward_batch):
            return False
    return True


def _e2m1_value(code: int) -> float:
    """Decode a 4-bit FP4 E2M1 nibble (0..15) to its exact Python float."""
    mag_lut = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    val = mag_lut[code & 7]
    return -val if (code & 8) else val


def _float_to_e4m3fn_byte(x: float) -> int:
    """Convert a Python float to IEEE/OCP FP8 E4M3FN byte (RNE, clamp ±448)."""
    if math.isnan(x):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0.0 else 0
    ax = abs(x)
    if ax == 0.0:
        return sign
    if ax >= FP8_E4M3_MAX:
        return sign | 0x7E
    # Subnormal region: value = m * 2^-9, m in 0..7 (boundary at 2^-6 = 8 * 2^-9)
    if ax < 2.0 ** -6:
        scaled = ax * (2.0 ** 9)
        m = int(math.floor(scaled))
        frac = scaled - m
        if frac > 0.5 or (frac == 0.5 and (m & 1) == 1):
            m += 1
        if m == 8:
            return sign | (1 << 3)  # rounds up into smallest normal 1.0 * 2^-6
        return sign | m
    exp = int(math.floor(math.log2(ax)))
    mant_f = (ax / (2.0 ** exp) - 1.0) * 8.0
    m = int(math.floor(mant_f))
    frac = mant_f - m
    if frac > 0.5 or (frac == 0.5 and (m & 1) == 1):
        m += 1
    if m == 8:
        m = 0
        exp += 1
    biased = exp + 7
    if biased > 15 or (biased == 15 and m >= 7):
        return sign | 0x7E
    return sign | (biased << 3) | m


def _e4m3fn_byte_to_float(b: int) -> float:
    """Decode an FP8 E4M3FN byte (0..255) to its exact Python float."""
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        return math.copysign(mant * (2.0 ** -9), sign)
    return math.copysign((1.0 + mant / 8.0) * (2.0 ** (exp - 7)), sign)


def build_fp4_to_fp8_pos_lut_rows() -> List[List[int]]:
    """Build the ``[256, 2]`` int32 positive E4M3FN LUT for all UE8M0 scales.

    Row ``s`` (``0 <= s <= 254``):
      - word 0 packs E4M3FN bytes for FP4 codes ``0, 1, 2, 3`` (0.0, 0.5, 1.0, 1.5) * 2^(s-127)
      - word 1 packs E4M3FN bytes for FP4 codes ``4, 5, 6, 7`` (2.0, 3.0, 4.0, 6.0) * 2^(s-127)
      Every positive byte is in ``0x00..0x7E`` (MSB clear), so ORing ``0x80`` for
      negative codes ``8..15`` yields the exact negative E4M3FN byte (incl. ``-0.0``),
      and every packed int32 word fits cleanly in non-negative signed ``int32``.
    Row ``255`` (OCP MX UE8M0 NaN sentinel):
      - both words are ``0x7F7F7F7F`` (E4M3FN +NaN; OR ``0x80`` -> ``0xFF``, -NaN).
    """
    rows: List[List[int]] = []
    for s in range(255):
        scale = math.ldexp(1.0, s - 127)
        b_lo = [_float_to_e4m3fn_byte(_e2m1_value(c) * scale) for c in range(4)]
        b_hi = [_float_to_e4m3fn_byte(_e2m1_value(c) * scale) for c in range(4, 8)]
        w0 = b_lo[0] | (b_lo[1] << 8) | (b_lo[2] << 16) | (b_lo[3] << 24)
        w1 = b_hi[0] | (b_hi[1] << 8) | (b_hi[2] << 16) | (b_hi[3] << 24)
        rows.append([w0, w1])
    rows.append([0x7F7F7F7F, 0x7F7F7F7F])
    return rows


def get_fp4_to_fp8_pos_lut(device: Any) -> Optional[Any]:
    """Return cached ``[256, 2]`` int32 LUT on ``device`` (2 KiB static const).

    CUDA Graph safe:
      - Cache hit: O(1) dict lookup, zero allocation, zero host sync.
      - Cache miss during stream capture: returns ``None`` so the caller fails
        closed back to stock ``_grouped_wgmma_kernel`` instead of raising.
      - Cache miss outside capture: uploads 2 KiB constant table and caches it.
    """
    if not HAS_TORCH or torch is None:
        return None
    key = _device_cache_key(device)
    cached = _LUT_POS_CACHE.get(key)
    if cached is not None:
        return cached
    if getattr(device, "type", None) == "cuda":
        is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(is_capturing) and is_capturing():
            return None
    lut = torch.tensor(
        build_fp4_to_fp8_pos_lut_rows(), dtype=torch.int32, device=device
    ).contiguous()
    _LUT_POS_CACHE[key] = lut
    return lut


def prewarm_fp4_to_fp8_pos_lut(device: Any = None) -> Optional[Any]:
    """Prewarm the 2 KiB LUT on an already-initialized SM90 CUDA device.

    Never initializes a CUDA context in controller/HTTP parent processes.
    """
    if not HAS_TORCH or torch is None:
        return None
    if device is None:
        is_init = getattr(torch.cuda, "is_initialized", None)
        if not callable(is_init) or not is_init():
            return None
        device = torch.device("cuda", torch.cuda.current_device())
    if not is_sm90_cuda_device(device):
        return None
    return get_fp4_to_fp8_pos_lut(device)


# ---------------------------------------------------------------------------
# NaN-preserving BF16 -> FP8 E4M3FN query quantizer (zero host sync)
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_q_bf16_to_fp8_nan_safe_kernel(
    q_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_ob,
    stride_oh,
    H: tl.constexpr,
    D: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    q = tl.load(
        q_ptr + row * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :]
    ).to(tl.float32)
    is_nan = q != q
    clamped = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX)
    q_safe = tl.where(is_nan, float("nan"), clamped)
    q_fp8 = q_safe.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + row * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :],
        q_fp8,
    )


def quantize_bf16_queries_to_fp8_nan_safe(q: Any) -> Any:
    """Cast contiguous ``[B, 32, 128]`` BF16 queries to E4M3FN preserving NaN.

    ``±Inf`` clamps to ``±448.0`` (finite E4M3FN max), while ``NaN`` remains
    ``NaN`` (never silently clamped to ``±448.0``). Ephemeral output tensor;
    zero persistent HBM, zero host sync, CUDA Graph capture/replay safe.
    """
    B, H, D = q.shape
    out = torch.empty((B, H, D), dtype=torch.float8_e4m3fn, device=q.device)
    if B > 0:
        _quantize_q_bf16_to_fp8_nan_safe_kernel[(B,)](
            q,
            out,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            H=H,
            D=D,
            FP8_MAX=FP8_E4M3_MAX,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# Hopper SM90 Gluon Helpers & Grouped FP8 LUT WGMMA Kernels (Batch 12 Winners)
# ---------------------------------------------------------------------------


@gluon.jit
def _prmt_i32(a, b, selectors):
    return gl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a, b, selectors],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _relu_weight_bf16x2(acc, w):
    # Matches sm90_fp4_indexer_wgmma._relu_weight bitwise:
    # rn_bf16(relu(rn_bf16(acc)) * w) as fp32 on bf16x2 pairs.
    return gl.inline_asm_elementwise(
        """
        {
        .reg .b32 t, z;
        mov.b32 z, 0;
        cvt.rn.bf16x2.f32 t, $3, $2;
        max.bf16x2 t, t, z;
        mul.rn.bf16x2 t, t, $4;
        shl.b32 $0, t, 16;
        and.b32 $1, t, 0xffff0000;
        }
        """,
        "=r,=r,r,r,r",
        [acc, w],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _head_sum_pair(s, BLOCK_K: gl.constexpr):
    # Exact same reduction tree as sm90_fp4_indexer_wgmma._head_sum.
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
def _max_nan(a, b):
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def _tile_slots_fp8(
    slots_ptr,
    req,
    tile,
    visible,
    stride_slots,
    RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    key_l: gl.constexpr,
):
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    valid = keys < visible
    slot = gl.load(slots_ptr + req * stride_slots + keys * RATIO, mask=valid, other=0)
    return slot.to(gl.int64) // RATIO, valid


@gluon.jit
def _tile_payload_words(
    table_w_ptr,
    table_u8_ptr,
    slot,
    valid,
    page_size,
    row_stride_w,
    row_stride_b,
    L3_W: gl.constexpr,
):
    valid_slot = valid & (slot >= 0)
    safe_slot = gl.where(valid_slot, slot, 0)
    page = safe_slot // page_size
    off = safe_slot % page_size
    page_base_w = page * row_stride_w
    page_base_b = page * row_stride_b
    blk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3_W)))
    word = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3_W)))
    cols_w = gl.expand_dims(gl.expand_dims(blk * 4, 0), 2) + gl.expand_dims(
        gl.expand_dims(word, 0), 1
    )
    row_w = gl.expand_dims(gl.expand_dims(page_base_w + off * 16, 1), 2)
    payload_w = gl.load(
        table_w_ptr + row_w + cols_w,
        mask=gl.expand_dims(gl.expand_dims(valid_slot, 1), 2),
        other=0,
    )
    scale_row = gl.expand_dims(page_base_b + page_size * 64 + off * 4, 1)
    scales = gl.load(
        table_u8_ptr + scale_row + gl.expand_dims(blk, 0),
        mask=gl.expand_dims(valid_slot, 1),
        other=127,
    )
    return payload_w, scales


@gluon.jit
def _decode_tile_fp8_lut(
    payload_w, scales, lut_pos_ptr, BLOCK_K: gl.constexpr, L3_W: gl.constexpr
):
    # 2 KiB L1-resident positive E4M3 LUT ([256, 2] int32) + prmt.b32 sign-bit OR.
    # Zero FP32 multiplies, zero clamp, zero F2F conversions.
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
    w8 = gl.join(lo4, hi4)  # [BLOCK_K, 4, 4, 2] int32
    b0 = (w8 & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b1 = ((w8 >> 8) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b2 = ((w8 >> 16) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    b3 = ((w8 >> 24) & 0xFF).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
    even = gl.join(b0, b2)
    odd = gl.join(b1, b3)
    quad = gl.join(even, odd)
    return gl.reshape(quad, [BLOCK_K, 128])


@gluon.jit
def _wgmma_k32_exact(k_tile, q_tile, c0, c1):
    # Four independent exact 32-wide FP8 dots summed in FP32 in canonical order
    # ((p0 + p1) + p2) + p3, using 2 recycled accumulator buffers.
    p0 = warpgroup_mma(
        k_tile.slice(0, 32, dim=1),
        q_tile.slice(0, 32, dim=1).permute((1, 0)),
        c0,
        use_acc=False,
        is_async=True,
    )
    p1 = warpgroup_mma(
        k_tile.slice(32, 32, dim=1),
        q_tile.slice(32, 32, dim=1).permute((1, 0)),
        c1,
        use_acc=False,
        is_async=True,
    )
    v0 = warpgroup_mma_wait(1, deps=[p0])
    v1 = warpgroup_mma_wait(0, deps=[p1])
    s01 = v0 + v1
    p2 = warpgroup_mma(
        k_tile.slice(64, 32, dim=1),
        q_tile.slice(64, 32, dim=1).permute((1, 0)),
        v0,
        use_acc=False,
        is_async=True,
    )
    p3 = warpgroup_mma(
        k_tile.slice(96, 32, dim=1),
        q_tile.slice(96, 32, dim=1).permute((1, 0)),
        v1,
        use_acc=False,
        is_async=True,
    )
    v2 = warpgroup_mma_wait(1, deps=[p2])
    v3 = warpgroup_mma_wait(0, deps=[p3])
    return (s01 + v2) + v3, v2, v3


@gluon.jit
def _store_pair_hoisted(
    acc,
    w_pair,
    n_even,
    n_odd,
    out_ptr,
    block_scores_ptr,
    row0,
    rows_left,
    tile,
    stride_out,
    stride_block_scores,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    OUT_BF16: gl.constexpr,
):
    s = _relu_weight_bf16x2(acc, gl.broadcast(gl.expand_dims(w_pair, 0), acc)[0])
    logit = _head_sum_pair(s, BLOCK_K).to(gl.bfloat16).to(gl.float32)
    LL: gl.constexpr = logit.type.layout
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, LL))
    pair = gl.arange(0, 2, layout=gl.SliceLayout(0, LL))
    live = pair < rows_left
    n_vis = gl.where(pair == 0, n_even, n_odd)
    logit = gl.where(
        gl.expand_dims(keys, 1) < gl.expand_dims(n_vis, 0), logit, float("-inf")
    )
    row = gl.expand_dims((row0 + pair).to(gl.int64), 0)
    out_val = logit.to(gl.bfloat16) if OUT_BF16 else logit
    gl.store(
        out_ptr + row * stride_out + gl.expand_dims(keys, 1),
        out_val,
        mask=gl.expand_dims(live, 0) & gl.expand_dims(keys < stride_out, 1),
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
        n_vis_b = gl.where(pair_b == 0, n_even, n_odd)
        last = gl.expand_dims((n_vis_b - 1) // CANDIDATE_BLOCK_SIZE, 0)
        maxima = gl.where(
            gl.expand_dims(n_vis_b > 0, 0) & (gl.expand_dims(blocks, 1) == last),
            float("inf"),
            maxima,
        )
        gl.store(
            block_scores_ptr
            + gl.expand_dims((row0 + pair_b).to(gl.int64), 0) * stride_block_scores
            + gl.expand_dims(blocks, 1),
            maxima,
            mask=gl.expand_dims(pair_b < rows_left, 0)
            & gl.expand_dims(blocks < stride_block_scores, 1),
        )


# ---------------------------------------------------------------------------
# Kernel 1 (mode="k128"): 1-Stage LUT + Chained K=128 FP8 WGMMA (32 KiB SMEM)
# ---------------------------------------------------------------------------


@gluon.jit
def _grouped_fp8_k128_lut_dbuf1_kernel(
    q_desc,  # [B * 32, 128] float8e4nv, block [64, 128]
    w_ptr,  # [B, 32] bf16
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
    page_size,
    row_stride_b,
    row_stride_w,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    OUT_BF16: gl.constexpr,
):
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
    )
    L3_W: gl.constexpr = gl.BlockedLayout([1, 1, 4], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3_W))
    group_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.float8e4nv
    )

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [3, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    first = gl.program_id(0) * 6
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    offs_g = gl.arange(0, 8, layout=group_l)
    in_group = (offs_g < 6) & (first + offs_g < B)
    group_req = gl.load(req_ptr + first + offs_g, mask=in_group, other=-1)
    req = gl.load(req_ptr + first)
    mixed = gl.max(gl.where(in_group & (group_req != req), 1, 0), axis=0)
    num_rows = gl.minimum(B - first, 6)
    visible = gl.load(lens_ptr + first + offs_g, mask=in_group, other=0)
    visible = gl.max(gl.minimum(gl.maximum(visible, 0), L), axis=0).to(gl.int32)
    visible = gl.where((mixed == 0) & (req >= 0), visible, 0)
    req = gl.where(req >= 0, req, 0).to(gl.int64)

    n0 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 0, mask=0 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n1 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 1, mask=1 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n2 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 2, mask=2 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n3 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 3, mask=3 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n4 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 4, mask=4 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n5 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 5, mask=5 < num_rows, other=0), 0), L
    ).to(gl.int32)

    w_cols = gl.arange(0, 64, layout=gl.SliceLayout(0, mma_layout))
    w_row_off = w_cols // 32
    w_h = w_cols % 32
    w0 = gl.load(
        w_ptr + (first + 0 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=w_row_off < num_rows,
        other=0.0,
    )
    w1 = gl.load(
        w_ptr + (first + 2 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(2 + w_row_off) < num_rows,
        other=0.0,
    )
    w2 = gl.load(
        w_ptr + (first + 4 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(4 + w_row_off) < num_rows,
        other=0.0,
    )

    # TMA load 3x [64, 128] FP8 queries (1 byte/elem = 24,576 bytes)
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 3 * 64 * 128)
    for p in gl.static_range(3):
        tma.async_copy_global_to_shared(
            q_desc, [(first + 2 * p) * 32, 0], bar, q_smem.index(p)
        )
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)

    slot, valid = _tile_slots_fp8(
        slots_ptr, req, lane, visible, stride_slots, COMPRESS_RATIO, BLOCK_K, key_l
    )
    payload, scales = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot,
        valid,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot, valid = _tile_slots_fp8(
        slots_ptr,
        req,
        lane + stride,
        visible,
        stride_slots,
        COMPRESS_RATIO,
        BLOCK_K,
        key_l,
    )

    n_tiles = gl.cdiv(visible, BLOCK_K)
    for tile in range(lane, n_tiles, stride):
        k_tile = _decode_tile_fp8_lut(payload, scales, lut_pos_ptr, BLOCK_K, L3_W)
        payload, scales = _tile_payload_words(
            table_w_ptr,
            table_u8_ptr,
            slot,
            valid,
            page_size,
            row_stride_w,
            row_stride_b,
            L3_W,
        )
        slot, valid = _tile_slots_fp8(
            slots_ptr,
            req,
            tile + 2 * stride,
            visible,
            stride_slots,
            COMPRESS_RATIO,
            BLOCK_K,
            key_l,
        )
        gl.barrier()
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()

        p0 = warpgroup_mma(
            k_smem,
            q_smem.index(0).permute((1, 0)),
            acc_a,
            use_acc=False,
            is_async=True,
        )
        p1 = warpgroup_mma(
            k_smem,
            q_smem.index(1).permute((1, 0)),
            acc_b,
            use_acc=False,
            is_async=True,
        )
        acc_a = warpgroup_mma_wait(1, deps=[p0])
        _store_pair_hoisted(
            acc_a,
            w0,
            n0,
            n1,
            out_ptr,
            block_scores_ptr,
            first + 0,
            num_rows,
            tile,
            stride_out,
            stride_block_scores,
            BLOCK_K,
            WRITE_BLOCK_SCORES,
            CANDIDATE_BLOCK_SIZE,
            OUT_BF16,
        )
        p2 = warpgroup_mma(
            k_smem,
            q_smem.index(2).permute((1, 0)),
            acc_a,
            use_acc=False,
            is_async=True,
        )
        acc_b = warpgroup_mma_wait(1, deps=[p1])
        if 2 < num_rows:
            _store_pair_hoisted(
                acc_b,
                w1,
                n2,
                n3,
                out_ptr,
                block_scores_ptr,
                first + 2,
                num_rows - 2,
                tile,
                stride_out,
                stride_block_scores,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
                OUT_BF16,
            )
        acc_a = warpgroup_mma_wait(0, deps=[p2])
        if 4 < num_rows:
            _store_pair_hoisted(
                acc_a,
                w2,
                n4,
                n5,
                out_ptr,
                block_scores_ptr,
                first + 4,
                num_rows - 4,
                tile,
                stride_out,
                stride_block_scores,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
                OUT_BF16,
            )


# ---------------------------------------------------------------------------
# Kernel 2 (mode="k32_exact"): 2-Stage LUT + Exact 4x K=32 FP32 WGMMA (40 KiB)
# ---------------------------------------------------------------------------


@gluon.jit
def _grouped_fp8_k32_exact_lut_dbuf2_step(
    k_cur,
    k_nxt,
    q_smem,
    acc_a,
    acc_b,
    payload,
    scales,
    slot,
    valid,
    table_u8_ptr,
    table_w_ptr,
    lut_pos_ptr,
    slots_ptr,
    req,
    tile,
    stride,
    visible,
    page_size,
    row_stride_b,
    row_stride_w,
    stride_slots,
    w0,
    w1,
    w2,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    out_ptr,
    block_scores_ptr,
    first,
    num_rows,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    OUT_BF16: gl.constexpr,
    L3_W: gl.constexpr,
    key_l: gl.constexpr,
):
    s0, acc_a, acc_b = _wgmma_k32_exact(k_cur, q_smem.index(0), acc_a, acc_b)
    _store_pair_hoisted(
        s0,
        w0,
        n0,
        n1,
        out_ptr,
        block_scores_ptr,
        first + 0,
        num_rows,
        tile,
        stride_out,
        stride_block_scores,
        BLOCK_K,
        WRITE_BLOCK_SCORES,
        CANDIDATE_BLOCK_SIZE,
        OUT_BF16,
    )
    if 2 < num_rows:
        s1, acc_a, acc_b = _wgmma_k32_exact(k_cur, q_smem.index(1), acc_a, acc_b)
        _store_pair_hoisted(
            s1,
            w1,
            n2,
            n3,
            out_ptr,
            block_scores_ptr,
            first + 2,
            num_rows - 2,
            tile,
            stride_out,
            stride_block_scores,
            BLOCK_K,
            WRITE_BLOCK_SCORES,
            CANDIDATE_BLOCK_SIZE,
            OUT_BF16,
        )
    # Decode next tile into k_nxt while k_cur remains intact for pair 2.
    k_next = _decode_tile_fp8_lut(payload, scales, lut_pos_ptr, BLOCK_K, L3_W)
    payload, scales = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot,
        valid,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot, valid = _tile_slots_fp8(
        slots_ptr,
        req,
        tile + 3 * stride,
        visible,
        stride_slots,
        COMPRESS_RATIO,
        BLOCK_K,
        key_l,
    )
    k_nxt.store(k_next)
    fence_async_shared()
    if 4 < num_rows:
        s2, acc_a, acc_b = _wgmma_k32_exact(k_cur, q_smem.index(2), acc_a, acc_b)
        _store_pair_hoisted(
            s2,
            w2,
            n4,
            n5,
            out_ptr,
            block_scores_ptr,
            first + 4,
            num_rows - 4,
            tile,
            stride_out,
            stride_block_scores,
            BLOCK_K,
            WRITE_BLOCK_SCORES,
            CANDIDATE_BLOCK_SIZE,
            OUT_BF16,
        )
    # Single barrier per tile: makes k_nxt visible to WGMMA & retires k_cur.
    gl.barrier()
    return acc_a, acc_b, payload, scales, slot, valid


@gluon.jit
def _grouped_fp8_k32_exact_lut_dbuf2_kernel(
    q_desc,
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
    page_size,
    row_stride_b,
    row_stride_w,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    OUT_BF16: gl.constexpr,
):
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
    )
    L3_W: gl.constexpr = gl.BlockedLayout([1, 1, 4], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3_W))
    group_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.float8e4nv
    )

    # 24 KiB q_smem + 16 KiB 2-stage k_smem = 40 KiB/CTA
    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [3, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [2, BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    first = gl.program_id(0) * 6
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    offs_g = gl.arange(0, 8, layout=group_l)
    in_group = (offs_g < 6) & (first + offs_g < B)
    group_req = gl.load(req_ptr + first + offs_g, mask=in_group, other=-1)
    req = gl.load(req_ptr + first)
    mixed = gl.max(gl.where(in_group & (group_req != req), 1, 0), axis=0)
    num_rows = gl.minimum(B - first, 6)
    visible = gl.load(lens_ptr + first + offs_g, mask=in_group, other=0)
    visible = gl.max(gl.minimum(gl.maximum(visible, 0), L), axis=0).to(gl.int32)
    visible = gl.where((mixed == 0) & (req >= 0), visible, 0)
    req = gl.where(req >= 0, req, 0).to(gl.int64)

    n0 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 0, mask=0 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n1 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 1, mask=1 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n2 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 2, mask=2 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n3 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 3, mask=3 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n4 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 4, mask=4 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n5 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 5, mask=5 < num_rows, other=0), 0), L
    ).to(gl.int32)

    w_cols = gl.arange(0, 64, layout=gl.SliceLayout(0, mma_layout))
    w_row_off = w_cols // 32
    w_h = w_cols % 32
    w0 = gl.load(
        w_ptr + (first + 0 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=w_row_off < num_rows,
        other=0.0,
    )
    w1 = gl.load(
        w_ptr + (first + 2 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(2 + w_row_off) < num_rows,
        other=0.0,
    )
    w2 = gl.load(
        w_ptr + (first + 4 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(4 + w_row_off) < num_rows,
        other=0.0,
    )

    # TMA load 3x [64, 128] FP8 queries (1 byte/elem = 24,576 bytes)
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 3 * 64 * 128)
    for p in gl.static_range(3):
        tma.async_copy_global_to_shared(
            q_desc, [(first + 2 * p) * 32, 0], bar, q_smem.index(p)
        )
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    n_tiles = gl.cdiv(visible, BLOCK_K)
    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)

    slot0, valid0 = _tile_slots_fp8(
        slots_ptr, req, lane, visible, stride_slots, COMPRESS_RATIO, BLOCK_K, key_l
    )
    pay0, sc0 = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot0,
        valid0,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot1, valid1 = _tile_slots_fp8(
        slots_ptr,
        req,
        lane + stride,
        visible,
        stride_slots,
        COMPRESS_RATIO,
        BLOCK_K,
        key_l,
    )
    k0 = _decode_tile_fp8_lut(pay0, sc0, lut_pos_ptr, BLOCK_K, L3_W)
    payload, scales = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot1,
        valid1,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot, valid = _tile_slots_fp8(
        slots_ptr,
        req,
        lane + 2 * stride,
        visible,
        stride_slots,
        COMPRESS_RATIO,
        BLOCK_K,
        key_l,
    )
    k_smem.index(0).store(k0)
    fence_async_shared()
    gl.barrier()

    for t0 in range(lane, n_tiles, 2 * stride):
        acc_a, acc_b, payload, scales, slot, valid = (
            _grouped_fp8_k32_exact_lut_dbuf2_step(
                k_smem.index(0),
                k_smem.index(1),
                q_smem,
                acc_a,
                acc_b,
                payload,
                scales,
                slot,
                valid,
                table_u8_ptr,
                table_w_ptr,
                lut_pos_ptr,
                slots_ptr,
                req,
                t0,
                stride,
                visible,
                page_size,
                row_stride_b,
                row_stride_w,
                stride_slots,
                w0,
                w1,
                w2,
                n0,
                n1,
                n2,
                n3,
                n4,
                n5,
                out_ptr,
                block_scores_ptr,
                first,
                num_rows,
                stride_out,
                stride_block_scores,
                COMPRESS_RATIO,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
                OUT_BF16,
                L3_W,
                key_l,
            )
        )
        t1 = t0 + stride
        if t1 < n_tiles:
            acc_a, acc_b, payload, scales, slot, valid = (
                _grouped_fp8_k32_exact_lut_dbuf2_step(
                    k_smem.index(1),
                    k_smem.index(0),
                    q_smem,
                    acc_a,
                    acc_b,
                    payload,
                    scales,
                    slot,
                    valid,
                    table_u8_ptr,
                    table_w_ptr,
                    lut_pos_ptr,
                    slots_ptr,
                    req,
                    t1,
                    stride,
                    visible,
                    page_size,
                    row_stride_b,
                    row_stride_w,
                    stride_slots,
                    w0,
                    w1,
                    w2,
                    n0,
                    n1,
                    n2,
                    n3,
                    n4,
                    n5,
                    out_ptr,
                    block_scores_ptr,
                    first,
                    num_rows,
                    stride_out,
                    stride_block_scores,
                    COMPRESS_RATIO,
                    BLOCK_K,
                    WRITE_BLOCK_SCORES,
                    CANDIDATE_BLOCK_SIZE,
                    OUT_BF16,
                    L3_W,
                    key_l,
                )
            )


# ---------------------------------------------------------------------------
# Fail-Closed Structural Gate & Grouped Dispatch Wrapper
# ---------------------------------------------------------------------------


def can_use_grouped_fp8_lut(
    q: Any,
    weights: Any,
    slots: Any,
    req_indices: Any,
    lens: Any,
    table: Any,
    page_size: int,
    out: Any,
    block_scores: Any,
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    target_ctas: int,
) -> bool:
    """Strict fail-closed gate for Grouped FP8 LUT WGMMA on SM90 (9, 0)."""
    if not HAS_TORCH or not HAS_GLUON or torch is None:
        return False
    if (
        isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size <= 0
    ):
        return False
    if (
        isinstance(compress_ratio, bool)
        or not isinstance(compress_ratio, int)
        or compress_ratio not in (1, 2)
    ):
        return False
    if (
        isinstance(rows_per_group, bool)
        or not isinstance(rows_per_group, int)
        or rows_per_group != _GROUP_SIZE
    ):
        return False
    if (
        isinstance(target_ctas, bool)
        or not isinstance(target_ctas, int)
        or target_ctas <= 0
    ):
        return False

    if (
        q.ndim != 3
        or q.shape[1] != HEADS
        or q.shape[2] != INDEX_HEAD_DIM
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
    ):
        return False
    B = q.shape[0]
    if (
        weights.ndim != 2
        or weights.shape != (B, HEADS)
        or weights.dtype != torch.bfloat16
        or weights.stride(1) != 1
        or (B > 1 and weights.stride(0) < HEADS)
    ):
        return False
    if (
        slots.ndim != 2
        or slots.stride(1) != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or (slots.shape[0] > 1 and slots.stride(0) < slots.shape[1])
    ):
        return False
    if (
        req_indices.ndim != 1
        or req_indices.shape != (B,)
        or not req_indices.is_contiguous()
        or req_indices.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        lens.ndim != 1
        or lens.shape != (B,)
        or not lens.is_contiguous()
        or lens.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        out.ndim != 2
        or out.shape[0] != B
        or out.stride(1) != 1
        or out.dtype not in (torch.float32, torch.bfloat16)
    ):
        return False
    L = out.shape[1]
    if B > 1 and out.stride(0) < L:
        return False
    if L * compress_ratio > slots.shape[1]:
        return False
    if (
        table.ndim != 2
        or table.dtype != torch.uint8
        or table.stride(1) != 1
        or table.shape[1] != page_size * 68
        or table.stride(0) < table.shape[1]
        or table.stride(0) % 4 != 0
        or table.data_ptr() % 4 != 0
    ):
        return False
    if B > 0 and L > 0 and (slots.shape[0] <= 0 or table.shape[0] <= 0):
        return False

    if write_block_scores:
        if (
            isinstance(candidate_block_size, bool)
            or not isinstance(candidate_block_size, int)
            or candidate_block_size not in _ALLOWED_CANDIDATE_BLOCK_SIZES
        ):
            return False
        num_blocks = (L + candidate_block_size - 1) // candidate_block_size
        if (
            block_scores is None
            or block_scores.ndim != 2
            or block_scores.shape[0] != B
            or block_scores.shape[1] < num_blocks
            or block_scores.stride(1) != 1
            or (B > 1 and block_scores.stride(0) < num_blocks)
            or block_scores.dtype != torch.float32
        ):
            return False

    dev = q.device
    if not is_sm90_cuda_device(dev):
        return False
    tensors = (weights, slots, req_indices, lens, table, out)
    if any(t.device != dev for t in tensors):
        return False
    if write_block_scores and block_scores.device != dev:
        return False
    return True


def try_fp4_index_logits_grouped_fp8_lut(
    q: Any,
    weights: Any,
    slots: Any,
    req_indices: Any,
    lens: Any,
    table: Any,
    page_size: int,
    out: Any,
    block_scores: Any,
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    target_ctas: int,
) -> bool:
    """Attempt to score Grouped decode indexer logits via Hopper FP8 LUT WGMMA.

    Returns ``True`` iff this path handled the call; returns ``False`` when
    ``SGLANG_OPT_H200_D1_INDEXER_FP8_LUT`` is ``"off"`` or any SM90/layout/
    capture precondition fails (caller seamlessly falls back to stock
    ``_grouped_wgmma_kernel``). Never invoked by Candidate layers.
    """
    mode = active_d1_indexer_fp8_lut_mode()
    if mode == "off":
        return False
    if not can_use_grouped_fp8_lut(
        q,
        weights,
        slots,
        req_indices,
        lens,
        table,
        page_size,
        out,
        block_scores,
        compress_ratio=compress_ratio,
        rows_per_group=rows_per_group,
        write_block_scores=write_block_scores,
        candidate_block_size=candidate_block_size,
        target_ctas=target_ctas,
    ):
        return False

    B = q.shape[0]
    L = out.shape[1]
    if B == 0 or L == 0:
        return True

    lut_pos = get_fp4_to_fp8_pos_lut(table.device)
    if lut_pos is None:
        return False

    q_fp8 = quantize_bf16_queries_to_fp8_nan_safe(q)
    if q_fp8.data_ptr() % 16 != 0:
        return False

    table_w = table.view(torch.int32)
    q_layout = gl.NVMMASharedLayout.get_default_for([64, 128], gl.float8e4nv)
    q_desc = TensorDescriptor.from_tensor(
        q_fp8.view(B * HEADS, INDEX_HEAD_DIM), [64, 128], q_layout
    )
    groups = triton.cdiv(B, _GROUP_SIZE)
    lanes = max(1, min(triton.cdiv(L, _BLOCK_K), triton.cdiv(target_ctas, groups)))
    bs_tensor = block_scores if write_block_scores else out
    cbs = candidate_block_size if write_block_scores else 1
    out_bf16 = out.dtype == torch.bfloat16

    if mode == "k128":
        if (
            active_d1_indexer_grouped_0spill()
            and can_use_grouped_fp8_lut_0spill(
                q,
                weights,
                slots,
                req_indices,
                lens,
                table,
                page_size,
                out,
                block_scores,
                compress_ratio=compress_ratio,
                rows_per_group=rows_per_group,
                write_block_scores=write_block_scores,
                candidate_block_size=candidate_block_size,
                target_ctas=target_ctas,
            )
        ):
            num_blocks = (
                min(block_scores.shape[1], (L + cbs - 1) // cbs)
                if write_block_scores
                else 0
            )
            _grouped_fp8_k128_lut_dbuf1_0spill_kernel[(groups, lanes)](
                q_desc,
                weights,
                slots,
                req_indices,
                lens,
                table,
                table_w,
                lut_pos,
                out,
                bs_tensor,
                B,
                L,
                num_blocks,
                page_size,
                table.stride(0),
                table_w.stride(0),
                weights.stride(0),
                slots.stride(0),
                out.stride(0),
                bs_tensor.stride(0),
                COMPRESS_RATIO=compress_ratio,
                BLOCK_K=_BLOCK_K,
                WRITE_BLOCK_SCORES=write_block_scores,
                CANDIDATE_BLOCK_SIZE=cbs,
                num_warps=4,
                maxnreg=_K128_0SPILL_MAXNREG,
            )
        else:
            _grouped_fp8_k128_lut_dbuf1_kernel[(groups, lanes)](
                q_desc,
                weights,
                slots,
                req_indices,
                lens,
                table,
                table_w,
                lut_pos,
                out,
                bs_tensor,
                B,
                L,
                page_size,
                table.stride(0),
                table_w.stride(0),
                weights.stride(0),
                slots.stride(0),
                out.stride(0),
                bs_tensor.stride(0),
                COMPRESS_RATIO=compress_ratio,
                BLOCK_K=_BLOCK_K,
                WRITE_BLOCK_SCORES=write_block_scores,
                CANDIDATE_BLOCK_SIZE=cbs,
                OUT_BF16=out_bf16,
                num_warps=4,
                maxnreg=_K128_MAXNREG,
            )
    elif mode == "k32_exact":
        _grouped_fp8_k32_exact_lut_dbuf2_kernel[(groups, lanes)](
            q_desc,
            weights,
            slots,
            req_indices,
            lens,
            table,
            table_w,
            lut_pos,
            out,
            bs_tensor,
            B,
            L,
            page_size,
            table.stride(0),
            table_w.stride(0),
            weights.stride(0),
            slots.stride(0),
            out.stride(0),
            bs_tensor.stride(0),
            COMPRESS_RATIO=compress_ratio,
            BLOCK_K=_BLOCK_K,
            WRITE_BLOCK_SCORES=write_block_scores,
            CANDIDATE_BLOCK_SIZE=cbs,
            OUT_BF16=out_bf16,
            num_warps=4,
            maxnreg=_K32_EXACT_MAXNREG,
        )
    else:
        return False
    return True


# ---------------------------------------------------------------------------
# Wave 12 H200 D1 Pure-FP32 Kernels:
#   1. Candidate FP8-LUT + dbuf1 + fused NaN-safe Q (12 KiB SMEM, 0 spills,
#      ZERO 6-row union, strictly FP32 output; k128 @ r144 or k32_exact @ r128)
#   2. Grouped FP8-LUT k128 + dbuf1 + 0-spill r168 (32 KiB SMEM, 0 spills,
#      strictly FP32 output, hardened stride_slots & L/num_blocks store masks)
# ---------------------------------------------------------------------------


@gluon.jit
def _head_sum_single(s, BLOCK_K: gl.constexpr):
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
def _or_i32(a, b):
    return a | b


@gluon.jit
def _tile_slots_fp8_guarded(
    slots_ptr,
    req,
    tile,
    visible,
    stride_slots,
    RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    key_l: gl.constexpr,
):
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    valid = (keys < visible) & (keys.to(gl.int64) * RATIO < stride_slots)
    safe_keys = gl.where(valid, keys, 0).to(gl.int64)
    slot = gl.load(
        slots_ptr + req * stride_slots + safe_keys * RATIO, mask=valid, other=-1
    )
    valid_s = valid & (slot >= 0)
    return gl.where(valid_s, slot.to(gl.int64) // RATIO, -1), valid_s


@gluon.jit
def _cand_slots_fp8_guarded(
    slots_ptr,
    blocks_ptr,
    req,
    tile,
    count,
    num_cand_blocks,
    stride_slots,
    COMPRESS_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE_C: gl.constexpr,
    BLOCK_K: gl.constexpr,
    key_l: gl.constexpr,
):
    cols = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    valid = cols < count
    blk_col = cols // CANDIDATE_BLOCK_SIZE_C
    valid_blk = valid & (blk_col < num_cand_blocks)
    safe_blk_col = gl.where(valid_blk, blk_col, 0)
    block = gl.load(blocks_ptr + safe_blk_col, mask=valid_blk, other=-1)
    valid_b0 = valid_blk & (block >= 0)
    safe_block = gl.where(valid_b0, block, 0)
    logical = (
        safe_block.to(gl.int64) * CANDIDATE_BLOCK_SIZE_C
        + cols % CANDIDATE_BLOCK_SIZE_C
    )
    valid_b = valid_b0 & (logical * COMPRESS_RATIO < stride_slots)
    safe_logical = gl.where(valid_b, logical, 0)
    slot = gl.load(
        slots_ptr + req * stride_slots + safe_logical * COMPRESS_RATIO,
        mask=valid_b,
        other=-1,
    )
    valid_s = valid_b & (slot >= 0)
    return gl.where(valid_s, slot.to(gl.int64) // COMPRESS_RATIO, -1), valid_s


@gluon.jit
def _store_pair_hoisted_guarded(
    acc,
    w_pair,
    n_even,
    n_odd,
    valid_slot,
    out_ptr,
    block_scores_ptr,
    row0,
    rows_left,
    tile,
    L,
    num_blocks,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    s = _relu_weight_bf16x2(acc, gl.broadcast(gl.expand_dims(w_pair, 0), acc)[0])
    logit = _head_sum_pair(s, BLOCK_K).to(gl.bfloat16).to(gl.float32)
    LL: gl.constexpr = logit.type.layout
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, LL))
    pair = gl.arange(0, 2, layout=gl.SliceLayout(0, LL))
    live = pair < rows_left
    n_vis = gl.where(pair == 0, n_even, n_odd)
    valid_k = gl.convert_layout(valid_slot, gl.SliceLayout(1, LL))
    key_valid = (
        gl.expand_dims(keys, 1) < gl.expand_dims(n_vis, 0)
    ) & gl.expand_dims(valid_k, 1)
    logit = gl.where(key_valid, logit, float("-inf"))
    row = gl.expand_dims((row0 + pair).to(gl.int64), 0)
    gl.store(
        out_ptr + row * stride_out + gl.expand_dims(keys, 1),
        logit,
        mask=gl.expand_dims(live, 0) & gl.expand_dims(keys < L, 1),
    )
    if WRITE_BLOCK_SCORES:
        blocks_per_tile: gl.constexpr = BLOCK_K // CANDIDATE_BLOCK_SIZE
        maxima = gl.reduce(
            gl.reshape(logit, [blocks_per_tile, CANDIDATE_BLOCK_SIZE, 2]), 1, _max_nan
        )
        block_has_valid = (
            gl.reduce(
                gl.reshape(
                    key_valid.to(gl.int32), [blocks_per_tile, CANDIDATE_BLOCK_SIZE, 2]
                ),
                1,
                _or_i32,
            )
            != 0
        )
        BL: gl.constexpr = maxima.type.layout
        blocks = tile * blocks_per_tile + gl.arange(
            0, blocks_per_tile, layout=gl.SliceLayout(1, BL)
        )
        pair_b = gl.arange(0, 2, layout=gl.SliceLayout(0, BL))
        n_vis_b = gl.where(pair_b == 0, n_even, n_odd)
        max_slot_keys = (
            gl.maximum(stride_slots, 0) + COMPRESS_RATIO - 1
        ) // COMPRESS_RATIO
        n_vis_eff = gl.minimum(n_vis_b.to(gl.int64), max_slot_keys)
        last = gl.expand_dims((n_vis_eff - 1) // CANDIDATE_BLOCK_SIZE, 0)
        maxima = gl.where(
            block_has_valid
            & gl.expand_dims(n_vis_eff > 0, 0)
            & (gl.expand_dims(blocks.to(gl.int64), 1) == last),
            float("inf"),
            maxima,
        )
        gl.store(
            block_scores_ptr
            + gl.expand_dims((row0 + pair_b).to(gl.int64), 0) * stride_block_scores
            + gl.expand_dims(blocks, 1),
            maxima,
            mask=gl.expand_dims(pair_b < rows_left, 0)
            & gl.expand_dims(blocks < num_blocks, 1),
        )


@gluon.jit
def _grouped_fp8_k128_lut_dbuf1_0spill_kernel(
    q_desc,  # [B * 32, 128] float8e4nv, block [64, 128]
    w_ptr,  # [B, 32] bf16
    slots_ptr,
    req_ptr,
    lens_ptr,
    table_u8_ptr,
    table_w_ptr,
    lut_pos_ptr,
    out_ptr,  # [B, L] float32 (strictly FP32!)
    block_scores_ptr,
    B,
    L,
    num_blocks,
    page_size,
    row_stride_b,
    row_stride_w,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
    )
    L3_W: gl.constexpr = gl.BlockedLayout([1, 1, 4], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3_W))
    group_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.float8e4nv
    )

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [3, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    first = gl.program_id(0) * 6
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    offs_g = gl.arange(0, 8, layout=group_l)
    in_group = (offs_g < 6) & (first + offs_g < B)
    group_req = gl.load(req_ptr + first + offs_g, mask=in_group, other=-1)
    req = gl.load(req_ptr + first)
    mixed = gl.max(gl.where(in_group & (group_req != req), 1, 0), axis=0)
    num_rows = gl.minimum(B - first, 6)
    visible = gl.load(lens_ptr + first + offs_g, mask=in_group, other=0)
    visible = gl.max(gl.minimum(gl.maximum(visible, 0), L), axis=0).to(gl.int32)
    visible = gl.where((mixed == 0) & (req >= 0), visible, 0)
    req = gl.where(req >= 0, req, 0).to(gl.int64)

    n0 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 0, mask=0 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n1 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 1, mask=1 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n2 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 2, mask=2 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n3 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 3, mask=3 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n4 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 4, mask=4 < num_rows, other=0), 0), L
    ).to(gl.int32)
    n5 = gl.minimum(
        gl.maximum(gl.load(lens_ptr + first + 5, mask=5 < num_rows, other=0), 0), L
    ).to(gl.int32)

    w_cols = gl.arange(0, 64, layout=gl.SliceLayout(0, mma_layout))
    w_row_off = w_cols // 32
    w_h = w_cols % 32
    w0 = gl.load(
        w_ptr + (first + 0 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=w_row_off < num_rows,
        other=0.0,
    )
    w1 = gl.load(
        w_ptr + (first + 2 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(2 + w_row_off) < num_rows,
        other=0.0,
    )
    w2 = gl.load(
        w_ptr + (first + 4 + w_row_off).to(gl.int64) * stride_wb + w_h,
        mask=(4 + w_row_off) < num_rows,
        other=0.0,
    )

    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 3 * 64 * 128)
    for p in gl.static_range(3):
        tma.async_copy_global_to_shared(
            q_desc, [(first + 2 * p) * 32, 0], bar, q_smem.index(p)
        )
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)

    slot, valid = _tile_slots_fp8_guarded(
        slots_ptr, req, lane, visible, stride_slots, COMPRESS_RATIO, BLOCK_K, key_l
    )
    valid_cur = valid
    payload, scales = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot,
        valid,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot, valid = _tile_slots_fp8_guarded(
        slots_ptr,
        req,
        lane + stride,
        visible,
        stride_slots,
        COMPRESS_RATIO,
        BLOCK_K,
        key_l,
    )
    valid_next = valid

    n_tiles = gl.cdiv(visible, BLOCK_K)
    for tile in range(lane, n_tiles, stride):
        k_tile = _decode_tile_fp8_lut(payload, scales, lut_pos_ptr, BLOCK_K, L3_W)
        payload, scales = _tile_payload_words(
            table_w_ptr,
            table_u8_ptr,
            slot,
            valid,
            page_size,
            row_stride_w,
            row_stride_b,
            L3_W,
        )
        slot, valid = _tile_slots_fp8_guarded(
            slots_ptr,
            req,
            tile + 2 * stride,
            visible,
            stride_slots,
            COMPRESS_RATIO,
            BLOCK_K,
            key_l,
        )
        gl.barrier()
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()

        p0 = warpgroup_mma(
            k_smem,
            q_smem.index(0).permute((1, 0)),
            acc_a,
            use_acc=False,
            is_async=True,
        )
        p1 = warpgroup_mma(
            k_smem,
            q_smem.index(1).permute((1, 0)),
            acc_b,
            use_acc=False,
            is_async=True,
        )
        acc_a = warpgroup_mma_wait(1, deps=[p0])
        _store_pair_hoisted_guarded(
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
            stride_slots,
            stride_out,
            stride_block_scores,
            COMPRESS_RATIO,
            BLOCK_K,
            WRITE_BLOCK_SCORES,
            CANDIDATE_BLOCK_SIZE,
        )
        p2 = warpgroup_mma(
            k_smem,
            q_smem.index(2).permute((1, 0)),
            acc_a,
            use_acc=False,
            is_async=True,
        )
        acc_b = warpgroup_mma_wait(1, deps=[p1])
        if 2 < num_rows:
            _store_pair_hoisted_guarded(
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
                stride_slots,
                stride_out,
                stride_block_scores,
                COMPRESS_RATIO,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
            )
        acc_a = warpgroup_mma_wait(0, deps=[p2])
        if 4 < num_rows:
            _store_pair_hoisted_guarded(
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
                stride_slots,
                stride_out,
                stride_block_scores,
                COMPRESS_RATIO,
                BLOCK_K,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
            )
        valid_cur = valid_next
        valid_next = valid


@gluon.jit
def _candidate_fp8_lut_dbuf1_fusedq_kernel(
    q_bf16_ptr,  # [B * 32, 128] bf16 contiguous
    w_ptr,  # [B, 32] bf16
    slots_ptr,
    req_ptr,
    blocks_ptr,
    counts_ptr,
    table_u8_ptr,
    table_w_ptr,
    lut_pos_ptr,
    out_ptr,  # [B, L] float32 (strictly FP32!)
    B,
    L,
    num_cand_blocks,
    page_size,
    row_stride_b,
    row_stride_w,
    stride_qrow,
    stride_wb,
    stride_slots,
    stride_blocks,
    stride_out,
    COMPRESS_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE_C: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K32_EXACT: gl.constexpr,
):
    # 12 KiB SMEM/CTA (4 KiB q_smem + 8 KiB k_smem), 0 spills, ZERO 6-row union.
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 32]
    )
    L3_W: gl.constexpr = gl.BlockedLayout([1, 1, 4], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3_W))
    q_reg_l: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    q_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [32, 128], gl.float8e4nv
    )
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.float8e4nv
    )

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [32, 128], q_smem_layout)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_K, 128], k_layout)

    row = gl.program_id(0)
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    req_raw = gl.load(req_ptr + row)
    count_raw = gl.load(counts_ptr + row)
    count = gl.minimum(gl.maximum(count_raw, 0), L).to(gl.int32)
    count = gl.where(req_raw >= 0, count, 0)
    req = gl.where(req_raw >= 0, req_raw, 0).to(gl.int64)
    blocks_row = blocks_ptr + row.to(gl.int64) * stride_blocks
    out_row_ptr = out_ptr + row.to(gl.int64) * stride_out

    # Fused NaN-safe BF16 -> FP8 E4M3FN query quantization directly into q_smem:
    # ±600 / ±Inf clamp safely to ±448.0; NaN is explicitly preserved (not clamped).
    q_rows = gl.arange(0, 32, layout=gl.SliceLayout(1, q_reg_l))
    q_cols = gl.arange(0, 128, layout=gl.SliceLayout(0, q_reg_l))
    q_row_i32 = row * 32 + q_rows
    q_bf16 = gl.load(
        q_bf16_ptr
        + gl.expand_dims(q_row_i32.to(gl.int64) * stride_qrow, 1)
        + gl.expand_dims(q_cols, 0),
        mask=gl.expand_dims(q_row_i32 < B * 32, 1),
        other=0.0,
    ).to(gl.float32)
    is_nan = q_bf16 != q_bf16
    q_clamped = gl.minimum(gl.maximum(q_bf16, -448.0), 448.0)
    q_fp8 = gl.where(is_nan, float("nan"), q_clamped).to(gl.float8e4nv)
    q_smem.store(q_fp8)
    fence_async_shared()
    gl.barrier()

    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mma_layout))
    w_1d = gl.load(w_ptr + row.to(gl.int64) * stride_wb + cols)
    acc = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)
    w = gl.broadcast(gl.expand_dims(w_1d, 0), acc)[0]
    if K32_EXACT:
        acc2 = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)

    slot, valid = _cand_slots_fp8_guarded(
        slots_ptr,
        blocks_row,
        req,
        lane,
        count,
        num_cand_blocks,
        stride_slots,
        COMPRESS_RATIO,
        CANDIDATE_BLOCK_SIZE_C,
        BLOCK_K,
        key_l,
    )
    valid_cur = valid
    payload, scales = _tile_payload_words(
        table_w_ptr,
        table_u8_ptr,
        slot,
        valid,
        page_size,
        row_stride_w,
        row_stride_b,
        L3_W,
    )
    slot, valid = _cand_slots_fp8_guarded(
        slots_ptr,
        blocks_row,
        req,
        lane + stride,
        count,
        num_cand_blocks,
        stride_slots,
        COMPRESS_RATIO,
        CANDIDATE_BLOCK_SIZE_C,
        BLOCK_K,
        key_l,
    )
    valid_next = valid

    n_tiles = gl.cdiv(count, BLOCK_K)
    for tile in range(lane, n_tiles, stride):
        k_tile = _decode_tile_fp8_lut(payload, scales, lut_pos_ptr, BLOCK_K, L3_W)
        payload, scales = _tile_payload_words(
            table_w_ptr,
            table_u8_ptr,
            slot,
            valid,
            page_size,
            row_stride_w,
            row_stride_b,
            L3_W,
        )
        slot, valid = _cand_slots_fp8_guarded(
            slots_ptr,
            blocks_row,
            req,
            tile + 2 * stride,
            count,
            num_cand_blocks,
            stride_slots,
            COMPRESS_RATIO,
            CANDIDATE_BLOCK_SIZE_C,
            BLOCK_K,
            key_l,
        )
        gl.barrier()
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()

        if K32_EXACT:
            res, acc, acc2 = _wgmma_k32_exact(k_smem, q_smem, acc, acc2)
            logit = (
                _head_sum_single(_relu_weight_bf16x2(res, w), BLOCK_K)
                .to(gl.bfloat16)
                .to(gl.float32)
            )
        else:
            acc = warpgroup_mma(k_smem, q_smem.permute((1, 0)), acc, use_acc=False)
            logit = (
                _head_sum_single(_relu_weight_bf16x2(acc, w), BLOCK_K)
                .to(gl.bfloat16)
                .to(gl.float32)
            )

        LL: gl.constexpr = logit.type.layout
        keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=LL)
        valid_ep = gl.convert_layout(valid_cur, LL)
        logit = gl.where((keys < count) & valid_ep, logit, float("-inf"))
        gl.store(out_row_ptr + keys, logit, mask=keys < L)
        valid_cur = valid_next
        valid_next = valid


def can_use_grouped_fp8_lut_0spill(
    q: Any,
    weights: Any,
    slots: Any,
    req_indices: Any,
    lens: Any,
    table: Any,
    page_size: int,
    out: Any,
    block_scores: Any,
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    target_ctas: int,
    check_runtime_scope: bool = True,
) -> bool:
    """Strict fail-closed gate for Wave 12 H200 D1 FP32 Grouped 0-spill r168 WGMMA."""
    if out is None or getattr(out, "dtype", None) != torch.float32:
        return False
    if check_runtime_scope and not is_w12_d1_decode_indexer_runtime_eligible():
        return False
    if not can_use_grouped_fp8_lut(
        q,
        weights,
        slots,
        req_indices,
        lens,
        table,
        page_size,
        out,
        block_scores,
        compress_ratio=compress_ratio,
        rows_per_group=rows_per_group,
        write_block_scores=write_block_scores,
        candidate_block_size=candidate_block_size,
        target_ctas=target_ctas,
    ):
        return False
    return is_h200_132sm_sm90_device(q.device)


def can_use_candidate_fp8_lut(
    q: Any,
    weights: Any,
    slots: Any,
    req_indices: Any,
    candidate_blocks: Any,
    counts: Any,
    table: Any,
    page_size: int,
    out: Any,
    *,
    compress_ratio: int,
    candidate_block_size: int,
    target_ctas: int,
    check_runtime_scope: bool = True,
) -> bool:
    """Strict fail-closed gate for Wave 12 H200 D1 FP32 Candidate FP8-LUT WGMMA."""
    if not HAS_TORCH or not HAS_GLUON or torch is None:
        return False
    if check_runtime_scope and not is_w12_d1_decode_indexer_runtime_eligible():
        return False
    if (
        isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size <= 0
    ):
        return False
    if (
        isinstance(compress_ratio, bool)
        or not isinstance(compress_ratio, int)
        or compress_ratio not in (1, 2)
    ):
        return False
    if (
        isinstance(candidate_block_size, bool)
        or not isinstance(candidate_block_size, int)
        or candidate_block_size not in _ALLOWED_CANDIDATE_BLOCK_SIZES
    ):
        return False
    if (
        isinstance(target_ctas, bool)
        or not isinstance(target_ctas, int)
        or target_ctas <= 0
    ):
        return False

    if (
        q.ndim != 3
        or q.shape[1] != HEADS
        or q.shape[2] != INDEX_HEAD_DIM
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
    ):
        return False
    B = q.shape[0]
    if (
        weights.ndim != 2
        or weights.shape != (B, HEADS)
        or weights.dtype != torch.bfloat16
        or weights.stride(1) != 1
        or (B > 1 and weights.stride(0) < HEADS)
    ):
        return False
    if (
        slots.ndim != 2
        or slots.stride(1) != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or (slots.shape[0] > 1 and slots.stride(0) < slots.shape[1])
    ):
        return False
    if (
        req_indices.ndim != 1
        or req_indices.shape != (B,)
        or not req_indices.is_contiguous()
        or req_indices.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        candidate_blocks is None
        or candidate_blocks.ndim != 2
        or candidate_blocks.shape[0] != B
        or candidate_blocks.stride(1) != 1
        or candidate_blocks.dtype not in (torch.int32, torch.int64)
        or (B > 1 and candidate_blocks.stride(0) < candidate_blocks.shape[1])
    ):
        return False
    if (
        counts.ndim != 1
        or counts.shape != (B,)
        or not counts.is_contiguous()
        or counts.dtype not in (torch.int32, torch.int64)
    ):
        return False
    # Strictly FP32 score output only (zero TopK changes!).
    if (
        out.ndim != 2
        or out.shape[0] != B
        or out.stride(1) != 1
        or out.dtype != torch.float32
    ):
        return False
    L = out.shape[1]
    if B > 1 and out.stride(0) < L:
        return False
    if L > candidate_blocks.shape[1] * candidate_block_size:
        return False
    if (
        table.ndim != 2
        or table.dtype != torch.uint8
        or table.stride(1) != 1
        or table.shape[1] != page_size * 68
        or table.stride(0) < table.shape[1]
        or table.stride(0) % 4 != 0
        or table.data_ptr() % 4 != 0
    ):
        return False
    if B > 0 and L > 0 and (
        slots.shape[0] <= 0
        or slots.shape[1] <= 0
        or table.shape[0] <= 0
        or candidate_blocks.shape[1] <= 0
    ):
        return False

    dev = q.device
    if not is_h200_132sm_sm90_device(dev):
        return False
    tensors = (weights, slots, req_indices, candidate_blocks, counts, table, out)
    if any(t.device != dev for t in tensors):
        return False
    return True


def try_fp4_index_logits_candidates_fp8_lut(
    q: Any,
    weights: Any,
    slots: Any,
    req_indices: Any,
    candidate_blocks: Any,
    counts: Any,
    table: Any,
    page_size: int,
    out: Any,
    *,
    compress_ratio: int,
    candidate_block_size: int,
    target_ctas: int = 4096,
) -> bool:
    """Attempt to score Candidate decode indexer logits via Wave 12 H200 FP8-LUT WGMMA.

    Strictly opt-in via ``SGLANG_OPT_H200_D1_INDEXER_CAND_LUT`` (``"k128"`` or
    ``"k32_exact"``; default ``"off"``). Returns ``True`` iff handled; otherwise
    returns ``False`` so ``fp4_index_logits_candidates_wgmma`` runs stock BF16 WGMMA.
    """
    mode = active_d1_indexer_cand_lut_mode()
    if mode == "off":
        return False
    if not can_use_candidate_fp8_lut(
        q,
        weights,
        slots,
        req_indices,
        candidate_blocks,
        counts,
        table,
        page_size,
        out,
        compress_ratio=compress_ratio,
        candidate_block_size=candidate_block_size,
        target_ctas=target_ctas,
    ):
        return False

    B = q.shape[0]
    L = out.shape[1]
    if B == 0 or L == 0:
        return True

    lut_pos = get_fp4_to_fp8_pos_lut(table.device)
    if lut_pos is None:
        return False

    q_bf16_2d = q.view(B * HEADS, INDEX_HEAD_DIM)
    lanes = max(1, min(triton.cdiv(L, _BLOCK_K), triton.cdiv(target_ctas, B)))
    table_w = table.view(torch.int32)
    k32_exact = mode == "k32_exact"
    maxnreg = _CAND_K32_EXACT_MAXNREG if k32_exact else _CAND_K128_MAXNREG

    _candidate_fp8_lut_dbuf1_fusedq_kernel[(B, lanes)](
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
        candidate_blocks.shape[1],
        page_size,
        table.stride(0),
        table_w.stride(0),
        q_bf16_2d.stride(0),
        weights.stride(0),
        slots.stride(0),
        candidate_blocks.stride(0),
        out.stride(0),
        COMPRESS_RATIO=compress_ratio,
        CANDIDATE_BLOCK_SIZE_C=candidate_block_size,
        BLOCK_K=_BLOCK_K,
        K32_EXACT=k32_exact,
        num_warps=4,
        maxnreg=maxnreg,
    )
    return True


def precompile_w12_d1_indexer_kernels(
    device: Any,
    *,
    cand_lut_mode: str,
    grouped_0spill: bool,
    fp8_lut_mode: str,
    candidate_block_size: int = 64,
) -> Tuple[bool, bool]:
    """Startup-precompile enabled Wave 12 H200 D1 FP32 indexer kernels (0 online JIT).

    Reuses the shared 2 KiB ``_LUT_POS_CACHE`` and deletes all tiny dummy tensors
    immediately after synchronizing (0 B persistent HBM delta).
    """
    if not HAS_TORCH or not HAS_GLUON or torch is None:
        return (False, False)
    if not is_h200_132sm_sm90_device(device):
        return (False, False)

    cbs = (
        candidate_block_size
        if (
            not isinstance(candidate_block_size, bool)
            and isinstance(candidate_block_size, int)
            and candidate_block_size in _ALLOWED_CANDIDATE_BLOCK_SIZES
        )
        else 64
    )
    compile_cand = cand_lut_mode in ("k128", "k32_exact")
    compile_grouped = grouped_0spill and fp8_lut_mode == "k128"
    if not (compile_cand or compile_grouped):
        return (False, False)

    dev_idx = _device_cache_key(device)[1]
    cache_key = (dev_idx, cand_lut_mode, compile_grouped, cbs)
    if cache_key in _W12_PRECOMPILED_KEYS:
        return (compile_cand, compile_grouped)

    lut_pos = prewarm_fp4_to_fp8_pos_lut(device)
    if lut_pos is None:
        return (False, False)

    # Tiny dummy shapes whose strides/widths match production div-16 specialization:
    #   page_size=64, k_blocks=16 (L=1024 for cbs=64), slots_w=2048;
    #   Candidate compiles B in (1, 6, 48) covering B==1 (single-token decode),
    #   B%16!=0 (e.g. bs=1..7 verify), and B%16==0 (bs=8,16,32,56,64);
    #   Grouped compiles B in (6, 48) (rows_per_group=6 verify buckets).
    page_size = 64
    k_blocks = 16
    L_dummy = max(64, k_blocks * cbs)
    L_dummy = ((L_dummy + 63) // 64) * 64
    num_blocks = L_dummy // cbs
    slots_w = L_dummy * 2
    num_pages = 32
    table = torch.zeros((num_pages, page_size * 68), dtype=torch.uint8, device=device)
    table_w = table.view(torch.int32)

    for B_d in (1, 6, 48):
        if not compile_cand and B_d == 1:
            continue
        num_reqs = max(1, (B_d + _GROUP_SIZE - 1) // _GROUP_SIZE)
        q = torch.zeros((B_d, HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        w = torch.ones((B_d, HEADS), dtype=torch.bfloat16, device=device)
        slots = torch.zeros((num_reqs, slots_w), dtype=torch.int32, device=device)
        req = (
            torch.arange(num_reqs, dtype=torch.int32, device=device)
            .repeat_interleave(_GROUP_SIZE)[:B_d]
            .contiguous()
        )
        lens_i64 = torch.full((B_d,), 64, dtype=torch.int64, device=device)
        out = torch.empty((B_d, L_dummy), dtype=torch.float32, device=device)

        if compile_cand:
            blocks = torch.zeros((B_d, k_blocks), dtype=torch.int32, device=device)
            q_2d = q.view(B_d * HEADS, INDEX_HEAD_DIM)
            k32_exact = cand_lut_mode == "k32_exact"
            maxnreg = _CAND_K32_EXACT_MAXNREG if k32_exact else _CAND_K128_MAXNREG
            for ratio in (1, 2):
                _candidate_fp8_lut_dbuf1_fusedq_kernel[(B_d, 1)](
                    q_2d,
                    w,
                    slots,
                    req,
                    blocks,
                    lens_i64,
                    table,
                    table_w,
                    lut_pos,
                    out,
                    B_d,
                    L_dummy,
                    k_blocks,
                    page_size,
                    table.stride(0),
                    table_w.stride(0),
                    q_2d.stride(0),
                    w.stride(0),
                    slots.stride(0),
                    blocks.stride(0),
                    out.stride(0),
                    COMPRESS_RATIO=ratio,
                    CANDIDATE_BLOCK_SIZE_C=cbs,
                    BLOCK_K=_BLOCK_K,
                    K32_EXACT=k32_exact,
                    num_warps=4,
                    maxnreg=maxnreg,
                )
            del blocks

        if compile_grouped and B_d >= _GROUP_SIZE:
            q_fp8 = quantize_bf16_queries_to_fp8_nan_safe(q)
            q_layout = gl.NVMMASharedLayout.get_default_for([64, 128], gl.float8e4nv)
            q_desc = TensorDescriptor.from_tensor(
                q_fp8.view(B_d * HEADS, INDEX_HEAD_DIM), [64, 128], q_layout
            )
            groups = triton.cdiv(B_d, _GROUP_SIZE)
            bs_buf = torch.empty((B_d, num_blocks), dtype=torch.float32, device=device)
            for ratio, write_bs, cbs_k in ((1, True, cbs), (2, False, 1)):
                bs_t = bs_buf if write_bs else out
                nb = num_blocks if write_bs else 0
                _grouped_fp8_k128_lut_dbuf1_0spill_kernel[(groups, 1)](
                    q_desc,
                    w,
                    slots,
                    req,
                    lens_i64,
                    table,
                    table_w,
                    lut_pos,
                    out,
                    bs_t,
                    B_d,
                    L_dummy,
                    nb,
                    page_size,
                    table.stride(0),
                    table_w.stride(0),
                    w.stride(0),
                    slots.stride(0),
                    out.stride(0),
                    bs_t.stride(0),
                    COMPRESS_RATIO=ratio,
                    BLOCK_K=_BLOCK_K,
                    WRITE_BLOCK_SCORES=write_bs,
                    CANDIDATE_BLOCK_SIZE=cbs_k,
                    num_warps=4,
                    maxnreg=_K128_0SPILL_MAXNREG,
                )
            del q_fp8, bs_buf
        del q, w, slots, req, lens_i64, out

    del table, table_w
    torch.cuda.synchronize(device)
    _W12_PRECOMPILED_KEYS.add(cache_key)
    return (compile_cand, compile_grouped)


def coordinate_and_precompile_w12_d1_indexer(model: Any) -> None:
    """Rank-uniform 8-rank consensus env validation + startup LUT/kernel precompile.

    Runs once during ``precompile_kernels_after_loading`` across all TP ranks:
      - Gathers raw env strings across ``tp_group`` and parses every rank in
        deterministic order so typos or cross-rank config divergence fail fast
        identically on all ranks.
      - When default OFF across all ranks, returns immediately (zero CUDA work).
      - When active on eligible H200 132-SM non-NVL D1 decode, prewarms shared
        2 KiB LUT and precompiles all enabled Candidate/Grouped FP32 kernels.
    """
    local_raw = (
        os.environ.get(D1_INDEXER_FP8_LUT_ENV),
        os.environ.get(D1_INDEXER_CAND_LUT_ENV),
        os.environ.get(D1_INDEXER_GROUPED_0SPILL_ENV),
    )

    tp_rank = 0
    tp_group = None
    if HAS_TORCH and torch is not None:
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel

        if dist.is_available() and dist.is_initialized():
            try:
                parallel = get_parallel()
                tp_rank = int(parallel.tp_rank)
                cand_group = getattr(parallel, "tp_group", None)
                if cand_group is not None and getattr(cand_group, "world_size", 1) > 1:
                    tp_group = cand_group
            except (ValueError, RuntimeError):
                tp_group = None

    gathered = (
        tp_group.all_gather_object(local_raw) if tp_group is not None else [local_raw]
    )

    parsed_per_rank: List[Tuple[str, str, bool]] = []
    for raw_fp8, raw_cand, raw_0spill in gathered:
        fp8_mode = parse_d1_indexer_fp8_lut_mode(raw_fp8)
        cand_mode = parse_d1_indexer_cand_lut_mode(raw_cand)
        g0spill = parse_d1_indexer_grouped_0spill(raw_0spill)
        parsed_per_rank.append((fp8_mode, cand_mode, g0spill))

    if len(set(parsed_per_rank)) != 1:
        raise ValueError(
            "Cross-rank mismatch in Wave 12 D1 indexer switches "
            f"({D1_INDEXER_FP8_LUT_ENV}, {D1_INDEXER_CAND_LUT_ENV}, "
            f"{D1_INDEXER_GROUPED_0SPILL_ENV}): {parsed_per_rank!r}"
        )

    fp8_mode, cand_mode, g0spill = parsed_per_rank[0]
    if cand_mode == "off" and not g0spill:
        return

    precompiled_cand = False
    precompiled_grouped = False
    eligible = is_w12_d1_decode_indexer_runtime_eligible()
    if eligible and HAS_TORCH and torch is not None:
        device = next(
            (p.device for p in model.parameters() if getattr(p, "is_cuda", False)),
            None,
        )
        if device is not None and is_h200_132sm_sm90_device(device):
            cfg = getattr(model, "config", None)
            cbs = getattr(cfg, "candidate_block_size", 64) or 64
            precompiled_cand, precompiled_grouped = precompile_w12_d1_indexer_kernels(
                device,
                cand_lut_mode=cand_mode,
                grouped_0spill=g0spill,
                fp8_lut_mode=fp8_mode,
                candidate_block_size=int(cbs),
            )

    if tp_rank == 0:
        if g0spill and fp8_mode != "k128":
            logger.warning(
                "[W12-D1-INDEXER] %s=1 requires %s=k128 (current=%s); "
                "grouped 0-spill r168 stays inactive.",
                D1_INDEXER_GROUPED_0SPILL_ENV,
                D1_INDEXER_FP8_LUT_ENV,
                fp8_mode,
            )
        logger.info(
            "[W12-D1-INDEXER] eligible=%s fp8_lut=%s cand_lut=%s (precompiled=%s) "
            "grouped_0spill=%s (precompiled=%s)",
            eligible,
            fp8_mode,
            cand_mode,
            precompiled_cand,
            g0spill,
            precompiled_grouped,
        )
