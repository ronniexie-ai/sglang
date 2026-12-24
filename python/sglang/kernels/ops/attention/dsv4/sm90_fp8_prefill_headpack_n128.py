"""Opt-in Wave 22 H200 SM90 Prefill-only HEAD 3L Indexer HeadPack N=128 TMA (`c3_hp_n128_w8_bk128_db_tma_diet`).

Stacks cleanly on top of Wave 19 ``SGLANG_OPT_H200_P_INDEXER_K128`` (``W19 v5``)
and Wave 20 ``SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64`` (``#67 v3``), upgrading
silicon-validated long-context regimes on ``HEAD 3L`` ``Sm90FullTopKIndexer``
from ``PACK_H=2`` ``N=64`` (16 warps, ``BLOCK_K=256``, coalesced/direct store)
to ``PACK_H=4`` ``N=128`` (8 warps, ``BLOCK_K=128``, double-buffered RS WGMMA,
interleaved per-head FP32 ``w_smem`` loads, ``int32`` clamped ``n_vis``, async
TMA store via ``o_smem``, unconditional ``-inf`` invisible-tile fill), while
seamlessly routing short/medium shapes back to ``#67 HeadPack N=64`` (zero
short-context regression).

Numeric semantics:
  - Bitwise identical to Wave 19 ``k128_rs_fp32`` and Wave 20 HeadPack N=64
    ``b3_hp_n64_w16_bk256_sb_co`` (sequential ``h = 0..31`` FP32 ReLU + FP32
    FMA accumulation before final output rounding).
  - NOT bitwise identical to stock ``sm90_fp8_prefill_keys_major`` / tiled
    (which round per-head dot and weighted product to BF16).
  - Independent target-hardware compilation, resource, accuracy, and top-k
    recall acceptance are required on the deployment toolchain before rollout;
    Batch 21b single-GPU metrics (255/255 regs, 0/0 B stack/local spills,
    176/184 KiB SMEM, up to 1,099.03 TFLOPS) are historical design reference
    only.

Shape-based routing boundary (Batch 21b H200 positive-median / ``sep=True`` regimes):
  - Enforces ``rows * width >= W19_MIN_SCORES`` (``1,048,576``) across all shapes
    (e.g. ``1 x 1,048,576`` passes for both BF16 & FP32; ``1 x 1,048,575`` stays
    on ``#67 N=64`` / stock).
  - BF16 output (``out.dtype == torch.bfloat16``): ``width >= 131,072``
    (covers ``S4 Ch2 131K``, ``S4H 13K/C1 131.3K``, ``S5 Ch2..Ch21 131K..1M``;
    ``s4_ch2``, ``s4h_13k``, ``s5_ch11``, ``s5_ch21`` were ``sep=True`` and
    ``s4h_c1`` / ``s5_ch5`` were ``+4.41%`` / ``+2.72%`` median faster on H200).
  - FP32 output (``out.dtype == torch.float32``): ``width >= 65,536`` AND
    ``rows <= 2,048`` (covers ``S4H C2 1220x65,673`` where ``BK=128`` async TMA
    store beats ``#67`` direct FP32 store by ``+6.63% med / +4.76% cons, sep=True``).
  - All other shapes (short ``S1``, ``S4 Ch0 6144x49K``, ``S4 Ch1 6144x98K``,
    unaligned TMA stride/pointer, or shapes below ``W19_MIN_SCORES``) remain on
    ``#67 HeadPack N=64``.

Design invariants:
  1. Single opt-in switch ``SGLANG_OPT_H200_P_INDEXER_HEADPACK_N128`` (default
     ``False``, strict fail-fast boolean, 0 sub-switches). When OFF (unset or
     ``0``): skips all local hardware/role/subsystem discovery probes (retaining
     only a single startup raw-flag consensus gather when TP > 1), installs no
     hot-path hook (leaving a single ``None`` pointer check inside
     ``try_run_w20_p_indexer_headpack_n64``), performs 0 HeadPack N=128 Gluon
     import, 0 prewarm, 0 extra HBM, and has 0 D1 decode impact.
  2. Strict hardware & role gating:
     - Prefill-only: requires BOTH static ``dsv41_sm90_role() == "prefill"``
       AND readable live ``get_disagg().disaggregation_mode == "prefill"`` at
       startup and dispatch (fails closed when ``get_disagg()`` raises or static
       role is empty; vetoes decode, mix, and ``encoder_only`` on runtime context,
       model, or config; live ``role_switch`` or unreadable live context
       instantly deactivates).
     - Exact raw unstripped ``props.name == "NVIDIA H200"`` with 132 SMs and
       SM 9.0 CUDA (rejects whitespace variants, NVL, H100, H20-3e, SM100, HIP).
     - Requires active & authorized ``SGLANG_OPT_H200_P_INDEXER_K128=1`` AND
       ``SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64=1`` on all participating ranks;
       missing either disables symmetrically across all ranks with 0 N=128
       Gluon import and 0 extra HBM.
  3. Non-throwing exception packaging, full-state revocation & two-phase consensus:
     - Resolves TP CPU group FIRST (singleton-safe for unwritten derived fields,
       fail-closed for multi-rank jobs; pre-dist unset env returns ``False``
       without freezing or crashing).
     - Packages local discovery errors and warmup errors through never-throwing
       bounded ``_safe_format_exc`` / ``_safe_add_note`` (immune to
       ``RuntimeError(10**5000)`` or broken ``__str__``/``__name__``).
     - Phase 2 staged prewarm runs inside ``_scoped_cuda_device(dev_idx)``,
       refuses ``torch.compile`` and CUDA graph capture before allocation, keeps
       all transient backings & views alive until ``torch.cuda.synchronize``
       completes, treats any cleanup sync failure as independently fatal, and
       exchanges outcomes across all TP ranks before committing or rolling back.
     - Any runtime exception on ANY device (including unauthorized devices)
       revokes ALL W22 authorization/warmup/frozen/hook state unconditionally so
       even module reload cannot republish a broken hook.
  4. Fatal-first cycle-safe fault classification & single-slab inheritance:
     - Traverses ``exc``, ``__cause__``, ``__context__``, and
       ``BaseExceptionGroup.exceptions`` (cycle-safe, max 16 nodes) on full
       untruncated messages (fail-closed above 64 KiB chars OR UTF-8 bytes, or
       on unreadable metadata).
     - Validates every ``CUDA error: ...`` occurrence independently (comma,
       semicolon, colon, pipe, or newline separated) and applies all fatal CUDA
       and programming/runtime-bug/compiler-internal markers strictly BEFORE any
       recoverable exception type checks (including ``OSError``/``MemoryError``).
     - Inherits ``W19 v5`` single-slab ``<= 1024 MiB`` lifetime, bounded
       consumer windows, cross-device capture allocation, full padded
       ``rows * out.stride(0)`` backing & anti-aliasing, and release-before-grow
       shared ``prefix_buf``.
     - Enforces TMA 16-byte global base & stride alignment and ``int32`` bounds
       for the ``int32`` ``n_vis`` diet and ``BLOCK_K=128`` tile indexing.
     - Outside capture, allowlisted recoverable eager pre-launch failure
       retracts W22 state/hooks and returns ``False`` so ``#67 HeadPack N=64``
       runs seamlessly reusing valid ``out``. Sticky async CUDA faults, capture
       failures, mixed/chained/long fatal errors, and programming bugs retract
       all hooks/state and re-raise immediately with 0 retries.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import Any, Callable, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64 import (
    _safe_add_note,
    _safe_format_exc,
    w20_p_indexer_headpack_n64_enabled,
)
from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128 import (
    W19_BLOCK_R,
    W19_DIM,
    W19_HEADS,
    W19_MIN_SCORES,
    _acquire_prefix_buf,
    _device_index_of,
    _has_padded_output_backing,
    _is_torch_compiling,
    _padded_output_byte_span,
    _scoped_cuda_device,
    _spans_overlap,
    _storage_byte_span,
    w19_p_indexer_k128_enabled,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_INDEXER_HEADPACK_N128_ENV = "SGLANG_OPT_H200_P_INDEXER_HEADPACK_N128"

W22_H200_EXACT_DEVICE_NAME = "NVIDIA H200"
W22_H200_SM_COUNT = 132
W22_BLOCK_R = W19_BLOCK_R  # 32
W22_BLOCK_K = 128
W22_HEADS = W19_HEADS  # 32
W22_DIM = W19_DIM  # 128
W22_INT32_MAX = (1 << 31) - 1

# Silicon-validated routing thresholds (Batch 21b H200 sep=True regimes vs #67 N=64):
#   - BF16 output: width >= 131,072 (S4 Ch2 131K, S4H 13K/C1 131.3K, S5 131K..1M)
#   - FP32 output: width >= 65,536 and rows <= 2,048 (S4H C2 1220x65,673 +6.63%)
#   - Short/medium shapes (S1, S4 Ch0 6144x49K, S4 Ch1 6144x98K) stay on #67 N=64.
W22_N128_MIN_BF16_WIDTH = 131072
W22_N128_MIN_FP32_WIDTH = 65536
W22_N128_MAX_FP32_ROWS = 2048

# Complete Triton 3.8 TensorDescriptor (q_desc, k_desc, out_desc) + OUT_L +
# lens_ptr alignment startup prewarm matrix (0 online cubin compilation on
# S4 / S4H / S5 1M):
#   - rows in (64 [div16], 33 [non-div16], 1 [equal_to_1]) x lens_ptr offset in (0, 1)
#   - 5 (dtype, width, out_w) specs covering all (width_div16, out_w_div16) quadrants
#     for both BF16 (out_w % 16 == 0) and FP32 (out_w % 16 == 0 and out_w % 4 == 0).
#   - Peak transient warmup HBM ~0.39 MiB (~404,116 bytes before allocator
#     rounding; strict sync-before-free -> 0 B persistent).
W22_HEADPACK_N128_PREWARM_ROW_SPECS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (W22_BLOCK_R * 2, (0, 1)),  # rows=64 (div16, >1)
    (W22_BLOCK_R + 1, (0, 1)),  # rows=33 (non-div16, >1)
    (1, (0,)),  # rows=1 (equal_to_1 single-token cached prefill)
)
W22_HEADPACK_N128_PREWARM_WIDTH_SPECS: tuple[tuple[str, int, int], ...] = (
    ("bfloat16", W22_BLOCK_K * 2, W22_BLOCK_K * 2),  # (256, 256): BF16 div16, OUT_L div16
    (
        "bfloat16",
        W22_BLOCK_K * 2 + 1,
        ((W22_BLOCK_K * 2 + 1 + 15) // 16) * 16,
    ),  # (257, 272): BF16 non-div16, OUT_L div16
    ("float32", W22_BLOCK_K * 2, W22_BLOCK_K * 2),  # (256, 256): FP32 div16, OUT_L div16
    (
        "float32",
        W22_BLOCK_K * 2 + 1,
        ((W22_BLOCK_K * 2 + 1 + 15) // 16) * 16,
    ),  # (257, 272): FP32 non-div16, OUT_L div16
    (
        "float32",
        W22_BLOCK_K * 2 + 1,
        ((W22_BLOCK_K * 2 + 1 + 3) // 4) * 4,
    ),  # (257, 260): FP32 non-div16, OUT_L non-div16 (16B TMA aligned)
)

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))
_UNSET = object()
_W22_MAX_CLASSIFY_MSG_BYTES = 65536
_W22_MAX_EXC_CHAIN_DEPTH = 16

_NON_RECOVERABLE_PROGRAMMING_EXC_TYPES = (
    TypeError,
    ValueError,
    AttributeError,
    KeyError,
    IndexError,
    AssertionError,
    ZeroDivisionError,
    NameError,
    RecursionError,
    SyntaxError,
    LookupError,
    ArithmeticError,
    NotImplementedError,
    UnboundLocalError,
    BufferError,
)
_NON_RECOVERABLE_RUNTIME_BUG_MARKERS = (
    "shape mismatch",
    "size mismatch",
    "dtype mismatch",
    "device mismatch",
    "stride mismatch",
    "dimension mismatch",
    "invalid argument",
    "invalid value",
    "unexpected keyword",
    "missing required",
    "assertion failed",
    "not implemented",
    "internal compiler error",
    "compiler internal error",
    "illegal",
    "corrupt",
    "segfault",
    "bus error",
)
_RECOVERABLE_CUDA_ERROR_CODES = frozenset(
    (
        "cuda_error_out_of_memory",
        "cuda_error_launch_out_of_resources",
    )
)
_RECOVERABLE_CUDA_CAMEL_CODES = frozenset(
    (
        "cudaerrormemoryallocation",
        "cudaerrorlaunchoutofresources",
    )
)
_CUDA_ERROR_CODE_RE = re.compile(r"cuda_error_[a-z0-9_]+")
_CUDA_CAMEL_ERROR_RE = re.compile(r"\bcudaerror[a-z0-9]+\b")
# Capture each `cuda error: ...` occurrence independently, stopping only before
# another `cuda error:` (comma/semicolon/colon/pipe/whitespace separated) or newline/EOF.
_CUDA_COLON_SEGMENT_RE = re.compile(
    r"cuda error\s*:\s*(.*?)(?=(?:\s*[,;:|]\s*cuda error\s*:|\s*cuda error\s*:|\s*\n|$))"
)
_RECOVERABLE_CUDA_COLON_RE = re.compile(
    r"^(?:out of memory|too many resources requested for launch)"
    r"(?:\s*\(tried to allocate [^)]*\))?\.?$"
)
_CUDA_ASYNC_FAULT_TOKENS = (
    "illegal memory access",
    "illegal instruction",
    "misaligned address",
    "device-side assert",
    "device side assert",
    "an illegal memory access",
    "unspecified launch failure",
    "launch failure",
    "launch timed out",
    "hardware stack error",
    "ecc error",
    "uncorrectable ecc",
    "initialization error",
    "unknown error",
    "invalid resource",
    "invalid configuration",
    "no kernel image",
    "driver shutting down",
    "not initialized",
    "uninitialized",
    "device not ready",
    "peer access",
    "cudaerrorillegaladdress",
    "cudaerrorlaunchfailure",
    "cudaerrorlaunchtimeout",
    "cudaerrorassert",
    "cuda_error_illegal_address",
    "cuda_error_launch_failed",
    "cuda_error_launch_timeout",
    "cuda_error_assert",
    "stream capture",
    "capture invalidated",
    "operation not permitted when stream is capturing",
    "cudaerrorstreamcapture",
    "cuda_error_stream_capture",
    "cudaerrorcaptured",
    "invalid device context",
    "context is destroyed",
)
_STRICT_PRELAUNCH_COMPILE_EXC_NAMES = frozenset(
    (
        "CompilationError",
        "PTXASError",
        "CompileError",
        "BuildError",
        "JITCompileError",
        "OutOfResources",
        "OutOfMemoryError",
    )
)
_RECOVERABLE_PRELAUNCH_MSG_TOKENS = (
    "out of memory",
    "cuda out of memory",
    "cuda_error_out_of_memory",
    "cudaerrormemoryallocation",
    "cuda_error_launch_out_of_resources",
    "cudaerrorlaunchoutofresources",
    "too many resources requested for launch",
    "nvcc error",
    "nvcc fatal",
    "ptxas error",
    "ptxas fatal",
    "ptxas failed",
    "ptxas compilation failed",
    "ninja: build stopped",
    "jit compilation failed",
    "compilation failed",
    "failed to compile",
    "compile error",
)

# Process-wide startup-frozen state (never mutated on hot path unless retracted on fault).
_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_NUM_SMS_BY_DEV: dict[int, int] = {}
_LOGGED_ACTIVATION: bool = False


def _safe_untruncated_lower_msg(exc: BaseException) -> Optional[str]:
    """Return full lowercase exception text or ``None`` if unreadable / > 64 KiB chars or UTF-8 bytes."""
    try:
        raw = str(exc)
        if not isinstance(raw, str):
            return None
        s = str.__str__(raw)
        if (
            len(s) > _W22_MAX_CLASSIFY_MSG_BYTES
            or len(s.encode("utf-8")) > _W22_MAX_CLASSIFY_MSG_BYTES
        ):
            return None
        return s.lower()
    except BaseException:
        return None


def _has_any_non_recoverable_cuda_error(msg_lower: str) -> bool:
    """True if ``msg_lower`` contains any fatal or unknown CUDA error token/code."""
    if any(tok in msg_lower for tok in _CUDA_ASYNC_FAULT_TOKENS):
        return True
    for code in _CUDA_ERROR_CODE_RE.findall(msg_lower):
        if code not in _RECOVERABLE_CUDA_ERROR_CODES:
            return True
    for camel in _CUDA_CAMEL_ERROR_RE.findall(msg_lower):
        if camel not in _RECOVERABLE_CUDA_CAMEL_CODES:
            return True
    for seg in _CUDA_COLON_SEGMENT_RE.findall(msg_lower):
        seg_clean = seg.strip()
        if not seg_clean or _RECOVERABLE_CUDA_COLON_RE.fullmatch(seg_clean) is None:
            return True
    return False


def _is_single_node_recoverable_prelaunch_error(exc: BaseException) -> bool:
    """Fatal-first, untruncated allowlist check for a single exception node.

    All fatal CUDA checks and runtime-bug/compiler-internal markers run
    strictly BEFORE any recoverable exception type checks (including
    ``OSError`` / ``ImportError`` / ``MemoryError``).
    """
    accel_cls = getattr(torch, "AcceleratorError", None)
    if (
        isinstance(accel_cls, type)
        and issubclass(accel_cls, BaseException)
        and isinstance(exc, accel_cls)
    ):
        return False
    try:
        cls_name = type(exc).__name__
        if not isinstance(cls_name, str) or not cls_name:
            return False
        cls_name = str.__str__(cls_name)
    except BaseException:
        return False
    if cls_name.lower() == "acceleratorerror":
        return False
    if isinstance(exc, _NON_RECOVERABLE_PROGRAMMING_EXC_TYPES):
        return False
    msg_lower = _safe_untruncated_lower_msg(exc)
    if msg_lower is None:
        return False
    if _has_any_non_recoverable_cuda_error(msg_lower):
        return False
    if any(marker in msg_lower for marker in _NON_RECOVERABLE_RUNTIME_BUG_MARKERS):
        return False

    oom_types: list[type[BaseException]] = [MemoryError]
    for obj in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
    ):
        if isinstance(obj, type) and issubclass(obj, BaseException):
            oom_types.append(obj)
    if isinstance(exc, tuple(oom_types)):
        return True
    if isinstance(exc, (ImportError, ModuleNotFoundError, OSError)):
        return True

    if cls_name in _STRICT_PRELAUNCH_COMPILE_EXC_NAMES:
        return True

    if isinstance(exc, RuntimeError):
        if any(tok in msg_lower for tok in _RECOVERABLE_PRELAUNCH_MSG_TOKENS):
            return True

    return False


def _iter_exception_chain(
    root: BaseException, *, max_nodes: int = _W22_MAX_EXC_CHAIN_DEPTH
) -> Optional[list[BaseException]]:
    """Cycle-safe bounded BFS over ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions`` (returns ``None`` -> fail-closed fatal)."""
    try:
        visited: set[int] = set()
        queue: list[BaseException] = [root]
        nodes: list[BaseException] = []
        while queue:
            cur = queue.pop(0)
            oid = id(cur)
            if oid in visited:
                continue
            visited.add(oid)
            nodes.append(cur)
            if len(nodes) > max_nodes:
                return None
            cause = getattr(cur, "__cause__", None)
            if isinstance(cause, BaseException) and id(cause) not in visited:
                queue.append(cause)
            context = getattr(cur, "__context__", None)
            if isinstance(context, BaseException) and id(context) not in visited:
                queue.append(context)
            sub_excs = getattr(cur, "exceptions", None)
            if isinstance(sub_excs, (tuple, list)):
                for sub in sub_excs:
                    if isinstance(sub, BaseException) and id(sub) not in visited:
                        queue.append(sub)
        return nodes
    except BaseException:
        return None


def _is_recoverable_headpack_n128_prelaunch_error(exc: BaseException) -> bool:
    """Never-throwing chain-aware strict allowlist check (fails closed to fatal)."""
    try:
        nodes = _iter_exception_chain(exc)
        if not nodes:
            return False
        for node in nodes:
            if not _is_single_node_recoverable_prelaunch_error(node):
                return False
        return True
    except BaseException:
        return False


def parse_w22_p_indexer_headpack_n128_env(
    env_name: str, raw: Optional[str]
) -> bool:
    """Strict fail-fast boolean parser (exact ``EnvStrictBool(False)`` semantics)."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid value for {env_name}: {raw!r}; expected one of "
        "0/1/true/false/yes/no/on/off"
    )


def should_route_w22_headpack_n128(
    rows: int, width: int, out_dtype: torch.dtype
) -> bool:
    """Deterministic silicon-validated routing predicate (N=128 TMA vs #67 N=64).

    Routes strictly to regimes where ``c3_hp_n128_w8_bk128_db_tma_diet`` beats
    ``#67 b3_hp_n64_w16_bk256_sb_co`` on H200:
      - BF16 output with ``width >= 131,072`` (S4 Ch2, S4H 13K/C1, S5 131K..1M)
      - FP32 output with ``width >= 65,536`` and ``rows <= 2,048`` (S4H C2)
    All short/medium shapes (S1, S4 Ch0 49K, S4 Ch1 98K) remain on ``#67 N=64``.
    """
    if rows <= 0 or width <= 0 or rows * width < W19_MIN_SCORES:
        return False
    if out_dtype == torch.bfloat16:
        return width >= W22_N128_MIN_BF16_WIDTH
    if out_dtype == torch.float32:
        return width >= W22_N128_MIN_FP32_WIDTH and rows <= W22_N128_MAX_FP32_ROWS
    return False


def _safe_parallel_attr(parallel: Any, name: str) -> Any:
    """Read an attribute on ``get_parallel()`` without raising on unwritten derived fields."""
    if parallel is None:
        return _UNSET
    try:
        return getattr(parallel, name)
    except (AttributeError, RuntimeError, ValueError):
        return _UNSET


def _model_is_encoder_only(model: Any) -> bool:
    """Veto encoder-only models regardless of stale runtime role flags."""
    if model is None:
        return False
    if bool(getattr(model, "encoder_only", False)):
        return True
    cfg = getattr(model, "config", None)
    if cfg is not None and bool(getattr(cfg, "encoder_only", False)):
        return True
    return False


def _w22_live_is_prefill_mode() -> bool:
    """Check BOTH static role and readable live disagg mode (fail-closed)."""
    if str(dsv41_sm90_role() or "") != "prefill":
        return False
    try:
        disagg = get_disagg()
    except RuntimeError:
        return False
    if disagg is None or bool(getattr(disagg, "encoder_only", False)):
        return False
    return str(getattr(disagg, "disaggregation_mode", "")) == "prefill"


def _resolve_live_role(model: Any) -> str:
    """Require BOTH static role=='prefill' AND readable live disagg=='prefill'.

    Fails closed (never returns ``'prefill'``) if ``get_disagg()`` raises
    ``RuntimeError``, returns ``None``, or if static ``dsv41_sm90_role()`` is
    empty or disagrees with live ``disaggregation_mode``.
    """
    if _model_is_encoder_only(model):
        return "encoder"
    sm90_role = str(dsv41_sm90_role() or "")
    try:
        disagg = get_disagg()
    except RuntimeError:
        return "uninitialized"
    if disagg is None:
        return "uninitialized"
    if bool(getattr(disagg, "encoder_only", False)):
        return "encoder"
    mode = str(getattr(disagg, "disaggregation_mode", ""))
    live_role = mode if mode in ("prefill", "decode") else "mix"
    if sm90_role == "prefill" and live_role == "prefill":
        return "prefill"
    if live_role != "prefill":
        return live_role
    return sm90_role if sm90_role else "unknown"


def _query_is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Strict per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 CUDA query.

    Propagates CUDA driver / ``get_device_properties()`` / ``current_device()``
    exceptions so hardware-query failures surface as discovery/startup faults
    rather than silent hardware mismatches. Zero Triton/Gluon imports.
    """
    if device is None:
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not torch.cuda.is_available():
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    props = torch.cuda.get_device_properties(dev_idx)
    major = int(getattr(props, "major", 0))
    minor = int(getattr(props, "minor", 0))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    raw_name = getattr(props, "name", "")
    name = raw_name if isinstance(raw_name, str) else ""
    return (
        major == 9
        and minor == 0
        and sm_count == W22_H200_SM_COUNT
        and name == W22_H200_EXACT_DEVICE_NAME
    )


def is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Non-throwing per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 check."""
    try:
        return _query_is_verified_h200_sm90_device(device)
    except Exception:
        return False


def _resolve_model_cuda_device(model: Any) -> Optional[torch.device]:
    if getattr(torch.version, "hip", None) is not None:
        return None
    if not torch.cuda.is_available():
        return None
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "is_cuda", False):
                return param.device
    return torch.device("cuda", torch.cuda.current_device())


def _publish_w22_headpack_n128_hooks(active: bool) -> None:
    """Atomically publish or retract HeadPack N=128 hook into ``sm90_fp8_prefill_headpack_n64``."""
    hooks = get_w22_p_indexer_headpack_n128_hooks() if active else None
    n64_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64"
    )
    if n64_mod is not None:
        setter = getattr(n64_mod, "_set_w22_headpack_n128_hooks", None)
        if callable(setter):
            setter(hooks)


def reset_w22_p_indexer_headpack_n128_state() -> None:
    """Clear frozen consensus, authorization, warmup, and hot-path hooks."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _LOGGED_ACTIVATION = False
    _publish_w22_headpack_n128_hooks(False)


def _retract_all_on_runtime_failure() -> None:
    """Unconditionally revoke all global HeadPack N=128 state on any runtime fault."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _FROZEN_ENABLED = False
    _FROZEN_ROLE = None
    _LOGGED_ACTIVATION = False
    _publish_w22_headpack_n128_hooks(False)


def _retract_device_on_runtime_failure(dev_idx: Optional[int] = None) -> None:
    """Revoke all process-global HeadPack N=128 state on runtime failure."""
    del dev_idx
    _retract_all_on_runtime_failure()


def w22_p_indexer_headpack_n128_hooks_installed() -> bool:
    """True iff startup consensus approved HeadPack N=128 and prewarmed >= 1 device."""
    return (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and bool(_AUTHORIZED_DEVICES)
        and bool(_WARMED_DEVICES)
    )


def w22_p_indexer_headpack_n128_enabled(
    device: Optional[torch.device] = None,
) -> bool:
    """True iff HeadPack N=128 is approved, live role is prefill, W19 K128 & W20 N64
    are still active, and (when ``device`` is provided) ``device`` is authorized & warmed."""
    if not (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and _w22_live_is_prefill_mode()
        and w19_p_indexer_k128_enabled(device)
        and w20_p_indexer_headpack_n64_enabled(device)
    ):
        return False
    if device is None:
        return bool(_AUTHORIZED_DEVICES) and bool(_WARMED_DEVICES)
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    return dev_idx in _AUTHORIZED_DEVICES and dev_idx in _WARMED_DEVICES


def get_w22_p_indexer_headpack_n128_hooks() -> tuple[Any, Any]:
    """Return hot-path ``(can_use_fn, try_run_fn)`` tuple for ``sm90_fp8_prefill_headpack_n64``."""
    return (
        can_use_w22_p_indexer_headpack_n128,
        try_run_w22_p_indexer_headpack_n128,
    )


def can_use_w22_p_indexer_headpack_n128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    is_full_topk_only: bool,
    row_starts: Optional[torch.Tensor] = None,
) -> bool:
    """Strict hot-path eligibility & routing check (0 ``os.getenv``, 0 host sync, 0 JIT).

    Enforces prefix-only ``ks == 0``, live prefill + active W19 K128 & W20 N64,
    per-device authorization/warmup, silicon-validated ``should_route_w22_headpack_n128``,
    Hopper TMA 16-byte global base & stride alignment, ``int32`` bounds for the
    ``int32`` ``n_vis`` diet & ``BLOCK_K=128`` tile index, and full padded
    ``rows * out.stride(0)`` backing capacity & anti-aliasing.
    """
    if _FROZEN_ENABLED is not True:
        return False
    if _FROZEN_ROLE != "prefill" or not _w22_live_is_prefill_mode():
        return False
    if not is_full_topk_only or row_starts is not None:
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if _is_torch_compiling():
        return False
    for tensor in (q, weights, keys, lens, out):
        if (
            not isinstance(tensor, torch.Tensor)
            or isinstance(tensor, FakeTensor)
            or not tensor.is_cuda
        ):
            return False

    dev_idx = _device_index_of(q.device)
    if dev_idx not in _AUTHORIZED_DEVICES or dev_idx not in _WARMED_DEVICES:
        return False
    if not w19_p_indexer_k128_enabled(q.device):
        return False
    if not w20_p_indexer_headpack_n64_enabled(q.device):
        return False
    if (
        _device_index_of(weights.device) != dev_idx
        or _device_index_of(keys.device) != dev_idx
        or _device_index_of(lens.device) != dev_idx
        or _device_index_of(out.device) != dev_idx
    ):
        return False

    if (
        q.ndim != 3
        or keys.ndim != 2
        or weights.ndim != 2
        or lens.ndim != 1
        or out.ndim != 2
    ):
        return False
    if q.dtype != torch.float8_e4m3fn or keys.dtype != torch.float8_e4m3fn:
        return False
    if weights.dtype != torch.bfloat16 or lens.dtype != torch.int64:
        return False
    if out.dtype not in (torch.bfloat16, torch.float32):
        return False

    rows, heads, dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    width, k_dim = int(keys.shape[0]), int(keys.shape[1])
    if heads != W22_HEADS or dim != W22_DIM or k_dim != W22_DIM:
        return False
    if rows <= 0 or width <= 0 or rows > W22_INT32_MAX or width > W22_INT32_MAX:
        return False
    if not should_route_w22_headpack_n128(rows, width, out.dtype):
        return False
    if tuple(weights.shape) != (rows, heads) or tuple(lens.shape) != (rows,):
        return False
    if tuple(out.shape) != (rows, width):
        return False

    if (
        not q.is_contiguous()
        or not keys.is_contiguous()
        or not lens.is_contiguous()
        or int(weights.stride(1)) != 1
        or int(weights.stride(0)) < heads
        or int(out.stride(1)) != 1
    ):
        return False

    out_stride0 = int(out.stride(0))
    req_stride_align = 16 if out.dtype == torch.bfloat16 else 4
    if (
        out_stride0 < width
        or out_stride0 > W22_INT32_MAX
        or (out_stride0 % req_stride_align) != 0
        or ((out_stride0 * out.element_size()) % 16) != 0
    ):
        return False
    # Enforce int32 tile index capacity for BLOCK_K=128.
    if ((rows + 31) // 32) * ((out_stride0 + W22_BLOCK_K - 1) // W22_BLOCK_K) >= (
        1 << 31
    ):
        return False
    if (
        (int(q.data_ptr()) % 16) != 0
        or (int(keys.data_ptr()) % 16) != 0
        or (int(out.data_ptr()) % 16) != 0
    ):
        return False
    if not _has_padded_output_backing(out):
        return False

    out_span = _padded_output_byte_span(out)
    for inp in (q, weights, keys, lens):
        if _spans_overlap(out_span, _storage_byte_span(inp)):
            return False

    return True


def run_w22_p_indexer_headpack_n128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    prefix_buf_fn: Optional[Callable[[torch.device, int, int], torch.Tensor]] = None,
    _log_activation: bool = True,
) -> None:
    """Execute ``c3_hp_n128_w8_bk128_db_tma_diet`` scorer into ``out`` (full invisible fill)."""
    global _LOGGED_ACTIVATION
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128_gluon import (
        launch_w22_headpack_n128,
    )

    device = q.device
    dev_idx = _device_index_of(device)
    rows = int(q.shape[0])
    n_row_blocks = (rows + W22_BLOCK_R - 1) // W22_BLOCK_R
    num_sms = _NUM_SMS_BY_DEV.get(dev_idx)
    if num_sms is None:
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _NUM_SMS_BY_DEV[dev_idx] = num_sms

    acquire_fn = prefix_buf_fn if callable(prefix_buf_fn) else _acquire_prefix_buf
    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing() and dev_idx not in _WARMED_DEVICES:
            raise RuntimeError(
                f"W22 P Indexer HeadPack N=128 called during CUDA graph capture on "
                f"un-warmed device {dev_idx}"
            )
        prefix = acquire_fn(device, dev_idx, n_row_blocks)
        launch_w22_headpack_n128(
            q, weights, keys, lens, out, prefix, num_sms=num_sms
        )

    if _log_activation and not _LOGGED_ACTIVATION:
        _LOGGED_ACTIVATION = True
        logger.info(
            "[W22-P-INDEXER-HEADPACK-N128] First active launch on dev=%d "
            "(rows=%d, width=%d, out_dtype=%s, kernel=c3_hp_n128_w8_bk128_db_tma_diet).",
            dev_idx,
            rows,
            int(keys.shape[0]),
            out.dtype,
        )


def try_run_w22_p_indexer_headpack_n128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    prefix_buf_fn: Optional[Callable[[torch.device, int, int], torch.Tensor]] = None,
    _log_activation: bool = True,
) -> bool:
    """Execute HeadPack N=128 TMA with allowlisted eager fallback & capture retraction.

    Returns ``True`` on launch success, ``False`` ONLY on an allowlisted
    recoverable eager pre-launch failure (outside capture) after retracting
    W22 device state so ``sm90_fp8_prefill_headpack_n64`` falls back cleanly
    to ``#67 HeadPack N=64`` reusing valid ``out``. During CUDA graph capture
    or on any non-allowlisted / async CUDA / chained fatal / internal
    programming fault: retracts W22 hooks/state WITHOUT additional CUDA queries
    and re-raises so callers retract upstream hooks cleanly.
    """
    try:
        dev_idx = _device_index_of(q.device)
    except Exception:
        _retract_all_on_runtime_failure()
        raise
    with _scoped_cuda_device(dev_idx):
        capturing = bool(torch.cuda.is_current_stream_capturing())
        try:
            run_w22_p_indexer_headpack_n128(
                q,
                weights,
                keys,
                lens,
                out,
                prefix_buf_fn=prefix_buf_fn,
                _log_activation=_log_activation,
            )
            return True
        except Exception as exc:
            _retract_all_on_runtime_failure()
            if capturing or not _is_recoverable_headpack_n128_prelaunch_error(exc):
                logger.error(
                    "[W22-P-INDEXER-HEADPACK-N128] Non-recoverable %s fault on "
                    "dev=%d (%s); retracted all hooks/state and aborting without fallback.",
                    "capture" if capturing else "CUDA/internal",
                    dev_idx,
                    _safe_format_exc(exc),
                )
                raise
            logger.warning(
                "[W22-P-INDEXER-HEADPACK-N128] Allowlisted recoverable eager "
                "pre-launch failure on dev=%d (%s); retracted HeadPack N=128 "
                "state and falling back to #67 HeadPack N=64.",
                dev_idx,
                _safe_format_exc(exc),
            )
            return False


@torch.no_grad()
def _prewarm_w22_p_indexer_headpack_n128_staged(
    device: torch.device,
    *,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> Optional[int]:
    """Run complete 25-spec BF16/FP32 TMA warmups + sync-before-free WITHOUT publishing globals.

    Covers every ``(rows in {64, 33, 1}, width_div16, out_dtype, out_stride_div16,
    lens_ptr_align)`` specialization across ``q_desc``, ``k_desc``, and ``out_desc``
    using tiny ``<= 64 x 272`` transient buffers (``~0.39 MiB`` / ``~404,116 bytes``
    before allocator rounding; 0 B persistent HBM) so serving hits ``d_cubin == 0``
    from the first request.
    Refuses ``torch.compile`` and CUDA graph capture before allocation. Keeps all
    transient backings AND launched tensor views alive in ``kept_views`` until
    ``torch.cuda.synchronize(device)`` completes inside ``_scoped_cuda_device(dev_idx)``.
    Records any cleanup sync failure into ``_sync_errors_out`` so callers always treat
    failed cleanup sync as fatal independently of any recoverable primary failure.
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "_prewarm_w22_p_indexer_headpack_n128_staged must be called outside torch.compile"
        )
    if not _query_is_verified_h200_sm90_device(device):
        return None
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES and dev_idx in _NUM_SMS_BY_DEV:
        return _NUM_SMS_BY_DEV[dev_idx]

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "_prewarm_w22_p_indexer_headpack_n128_staged must be called outside CUDA graph capture"
            )

        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128_gluon import (
            launch_w22_headpack_n128,
        )

        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        q_buf = None
        keys_buf = None
        weights_buf = None
        lengths_buf = None
        prefix = None
        storage_bf16 = None
        storage_fp32 = None
        q_view = None
        keys_view = None
        w_view = None
        out_view = None
        lens_view = None
        kept_views: list[torch.Tensor] = []
        primary_exc: Optional[BaseException] = None
        gpu_work_may_be_pending = False
        try:
            try:
                max_rows = max(r for r, _ in W22_HEADPACK_N128_PREWARM_ROW_SPECS)  # 64
                max_width = max(
                    w for _, w, _ in W22_HEADPACK_N128_PREWARM_WIDTH_SPECS
                )  # 257
                max_out_w = max(
                    ow for _, _, ow in W22_HEADPACK_N128_PREWARM_WIDTH_SPECS
                )  # 272
                gpu_work_may_be_pending = True
                q_buf = torch.zeros(
                    (max_rows, W22_HEADS, W22_DIM),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                )
                keys_buf = torch.zeros(
                    (max_width, W22_DIM), device=device, dtype=torch.float8_e4m3fn
                )
                weights_buf = torch.ones(
                    (max_rows, W22_HEADS), device=device, dtype=torch.bfloat16
                )
                lengths_buf = torch.full(
                    (max_rows + 1,), max_width, device=device, dtype=torch.int64
                )
                max_row_blocks = (max_rows + W22_BLOCK_R - 1) // W22_BLOCK_R
                prefix = torch.empty(
                    (max_row_blocks + 1,), dtype=torch.int32, device=device
                )
                storage_bf16 = torch.empty(
                    (max_rows * max_out_w,), device=device, dtype=torch.bfloat16
                )
                storage_fp32 = torch.empty(
                    (max_rows * max_out_w,), device=device, dtype=torch.float32
                )

                for rows, offsets in W22_HEADPACK_N128_PREWARM_ROW_SPECS:
                    q_view = q_buf[:rows]
                    w_view = weights_buf[:rows]
                    kept_views.extend((q_view, w_view))
                    for dt_name, width, out_w in W22_HEADPACK_N128_PREWARM_WIDTH_SPECS:
                        keys_view = keys_buf[:width]
                        backing = (
                            storage_bf16 if dt_name == "bfloat16" else storage_fp32
                        )
                        out_view = backing[: rows * out_w].view(rows, out_w)[:, :width]
                        kept_views.extend((keys_view, out_view))
                        for offset in offsets:
                            lens_view = lengths_buf[offset : offset + rows]
                            kept_views.append(lens_view)
                            launch_w22_headpack_n128(
                                q_view,
                                w_view,
                                keys_view,
                                lens_view,
                                out_view,
                                prefix,
                                num_sms=num_sms,
                            )
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                # Sync inside scoped device BEFORE dropping owners, even on failure.
                if gpu_work_may_be_pending:
                    try:
                        torch.cuda.synchronize(device)
                    except BaseException as sync_exc:
                        if _sync_errors_out is not None:
                            _sync_errors_out.append(sync_exc)
                        if primary_exc is None:
                            raise
                        _safe_add_note(
                            primary_exc,
                            f"W22 HeadPack N=128 cleanup synchronize(cuda:{dev_idx}) also failed",
                            sync_exc,
                        )
        finally:
            kept_views.clear()
            del (
                kept_views,
                lens_view,
                out_view,
                w_view,
                keys_view,
                q_view,
                storage_fp32,
                storage_bf16,
                prefix,
                lengths_buf,
                weights_buf,
                keys_buf,
                q_buf,
            )

    return num_sms


@torch.no_grad()
def precompile_w22_p_indexer_headpack_n128(device: torch.device) -> bool:
    """Prewarm all BF16 & FP32 HeadPack N=128 TMA serving specs outside capture."""
    num_sms = _prewarm_w22_p_indexer_headpack_n128_staged(device)
    if num_sms is None:
        return False
    dev_idx = _device_index_of(device)
    _NUM_SMS_BY_DEV[dev_idx] = num_sms
    _WARMED_DEVICES.add(dev_idx)
    return True


def _configured_multi_rank_world(model: Any) -> int:
    """Detect whether a multi-rank TP/distributed job is configured prior to dist init."""
    try:
        parallel = get_parallel()
    except RuntimeError:
        parallel = None
    if parallel is not None:
        for attr in ("tp_size", "world_size"):
            val = _safe_parallel_attr(parallel, attr)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
        pg = _safe_parallel_attr(parallel, "tp_group")
        if pg is not _UNSET and pg is not None:
            w = getattr(pg, "world_size", None)
            if isinstance(w, int) and not isinstance(w, bool) and w > 1:
                return w

    if model is not None:
        objs = [model]
        for sub_attr in ("config", "model_config", "server_args"):
            try:
                sub_obj = getattr(model, sub_attr, None)
            except Exception:
                sub_obj = None
            if sub_obj is not None:
                objs.append(sub_obj)
        for obj in objs:
            for attr in ("tp_size", "tensor_parallel_size", "world_size"):
                try:
                    val = getattr(obj, attr, None)
                except Exception:
                    val = None
                if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                    return val

    for env_key in ("WORLD_SIZE", "SGLANG_TP_SIZE"):
        raw = os.environ.get(env_key)
        if raw is not None:
            try:
                val = int(raw.strip())
                if val > 1:
                    return val
            except ValueError:
                pass
    return 1


def _resolve_tp_group(
    model: Any, _tp_group: Any, *, raw_env: Optional[str]
) -> tuple[Any, int, int, bool]:
    """Resolve TP CPU communication group BEFORE any local discovery probes.

    Returns ``(tp_group, tp_rank, expected_world, early_predist_unset_off)``.
    """
    if _tp_group is not None:
        tp_rank = int(getattr(_tp_group, "rank_in_group", 0))
        expected_world = int(getattr(_tp_group, "world_size", 1))
        return _tp_group, tp_rank, expected_world, False

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist_world = (
            int(dist.get_world_size()) if hasattr(dist, "get_world_size") else 1
        )
        try:
            parallel = get_parallel()
        except RuntimeError as exc:
            if dist_world > 1:
                raise RuntimeError(
                    "W22 P Indexer HeadPack N=128 startup consensus requires "
                    f"initialized parallel tp_group when distributed world_size={dist_world} > 1"
                ) from exc
            parallel = None

        if parallel is None:
            return None, 0, 1, False

        rank_val = _safe_parallel_attr(parallel, "tp_rank")
        tp_rank = (
            int(rank_val)
            if isinstance(rank_val, int) and not isinstance(rank_val, bool)
            else 0
        )
        tp_size_val = _safe_parallel_attr(parallel, "tp_size")
        tp_size_int = (
            int(tp_size_val)
            if isinstance(tp_size_val, int) and not isinstance(tp_size_val, bool)
            else None
        )
        cand_group = _safe_parallel_attr(parallel, "tp_group")

        if cand_group is _UNSET or cand_group is None:
            if (tp_size_int is not None and tp_size_int > 1) or dist_world > 1:
                raise RuntimeError(
                    "W22 P Indexer HeadPack N=128 startup consensus cannot skip "
                    f"tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return None, tp_rank, 1, False

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W22 P Indexer HeadPack N=128 tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return cand_group, tp_rank, cand_world, False
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W22 P Indexer HeadPack N=128 startup consensus got single-rank "
                f"tp_group under distributed world_size={dist_world}"
            )
        return None, tp_rank, 1, False

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        if raw_env is None:
            return None, 0, 1, True
        raise RuntimeError(
            "W22 P Indexer HeadPack N=128 startup consensus cannot freeze as "
            f"singleton before torch.distributed is initialized "
            f"(configured world_size={configured_world})"
        )
    return None, 0, 1, False


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, bool, bool, Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into Phase-1 raw-env exchange.

    Never raises before ``all_gather_object``: probe failures are captured via
    ``_safe_format_exc`` so OFF ranks converge cleanly and ON ranks abort
    symmetrically across all TP ranks with zero barrier hangs.
    """
    try:
        local_role = _resolve_live_role(model)
        local_dev = _resolve_model_cuda_device(model)
        local_hw_ok = _query_is_verified_h200_sm90_device(local_dev)
        local_idx_on = bool(dsv41_sm90_on("indexer"))
        local_k128_ready = bool(
            local_dev is not None and w19_p_indexer_k128_enabled(local_dev)
        )
        local_n64_ready = bool(
            local_dev is not None and w20_p_indexer_headpack_n64_enabled(local_dev)
        )
        return (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_k128_ready,
            local_n64_ready,
            local_dev,
            None,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, False, False, None, _safe_format_exc(exc))


def coordinate_and_precompile_w22_p_indexer_headpack_n128(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Two-phase startup fail-closed TP CPU-group consensus & staged prewarm.

    1. Idempotent once frozen (runs at most once; 0 per-step Gloo).
    2. Resolves TP CPU communication group FIRST:
       - Uninitialized distributed + ``configured_world > 1`` + unset env:
         returns ``False`` WITHOUT raising or freezing so later distributed
         startup still runs full TP consensus.
       - True single-rank + unset env: freezes ``False`` immediately with zero
         CUDA / role / Gluon lookups.
       - Explicitly set env under uninitialized multi-rank job fails closed.
    3. Phase 1: skips local hardware/role/subsystem discovery probes whenever
       the local flag is OFF or unparseable, packaging raw flags (plus local
       discovery only when locally ON) into ONE startup-only
       ``tp_group.all_gather_object`` BEFORE strict boolean parsing. When OFF:
       returns ``False`` immediately (0 local probes, 0 Gather #2, 0 HeadPack
       N=128 Gluon import, 0 HBM).
    4. When ON: requires uniform ``role == "prefill"``, active ``indexer``,
       active & authorized ``W19 K128`` AND ``W20 HeadPack N=64`` on all ranks
       (missing either disables symmetrically across all ranks with 0 N=128 Gluon
       import and 0 extra HBM), and homogeneous raw unstripped ``"NVIDIA H200"``
       132-SM SM90 CUDA.
    5. Phase 2: runs sync-before-free staged prewarm without publishing hooks,
       packages any exception via never-throwing ``_safe_format_exc``, and
       exchanges outcomes across all participating TP ranks before committing
       or symmetrically rolling back.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_INDEXER_HEADPACK_N128_ENV)
    try:
        tp_group, tp_rank, expected_world, early_predist_off = _resolve_tp_group(
            model, _tp_group, raw_env=local_raw
        )
    except Exception:
        reset_w22_p_indexer_headpack_n128_state()
        raise

    if early_predist_off:
        return False

    if tp_group is None and local_raw is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        return False

    # Skip local hardware/role/subsystem discovery probes whenever the local
    # switch is OFF (or unparseable) while still participating in Gather #1 so
    # multi-rank flag consensus remains symmetric and deadlock-free.
    try:
        local_flag_hint: Optional[bool] = parse_w22_p_indexer_headpack_n128_env(
            H200_P_INDEXER_HEADPACK_N128_ENV, local_raw
        )
    except ValueError:
        local_flag_hint = None

    if local_flag_hint is True:
        (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_k128_ready,
            local_n64_ready,
            local_dev,
            local_disc_err,
        ) = _probe_local_eligibility(model)
    else:
        local_role = ""
        local_hw_ok = False
        local_idx_on = False
        local_k128_ready = False
        local_n64_ready = False
        local_dev = None
        local_disc_err = None

    local_payload = (
        local_raw,
        local_role,
        local_hw_ok,
        local_idx_on,
        local_k128_ready,
        local_n64_ready,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w22_p_indexer_headpack_n128_state()
        raise RuntimeError(
            f"W22 P Indexer HeadPack N=128 consensus gathered {len(gathered)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    k128_flags: list[bool] = []
    n64_flags: list[bool] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            (
                raw_val,
                role_val,
                hw_val,
                idx_val,
                k128_val,
                n64_val,
                derr_val,
            ) = item
            parsed_flags.append(
                parse_w22_p_indexer_headpack_n128_env(
                    f"{H200_P_INDEXER_HEADPACK_N128_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            k128_flags.append(bool(k128_val))
            n64_flags.append(bool(n64_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w22_p_indexer_headpack_n128_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w22_p_indexer_headpack_n128_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_INDEXER_HEADPACK_N128_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        return False

    if disc_errs:
        reset_w22_p_indexer_headpack_n128_state()
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W22 P Indexer HeadPack N=128 local discovery failed with "
            f"{H200_P_INDEXER_HEADPACK_N128_ENV}=1: {summary}"
        )

    if len(set(roles)) != 1:
        reset_w22_p_indexer_headpack_n128_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_INDEXER_HEADPACK_N128_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-INDEXER-HEADPACK-N128] %s=1 disabled on role=%s "
                "(strictly prefill-only; decode/mix/encoder forbidden).",
                H200_P_INDEXER_HEADPACK_N128_ENV,
                agreed_role,
            )
        return False

    if not all(idx_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-INDEXER-HEADPACK-N128] %s=1 disabled: dsv41_sm90 'indexer' "
                "subsystem is not active across all ranks (%r).",
                H200_P_INDEXER_HEADPACK_N128_ENV,
                idx_flags,
            )
        return False

    if not all(k128_flags) or not all(n64_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        if tp_rank == 0:
            logger.warning(
                "[W22-P-INDEXER-HEADPACK-N128] %s=1 requires active & authorized "
                "SGLANG_OPT_H200_P_INDEXER_K128=1 (%r) AND "
                "SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64=1 (%r) across all %d rank(s); "
                "disabled symmetrically (0 HeadPack N=128 Gluon import, 0 extra HBM).",
                H200_P_INDEXER_HEADPACK_N128_ENV,
                k128_flags,
                n64_flags,
                expected_world,
            )
        return False

    if not all(hw_flags) or local_dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_headpack_n128_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-INDEXER-HEADPACK-N128] %s=1 disabled: requires homogeneous "
                "exact raw 'NVIDIA H200' 132-SM SM90 CUDA devices across all ranks (%r).",
                H200_P_INDEXER_HEADPACK_N128_ENV,
                hw_flags,
            )
        return False

    # Phase 2: sync-before-free staged prewarm + mandatory outcome barrier.
    dev_idx: Optional[int] = None
    local_warm_ok = False
    local_fatal = False
    local_warm_err = ""
    local_exc: Optional[BaseException] = None
    staged_num_sms: Optional[int] = None
    cleanup_sync_errs: list[BaseException] = []
    try:
        dev_idx = _device_index_of(local_dev)
        staged_num_sms = _prewarm_w22_p_indexer_headpack_n128_staged(
            local_dev, _sync_errors_out=cleanup_sync_errs
        )
        local_warm_ok = staged_num_sms is not None
        if not local_warm_ok:
            local_warm_err = "ineligible hardware during staged prewarm"
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        local_exc = exc
        local_warm_ok = False
        if cleanup_sync_errs:
            local_fatal = True
            primary_diag = _safe_format_exc(exc)
            sync_diag = _safe_format_exc(cleanup_sync_errs[0])
            if cleanup_sync_errs[0] is exc:
                local_warm_err = f"cleanup synchronize failed: {sync_diag}"
            else:
                local_warm_err = (
                    f"{primary_diag} | cleanup synchronize failed: {sync_diag}"
                )
        else:
            local_fatal = not _is_recoverable_headpack_n128_prelaunch_error(exc)
            local_warm_err = _safe_format_exc(exc)

    warm_payload = (local_warm_ok, local_fatal, local_warm_err)
    try:
        warm_statuses = (
            tp_group.all_gather_object(warm_payload)
            if tp_group is not None
            else [warm_payload]
        )
    except BaseException as barrier_exc:
        reset_w22_p_indexer_headpack_n128_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W22 HeadPack N=128 startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(warm_statuses) != expected_world:
        reset_w22_p_indexer_headpack_n128_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W22 P Indexer HeadPack N=128 warmup consensus gathered "
            f"{len(warm_statuses)} payloads, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in warm_statuses):
        reset_w22_p_indexer_headpack_n128_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, err)
            for r, (ok, fatal, err) in enumerate(warm_statuses)
            if fatal or not ok
        ]
        raise RuntimeError(
            "W22 P Indexer HeadPack N=128 aborted due to non-recoverable fault "
            f"during startup warmup: {errs!r}"
        )

    if not all(bool(ok) for ok, _, _ in warm_statuses):
        # Symmetric rollback on ALL ranks (cleanly retryable; stays on #67 N=64).
        reset_w22_p_indexer_headpack_n128_state()
        if tp_rank == 0:
            failed = [
                (r, err)
                for r, (ok, _, err) in enumerate(warm_statuses)
                if not ok
            ]
            logger.warning(
                "[W22-P-INDEXER-HEADPACK-N128] Startup warmup failed on >=1 rank "
                "(%r); rolled back symmetrically on all %d rank(s) -> staying on "
                "#67 HeadPack N=64.",
                failed,
                expected_world,
            )
        return False

    # Commit readiness strictly AFTER every TP rank warmed & synchronized cleanly.
    assert dev_idx is not None and staged_num_sms is not None
    _NUM_SMS_BY_DEV[dev_idx] = staged_num_sms
    _WARMED_DEVICES.clear()
    _WARMED_DEVICES.add(dev_idx)
    _AUTHORIZED_DEVICES.clear()
    _AUTHORIZED_DEVICES.add(dev_idx)
    _FROZEN_ROLE = agreed_role
    _FROZEN_ENABLED = True
    _publish_w22_headpack_n128_hooks(True)
    if tp_rank == 0:
        logger.info(
            "[W22-P-INDEXER-HEADPACK-N128] Precompiled & warmed HeadPack N=128 TMA "
            "scorer (c3_hp_n128_w8_bk128_db_tma_diet) on %s (dev_idx=%d, world_size=%d, "
            "bf16_min_width=%d, fp32_min_width=%d, fp32_max_rows=%d, prefill-only, "
            "full_invisible_fill=True, bitwise_vs_w19_k128=True).",
            local_dev,
            dev_idx,
            expected_world,
            W22_N128_MIN_BF16_WIDTH,
            W22_N128_MIN_FP32_WIDTH,
            W22_N128_MAX_FP32_ROWS,
        )
    return True
