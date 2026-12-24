"""Opt-in Wave 19 H200 SM90 Prefill-only HEAD 3L Indexer Floor Breaker (`k128_rs_fp32`).

Numeric semantics (NOT bitwise identical to stock ``keys_major`` / tiled):
  - Keeps per-head ReLU and weighted FMA accumulation in FP32 before final
    BF16 rounding (stock rounds per-head dot and weighted product to BF16).
  - Requires explicit target-hardware compilation, resource, accuracy, and
    top-k recall acceptance before rollout; single-GPU Batch 19b measurements
    (128 regs, 0 spills, FP64 recall@2048 = 0.997425 vs stock 0.997307, up to
    1,018.9 TFLOPS) serve as historical design reference only.

Design invariants:
  1. Single opt-in master switch ``SGLANG_OPT_H200_P_INDEXER_K128`` (default OFF,
     0 sub-switches -> 100.000% stock hot path, zero Gluon import, zero JIT
     compile, zero extra HBM, zero hot-path ``os.getenv``).
     - Startup OFF cost when ``torch.distributed`` is initialized: one startup-
       only CPU-group ``all_gather_object`` before strict boolean parsing so a
       single-rank typo or rank-skewed env raises uniformly without hanging
       peers (zero per-step Gloo, zero Gluon import, zero warmup, zero HBM).
     - Pre-distributed multi-rank jobs with the env unset return ``False``
       without raising or freezing, so later distributed init still executes
       full TP consensus.
  2. Two-phase startup TP consensus:
     - Phase 1 gathers ``(raw_env, role, hw_ok, indexer_subsys_on)`` before
       strict parsing.
     - Phase 2 stages local prewarm + ``torch.cuda.synchronize(device)``
       WITHOUT publishing hooks, then exchanges ``(warm_ok, fatal_cuda, err)``
       across all participating TP ranks. Hooks and device authorization are
       published ONLY if every rank succeeds; otherwise all ranks symmetrically
       roll back (cleanly retryable) or abort synchronously on fatal CUDA fault.
  3. Strictly Prefill-only (``dsv41_sm90_role() == "prefill"`` + live cached
     ``get_disagg().disaggregation_mode == "prefill"``), strictly ``HEAD 3L``
     ``Sm90FullTopKIndexer`` (never candidate source/consumer), prefix-only
     ``ks == 0`` (rejects non-None ``row_starts``), and startup-verified H200
     132-SM SM90 device index(es). D1 decode / mix / encoder / non-H200 stay
     strictly OFF (0 JIT / 0 HBM).
  4. Full padded output-span validation: verifies ``out``'s backing storage
     after ``storage_offset()`` covers all ``rows * stride(0)`` written
     elements and runs anti-aliasing over the full padded write span.
  5. Runtime fault isolation: outside CUDA graph capture, recoverable eager
     pre-launch allocation / import / compilation failures retract unusable
     device state and fall back cleanly to stock reusing valid ``out``;
     asynchronous CUDA faults or capture-time failures abort immediately
     without retrying on a poisoned stream or invalid capture.
  6. Always fills invisible tiles and stride tails with ``-inf``
     (``skip_invisible_fill`` is never used); release-before-grow eager
     ``prefix_buf`` cache under ``_scoped_cuda_device(dev_idx)``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import threading
from typing import Any, Iterator, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_INDEXER_K128_ENV = "SGLANG_OPT_H200_P_INDEXER_K128"

W19_H200_EXACT_DEVICE_NAME = "NVIDIA H200"
W19_H200_SM_COUNT = 132
_W19_MAX_EXC_DIAG_CHARS = 512
_W19_MAX_CLASSIFY_CHARS = 65536
_UNSET = object()

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

W19_HEADS = 32
W19_DIM = 128
W19_BLOCK_R = 32
W19_BLOCK_K = 256
# Match H200 keys_major_min_scores crossover so tiny S1/tail chunks stay on tiled.
W19_MIN_SCORES = 1 << 20  # 1,048,576
_MAX_CACHED_PREFIX_STREAMS_PER_DEV = 8

# Process-wide startup-frozen state (never mutated on hot path).
_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_NUM_SMS_BY_DEV: dict[int, int] = {}

_EAGER_PREFIX_LOCK = threading.Lock()
_EAGER_PREFIX_CACHE: dict[tuple[int, int], torch.Tensor] = {}

_LOGGED_ACTIVATION: bool = False
_W20_HEADPACK_N64_HOOKS: Optional[tuple[Any, Any]] = None


def _set_w20_headpack_n64_hooks(hooks: Optional[tuple[Any, Any]]) -> None:
    global _W20_HEADPACK_N64_HOOKS
    _W20_HEADPACK_N64_HOOKS = hooks


_w20_hp_mod = sys.modules.get(
    "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64"
)
_w20_hp_installed_fn = getattr(
    _w20_hp_mod, "w20_p_indexer_headpack_n64_hooks_installed", None
)
_w20_hp_hooks_fn = getattr(_w20_hp_mod, "get_w20_p_indexer_headpack_n64_hooks", None)
if (
    callable(_w20_hp_installed_fn)
    and callable(_w20_hp_hooks_fn)
    and _w20_hp_installed_fn()
):
    _set_w20_headpack_n64_hooks(_w20_hp_hooks_fn())


def _safe_format_exc(
    exc: BaseException, *, max_chars: int = _W19_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded exception diagnostic with literal fallback.

    Never raises even on ``RuntimeError(10**5000)`` or broken ``__str__`` /
    ``__name__``. Always returns a plain built-in ``str`` safe for
    ``all_gather_object``.
    """
    try:
        raw_name = type(exc).__name__
        if isinstance(raw_name, str) and raw_name:
            exc_name = str.__str__(raw_name)[:128]
        else:
            exc_name = "Exception"
    except BaseException:
        exc_name = "Exception"
    try:
        raw_detail = str(exc)
        if not isinstance(raw_detail, str):
            return f"{exc_name}: <unprintable exception>"
        detail = str.__str__(raw_detail)
        if len(detail) > max_chars:
            detail = f"{detail[:max_chars]}...<truncated>"
        return f"{exc_name}: {detail}" if detail else exc_name
    except BaseException:
        return f"{exc_name}: <unprintable exception>"


def _safe_add_note(
    exc: BaseException, prefix: str, secondary_exc: BaseException
) -> None:
    """Best-effort ``exc.add_note(...)`` that never raises or masks ``exc``."""
    try:
        add_note = getattr(exc, "add_note", None)
        if callable(add_note):
            add_note(f"{prefix}: {_safe_format_exc(secondary_exc)}")
    except BaseException:
        pass


def _query_is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Strict per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 CUDA query.

    Propagates CUDA driver / ``get_device_properties()`` / ``current_device()``
    exceptions to callers (such as ``_probe_local_eligibility`` and staged
    prewarm) so hardware-query failures are surfaced as discovery/startup faults
    rather than silently converted into an ineligible-hardware mismatch.
    Returns ``False`` ONLY when queries succeed and show ineligible hardware
    (rejects ``"NVIDIA H200 "``, ``"NVIDIA H200 NVL"``, H100, H20, SM100, HIP).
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
        and sm_count == W19_H200_SM_COUNT
        and name == W19_H200_EXACT_DEVICE_NAME
    )


def is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Non-throwing per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 check.

    Rejects trailing/leading whitespace (e.g. ``"NVIDIA H200 "``),
    ``"NVIDIA H200 NVL"``, ``"NVIDIA H2000"``, H100, H20/H20-3e, SM100, and HIP.
    """
    try:
        return _query_is_verified_h200_sm90_device(device)
    except Exception:
        return False


# Backward-compatible symbol alias for callers/tests inspecting the H200 predicate.
is_h200_132sm_sm90_device = is_verified_h200_sm90_device


def parse_w19_p_indexer_k128_env(env_name: str, raw: Optional[str]) -> bool:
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


def _device_index_of(device: torch.device) -> int:
    return (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )


@contextlib.contextmanager
def _scoped_cuda_device(dev_idx: int) -> Iterator[None]:
    """Bind CUDA device context to ``dev_idx`` when supported by ``torch.cuda``."""
    cuda_device_ctx = getattr(torch.cuda, "device", None)
    if callable(cuda_device_ctx):
        with cuda_device_ctx(dev_idx):
            yield
    else:
        yield


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None:
        fn = getattr(compiler, "is_compiling", None)
        if callable(fn):
            return bool(fn())
    return False


def _live_is_prefill_mode() -> bool:
    """Zero-env live disaggregation check so runtime PD role flips deactivate instantly."""
    try:
        disagg = get_disagg()
    except RuntimeError:
        return False
    if disagg is None:
        return False
    if bool(getattr(disagg, "encoder_only", False)):
        return False
    return str(getattr(disagg, "disaggregation_mode", "")) == "prefill"


def _clear_eager_prefix_for_device(dev_idx: int) -> None:
    with _EAGER_PREFIX_LOCK:
        for key in [k for k in _EAGER_PREFIX_CACHE if k[0] == dev_idx]:
            del _EAGER_PREFIX_CACHE[key]


def _publish_w19_hooks(active: bool) -> None:
    """Atomically publish or retract hot-path hooks without circular imports."""
    hooks = get_w19_p_indexer_k128_hooks() if active else None
    prefill_ops_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill"
    )
    if prefill_ops_mod is not None:
        setter = getattr(prefill_ops_mod, "_set_w19_k128_hooks", None)
        if callable(setter):
            setter(hooks)

    prefill_layer_mod = sys.modules.get(
        "sglang.srt.layers.attention.dsv4.v41_indexer.sm90_prefill"
    )
    if prefill_layer_mod is not None:
        bsetter = getattr(prefill_layer_mod, "_set_w19_k128_budget_enabled", None)
        if callable(bsetter):
            bsetter(w19_p_indexer_k128_enabled if active else None)


def reset_w19_p_indexer_k128_state() -> None:
    """Clear frozen consensus, authorization, warmup, hooks, and eager scratch."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION, _W20_HEADPACK_N64_HOOKS
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _LOGGED_ACTIVATION = False
    _W20_HEADPACK_N64_HOOKS = None
    with _EAGER_PREFIX_LOCK:
        _EAGER_PREFIX_CACHE.clear()
    _publish_w19_hooks(False)
    hp_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64"
    )
    if hp_mod is not None:
        hp_reset = getattr(hp_mod, "reset_w20_p_indexer_headpack_n64_state", None)
        if callable(hp_reset):
            hp_reset()


def w19_p_indexer_k128_hooks_installed() -> bool:
    """True iff startup consensus approved W19 K=128 and prewarmed >= 1 device."""
    return (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and bool(_AUTHORIZED_DEVICES)
        and bool(_WARMED_DEVICES)
    )


def w19_p_indexer_k128_enabled(device: Optional[torch.device] = None) -> bool:
    """True iff startup consensus approved W19 K=128, live role is still prefill,
    and (when ``device`` is provided) that CUDA device is authorized & warmed."""
    if not (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and _live_is_prefill_mode()
    ):
        return False
    if device is None:
        return bool(_AUTHORIZED_DEVICES) and bool(_WARMED_DEVICES)
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    return dev_idx in _AUTHORIZED_DEVICES and dev_idx in _WARMED_DEVICES


_CUDA_ASYNC_OR_CAPTURE_MARKERS = (
    "device-side assert",
    "illegal memory access",
    "illegal_address",
    "illegal address",
    "misaligned address",
    "illegal instruction",
    "unspecified launch failure",
    "launch failure",
    "launch failed",
    "launch timed out",
    "timed out",
    "was terminated",
    "asynchronously reported",
    "hardware stack error",
    "ecc error",
    "uncorrectable ecc",
    "stream capture",
    "stream is capturing",
    "graph capture",
    "context is destroyed",
    "invalid device context",
    "driver shutting down",
    "initialization error",
    "nccl",
)

_CUDA_DRIVER_ERROR_TOKEN_RE = re.compile(r"\bcuda_error_[a-z0-9_]+\b")
_CUDA_RUNTIME_ERROR_TOKEN_RE = re.compile(r"\bcudaerror[a-z0-9_]+\b")
_CUDA_MULTI_STATUS_SPLIT_RE = re.compile(r"[;\n\r|]+")
_ALLOWLISTED_CUDA_DRIVER_TOKENS = frozenset(
    (
        "cuda_error_launch_out_of_resources",
        "cuda_error_out_of_memory",
    )
)
_ALLOWLISTED_CUDA_RUNTIME_TOKENS = frozenset(
    (
        "cudaerrorlaunchoutofresources",
        "cudaerrormemoryallocation",
    )
)
_ALLOWLISTED_CUDA_STATUS_PREFIXES = (
    "too many resources requested for launch",
    "cuda out of memory",
    "out of memory",
    "cuda_error_launch_out_of_resources",
    "cuda_error_out_of_memory",
    "cudaerrorlaunchoutofresources",
    "cudaerrormemoryallocation",
)

_NON_RECOVERABLE_PROGRAMMING_EXC_TYPES = (
    TypeError,
    ValueError,
    AssertionError,
    AttributeError,
    KeyError,
    IndexError,
    LookupError,
    ArithmeticError,
    NameError,
    SyntaxError,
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
    "illegal",
    "corrupt",
    "segfault",
    "bus error",
)

_RECOVERABLE_COMPILER_EXC_NAMES = frozenset(
    (
        "compilationerror",
        "ptxaserror",
        "outofresources",
        "tritoncompileerror",
        "inductorerror",
    )
)

_RECOVERABLE_PRELAUNCH_RUNTIME_MARKERS = (
    "cuda out of memory",
    "out of memory",
    "cuda_error_out_of_memory",
    "cublas_status_alloc_failed",
    "too many resources requested for launch",
    "cuda_error_launch_out_of_resources",
    "ptxas error",
    "ptxas fatal",
    "ptxas compilation failed",
    "ptxas failed",
    "triton compilation failed",
    "triton compile error",
    "gluon compilation failed",
    "gluon compile error",
    "nvrtc: error",
    "nvrtc compilation failed",
    "nvrtc_error_compilation",
    "jit compilation failed",
    "compilation failed",
    "failed to compile",
)


def _safe_cls_and_mod(exc: BaseException) -> Optional[tuple[str, str]]:
    """Read lower-cased ``(__name__, __module__)``; returns ``None`` if unreadable."""
    try:
        raw_cls = type(exc).__name__
        if not isinstance(raw_cls, str) or not raw_cls:
            return None
        cls_name = str.__str__(raw_cls).lower()
    except BaseException:
        return None
    try:
        raw_mod = getattr(type(exc), "__module__", "")
        if not isinstance(raw_mod, str):
            return None
        mod_name = str.__str__(raw_mod).lower()
    except BaseException:
        return None
    return cls_name, mod_name


def _safe_raw_exc_text_for_classification(exc: BaseException) -> Optional[str]:
    """Return full UNTRUNCATED lower-cased ``str(exc)`` for fault classification.

    NEVER truncates before classification: if ``str(exc)`` raises, returns a
    non-``str``, or exceeds ``_W19_MAX_CLASSIFY_CHARS`` (64 KiB), returns
    ``None`` so classifiers fail closed as fatal instead of hiding a trailing
    fatal marker behind diagnostic truncation.
    """
    try:
        raw_detail = str(exc)
        if not isinstance(raw_detail, str):
            return None
        detail = str.__str__(raw_detail)
    except BaseException:
        return None
    if len(detail) > _W19_MAX_CLASSIFY_CHARS:
        return None
    return detail.lower()


def _is_cuda_async_or_capture_fault(exc: BaseException) -> bool:
    """True when ``exc`` signals a sticky async CUDA fault, invalid capture,
    mixed CUDA status, or unreadable/oversized exception text.

    Fatal markers ALWAYS win over any recoverable marker:
      - Inspects full UNTRUNCATED ``str(exc)`` (never the 512-char diagnostic);
        unprintable or ``> 64 KiB`` messages fail closed as fatal.
      - Validates EVERY ``CUDA_ERROR_*`` driver token AND EVERY camelCase
        ``cudaError*`` runtime token against strict allowlists.
      - When ANY ``"cuda error:"`` / ``CUDA_ERROR_*`` / ``cudaError*`` status
        appears, requires EVERY ``;``/newline/``|``-delimited clause to be
        unambiguously allowlisted (rejecting mixed faults like
        ``"CUDA_ERROR_OUT_OF_MEMORY; cudaErrorLaunchFailure"`` or
        ``"CUDA error: the launch timed out and was terminated; out of memory"``).
    """
    accel_err = getattr(torch, "AcceleratorError", None)
    if isinstance(accel_err, type) and issubclass(accel_err, BaseException):
        if isinstance(exc, accel_err):
            return True
    meta = _safe_cls_and_mod(exc)
    if meta is None:
        return True
    cls_name, _ = meta
    if "acceleratorerror" in cls_name or "cudaerror" in cls_name:
        return True
    msg = _safe_raw_exc_text_for_classification(exc)
    if msg is None:
        return True
    if any(marker in msg for marker in _CUDA_ASYNC_OR_CAPTURE_MARKERS):
        return True

    driver_tokens = _CUDA_DRIVER_ERROR_TOKEN_RE.findall(msg)
    if "cuda_error_" in msg and not driver_tokens:
        return True
    for tok in driver_tokens:
        if tok not in _ALLOWLISTED_CUDA_DRIVER_TOKENS:
            return True

    runtime_tokens = _CUDA_RUNTIME_ERROR_TOKEN_RE.findall(msg)
    if "cudaerr" in msg:
        if not runtime_tokens:
            return True
        residual = msg
        for tok in _ALLOWLISTED_CUDA_RUNTIME_TOKENS:
            residual = residual.replace(tok, "")
        if "cudaerr" in residual:
            return True
    for tok in runtime_tokens:
        if tok not in _ALLOWLISTED_CUDA_RUNTIME_TOKENS:
            return True

    has_cuda_status = (
        "cuda error:" in msg or bool(driver_tokens) or bool(runtime_tokens)
    )
    if has_cuda_status:
        if any(marker in msg for marker in _NON_RECOVERABLE_RUNTIME_BUG_MARKERS):
            return True
        segments = [
            s.strip() for s in _CUDA_MULTI_STATUS_SPLIT_RE.split(msg) if s.strip()
        ]
        if not segments:
            return True
        for seg in segments:
            if seg.startswith("cuda error:"):
                seg = seg[len("cuda error:") :].strip()
            if not any(seg.startswith(p) for p in _ALLOWLISTED_CUDA_STATUS_PREFIXES):
                return True
    return False


def _is_recoverable_eager_prelaunch_error(exc: BaseException) -> bool:
    """Strict allowlist for known recoverable pre-launch allocation/import/
    compilation/launch-resource failures.

    Fatal / async CUDA / capture / mixed-status / oversized / unprintable
    faults ALWAYS win first on the full untruncated message. Programming
    exceptions (including synthetic ``triton.runtime`` subclasses of
    ``TypeError`` / ``ValueError`` / etc.) and ambiguous runtime bugs (e.g.
    ``"shape mismatch in nvrtc wrapper"``) are strictly rejected.
    """
    if _is_cuda_async_or_capture_fault(exc):
        return False
    if isinstance(exc, _NON_RECOVERABLE_PROGRAMMING_EXC_TYPES):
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
    if isinstance(exc, (ImportError, OSError)):
        return True
    msg = _safe_raw_exc_text_for_classification(exc)
    if msg is None:
        return False
    if any(marker in msg for marker in _NON_RECOVERABLE_RUNTIME_BUG_MARKERS):
        return False
    meta = _safe_cls_and_mod(exc)
    if meta is None:
        return False
    cls_name, _ = meta
    if cls_name in _RECOVERABLE_COMPILER_EXC_NAMES:
        return True
    if isinstance(exc, RuntimeError):
        return any(
            marker in msg for marker in _RECOVERABLE_PRELAUNCH_RUNTIME_MARKERS
        )
    return False


def _safe_is_recoverable_eager_prelaunch_error(exc: BaseException) -> bool:
    """Never-throwing allowlist wrapper (fails closed to fatal=True)."""
    try:
        return bool(_is_recoverable_eager_prelaunch_error(exc))
    except BaseException:
        return False


def _retract_device_on_runtime_failure(dev_idx: int) -> None:
    """Retract unusable authorization/warmup/scratch for ``dev_idx`` after failure."""
    global _FROZEN_ENABLED
    _AUTHORIZED_DEVICES.discard(dev_idx)
    _WARMED_DEVICES.discard(dev_idx)
    _clear_eager_prefix_for_device(dev_idx)
    hp_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64"
    )
    if hp_mod is not None:
        hp_retract = getattr(hp_mod, "_retract_device_on_runtime_failure", None)
        if callable(hp_retract):
            hp_retract(dev_idx)
    if not _AUTHORIZED_DEVICES or not _WARMED_DEVICES:
        _FROZEN_ENABLED = False
        _publish_w19_hooks(False)


def get_w19_p_indexer_k128_hooks() -> tuple[Any, Any]:
    """Return hot-path ``(can_use_fn, try_run_fn)`` tuple for ``sm90_fp8_prefill``."""
    return (can_use_w19_p_indexer_k128, try_run_w19_p_indexer_k128)


def _storage_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Conservative byte span ``[lo, hi)`` covering ``t``'s view elements."""
    ptr = int(t.data_ptr())
    if t.numel() == 0:
        return ptr, ptr
    max_off = 0
    for dim_sz, stride in zip(t.shape, t.stride()):
        if dim_sz > 1:
            if stride < 0:
                return 0, 1 << 62
            max_off += (int(dim_sz) - 1) * int(stride)
    elem_sz = int(t.element_size())
    return ptr, ptr + (max_off + 1) * elem_sz


def _padded_output_byte_span(out: torch.Tensor) -> tuple[int, int]:
    """Full padded write span ``[ptr, ptr + rows * stride(0) * elem_size)``."""
    ptr = int(out.data_ptr())
    rows = int(out.shape[0])
    out_stride0 = int(out.stride(0))
    if rows <= 0 or out_stride0 <= 0:
        return ptr, ptr
    return ptr, ptr + rows * out_stride0 * int(out.element_size())


def _has_padded_output_backing(out: torch.Tensor) -> bool:
    """Verify ``out``'s backing storage after ``storage_offset()`` covers all
    ``rows * stride(0)`` elements written by the scorer (including tail padding)."""
    rows = int(out.shape[0])
    out_stride0 = int(out.stride(0))
    if rows <= 0 or out_stride0 <= 0:
        return False
    elem_sz = int(out.element_size())
    need_bytes = rows * out_stride0 * elem_sz
    untyped_fn = getattr(out, "untyped_storage", None)
    if not callable(untyped_fn):
        return False
    storage = untyped_fn()
    nbytes_fn = getattr(storage, "nbytes", None)
    if not callable(nbytes_fn):
        return False
    storage_nbytes = int(nbytes_fn())
    offset_fn = getattr(out, "storage_offset", None)
    offset_elems = int(offset_fn()) if callable(offset_fn) else 0
    if offset_elems < 0:
        return False
    return (storage_nbytes - offset_elems * elem_sz) >= need_bytes


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def can_use_w19_p_indexer_k128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    is_full_topk_only: bool,
    row_starts: Optional[torch.Tensor] = None,
) -> bool:
    """Strict hot-path eligibility check (0 ``os.getenv``, 0 host sync, 0 JIT).

    Enforces the prefix-only ``ks == 0`` contract (rejects any non-None
    ``row_starts``) and validates full padded ``rows * out.stride(0)`` backing
    capacity and anti-aliasing.
    """
    if _FROZEN_ENABLED is not True:
        return False
    if _FROZEN_ROLE != "prefill" or not _live_is_prefill_mode():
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
    if heads != W19_HEADS or dim != W19_DIM or k_dim != W19_DIM:
        return False
    if rows <= 0 or width <= 0 or rows * width < W19_MIN_SCORES:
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
    if out_stride0 < width or (out_stride0 % req_stride_align) != 0:
        return False
    if ((rows + 31) // 32) * ((out_stride0 + 255) // 256) >= (1 << 31):
        return False
    if (
        (int(q.data_ptr()) % 16) != 0
        or (int(keys.data_ptr()) % 16) != 0
        or (int(out.data_ptr()) % 16) != 0
    ):
        return False
    if not _has_padded_output_backing(out):
        return False

    # Anti-aliasing over the full padded write span [ptr, ptr + rows * stride0 * elem_size).
    out_span = _padded_output_byte_span(out)
    for inp in (q, weights, keys, lens):
        if _spans_overlap(out_span, _storage_byte_span(inp)):
            return False

    return True


def _acquire_prefix_buf(
    device: torch.device, dev_idx: int, n_row_blocks: int
) -> torch.Tensor:
    """Acquire int32 ``[n_row_blocks + 1]`` scratch under active ``dev_idx`` scope.

    Inside CUDA graph capture on ``dev_idx``: allocates a fresh transient buffer
    from PyTorch's CUDA Graph memory pool (0 lock, 0 eager cache pollution).
    Eager: bounded per-``(dev_idx, stream_ptr)`` cache (max 8 streams/device,
    true release-before-grow; excess streams fall back to transient).
    """
    need = n_row_blocks + 1
    if torch.cuda.is_current_stream_capturing():
        if dev_idx not in _WARMED_DEVICES:
            raise RuntimeError(
                f"W19 P Indexer K128 called during CUDA graph capture on un-warmed device {dev_idx}"
            )
        return torch.empty((need,), dtype=torch.int32, device=device)

    stream = torch.cuda.current_stream(device)
    stream_id = int(getattr(stream, "cuda_stream", id(stream)))
    key = (dev_idx, stream_id)
    with _EAGER_PREFIX_LOCK:
        cached = _EAGER_PREFIX_CACHE.get(key)
        if cached is not None:
            if int(cached.numel()) >= need:
                return cached[:need]
            # True release-before-grow: drop dict entry AND local reference
            # before allocating the larger replacement buffer.
            del _EAGER_PREFIX_CACHE[key]
        cached = None
        dev_entries = sum(1 for (d, _) in _EAGER_PREFIX_CACHE if d == dev_idx)
        if dev_entries >= _MAX_CACHED_PREFIX_STREAMS_PER_DEV:
            return torch.empty((need,), dtype=torch.int32, device=device)

    alloc_elems = max(need, 256)
    buf = torch.empty((alloc_elems,), dtype=torch.int32, device=device)
    with _EAGER_PREFIX_LOCK:
        dev_entries = sum(1 for (d, _) in _EAGER_PREFIX_CACHE if d == dev_idx)
        if (
            key not in _EAGER_PREFIX_CACHE
            and dev_entries < _MAX_CACHED_PREFIX_STREAMS_PER_DEV
        ):
            _EAGER_PREFIX_CACHE[key] = buf
    return buf[:need]


def run_w19_p_indexer_k128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    _log_activation: bool = True,
) -> None:
    """Execute ``k128_rs_fp32`` scorer into ``out`` (full invisible fill)."""
    global _LOGGED_ACTIVATION
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128_gluon import (
        launch_w19_k128_rs_fp32,
    )

    device = q.device
    dev_idx = _device_index_of(device)
    rows = int(q.shape[0])
    n_row_blocks = (rows + W19_BLOCK_R - 1) // W19_BLOCK_R
    num_sms = _NUM_SMS_BY_DEV.get(dev_idx)
    if num_sms is None:
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _NUM_SMS_BY_DEV[dev_idx] = num_sms

    with _scoped_cuda_device(dev_idx):
        prefix = _acquire_prefix_buf(device, dev_idx, n_row_blocks)
        launch_w19_k128_rs_fp32(
            q, weights, keys, lens, out, prefix, num_sms=num_sms
        )

    if _log_activation and not _LOGGED_ACTIVATION:
        _LOGGED_ACTIVATION = True
        logger.info(
            "[W19-P-INDEXER-K128] First active launch on dev=%d "
            "(rows=%d, width=%d, out_dtype=%s, kernel=k128_rs_fp32).",
            dev_idx,
            rows,
            int(keys.shape[0]),
            out.dtype,
        )


def try_run_w19_p_indexer_k128(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    _log_activation: bool = True,
) -> bool:
    """Execute ``k128_rs_fp32`` with allowlisted eager fallback & capture retraction.

    Returns ``True`` on launch success, ``False`` ONLY on an allowlisted
    recoverable eager pre-launch failure (outside capture) after retracting
    unusable device state so the caller can reuse valid ``out`` on stock.
    During CUDA graph capture or on any non-allowlisted / async CUDA /
    programming fault: retracts device state, hooks, and scratch WITHOUT
    additional CUDA queries and re-raises immediately.
    """
    dev_idx = _device_index_of(q.device)
    with _scoped_cuda_device(dev_idx):
        capturing = bool(torch.cuda.is_current_stream_capturing())
        hp_hooks = _W20_HEADPACK_N64_HOOKS
        if hp_hooks is not None:
            try:
                if hp_hooks[0](
                    q, weights, keys, lens, out, is_full_topk_only=True
                ) and hp_hooks[1](
                    q,
                    weights,
                    keys,
                    lens,
                    out,
                    prefix_buf_fn=_acquire_prefix_buf,
                    _log_activation=_log_activation,
                ):
                    return True
            except Exception:
                _retract_device_on_runtime_failure(dev_idx)
                raise
        try:
            run_w19_p_indexer_k128(
                q, weights, keys, lens, out, _log_activation=_log_activation
            )
            return True
        except Exception as exc:
            _retract_device_on_runtime_failure(dev_idx)
            if capturing or not _safe_is_recoverable_eager_prelaunch_error(exc):
                logger.error(
                    "[W19-P-INDEXER-K128] Non-recoverable %s fault on dev=%d "
                    "(%s); retracted hooks/state and aborting without retry.",
                    "capture" if capturing else "CUDA/internal",
                    dev_idx,
                    _safe_format_exc(exc),
                )
                raise
            logger.warning(
                "[W19-P-INDEXER-K128] Allowlisted recoverable eager pre-launch "
                "failure on dev=%d (%s); retracted dev state and falling back "
                "to stock reusing allocated output storage.",
                dev_idx,
                _safe_format_exc(exc),
            )
            return False


@torch.no_grad()
def _prewarm_w19_p_indexer_k128_staged(
    device: torch.device,
    *,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> Optional[int]:
    """Run all 6 BF16/FP32 warmups + sync-before-free WITHOUT publishing globals.

    Returns ``num_sms`` on clean completion, ``None`` if hardware is ineligible,
    or raises on warmup / capture / compile / device-query / sync error.
    Keeps all transient inputs AND every spec's output backing alive in
    ``kept_outputs`` until ``torch.cuda.synchronize(device)`` completes, then
    releases them and clears the eager prefix cache. Records any cleanup
    synchronize failure into ``_sync_errors_out`` so callers always treat failed
    cleanup sync as fatal independently of any recoverable primary failure.
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "precompile_w19_p_indexer_k128 must be called outside torch.compile"
        )
    if getattr(torch.version, "hip", None) is not None:
        return None
    if not _query_is_verified_h200_sm90_device(device):
        return None
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES and dev_idx in _NUM_SMS_BY_DEV:
        return _NUM_SMS_BY_DEV[dev_idx]

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "precompile_w19_p_indexer_k128 must be called outside CUDA graph capture"
            )

        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128_gluon import (
            launch_w19_k128_rs_fp32,
        )

        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        q = None
        keys = None
        weights = None
        lengths = None
        prefix = None
        storage = None
        out_view = None
        kept_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        primary_exc: Optional[BaseException] = None
        gpu_work_may_be_pending = False
        try:
            try:
                rows = W19_BLOCK_R + 1  # 33 (exercises non-aligned tail rows)
                width = W19_BLOCK_K + 1  # 257 (exercises non-aligned tail keys)
                gpu_work_may_be_pending = True
                q = torch.zeros(
                    (rows, W19_HEADS, W19_DIM),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                )
                keys = torch.zeros(
                    (width, W19_DIM), device=device, dtype=torch.float8_e4m3fn
                )
                weights = torch.ones(
                    (rows, W19_HEADS), device=device, dtype=torch.bfloat16
                )
                lengths = torch.full(
                    (rows + 1,), width, device=device, dtype=torch.int64
                )
                n_row_blocks = (rows + W19_BLOCK_R - 1) // W19_BLOCK_R
                prefix = torch.empty(
                    (n_row_blocks + 1,), dtype=torch.int32, device=device
                )

                w_align16 = ((width + 15) // 16) * 16
                w_align4 = ((width + 3) // 4) * 4
                # Warm BF16 (16-elem stride) and FP32 (16-elem & 4-elem strides) x lens offset (0, 1)
                specs = (
                    (torch.bfloat16, w_align16),
                    (torch.float32, w_align16),
                    (torch.float32, w_align4),
                )
                for out_dt, out_w in specs:
                    storage = torch.empty((rows, out_w), device=device, dtype=out_dt)
                    out_view = storage[:, :width]
                    kept_outputs.append((storage, out_view))
                    for offset in (0, 1):
                        launch_w19_k128_rs_fp32(
                            q,
                            weights,
                            keys,
                            lengths[offset : offset + rows],
                            out_view,
                            prefix,
                            num_sms=num_sms,
                        )
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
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
                            f"W19 cleanup synchronize(cuda:{dev_idx}) also failed",
                            sync_exc,
                        )
        finally:
            kept_outputs.clear()
            del kept_outputs, out_view, storage, prefix, lengths, weights, keys, q
            _clear_eager_prefix_for_device(dev_idx)

    return num_sms


@torch.no_grad()
def precompile_w19_p_indexer_k128(device: torch.device) -> bool:
    """Prewarm all BF16 & FP32 serving specializations outside CUDA graph capture.

    Publishes ``dev_idx`` to ``_WARMED_DEVICES`` ONLY AFTER all 6 specializations
    and ``torch.cuda.synchronize(device)`` succeed cleanly.
    """
    num_sms = _prewarm_w19_p_indexer_k128_staged(device)
    if num_sms is None:
        return False
    dev_idx = _device_index_of(device)
    _NUM_SMS_BY_DEV[dev_idx] = num_sms
    _WARMED_DEVICES.add(dev_idx)
    return True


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


def _configured_multi_rank_world(model: Any) -> int:
    """Detect whether a multi-rank TP/distributed job is configured prior to dist init."""
    try:
        parallel = get_parallel()
    except RuntimeError:
        parallel = None
    if parallel is not None:
        for attr in ("tp_size", "world_size"):
            val = getattr(parallel, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
        pg = getattr(parallel, "tp_group", None)
        if pg is not None:
            w = getattr(pg, "world_size", None)
            if isinstance(w, int) and not isinstance(w, bool) and w > 1:
                return w

    if model is not None:
        for obj in (
            model,
            getattr(model, "config", None),
            getattr(model, "model_config", None),
            getattr(model, "server_args", None),
        ):
            if obj is None:
                continue
            for attr in ("tp_size", "tensor_parallel_size", "world_size"):
                val = getattr(obj, attr, None)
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


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into Phase-1 raw-env exchange.

    Never raises before ``all_gather_object`` (even if ``current_device()`` or
    role/subsystem lookups fail): captures the error via never-throwing
    ``_safe_format_exc`` so OFF ranks still converge cleanly and ON ranks
    abort symmetrically across all TP ranks with zero barrier hangs.
    """
    try:
        local_role = str(dsv41_sm90_role())
        dev = _resolve_model_cuda_device(model)
        local_hw_ok = bool(dev is not None and _query_is_verified_h200_sm90_device(dev))
        local_idx_on = bool(dsv41_sm90_on("indexer"))
        return (local_role, local_hw_ok, local_idx_on, dev, None)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, None, _safe_format_exc(exc))


def coordinate_and_precompile_w19_p_indexer_k128(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Two-phase startup fail-closed TP CPU-group consensus & staged prewarm.

    1. Idempotent once frozen (Target + Draft compiles only ONCE).
    2. Single-rank / pre-dist fast handling when the env is unset:
       - Uninitialized distributed + ``configured_world > 1`` + unset env:
         returns ``False`` WITHOUT raising or freezing (avoids breaking non-
         distributed utilities with inherited ``WORLD_SIZE``, while letting
         later distributed startup run full TP consensus).
       - True single-rank + unset env: freezes ``False`` with zero CUDA / role
         / Gluon queries.
       - Explicitly set env under uninitialized multi-rank job still fails
         closed with ``RuntimeError``.
    3. Phase 1 (initialized TP): exchanges ``(raw_env, role, hw_ok,
       indexer_subsys_on)`` via ONE startup-only ``tp_group.all_gather_object``
       BEFORE strict boolean parsing (prevents single-rank typo hangs; zero
       per-step Gloo; zero Gluon import / warmup / HBM when OFF or ineligible).
    4. Phase 2 (all ranks ON + prefill + indexer + H200): runs staged local
       prewarm + ``torch.cuda.synchronize(dev)`` without publishing hooks, then
       exchanges ``(warm_ok, fatal_cuda, err)`` across all TP ranks.
       - All ranks OK -> atomically commits ``_WARMED_DEVICES``,
         ``_AUTHORIZED_DEVICES``, ``_FROZEN_ENABLED = True``, and hooks.
       - Any rank recoverable warmup failure -> symmetrically resets ALL ranks
         (cleanly retryable, falls back to stock, returns ``False``).
       - Any rank fatal async CUDA / capture fault -> symmetrically resets ALL
         ranks and raises ``RuntimeError`` synchronously on every rank.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_INDEXER_K128_ENV)

    tp_rank = 0
    expected_world = 1
    tp_group = _tp_group
    if tp_group is None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist_world = (
                int(dist.get_world_size()) if hasattr(dist, "get_world_size") else 1
            )
            try:
                parallel = get_parallel()
            except RuntimeError as exc:
                if dist_world > 1:
                    reset_w19_p_indexer_k128_state()
                    raise RuntimeError(
                        "W19 P Indexer K128 startup consensus requires initialized "
                        f"parallel tp_group when distributed world_size={dist_world} > 1"
                    ) from exc
                parallel = None
            if parallel is not None:
                tp_rank = int(parallel.tp_rank)
                cand_group = getattr(parallel, "tp_group", None)
                tp_size_attr = getattr(parallel, "tp_size", None)
                if cand_group is None:
                    if (
                        tp_size_attr is not None and int(tp_size_attr) > 1
                    ) or dist_world > 1:
                        reset_w19_p_indexer_k128_state()
                        raise RuntimeError(
                            "W19 P Indexer K128 startup consensus cannot skip tp_group "
                            f"(tp_size={tp_size_attr!r}, dist_world={dist_world})"
                        )
                else:
                    cand_world = int(getattr(cand_group, "world_size", 1))
                    if tp_size_attr is not None and cand_world != int(tp_size_attr):
                        reset_w19_p_indexer_k128_state()
                        raise RuntimeError(
                            f"W19 P Indexer K128 tp_group world_size={cand_world} "
                            f"does not match parallel.tp_size={tp_size_attr}"
                        )
                    if cand_world > 1:
                        tp_group = cand_group
                        expected_world = cand_world
                    elif dist_world > 1 and (
                        tp_size_attr is None or int(tp_size_attr) > 1
                    ):
                        reset_w19_p_indexer_k128_state()
                        raise RuntimeError(
                            "W19 P Indexer K128 startup consensus got single-rank "
                            f"tp_group under distributed world_size={dist_world}"
                        )
        else:
            configured_world = _configured_multi_rank_world(model)
            if configured_world > 1:
                if local_raw is None:
                    # Unset default-OFF before dist init: do not crash non-dist
                    # callers and do not freeze so later dist startup still runs.
                    return False
                reset_w19_p_indexer_k128_state()
                raise RuntimeError(
                    "W19 P Indexer K128 startup consensus cannot freeze as singleton "
                    f"before torch.distributed is initialized (configured world_size={configured_world})"
                )
            if local_raw is None:
                _AUTHORIZED_DEVICES.clear()
                _FROZEN_ROLE = None
                _FROZEN_ENABLED = False
                _publish_w19_hooks(False)
                return False
    else:
        tp_rank = int(getattr(tp_group, "rank_in_group", 0))
        expected_world = int(getattr(tp_group, "world_size", 1))

    local_role, local_hw_ok, local_idx_on, dev, local_disc_err = (
        _probe_local_eligibility(model)
    )
    local_payload = (
        local_raw,
        local_role,
        local_hw_ok,
        local_idx_on,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w19_p_indexer_k128_state()
        raise RuntimeError(
            f"W19 P Indexer K128 consensus gathered {len(gathered)} payloads, "
            f"expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            if len(item) == 5:
                raw_val, role_val, hw_val, idx_val, derr_val = item
            else:
                raw_val, role_val, hw_val, idx_val = item
                derr_val = None
            parsed_flags.append(
                parse_w19_p_indexer_k128_env(
                    f"{H200_P_INDEXER_K128_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w19_p_indexer_k128_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w19_p_indexer_k128_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_INDEXER_K128_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w19_hooks(False)
        return False

    if disc_errs:
        reset_w19_p_indexer_k128_state()
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W19 P Indexer K128 local discovery failed with "
            f"{H200_P_INDEXER_K128_ENV}=1: {summary}"
        )

    if len(set(roles)) != 1:
        reset_w19_p_indexer_k128_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_INDEXER_K128_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w19_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W19-P-INDEXER-K128] %s=1 disabled on role=%s "
                "(strictly prefill-only; D1 decode forbidden).",
                H200_P_INDEXER_K128_ENV,
                agreed_role,
            )
        return False

    if not all(idx_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w19_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W19-P-INDEXER-K128] %s=1 disabled: dsv41_sm90 'indexer' "
                "subsystem is not active across all ranks (%r).",
                H200_P_INDEXER_K128_ENV,
                idx_flags,
            )
        return False

    if not all(hw_flags) or dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w19_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W19-P-INDEXER-K128] %s=1 disabled: requires homogeneous exact "
                "raw 'NVIDIA H200' 132-SM SM90 CUDA devices across ranks (%r).",
                H200_P_INDEXER_K128_ENV,
                hw_flags,
            )
        return False

    # Phase 2: staged local warmup + sync-before-free, then all-rank outcome gather.
    dev_idx: Optional[int] = None
    local_warm_ok = False
    local_fatal = False
    local_warm_err = ""
    local_exc: Optional[BaseException] = None
    staged_num_sms: Optional[int] = None
    cleanup_sync_errs: list[BaseException] = []
    try:
        dev_idx = _device_index_of(dev)
        staged_num_sms = _prewarm_w19_p_indexer_k128_staged(
            dev, _sync_errors_out=cleanup_sync_errs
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
            # Failed cleanup synchronize is ALWAYS fatal independently of
            # whether the primary warmup failure was allowlisted/recoverable.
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
            # Strict never-throwing allowlist: unrecognized / mixed / driver / programming faults are fatal!
            local_fatal = not _safe_is_recoverable_eager_prelaunch_error(exc)
            local_warm_err = _safe_format_exc(exc)
        if dev_idx is not None:
            _clear_eager_prefix_for_device(dev_idx)

    warm_payload = (local_warm_ok, local_fatal, local_warm_err)
    try:
        warm_statuses = (
            tp_group.all_gather_object(warm_payload)
            if tp_group is not None
            else [warm_payload]
        )
    except BaseException as barrier_exc:
        reset_w19_p_indexer_k128_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W19 startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(warm_statuses) != expected_world:
        reset_w19_p_indexer_k128_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W19 P Indexer K128 warmup consensus gathered {len(warm_statuses)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in warm_statuses):
        reset_w19_p_indexer_k128_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, err)
            for r, (ok, fatal, err) in enumerate(warm_statuses)
            if fatal or not ok
        ]
        raise RuntimeError(
            "W19 P Indexer K128 aborted due to non-recoverable fault during "
            f"startup warmup: {errs!r}"
        )

    if not all(bool(ok) for ok, _, _ in warm_statuses):
        # Symmetric rollback on ALL ranks (leaves _FROZEN_ENABLED=None so a
        # clean multi-rank retry works without early-return divergence).
        reset_w19_p_indexer_k128_state()
        if tp_rank == 0:
            failed = [
                (r, err)
                for r, (ok, _, err) in enumerate(warm_statuses)
                if not ok
            ]
            logger.warning(
                "[W19-P-INDEXER-K128] Startup warmup failed on >=1 rank (%r); "
                "rolled back symmetrically on all %d rank(s) and falling back "
                "to stock keys_major.",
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
    _publish_w19_hooks(True)
    if tp_rank == 0:
        logger.info(
            "[W19-P-INDEXER-K128] Precompiled & warmed k128_rs_fp32 scorer "
            "on %s (dev_idx=%d, world_size=%d, min_scores=%d, prefill-only, "
            "full_invisible_fill=True, 2*lc_slab_capped=True, non_bitwise_fp32_acc=True).",
            dev,
            dev_idx,
            expected_world,
            W19_MIN_SCORES,
        )
    return True
