"""Opt-in Wave 19 H200 SM90 D1-only Decode FP4 Indexer V2 Controller (`G1a` + `C3@L8`).

Strictly opt-in via single master switch ``SGLANG_OPT_H200_D1_INDEXER_V2``
(``EnvStrictBool(False)``, 0 sub-switches).

Design invariants:
  1. Default OFF (unset or ``0``): zero Triton/Gluon imports, zero warmup,
     zero HBM delta, zero hot-path overhead (consumer hook tuple stays ``None``).
     - Pre-distributed multi-rank jobs with the env unset return ``False``
       without raising or freezing so subsequent ``torch.distributed`` init
       still runs full startup TP consensus.
  2. Strict D1-only H200 SM90 isolation:
     - Activates ONLY when startup-agreed role is ``"decode"``, model is not
       ``encoder_only``, ``dsv41_sm90_on("indexer")`` is True, live
       ``get_disagg().disaggregation_mode == "decode"``, and every TP rank runs
       on raw unmodified ``props.name == "NVIDIA H200"`` (no ``.strip()``),
       132 SMs, compute capability ``(9, 0)``, non-HIP.
     - Prefill / Mix / Encoder / non-H200 stay strictly OFF (0 Triton/Gluon
       import, 0 JIT, 0 HBM). Runtime PD ``role_switch`` (``decode -> prefill``
       or ``decode -> mix``) deactivates V2 instantaneously via live
       ``get_disagg().disaggregation_mode`` without editing ``role_switch.py``.
  3. Two-phase startup TP CPU-group consensus (0 per-step collective):
     - Resolves the TP communication group FIRST (singleton-safe for unwritten
       derived fields; fail-closed for multi-rank jobs).
     - Runs exception-safe local discovery (using non-throwing bounded
       ``_safe_format_exc``) and exchanges raw env strings BEFORE strict
       boolean parsing so single-rank typos or discovery faults never strand
       peers.
     - On agreed ON: runs staged local prewarm inside ``_scoped_cuda_device``
       with mandatory ``torch.cuda.synchronize(device)`` in nested ``finally``
       BEFORE releasing transient owners (preserving primary exception), then
       runs a mandatory second startup outcome ``all_gather_object`` BEFORE
       committing any global state or publishing hooks. Any single-rank error
       rolls back / aborts all ranks symmetrically.
  4. CUDA Graph capture/replay & fault isolation:
     - Reuses frozen ``#51``'s shared 2 KiB ``_LUT_POS_CACHE`` (``0 B`` extra
       persistent HBM).
     - Hot path validates warmed specialization keys, alignment, full backing
       storage span after ``storage_offset()``, and anti-aliasing (output vs
       all inputs and ``out`` vs ``block_scores``): zero dynamic allocation,
       zero dict growth, zero host sync, zero online Triton compilation during
       capture or replay.
     - Inside capture or on sticky async CUDA faults, retracts hooks and
       re-raises immediately; outside capture, recoverable pre-launch failures
       retract unusable device state and fall back cleanly to frozen ``#51``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
from typing import Any, Callable, Iterator, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_forward,
    get_parallel,
)

logger = logging.getLogger(__name__)

H200_D1_INDEXER_V2_ENV = "SGLANG_OPT_H200_D1_INDEXER_V2"

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

_EXACT_H200_NAME = "NVIDIA H200"
_H200_SM_COUNT = 132
_H200_CAP = (9, 0)

W19_D1_HEADS = 32
W19_D1_INDEX_HEAD_DIM = 128
W19_D1_GROUP_SIZE = 6
W19_D1_BLOCK_K = 64
W19_D1_ALLOWED_PAGE_SIZES = frozenset((64, 256))
W19_D1_ALLOWED_COMPRESS_RATIOS = frozenset((1, 2))
W19_D1_ALLOWED_GROUPED_CBS = frozenset((64,))
W19_D1_CAND_CBS = 64
_INT32_MAX = 0x7FFFFFFF

_WGMMA_MOD_NAME = "sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer_wgmma"
_UNSET = object()

# Startup-frozen state (never mutated on hot path during normal execution).
_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_NUM_SMS_BY_DEV: dict[int, int] = {}
_LUT_POS_BY_DEV: dict[int, torch.Tensor] = {}
# Exact warmed specialization keys:
#   grouped: (dev_idx, page_size, compress_ratio, write_block_scores, cbs, slots_dtype, req_dtype, lens_dtype)
#   cand:    (dev_idx, page_size, compress_ratio, cbs, slots_dtype, req_dtype, blocks_dtype, counts_dtype)
_WARMED_GROUPED_SPECS: set[tuple[Any, ...]] = set()
_WARMED_CAND_SPECS: set[tuple[Any, ...]] = set()
_LAUNCH_GROUPED_FN: Optional[Callable[..., Any]] = None
_LAUNCH_CAND_FN: Optional[Callable[..., Any]] = None
_PUBLISHED_HOOKS: Optional[tuple[Callable[..., bool], Callable[..., bool]]] = None
_LOGGED_GROUPED_ACTIVATION: bool = False
_LOGGED_CAND_ACTIVATION: bool = False


_W19_MAX_EXC_DIAG_CHARS = 512
_W19_MAX_CLASSIFY_CHARS = 65536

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

    NEVER truncates at 512 chars before classification: if ``str(exc)`` raises,
    returns a non-``str``, or exceeds ``_W19_MAX_CLASSIFY_CHARS`` (65,536 chars),
    returns ``None`` so classifiers fail closed as fatal instead of hiding a
    trailing fatal marker behind diagnostic truncation.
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


def _safe_format_exc(
    exc: BaseException, limit: int = _W19_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded diagnostic formatter (immune to unprintable exceptions)."""
    try:
        raw_name = type(exc).__name__
        if isinstance(raw_name, str) and raw_name:
            cls_name = str.__str__(raw_name)[:128]
        else:
            cls_name = "Exception"
    except BaseException:
        cls_name = "Exception"
    try:
        raw_msg = str(exc)
        if not isinstance(raw_msg, str):
            return f"{cls_name}: <unprintable exception>"
        msg = str.__str__(raw_msg)
    except BaseException:
        return f"{cls_name}: <unprintable exception>"
    if not msg:
        return cls_name
    if len(msg) > limit:
        msg = f"{msg[:limit]}...<truncated>"
    return f"{cls_name}: {msg}"


def _safe_add_note(
    exc: BaseException, prefix: str, secondary: BaseException
) -> None:
    """Attach a best-effort diagnostic note without ever masking ``exc``."""
    try:
        add_note = getattr(exc, "add_note", None)
        if callable(add_note):
            add_note(f"{prefix}: {_safe_format_exc(secondary)}")
    except BaseException:
        pass


def parse_w19_d1_indexer_v2_env(env_name: str, raw: Optional[str]) -> bool:
    """Strict fail-fast boolean parser (exact ``EnvStrictBool(False)`` semantics)."""
    if raw is None:
        return False
    if not isinstance(raw, str):
        raise ValueError(f"Invalid value for {env_name}: {raw!r}; expected str or None")
    norm = raw.strip().lower()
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
        is_comp = getattr(compiler, "is_compiling", None)
        if callable(is_comp) and bool(is_comp()):
            return True
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None:
        is_comp = getattr(dynamo, "is_compiling", None)
        if callable(is_comp) and bool(is_comp()):
            return True
    return False


def is_verified_h200_sm90_device(device: Any) -> bool:
    """Strict exact-equality check for NVIDIA H200 SXM (132-SM, SM90, non-HIP).

    Compares raw unmodified ``props.name == "NVIDIA H200"`` (no ``.strip()``,
    no substring match) to reject ``"NVIDIA H200 "``, ``"NVIDIA H200 NVL"``,
    ``"NVIDIA H2000"``, H100, and H20-3e.
    """
    if device is None or getattr(device, "type", None) != "cuda":
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not torch.cuda.is_available():
        return False
    dev_idx = _device_index_of(device)
    props = torch.cuda.get_device_properties(dev_idx)
    raw_name = getattr(props, "name", None)
    if not isinstance(raw_name, str) or raw_name != _EXACT_H200_NAME:
        return False
    sm_count = int(getattr(props, "multi_processor_count", 0))
    if sm_count != _H200_SM_COUNT:
        return False
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    if major is not None and minor is not None:
        cap = (int(major), int(minor))
    else:
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev_idx))
    return cap == _H200_CAP


def _model_is_encoder_only(model: Any) -> bool:
    if model is None:
        return False
    for obj in (model, getattr(model, "config", None), getattr(model, "model_config", None)):
        if obj is not None and bool(getattr(obj, "encoder_only", False)):
            return True
    return False


def _normalize_disagg_mode(mode: Any) -> str:
    if mode is None:
        return ""
    val = getattr(mode, "value", mode)
    if val is None:
        return ""
    return str(val)


def _live_is_decode_mode() -> bool:
    """Strict live decode check (100% consistent with startup ``_resolve_live_role``).

    Returns True ONLY when ``get_disagg()`` is initialized, ``encoder_only`` is
    False, and ``disaggregation_mode`` is strictly ``"decode"`` (rejects
    ``None``, ``"null"``, ``""``, ``"mix"``, and ``"prefill"``).
    """
    try:
        disagg = get_disagg()
    except (RuntimeError, ValueError):
        return False
    if disagg is None:
        return False
    if bool(getattr(disagg, "encoder_only", False)):
        return False
    return (
        _normalize_disagg_mode(getattr(disagg, "disaggregation_mode", None))
        == "decode"
    )


def _resolve_live_role(model: Any) -> str:
    """Resolve effective startup role with 100% parity to runtime ``_live_is_decode_mode``.

    Requires BOTH ``dsv41_sm90_role() == "decode"`` AND live
    ``get_disagg().disaggregation_mode == "decode"`` (and non-encoder).
    Any ``None`` / ``"null"`` / ``""`` / ``"mix"`` / ``"prefill"`` live
    ``disaggregation_mode`` strictly prevents ``"decode"`` activation at
    startup, eliminating any startup-vs-runtime mismatch.
    """
    if _model_is_encoder_only(model):
        return "encoder"
    sm90_role = str(dsv41_sm90_role() or "")
    disagg = get_disagg()
    if disagg is None:
        return "mix"
    if bool(getattr(disagg, "encoder_only", False)):
        return "encoder"
    mode = _normalize_disagg_mode(getattr(disagg, "disaggregation_mode", None))
    live_role = mode if mode in ("prefill", "decode") else "mix"
    if sm90_role and sm90_role != live_role:
        return live_role if live_role != "decode" else sm90_role
    return sm90_role or live_role


def _runtime_scope_eligible() -> bool:
    """Strict non-CP / non-DCP / non-deterministic / non-extend / live-decode scope check."""
    if _FROZEN_ENABLED is not True or _FROZEN_ROLE != "decode":
        return False
    if not _live_is_decode_mode():
        return False
    try:
        if not dsv41_sm90_on("indexer"):
            return False
    except (RuntimeError, ValueError):
        return False
    if is_batch_invariant_mode_enabled():
        return False
    try:
        exec_cfg = get_exec()
        parallel = get_parallel()
        fwd_flags = get_forward()
    except (RuntimeError, ValueError):
        return False
    if bool(
        getattr(
            getattr(exec_cfg, "deterministic", None),
            "enable_deterministic_inference",
            False,
        )
    ):
        return False
    if int(getattr(parallel, "attn_cp_size", 1)) > 1:
        return False
    if bool(getattr(parallel, "dcp_enabled", False)):
        return False
    if bool(getattr(fwd_flags, "is_extend_in_batch", False)):
        return False
    return True


def _startup_det_and_cp_ok() -> bool:
    if is_batch_invariant_mode_enabled():
        return False
    exec_cfg = get_exec()
    parallel = get_parallel()
    if bool(
        getattr(
            getattr(exec_cfg, "deterministic", None),
            "enable_deterministic_inference",
            False,
        )
    ):
        return False
    if int(getattr(parallel, "attn_cp_size", 1)) > 1:
        return False
    if bool(getattr(parallel, "dcp_enabled", False)):
        return False
    return True


def _publish_consumer_hooks(
    hooks: Optional[tuple[Callable[..., bool], Callable[..., bool]]]
) -> None:
    global _PUBLISHED_HOOKS
    _PUBLISHED_HOOKS = hooks
    wgmma_mod = sys.modules.get(_WGMMA_MOD_NAME)
    if wgmma_mod is not None:
        setattr(wgmma_mod, "_W19_D1_INDEXER_V2_HOOKS", hooks)


def reset_w19_d1_indexer_v2_state() -> None:
    """Clear all frozen consensus, authorization, LUT, and consumer hook state."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LAUNCH_GROUPED_FN, _LAUNCH_CAND_FN
    global _LOGGED_GROUPED_ACTIVATION, _LOGGED_CAND_ACTIVATION
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _LUT_POS_BY_DEV.clear()
    _WARMED_GROUPED_SPECS.clear()
    _WARMED_CAND_SPECS.clear()
    _LAUNCH_GROUPED_FN = None
    _LAUNCH_CAND_FN = None
    _LOGGED_GROUPED_ACTIVATION = False
    _LOGGED_CAND_ACTIVATION = False
    _publish_consumer_hooks(None)


def _retract_device_on_runtime_failure(dev_idx: int) -> None:
    """Retract unusable device state; clear consumer hooks if no authorized devices remain."""
    global _FROZEN_ENABLED
    _AUTHORIZED_DEVICES.discard(dev_idx)
    _WARMED_DEVICES.discard(dev_idx)
    _LUT_POS_BY_DEV.pop(dev_idx, None)
    _WARMED_GROUPED_SPECS.difference_update(
        {k for k in _WARMED_GROUPED_SPECS if k[0] == dev_idx}
    )
    _WARMED_CAND_SPECS.difference_update(
        {k for k in _WARMED_CAND_SPECS if k[0] == dev_idx}
    )
    if not _AUTHORIZED_DEVICES or not _WARMED_DEVICES:
        _FROZEN_ENABLED = False
        _publish_consumer_hooks(None)


def w19_d1_indexer_v2_enabled(device: Optional[torch.device] = None) -> bool:
    """Read-only frozen runtime status (0 ``os.getenv`` on hot path)."""
    if _FROZEN_ENABLED is not True or _FROZEN_ROLE != "decode":
        return False
    if not _live_is_decode_mode():
        return False
    if device is None:
        return bool(_AUTHORIZED_DEVICES) and bool(_WARMED_DEVICES)
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    return dev_idx in _AUTHORIZED_DEVICES and dev_idx in _WARMED_DEVICES


def _storage_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Conservative ``[start, end)`` byte span covering all addressable elements of ``t``."""
    elem_sz = int(t.element_size())
    base = int(t.data_ptr())
    if t.numel() == 0:
        return (base, base)
    max_off = 0
    for dim_sz, st in zip(t.shape, t.stride()):
        d = int(dim_sz)
        s = int(st)
        if d > 1 and s > 0:
            max_off += (d - 1) * s
    return (base, base + (max_off + 1) * elem_sz)


def _padded_2d_output_byte_span(out: torch.Tensor) -> tuple[int, int]:
    """Full ``rows * stride(0) * elem_size`` byte span for a 2D row-major output buffer."""
    elem_sz = int(out.element_size())
    base = int(out.data_ptr())
    rows = int(out.shape[0])
    stride0 = int(out.stride(0))
    if rows <= 0 or stride0 <= 0:
        return (base, base)
    return (base, base + rows * stride0 * elem_sz)


def _has_2d_output_backing(out: torch.Tensor, rows: int, width: int) -> bool:
    """Verify backing storage after ``storage_offset()`` covers the full padded 2D span."""
    if rows <= 0 or width <= 0:
        return True
    elem_sz = int(out.element_size())
    stride0 = int(out.stride(0))
    if stride0 < width:
        return False
    need_elems = max(rows * stride0, (rows - 1) * stride0 + width)
    need_bytes = need_elems * elem_sz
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


def _safe_is_stream_capturing() -> bool:
    """Query CUDA stream capture fail-closed (never masks a primary exception)."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except BaseException:
        return True


def _is_cuda_async_or_capture_fault(exc: BaseException) -> bool:
    """True when ``exc`` signals a sticky async CUDA fault, invalid capture,
    mixed CUDA status, or unreadable/oversized exception text.

    Fatal markers ALWAYS win over any recoverable marker:
      - Inspects full UNTRUNCATED ``str(exc)`` (never the 512-char diagnostic);
        unprintable or ``> 65,536``-char messages fail closed as fatal.
      - Validates EVERY ``CUDA_ERROR_*`` driver token AND EVERY camelCase
        ``cudaError*`` runtime token against strict allowlists.
      - When ANY ``"cuda error"`` / ``CUDA_ERROR_*`` / ``cudaError*`` status
        appears, requires EVERY ``[;\\n\\r|]+``-delimited clause to be
        unambiguously allowlisted (rejecting mixed faults like
        ``"CUDA_ERROR_OUT_OF_MEMORY; cudaErrorLaunchFailure"`` or
        ``"CUDA error: the launch timed out and was terminated; out of memory"``).
    """
    try:
        accel_err = getattr(torch, "AcceleratorError", None)
        if isinstance(accel_err, type) and issubclass(accel_err, BaseException):
            if isinstance(exc, accel_err):
                return True
    except BaseException:
        pass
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
        "cuda error:" in msg
        or "cuda error " in msg
        or msg.endswith("cuda error")
        or bool(driver_tokens)
        or bool(runtime_tokens)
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
    """Fatal-first strict allowlist for known recoverable eager pre-launch failures.

    Fatal / async CUDA / capture / mixed-status / oversized (``> 65,536`` chars) /
    unprintable faults ALWAYS win first on the full untruncated message.
    Programming exceptions and ambiguous runtime bugs are strictly rejected.
    Never raises even on broken exception classes (fails closed to ``False``).
    """
    try:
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
    except BaseException:
        return False
    return False


def _validate_table_and_page_size(table: torch.Tensor, page_size: int) -> bool:
    if isinstance(page_size, bool) or not isinstance(page_size, int):
        return False
    if page_size not in W19_D1_ALLOWED_PAGE_SIZES:
        return False
    if (
        table.ndim != 2
        or table.dtype != torch.uint8
        or int(table.stride(1)) != 1
        or int(table.shape[1]) != page_size * 68
        or int(table.stride(0)) < int(table.shape[1])
        or int(table.stride(0)) > _INT32_MAX
        or (int(table.stride(0)) % 64) != 0
        or (int(table.data_ptr()) % 16) != 0
        or int(table.shape[0]) <= 0
        or int(table.shape[0]) * page_size > _INT32_MAX
    ):
        return False
    return True


def can_use_w19_d1_grouped_v2(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    block_scores: Optional[torch.Tensor],
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    target_ctas: int,
) -> bool:
    """Strict hot-path eligibility check for Grouped `G1a` (0 env read, 0 alloc, 0 JIT)."""
    if not _runtime_scope_eligible():
        return False
    if getattr(torch.version, "hip", None) is not None or _is_torch_compiling():
        return False
    if (
        isinstance(compress_ratio, bool)
        or not isinstance(compress_ratio, int)
        or compress_ratio not in W19_D1_ALLOWED_COMPRESS_RATIOS
    ):
        return False
    if (
        isinstance(rows_per_group, bool)
        or not isinstance(rows_per_group, int)
        or rows_per_group != W19_D1_GROUP_SIZE
    ):
        return False
    if (
        isinstance(target_ctas, bool)
        or not isinstance(target_ctas, int)
        or target_ctas <= 0
    ):
        return False
    if isinstance(write_block_scores, int) and not isinstance(write_block_scores, bool):
        return False
    write_bs = bool(write_block_scores)
    if write_bs:
        if (
            isinstance(candidate_block_size, bool)
            or not isinstance(candidate_block_size, int)
            or candidate_block_size not in W19_D1_ALLOWED_GROUPED_CBS
        ):
            return False
        if block_scores is None:
            return False
    cbs_key = candidate_block_size if write_bs else 1

    tensors: list[Any] = [q, weights, slots, req_indices, lens, table, out]
    if write_bs:
        tensors.append(block_scores)
    for t in tensors:
        if (
            not isinstance(t, torch.Tensor)
            or isinstance(t, FakeTensor)
            or not t.is_cuda
        ):
            return False

    dev_idx = _device_index_of(q.device)
    if dev_idx not in _AUTHORIZED_DEVICES or dev_idx not in _WARMED_DEVICES:
        return False
    if dev_idx not in _LUT_POS_BY_DEV:
        return False
    for t in tensors[1:]:
        if _device_index_of(t.device) != dev_idx:
            return False

    if not _validate_table_and_page_size(table, page_size):
        return False

    if (
        q.ndim != 3
        or int(q.shape[1]) != W19_D1_HEADS
        or int(q.shape[2]) != W19_D1_INDEX_HEAD_DIM
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or (int(q.data_ptr()) % 16) != 0
    ):
        return False
    B = int(q.shape[0])
    if B < 0:
        return False
    if (
        B > 0
        and (
            ((B - 1) // W19_D1_GROUP_SIZE) * W19_D1_GROUP_SIZE + W19_D1_GROUP_SIZE
        )
        * W19_D1_HEADS
        > _INT32_MAX
    ):
        return False
    if (
        weights.ndim != 2
        or tuple(weights.shape) != (B, W19_D1_HEADS)
        or weights.dtype != torch.bfloat16
        or int(weights.stride(1)) != 1
        or int(weights.stride(0)) < W19_D1_HEADS
        or int(weights.stride(0)) > _INT32_MAX
        or (int(weights.stride(0)) % 16) != 0
        or (int(weights.data_ptr()) % 16) != 0
    ):
        return False
    if (
        slots.ndim != 2
        or int(slots.stride(1)) != 1
        or slots.dtype != torch.int32
        or int(slots.shape[1]) < 0
        or int(slots.shape[1]) > _INT32_MAX - 256
        or int(slots.stride(0)) != int(slots.shape[1])
        or (int(slots.data_ptr()) % 16) != 0
    ):
        return False
    if (
        req_indices.ndim != 1
        or tuple(req_indices.shape) != (B,)
        or not req_indices.is_contiguous()
        or req_indices.dtype not in (torch.int32, torch.int64)
        or (int(req_indices.data_ptr()) % int(req_indices.element_size())) != 0
    ):
        return False
    if (
        lens.ndim != 1
        or tuple(lens.shape) != (B,)
        or not lens.is_contiguous()
        or lens.dtype != torch.int64
        or (int(lens.data_ptr()) % 16) != 0
    ):
        return False
    if (
        out.ndim != 2
        or int(out.shape[0]) != B
        or int(out.stride(1)) != 1
        or out.dtype != torch.float32
        or (int(out.data_ptr()) % 16) != 0
    ):
        return False
    L = int(out.shape[1])
    if L < 0:
        return False
    if L > 0 and (((L - 1) // W19_D1_BLOCK_K) + 3) * W19_D1_BLOCK_K > _INT32_MAX:
        return False
    if int(out.stride(0)) < L or int(out.stride(0)) > _INT32_MAX:
        return False
    if L * compress_ratio > int(slots.shape[1]):
        return False
    if B > 0 and L > 0 and int(slots.shape[0]) <= 0:
        return False

    spec_key = (
        dev_idx,
        page_size,
        compress_ratio,
        write_bs,
        cbs_key,
        slots.dtype,
        req_indices.dtype,
        lens.dtype,
    )
    if spec_key not in _WARMED_GROUPED_SPECS:
        return False

    if B > 0 and L > 0:
        if not _has_2d_output_backing(out, B, L):
            return False
        out_span = _padded_2d_output_byte_span(out)
        inputs = (q, weights, slots, req_indices, lens, table)
        for inp in inputs:
            if _spans_overlap(out_span, _storage_byte_span(inp)):
                return False

    if write_bs:
        assert block_scores is not None
        num_blocks = (L + candidate_block_size - 1) // candidate_block_size
        if (
            block_scores.ndim != 2
            or int(block_scores.shape[0]) != B
            or int(block_scores.shape[1]) < num_blocks
            or int(block_scores.stride(1)) != 1
            or int(block_scores.stride(0)) < num_blocks
            or int(block_scores.stride(0)) > _INT32_MAX
            or block_scores.dtype != torch.float32
            or (int(block_scores.data_ptr()) % 16) != 0
        ):
            return False
        if B > 0 and num_blocks > 0:
            if not _has_2d_output_backing(block_scores, B, num_blocks):
                return False
            bs_span = _padded_2d_output_byte_span(block_scores)
            if L > 0 and _spans_overlap(bs_span, _padded_2d_output_byte_span(out)):
                return False
            for inp in (q, weights, slots, req_indices, lens, table):
                if _spans_overlap(bs_span, _storage_byte_span(inp)):
                    return False

    return True


def can_use_w19_d1_candidates_v2(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    candidate_block_size: int,
    target_ctas: int,
) -> bool:
    """Strict hot-path eligibility check for Candidate `C3@L8` (0 env read, 0 alloc, 0 JIT)."""
    if not _runtime_scope_eligible():
        return False
    if getattr(torch.version, "hip", None) is not None or _is_torch_compiling():
        return False
    if (
        isinstance(compress_ratio, bool)
        or not isinstance(compress_ratio, int)
        or compress_ratio not in W19_D1_ALLOWED_COMPRESS_RATIOS
    ):
        return False
    if (
        isinstance(candidate_block_size, bool)
        or not isinstance(candidate_block_size, int)
        or candidate_block_size != W19_D1_CAND_CBS
    ):
        return False
    if (
        isinstance(target_ctas, bool)
        or not isinstance(target_ctas, int)
        or target_ctas <= 0
    ):
        return False

    tensors = (q, weights, slots, req_indices, candidate_blocks, counts, table, out)
    for t in tensors:
        if (
            not isinstance(t, torch.Tensor)
            or isinstance(t, FakeTensor)
            or not t.is_cuda
        ):
            return False

    dev_idx = _device_index_of(q.device)
    if dev_idx not in _AUTHORIZED_DEVICES or dev_idx not in _WARMED_DEVICES:
        return False
    if dev_idx not in _LUT_POS_BY_DEV:
        return False
    for t in tensors[1:]:
        if _device_index_of(t.device) != dev_idx:
            return False

    if not _validate_table_and_page_size(table, page_size):
        return False

    if (
        q.ndim != 3
        or int(q.shape[1]) != W19_D1_HEADS
        or int(q.shape[2]) != W19_D1_INDEX_HEAD_DIM
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or (int(q.data_ptr()) % 16) != 0
    ):
        return False
    B = int(q.shape[0])
    if B < 0:
        return False
    if (
        B > 0
        and (
            ((B - 1) // W19_D1_GROUP_SIZE) * W19_D1_GROUP_SIZE + W19_D1_GROUP_SIZE
        )
        * W19_D1_HEADS
        > _INT32_MAX
    ):
        return False
    if (
        weights.ndim != 2
        or tuple(weights.shape) != (B, W19_D1_HEADS)
        or weights.dtype != torch.bfloat16
        or int(weights.stride(1)) != 1
        or int(weights.stride(0)) < W19_D1_HEADS
        or int(weights.stride(0)) > _INT32_MAX
        or (int(weights.stride(0)) % 16) != 0
        or (int(weights.data_ptr()) % 16) != 0
    ):
        return False
    if (
        slots.ndim != 2
        or int(slots.stride(1)) != 1
        or slots.dtype != torch.int32
        or int(slots.shape[1]) < 0
        or int(slots.shape[1]) > _INT32_MAX - 256
        or int(slots.stride(0)) != int(slots.shape[1])
        or (int(slots.data_ptr()) % 16) != 0
    ):
        return False
    if (
        req_indices.ndim != 1
        or tuple(req_indices.shape) != (B,)
        or not req_indices.is_contiguous()
        or req_indices.dtype not in (torch.int32, torch.int64)
        or (int(req_indices.data_ptr()) % int(req_indices.element_size())) != 0
    ):
        return False
    if (
        candidate_blocks.ndim != 2
        or int(candidate_blocks.shape[0]) != B
        or int(candidate_blocks.stride(1)) != 1
        or candidate_blocks.dtype != torch.int32
        or int(candidate_blocks.stride(0)) < int(candidate_blocks.shape[1])
        or int(candidate_blocks.stride(0)) > _INT32_MAX
        or int(candidate_blocks.shape[1]) > _INT32_MAX // W19_D1_CAND_CBS
        or (int(candidate_blocks.data_ptr()) % 16) != 0
    ):
        return False
    if (
        counts.ndim != 1
        or tuple(counts.shape) != (B,)
        or not counts.is_contiguous()
        or counts.dtype != torch.int64
        or (int(counts.data_ptr()) % 16) != 0
    ):
        return False
    if (
        out.ndim != 2
        or int(out.shape[0]) != B
        or int(out.stride(1)) != 1
        or out.dtype != torch.float32
        or (int(out.data_ptr()) % 16) != 0
    ):
        return False
    L = int(out.shape[1])
    if L < 0:
        return False
    if L > 0 and (((L - 1) // W19_D1_BLOCK_K) + 3) * W19_D1_BLOCK_K > _INT32_MAX:
        return False
    if int(out.stride(0)) < L or int(out.stride(0)) > _INT32_MAX:
        return False
    if L > int(candidate_blocks.shape[1]) * candidate_block_size:
        return False
    if B > 0 and L > 0 and (
        int(slots.shape[0]) <= 0
        or int(slots.shape[1]) <= 0
        or int(candidate_blocks.shape[1]) <= 0
    ):
        return False

    spec_key = (
        dev_idx,
        page_size,
        compress_ratio,
        candidate_block_size,
        slots.dtype,
        req_indices.dtype,
        candidate_blocks.dtype,
        counts.dtype,
    )
    if spec_key not in _WARMED_CAND_SPECS:
        return False

    if B > 0 and L > 0:
        if not _has_2d_output_backing(out, B, L):
            return False
        out_span = _padded_2d_output_byte_span(out)
        for inp in (q, weights, slots, req_indices, candidate_blocks, counts, table):
            if _spans_overlap(out_span, _storage_byte_span(inp)):
                return False

    return True


def try_fp4_index_logits_grouped_v2(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    block_scores: Optional[torch.Tensor],
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    target_ctas: int,
) -> bool:
    """Attempt Grouped `G1a` dispatch with device-scoped capture & fault isolation."""
    global _LOGGED_GROUPED_ACTIVATION
    if not can_use_w19_d1_grouped_v2(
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

    B = int(q.shape[0])
    L = int(out.shape[1])
    if B == 0 or L == 0:
        return True

    dev_idx = _device_index_of(q.device)
    lut_pos = _LUT_POS_BY_DEV.get(dev_idx)
    num_sms = _NUM_SMS_BY_DEV.get(dev_idx)
    launch_fn = _LAUNCH_GROUPED_FN
    if lut_pos is None or num_sms is None or launch_fn is None:
        return False

    with _scoped_cuda_device(dev_idx):
        try:
            capturing = bool(torch.cuda.is_current_stream_capturing())
        except Exception as cap_exc:
            _retract_device_on_runtime_failure(dev_idx)
            logger.error(
                "[W19-D1-INDEXER-V2] Stream-capture query failed on dev=%d (%s); "
                "retracted hooks/state and aborting without stock retry.",
                dev_idx,
                _safe_format_exc(cap_exc),
            )
            raise
        try:
            launch_fn(
                q,
                weights,
                slots,
                req_indices,
                lens,
                table,
                lut_pos,
                page_size,
                out,
                block_scores,
                compress_ratio=compress_ratio,
                write_block_scores=bool(write_block_scores),
                candidate_block_size=candidate_block_size,
                num_sms=num_sms,
            )
        except Exception as exc:
            _retract_device_on_runtime_failure(dev_idx)
            if (
                capturing
                or not _is_recoverable_eager_prelaunch_error(exc)
                or _safe_is_stream_capturing()
            ):
                logger.error(
                    "[W19-D1-INDEXER-V2] Non-recoverable grouped fault on dev=%d "
                    "(%s); retracted hooks and aborting without stock retry.",
                    dev_idx,
                    _safe_format_exc(exc),
                )
                raise
            logger.warning(
                "[W19-D1-INDEXER-V2] Recoverable eager grouped failure on dev=%d "
                "(%s); retracted dev state and falling back to #51 stock.",
                dev_idx,
                _safe_format_exc(exc),
            )
            return False

    if not _LOGGED_GROUPED_ACTIVATION:
        _LOGGED_GROUPED_ACTIVATION = True
        logger.info(
            "[W19-D1-INDEXER-V2] First active Grouped G1a launch on dev=%d "
            "(B=%d, L=%d, page_size=%d, ratio=%d, wbs=%s).",
            dev_idx,
            B,
            L,
            page_size,
            compress_ratio,
            bool(write_block_scores),
        )
    return True


def try_fp4_index_logits_candidates_v2(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    candidate_block_size: int,
    target_ctas: int = 4096,
) -> bool:
    """Attempt Candidate `C3@L8` dispatch with device-scoped capture & fault isolation."""
    global _LOGGED_CAND_ACTIVATION
    if not can_use_w19_d1_candidates_v2(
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

    B = int(q.shape[0])
    L = int(out.shape[1])
    if B == 0 or L == 0:
        return True

    dev_idx = _device_index_of(q.device)
    lut_pos = _LUT_POS_BY_DEV.get(dev_idx)
    launch_fn = _LAUNCH_CAND_FN
    if lut_pos is None or launch_fn is None:
        return False

    with _scoped_cuda_device(dev_idx):
        try:
            capturing = bool(torch.cuda.is_current_stream_capturing())
        except Exception as cap_exc:
            _retract_device_on_runtime_failure(dev_idx)
            logger.error(
                "[W19-D1-INDEXER-V2] Stream-capture query failed on dev=%d (%s); "
                "retracted hooks/state and aborting without stock retry.",
                dev_idx,
                _safe_format_exc(cap_exc),
            )
            raise
        try:
            launch_fn(
                q,
                weights,
                slots,
                req_indices,
                candidate_blocks,
                counts,
                table,
                lut_pos,
                page_size,
                out,
                compress_ratio=compress_ratio,
                candidate_block_size=candidate_block_size,
            )
        except Exception as exc:
            _retract_device_on_runtime_failure(dev_idx)
            if (
                capturing
                or not _is_recoverable_eager_prelaunch_error(exc)
                or _safe_is_stream_capturing()
            ):
                logger.error(
                    "[W19-D1-INDEXER-V2] Non-recoverable candidate fault on dev=%d "
                    "(%s); retracted hooks and aborting without stock retry.",
                    dev_idx,
                    _safe_format_exc(exc),
                )
                raise
            logger.warning(
                "[W19-D1-INDEXER-V2] Recoverable eager candidate failure on dev=%d "
                "(%s); retracted dev state and falling back to #51 stock.",
                dev_idx,
                _safe_format_exc(exc),
            )
            return False

    if not _LOGGED_CAND_ACTIVATION:
        _LOGGED_CAND_ACTIVATION = True
        logger.info(
            "[W19-D1-INDEXER-V2] First active Candidate C3@L8 launch on dev=%d "
            "(B=%d, L=%d, page_size=%d, ratio=%d).",
            dev_idx,
            B,
            L,
            page_size,
            compress_ratio,
        )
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


def _safe_parallel_attr(parallel: Any, attr: str) -> Any:
    if parallel is None:
        return _UNSET
    try:
        return getattr(parallel, attr)
    except (AttributeError, RuntimeError, ValueError):
        return _UNSET


def _configured_multi_rank_world(model: Any) -> int:
    try:
        parallel = get_parallel()
    except (RuntimeError, ValueError):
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


def _resolve_tp_group(model: Any, explicit_tp_group: Any = None) -> tuple[Any, int, int]:
    """Resolve TP communication group BEFORE discovery/parsing.

    Handles unwritten derived ``tp_group`` fields cleanly for confirmed
    singleton jobs while failing closed on multi-rank jobs.
    """
    if explicit_tp_group is not None:
        w = int(getattr(explicit_tp_group, "world_size", 1))
        r = int(getattr(explicit_tp_group, "rank_in_group", 0))
        return (explicit_tp_group if w > 1 else None, r, w)

    dist = getattr(torch, "distributed", None)
    dist_init = bool(dist is not None and dist.is_available() and dist.is_initialized())
    if dist_init:
        dist_world = int(dist.get_world_size())
        try:
            parallel = get_parallel()
        except (RuntimeError, ValueError):
            parallel = None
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
                    "W19 D1 Decode Indexer V2 startup consensus cannot skip "
                    f"tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return (None, tp_rank, 1)

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W19 D1 Decode Indexer V2 tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return (cand_group, tp_rank, cand_world)
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W19 D1 Decode Indexer V2 startup consensus got single-rank "
                f"tp_group under distributed world_size={dist_world}"
            )
        return (None, tp_rank, 1)

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        raise RuntimeError(
            "W19 D1 Decode Indexer V2 startup consensus cannot freeze as "
            f"singleton before torch.distributed is initialized "
            f"(configured world_size={configured_world})"
        )
    return (None, 0, 1)


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, bool, Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into Phase-1 raw-env exchange.

    Never swallows ``get_device_properties()`` / CUDA / role / subsystem errors
    into ``hw_ok=False, error=None``: all probe failures are captured via
    non-throwing ``_safe_format_exc`` into Gather #1 ``local_disc_err`` so OFF
    ranks converge cleanly and ON ranks abort symmetrically across all TP peers.
    """
    try:
        local_role = _resolve_live_role(model)
        local_indexer_on = bool(dsv41_sm90_on("indexer"))
        local_device = _resolve_model_cuda_device(model)
        local_hw_ok = is_verified_h200_sm90_device(local_device)
        local_det_ok = _startup_det_and_cp_ok()
        return (
            local_role,
            local_hw_ok,
            local_indexer_on,
            local_det_ok,
            local_device,
            None,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, False, None, _safe_format_exc(exc))


@torch.no_grad()
def _precompile_w19_d1_indexer_v2_staged(
    device: torch.device,
    *,
    _diag: Optional[dict[str, Any]] = None,
) -> Optional[
    tuple[
        int,
        int,
        torch.Tensor,
        set[tuple[Any, ...]],
        set[tuple[Any, ...]],
        Callable[..., Any],
        Callable[..., Any],
    ]
]:
    """Prewarm all Grouped `G1a` & Candidate `C3@L8` specializations WITHOUT publishing globals.

    Keeps EVERY transient tensor, slice/view, table, and launch output owner
    alive in ``kept_outputs`` until AFTER ``torch.cuda.synchronize(device)``
    completes inside ``_scoped_cuda_device(dev_idx)`` (even on partial-launch
    or OOM failure), preserving primary exception identity while recording any
    cleanup sync error into ``_diag["sync_err"]`` and ``add_note``.
    Reuses ``#51``'s shared 2 KiB ``_LUT_POS_CACHE`` (``0 B`` extra persistent HBM).
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "_precompile_w19_d1_indexer_v2_staged must be called outside torch.compile"
        )
    if not is_verified_h200_sm90_device(device):
        return None

    dev_idx = _device_index_of(device)
    props = torch.cuda.get_device_properties(dev_idx)
    num_sms = int(getattr(props, "multi_processor_count", _H200_SM_COUNT))

    with _scoped_cuda_device(dev_idx):
        if bool(torch.cuda.is_current_stream_capturing()):
            raise RuntimeError(
                "_precompile_w19_d1_indexer_v2_staged must be called outside CUDA graph capture"
            )

        from sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer_fp8_lut import (
            get_fp4_to_fp8_pos_lut,
        )
        from sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer_v2_gluon import (
            launch_w19_d1_cand_c3,
            launch_w19_d1_grouped_g1a,
        )

        lut_pos = get_fp4_to_fp8_pos_lut(device)
        if lut_pos is None:
            return None

        warmed_grouped: set[tuple[Any, ...]] = set()
        warmed_cand: set[tuple[Any, ...]] = set()

        kept_outputs: list[Any] = []
        q = None
        w = None
        slots = None
        req_i32_pad = None
        req_i64_pad = None
        lens_i64 = None
        blocks_i32 = None
        out = None
        bs_buf = None
        table = None
        req_view = None
        launch_ret = None

        primary_exc: Optional[BaseException] = None
        gpu_work_may_be_pending = False
        try:
            try:
                gpu_work_may_be_pending = True
                B_d = W19_D1_GROUP_SIZE  # 6
                L_d = 128
                k_blocks_d = 2
                num_blocks_d = L_d // W19_D1_CAND_CBS
                slots_w = L_d * 2

                q = torch.zeros(
                    (B_d, W19_D1_HEADS, W19_D1_INDEX_HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=device,
                )
                kept_outputs.append(q)
                w = torch.ones(
                    (B_d, W19_D1_HEADS), dtype=torch.bfloat16, device=device
                )
                kept_outputs.append(w)
                slots = torch.zeros((1, slots_w), dtype=torch.int32, device=device)
                kept_outputs.append(slots)
                req_i32_pad = torch.zeros((B_d + 1,), dtype=torch.int32, device=device)
                kept_outputs.append(req_i32_pad)
                req_i64_pad = torch.zeros((B_d + 1,), dtype=torch.int64, device=device)
                kept_outputs.append(req_i64_pad)
                lens_i64 = torch.full((B_d,), 64, dtype=torch.int64, device=device)
                kept_outputs.append(lens_i64)
                blocks_i32 = torch.zeros(
                    (B_d, k_blocks_d), dtype=torch.int32, device=device
                )
                kept_outputs.append(blocks_i32)
                out = torch.empty((B_d, L_d), dtype=torch.float32, device=device)
                kept_outputs.append(out)
                bs_buf = torch.empty(
                    (B_d, max(4, num_blocks_d)), dtype=torch.float32, device=device
                )
                kept_outputs.append(bs_buf)

                for ps in (64, 256):
                    table = torch.zeros((4, ps * 68), dtype=torch.uint8, device=device)
                    kept_outputs.append(table)
                    for req_pad in (req_i32_pad, req_i64_pad):
                        for req_off in (0, 1):
                            req_view = req_pad[req_off : req_off + B_d]
                            kept_outputs.append(req_view)
                            for ratio, write_bs, cbs_k in (
                                (1, True, 64),
                                (2, False, 1),
                                (1, False, 1),
                                (2, True, 64),
                            ):
                                launch_ret = launch_w19_d1_grouped_g1a(
                                    q,
                                    w,
                                    slots,
                                    req_view,
                                    lens_i64,
                                    table,
                                    lut_pos,
                                    ps,
                                    out,
                                    bs_buf if write_bs else None,
                                    compress_ratio=ratio,
                                    write_block_scores=write_bs,
                                    candidate_block_size=cbs_k,
                                    num_sms=num_sms,
                                )
                                if launch_ret is not None:
                                    kept_outputs.append(launch_ret)
                                if req_off == 1:
                                    warmed_grouped.add(
                                        (
                                            dev_idx,
                                            ps,
                                            ratio,
                                            write_bs,
                                            cbs_k,
                                            slots.dtype,
                                            req_pad.dtype,
                                            lens_i64.dtype,
                                        )
                                    )
                            for ratio in (1, 2):
                                launch_ret = launch_w19_d1_cand_c3(
                                    q,
                                    w,
                                    slots,
                                    req_view,
                                    blocks_i32,
                                    lens_i64,
                                    table,
                                    lut_pos,
                                    ps,
                                    out,
                                    compress_ratio=ratio,
                                    candidate_block_size=W19_D1_CAND_CBS,
                                )
                                if launch_ret is not None:
                                    kept_outputs.append(launch_ret)
                                if req_off == 1:
                                    warmed_cand.add(
                                        (
                                            dev_idx,
                                            ps,
                                            ratio,
                                            W19_D1_CAND_CBS,
                                            slots.dtype,
                                            req_pad.dtype,
                                            blocks_i32.dtype,
                                            lens_i64.dtype,
                                        )
                                    )
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                # Sync inside scoped device BEFORE releasing any kept_outputs owner.
                if gpu_work_may_be_pending:
                    try:
                        torch.cuda.synchronize(device)
                    except BaseException as sync_exc:
                        if _diag is not None:
                            _diag["sync_err"] = _safe_format_exc(sync_exc)
                            _diag["sync_exc"] = sync_exc
                        if primary_exc is None:
                            raise
                        _safe_add_note(
                            primary_exc,
                            f"W19 D1 Indexer V2 cleanup synchronize(cuda:{dev_idx}) also failed",
                            sync_exc,
                        )
        finally:
            kept_outputs.clear()
            del (
                q,
                w,
                slots,
                req_i32_pad,
                req_i64_pad,
                lens_i64,
                blocks_i32,
                out,
                bs_buf,
                table,
                req_view,
                launch_ret,
            )

    return (
        dev_idx,
        num_sms,
        lut_pos,
        warmed_grouped,
        warmed_cand,
        launch_w19_d1_grouped_g1a,
        launch_w19_d1_cand_c3,
    )


def coordinate_and_precompile_w19_d1_indexer_v2(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Two-phase startup TP CPU-group consensus and precompilation for D1 Indexer V2.

    1. Idempotent once frozen (runs at most ONCE per worker; 0 per-step Gloo).
    2. Pre-distributed unset env returns ``False`` without raising or freezing.
    3. Resolves TP communication group FIRST, then performs exception-safe local
       discovery and Phase-1 raw-env ``all_gather_object`` BEFORE strict boolean
       parsing. When OFF, returns ``False`` immediately (0 Triton/Gluon imports,
       0 warmup, 0 HBM).
    4. On agreed ON + homogeneous verified ``NVIDIA H200`` (132-SM SM90) Decode
       ranks, stages local prewarm + sync-before-free, then runs Phase-2
       mandatory outcome ``all_gather_object`` BEFORE publishing hooks.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LAUNCH_GROUPED_FN, _LAUNCH_CAND_FN

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    raw_env = os.environ.get(H200_D1_INDEXER_V2_ENV)

    # Pre-distributed unset env returns False cleanly without freezing or raising.
    if _tp_group is None:
        dist = getattr(torch, "distributed", None)
        dist_init = bool(
            dist is not None and dist.is_available() and dist.is_initialized()
        )
        if not dist_init and raw_env is None:
            return False

    try:
        tp_group, tp_rank, expected_world = _resolve_tp_group(model, _tp_group)
    except Exception:
        reset_w19_d1_indexer_v2_state()
        raise

    (
        local_role,
        local_hw_ok,
        local_indexer_on,
        local_det_ok,
        local_device,
        local_disc_err,
    ) = _probe_local_eligibility(model)
    local_payload = (
        raw_env,
        local_role,
        local_hw_ok,
        local_indexer_on,
        local_det_ok,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w19_d1_indexer_v2_state()
        raise RuntimeError(
            f"W19 D1 Decode Indexer V2 consensus gathered {len(gathered)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    det_flags: list[bool] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            raw_val, role_val, hw_val, idx_val, det_val, derr_val = item
            parsed_flags.append(
                parse_w19_d1_indexer_v2_env(
                    f"{H200_D1_INDEXER_V2_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            det_flags.append(bool(det_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w19_d1_indexer_v2_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w19_d1_indexer_v2_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_D1_INDEXER_V2_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_consumer_hooks(None)
        return False

    if disc_errs:
        reset_w19_d1_indexer_v2_state()
        err_summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W19 D1 Decode Indexer V2 local discovery failed with "
            f"{H200_D1_INDEXER_V2_ENV}=1: {err_summary}"
        )

    if len(set(roles)) != 1:
        reset_w19_d1_indexer_v2_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_D1_INDEXER_V2_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "decode":
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_consumer_hooks(None)
        if tp_rank == 0:
            logger.info(
                "[W19-D1-INDEXER-V2] %s=1 disabled on role=%s "
                "(strictly decode-only; prefill/mix/encoder forbidden).",
                H200_D1_INDEXER_V2_ENV,
                agreed_role,
            )
        return False

    if (
        not all(idx_flags)
        or not all(hw_flags)
        or not all(det_flags)
        or local_device is None
    ):
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_consumer_hooks(None)
        if tp_rank == 0:
            logger.info(
                "[W19-D1-INDEXER-V2] %s=1 disabled (requires homogeneous verified "
                "NVIDIA H200 132-SM SM90 decode devices with indexer on & non-CP/non-det).",
                H200_D1_INDEXER_V2_ENV,
            )
        return False

    # Phase 2: staged local prewarm + mandatory outcome barrier BEFORE hook publication.
    local_exc: Optional[BaseException] = None
    local_warm_ok = False
    local_fatal = False
    local_warm_err = ""
    prewarm_diag: dict[str, Any] = {"sync_err": None, "sync_exc": None}
    staged: Optional[
        tuple[
            int,
            int,
            torch.Tensor,
            set[tuple[Any, ...]],
            set[tuple[Any, ...]],
            Callable[..., Any],
            Callable[..., Any],
        ]
    ] = None
    try:
        staged = _precompile_w19_d1_indexer_v2_staged(
            local_device, _diag=prewarm_diag
        )
        local_warm_ok = staged is not None
        if not local_warm_ok:
            local_warm_err = "ineligible hardware or missing LUT during staged prewarm"
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        local_exc = exc
        local_warm_ok = False
        sync_err = prewarm_diag.get("sync_err")
        sync_exc_obj = prewarm_diag.get("sync_exc")
        primary_diag = _safe_format_exc(exc)
        if sync_err is not None:
            # Cleanup synchronize() failure is ALWAYS fatal independently of primary exc.
            # Compare by exception object identity (never formatted text equality) so two
            # distinct exceptions with identical formatted strings preserve BOTH diagnostics!
            local_fatal = True
            if sync_exc_obj is exc:
                local_warm_err = f"cleanup synchronize failed: {sync_err}"
            else:
                local_warm_err = (
                    f"{primary_diag}; cleanup synchronize failed: {sync_err}"
                )
        else:
            local_fatal = not _is_recoverable_eager_prelaunch_error(exc)
            local_warm_err = primary_diag
    finally:
        prewarm_diag["sync_exc"] = None

    # Belt-and-suspenders: if cleanup synchronize() somehow recorded an error
    # even without an active exception, force local_fatal = True.
    if prewarm_diag.get("sync_err") is not None and not local_fatal:
        local_fatal = True
        local_warm_ok = False
        local_warm_err = f"cleanup synchronize failed: {prewarm_diag['sync_err']}"

    local_outcome = (local_warm_ok, local_fatal, local_warm_err)

    try:
        outcomes = (
            tp_group.all_gather_object(local_outcome)
            if tp_group is not None
            else [local_outcome]
        )
    except BaseException as barrier_exc:
        reset_w19_d1_indexer_v2_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W19 D1 Indexer V2 startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(outcomes) != expected_world:
        reset_w19_d1_indexer_v2_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W19 D1 Decode Indexer V2 outcome barrier gathered {len(outcomes)} "
            f"outcomes, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in outcomes):
        reset_w19_d1_indexer_v2_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, msg)
            for r, (ok, fatal, msg) in enumerate(outcomes)
            if fatal or not ok
        ]
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in errs)
        raise RuntimeError(
            "W19 D1 Decode Indexer V2 startup aborted due to non-recoverable "
            f"fault during warmup: {summary}"
        )

    if not all(bool(ok) for ok, _, _ in outcomes) or staged is None:
        # Clean recoverable prewarm OOM/skip with successful sync: roll back
        # symmetrically on all ranks and fall back to frozen #51 stock.
        reset_w19_d1_indexer_v2_state()
        if tp_rank == 0:
            failed = [
                (r, msg) for r, (ok, _, msg) in enumerate(outcomes) if not ok
            ]
            logger.warning(
                "[W19-D1-INDEXER-V2] %s=1 warmup rolled back symmetrically on "
                "all %d rank(s) (%r); falling back to #51 stock.",
                H200_D1_INDEXER_V2_ENV,
                expected_world,
                failed,
            )
        return False

    (
        dev_idx,
        num_sms,
        lut_pos,
        warmed_grouped,
        warmed_cand,
        launch_grouped_fn,
        launch_cand_fn,
    ) = staged
    _NUM_SMS_BY_DEV[dev_idx] = num_sms
    _LUT_POS_BY_DEV[dev_idx] = lut_pos
    _WARMED_GROUPED_SPECS.update(warmed_grouped)
    _WARMED_CAND_SPECS.update(warmed_cand)
    _LAUNCH_GROUPED_FN = launch_grouped_fn
    _LAUNCH_CAND_FN = launch_cand_fn
    _WARMED_DEVICES.add(dev_idx)
    _AUTHORIZED_DEVICES.clear()
    _AUTHORIZED_DEVICES.add(dev_idx)
    _FROZEN_ROLE = "decode"
    _FROZEN_ENABLED = True
    _publish_consumer_hooks(
        (try_fp4_index_logits_grouped_v2, try_fp4_index_logits_candidates_v2)
    )
    if tp_rank == 0:
        logger.info(
            "[W19-D1-INDEXER-V2] Enabled G1a (Grouped) + C3@L8 (Candidate) on "
            "dev=%d (num_sms=%d, page_sizes=(64,256), 0 B extra persistent HBM).",
            dev_idx,
            num_sms,
        )
    return True
