"""Opt-in Wave 22 H200 SM90 Prefill-only lossless BF16 Top-K 13-bit radix upgrade.

Upgrades active Wave 7.2 native BF16 ragged Top-K (``topk_transform_ragged_v2_bf16``,
``scores.shape[1] >= BF16_TOPK_MIN_SEQ_LEN == 131,072``) from 14-bit radix
histogram (64 KiB dynamic SMEM) to 13-bit radix histogram (32 KiB SMEM, higher
SM occupancy) strictly on verified raw ``"NVIDIA H200"`` 132-SM SM90 Prefill
workers, reusing the existing compiled ``topk_v2_bf16_v6`` kernel with ZERO
C++/CUDA changes and ZERO D1 decode impact.

Numeric semantics:
  - Mathematically identical exact Top-K output (``exact_topk_parity=True`` vs
    14-bit radix under identical IEEE-754 canonical BF16 ordering, NaN-to-(-1)
    underfill contract, and ``det_ties=True`` lowest-index tie breaking).
  - Independent target-hardware verification is required before rollout;
    Batch 21b single-GPU metrics (``s4h_118k`` 0.9057 -> 0.8513 ms / +6.01% med,
    ``s5_1m`` 0.6691 -> 0.6197 ms / +7.39% med, both ``sep=True`` and
    ``exact_topk_parity=True``) are historical design reference only.

Design invariants:
  1. Single opt-in switch ``SGLANG_OPT_H200_P_TOPK_BF16_13`` (default ``False``,
     strict fail-fast boolean, 0 sub-switches). When OFF (unset or ``0``):
     skips all local hardware/role/subsystem discovery probes (retaining only a
     single startup raw-flag consensus gather when TP > 1), installs no hot-path
     hook (leaving a single ``None`` pointer check on ``>= 128K`` BF16 Top-K
     dispatch), performs 0 JIT load, allocates 0 HBM, and has 0 D1 decode impact.
  2. Strict hardware, role, and prerequisite gating:
     - Prefill-only: requires BOTH static ``dsv41_sm90_role() == "prefill"``
       AND readable live ``get_disagg().disaggregation_mode == "prefill"``
       (fails closed when ``get_disagg()`` raises or static role is empty;
       vetoes decode, mix, and ``encoder_only`` on runtime context, model, or
       config; live ``role_switch`` away from prefill or unreadable live context
       instantly reverts to stock ``hist_bits``).
     - Exact raw unstripped ``props.name == "NVIDIA H200"`` with 132 SMs and
       SM 9.0 CUDA (rejects whitespace variants, NVL, H100, H20-3e, SM100, HIP).
     - Requires active ``SGLANG_OPT_H200_INDEXER_BF16_TOPK_MODE`` != ``"off"``
       and active ``dsv41_sm90_on("indexer")`` across all participating ranks;
       otherwise disables symmetrically across all ranks with 0 hook and 0 JIT.
  3. Non-throwing exception packaging, full-state revocation & two-phase consensus:
     - Resolves TP CPU group FIRST (singleton-safe for unwritten derived fields,
       fail-closed for multi-rank jobs; pre-dist unset env returns ``False``
       without freezing or crashing).
     - Packages local discovery and warmup failures via never-throwing bounded
       ``_safe_format_exc`` / ``_safe_add_note`` (immune to
       ``RuntimeError(10**5000)`` or broken ``__str__``/``__name__``).
     - Any runtime exception raised by the process-global dispatch hook on ANY
       device revokes ALL authorization/warmup sets, clears ``_FROZEN_ENABLED``
       and the hook (so even module reload cannot republish it), and re-raises
       without retry.
     - Phase 2 runs a tiny sync-before-free staged prewarm (``1 x 4096`` BF16,
       ``topk=2048``, ``det_ties=True``, ``hist_bits=13``, ``~16 KiB`` /
       ``16,392 bytes`` transient HBM before allocator rounding -> ``0 B``
       persistent) inside ``_scoped_cuda_device(dev_idx)``, refuses
       ``torch.compile`` and CUDA graph capture before allocation, treats any
       cleanup sync failure as independently fatal, and exchanges outcomes
       across all TP ranks before publishing or symmetrically rolling back.
  4. Fatal-first cycle-safe exception classification:
     - Traverses ``exc``, ``__cause__``, ``__context__``, and
       ``BaseExceptionGroup.exceptions`` (cycle-safe, max 16 nodes) on full
       untruncated messages (fail-closed above 64 KiB or on unreadable metadata).
     - Validates every ``CUDA error: ...`` occurrence independently and applies
       all fatal CUDA and programming/runtime-bug markers strictly BEFORE any
       recoverable exception type checks (including ``OSError``/``MemoryError``).
     - Any async/sticky CUDA fault, mixed CUDA error, programming bug, or
       non-allowlisted error aborts symmetrically across all TP ranks.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import re
import sys
from typing import Any, Iterator, Optional

import torch

from sglang.kernels.ops.attention.dsv4.topk import (
    _BF16_TOPK_MODE_ENV,
    parse_bf16_topk_mode,
    topk_transform_ragged_v2_bf16,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_TOPK_BF16_13_ENV = "SGLANG_OPT_H200_P_TOPK_BF16_13"

W22_H200_EXACT_DEVICE_NAME = "NVIDIA H200"
W22_H200_SM_COUNT = 132
W22_TOPK_BF16_HIST_BITS = 13
W22_TOPK_PREWARM_WIDTH = 4096
W22_TOPK_PREWARM_K = 2048

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))
_UNSET = object()
_W22_MAX_EXC_DIAG_CHARS = 512
_W22_MAX_CLASSIFY_MSG_CHARS = 65536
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
# another `cuda error:` (comma/semicolon/pipe/whitespace separated) or newline/EOF.
_CUDA_COLON_SEGMENT_RE = re.compile(
    r"cuda error\s*:\s*(.*?)(?=(?:\s*[,;|]\s*cuda error\s*:|\s*cuda error\s*:|\s*\n|$))"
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
_LOGGED_ACTIVATION: bool = False


def _safe_format_exc(
    exc: BaseException, *, max_chars: int = _W22_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded exception diagnostic with literal fallback."""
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


def _safe_untruncated_lower_msg(exc: BaseException) -> Optional[str]:
    """Return full lowercase exception text or ``None`` if unreadable / > 64 KiB."""
    try:
        raw = str(exc)
        if not isinstance(raw, str):
            return None
        s = str.__str__(raw)
        if len(s) > _W22_MAX_CLASSIFY_MSG_CHARS:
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


def _is_recoverable_topk_bf16_13_prelaunch_error(exc: BaseException) -> bool:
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


def parse_w22_p_topk_bf16_13_env(env_name: str, raw: Optional[str]) -> bool:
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


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if callable(is_compiling):
        try:
            return bool(is_compiling())
        except Exception:
            return False
    return False


def _device_index_of(device: torch.device) -> int:
    idx = getattr(device, "index", None)
    if idx is not None:
        return int(idx)
    return int(torch.cuda.current_device())


@contextmanager
def _scoped_cuda_device(dev_idx: int) -> Iterator[None]:
    """Bind current CUDA device to ``dev_idx`` without touching stream state."""
    prev_idx = int(torch.cuda.current_device())
    if prev_idx == dev_idx:
        yield
        return
    torch.cuda.set_device(dev_idx)
    try:
        yield
    finally:
        torch.cuda.set_device(prev_idx)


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


def _live_is_prefill_mode() -> bool:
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
    rather than silent hardware mismatches.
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


def _publish_w22_topk_bf16_13_hook(active: bool) -> None:
    """Atomically publish or retract the 13-bit hist_bits hook into ``topk.py``."""
    hook = resolve_w22_p_topk_bf16_13_hist_bits if active else None
    topk_mod = sys.modules.get("sglang.kernels.ops.attention.dsv4.topk")
    if topk_mod is not None:
        setter = getattr(topk_mod, "_set_w22_topk_bf16_13_hist_bits_hook", None)
        if callable(setter):
            setter(hook)


def reset_w22_p_topk_bf16_13_state() -> None:
    """Clear frozen consensus, authorization, warmup, and hot-path hook."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _LOGGED_ACTIVATION = False
    _publish_w22_topk_bf16_13_hook(False)


def _retract_all_on_runtime_failure() -> None:
    """Unconditionally revoke all global Top-K BF16-13 state on any hook fault."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _FROZEN_ENABLED = False
    _FROZEN_ROLE = None
    _LOGGED_ACTIVATION = False
    _publish_w22_topk_bf16_13_hook(False)


def _retract_device_on_runtime_failure(dev_idx: Optional[int] = None) -> None:
    """Revoke all process-global Top-K BF16-13 state on runtime hook failure."""
    del dev_idx
    _retract_all_on_runtime_failure()


def w22_p_topk_bf16_13_hooks_installed() -> bool:
    """True iff startup consensus approved BF16-13 Top-K and prewarmed >= 1 device."""
    return (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and bool(_AUTHORIZED_DEVICES)
        and bool(_WARMED_DEVICES)
    )


def w22_p_topk_bf16_13_enabled(device: Optional[torch.device] = None) -> bool:
    """True iff BF16-13 Top-K is approved, live role is prefill, and ``device`` is authorized."""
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


def resolve_w22_p_topk_bf16_13_hist_bits(
    device: Optional[torch.device],
) -> Optional[int]:
    """Hot-path hook for ``topk.py``: returns ``13`` iff active on ``device``, else ``None``."""
    global _LOGGED_ACTIVATION
    if not w22_p_topk_bf16_13_enabled(device):
        return None
    if not _LOGGED_ACTIVATION:
        _LOGGED_ACTIVATION = True
        dev_str = str(device) if device is not None else "unknown"
        logger.info(
            "[W22-P-TOPK-BF16-13] First active dispatch on %s "
            "(hist_bits=13, 32 KiB SMEM radix, exact_topk_parity=True).",
            dev_str,
        )
    return W22_TOPK_BF16_HIST_BITS


@torch.no_grad()
def _prewarm_w22_p_topk_bf16_13_staged(
    device: torch.device,
    *,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> bool:
    """Run tiny sync-before-free BF16-13 Top-K prewarm WITHOUT publishing globals.

    Exercises the exact production ``det_ties=True``, ``hist_bits=13``,
    ``seq_len=4096 > topk=2048`` radix-13 path using ``~16 KiB`` (``16,392 bytes``
    before allocator rounding -> ``0 B`` persistent HBM). Refuses
    ``torch.compile`` and CUDA graph capture before allocation, keeps all
    transient tensors alive until ``torch.cuda.synchronize(device)`` finishes
    inside ``_scoped_cuda_device(dev_idx)``, and records any cleanup sync failure
    into ``_sync_errors_out`` so callers treat it as independently fatal.
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "_prewarm_w22_p_topk_bf16_13_staged must be called outside torch.compile"
        )
    if not _query_is_verified_h200_sm90_device(device):
        return False
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "_prewarm_w22_p_topk_bf16_13_staged must be called outside CUDA graph capture"
            )

        scores = None
        seq_lens = None
        out_offsets = None
        out_indices = None
        kept_views: list[torch.Tensor] = []
        primary_exc: Optional[BaseException] = None
        gpu_work_may_be_pending = False
        try:
            try:
                gpu_work_may_be_pending = True
                scores = torch.zeros(
                    (1, W22_TOPK_PREWARM_WIDTH),
                    device=device,
                    dtype=torch.bfloat16,
                )
                seq_lens = torch.full(
                    (1,), W22_TOPK_PREWARM_WIDTH, device=device, dtype=torch.int32
                )
                out_offsets = torch.zeros((1,), device=device, dtype=torch.int32)
                out_indices = torch.empty(
                    (1, W22_TOPK_PREWARM_K), device=device, dtype=torch.int32
                )
                kept_views.extend((scores, seq_lens, out_offsets, out_indices))
                topk_transform_ragged_v2_bf16(
                    scores,
                    seq_lens,
                    out_offsets=out_offsets,
                    out_indices=out_indices,
                    row_starts=None,
                    det_ties=True,
                    hist_bits=W22_TOPK_BF16_HIST_BITS,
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
                            f"W22 Top-K BF16-13 cleanup synchronize(cuda:{dev_idx}) also failed",
                            sync_exc,
                        )
        finally:
            kept_views.clear()
            del kept_views, out_indices, out_offsets, seq_lens, scores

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
    """Resolve TP CPU communication group BEFORE any local discovery probes."""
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
                    "W22 P Top-K BF16-13 startup consensus requires initialized "
                    f"parallel tp_group when distributed world_size={dist_world} > 1"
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
                    "W22 P Top-K BF16-13 startup consensus cannot skip "
                    f"tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return None, tp_rank, 1, False

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W22 P Top-K BF16-13 tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return cand_group, tp_rank, cand_world, False
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W22 P Top-K BF16-13 startup consensus got single-rank "
                f"tp_group under distributed world_size={dist_world}"
            )
        return None, tp_rank, 1, False

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        if raw_env is None:
            return None, 0, 1, True
        raise RuntimeError(
            "W22 P Top-K BF16-13 startup consensus cannot freeze as singleton "
            f"before torch.distributed is initialized "
            f"(configured world_size={configured_world})"
        )
    return None, 0, 1, False


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, str, Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into Phase-1 raw-env exchange."""
    try:
        local_role = _resolve_live_role(model)
        local_dev = _resolve_model_cuda_device(model)
        local_hw_ok = _query_is_verified_h200_sm90_device(local_dev)
        local_idx_on = bool(dsv41_sm90_on("indexer"))
        local_bf16_mode = parse_bf16_topk_mode(os.environ.get(_BF16_TOPK_MODE_ENV))
        return (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_bf16_mode,
            local_dev,
            None,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, "off", None, _safe_format_exc(exc))


def coordinate_and_precompile_w22_p_topk_bf16_13(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Two-phase startup fail-closed TP CPU-group consensus & staged prewarm."""
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_TOPK_BF16_13_ENV)
    try:
        tp_group, tp_rank, expected_world, early_predist_off = _resolve_tp_group(
            model, _tp_group, raw_env=local_raw
        )
    except Exception:
        reset_w22_p_topk_bf16_13_state()
        raise

    if early_predist_off:
        return False

    if tp_group is None and local_raw is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        return False

    # Skip local hardware/role/subsystem discovery probes whenever the local
    # switch is OFF (or unparseable) while still participating in Gather #1 so
    # multi-rank flag consensus remains symmetric and deadlock-free.
    try:
        local_flag_hint: Optional[bool] = parse_w22_p_topk_bf16_13_env(
            H200_P_TOPK_BF16_13_ENV, local_raw
        )
    except ValueError:
        local_flag_hint = None

    if local_flag_hint is True:
        (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_bf16_mode,
            local_dev,
            local_disc_err,
        ) = _probe_local_eligibility(model)
    else:
        local_role = ""
        local_hw_ok = False
        local_idx_on = False
        local_bf16_mode = "off"
        local_dev = None
        local_disc_err = None

    local_payload = (
        local_raw,
        local_role,
        local_hw_ok,
        local_idx_on,
        local_bf16_mode,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w22_p_topk_bf16_13_state()
        raise RuntimeError(
            f"W22 P Top-K BF16-13 consensus gathered {len(gathered)} payloads, "
            f"expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    bf16_modes: list[str] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            raw_val, role_val, hw_val, idx_val, mode_val, derr_val = item
            parsed_flags.append(
                parse_w22_p_topk_bf16_13_env(
                    f"{H200_P_TOPK_BF16_13_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            bf16_modes.append(str(mode_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w22_p_topk_bf16_13_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w22_p_topk_bf16_13_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_TOPK_BF16_13_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        return False

    if disc_errs:
        reset_w22_p_topk_bf16_13_state()
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W22 P Top-K BF16-13 local discovery failed with "
            f"{H200_P_TOPK_BF16_13_ENV}=1: {summary}"
        )

    if len(set(roles)) != 1:
        reset_w22_p_topk_bf16_13_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_TOPK_BF16_13_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-TOPK-BF16-13] %s=1 disabled on role=%s "
                "(strictly prefill-only; decode/mix/encoder forbidden).",
                H200_P_TOPK_BF16_13_ENV,
                agreed_role,
            )
        return False

    if not all(idx_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-TOPK-BF16-13] %s=1 disabled: dsv41_sm90 'indexer' "
                "subsystem is not active across all ranks (%r).",
                H200_P_TOPK_BF16_13_ENV,
                idx_flags,
            )
        return False

    if not all(m != "off" for m in bf16_modes):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        if tp_rank == 0:
            logger.warning(
                "[W22-P-TOPK-BF16-13] %s=1 requires active %s != 'off' across "
                "all %d rank(s) (%r); disabled symmetrically (0 JIT, 0 HBM).",
                H200_P_TOPK_BF16_13_ENV,
                _BF16_TOPK_MODE_ENV,
                expected_world,
                bf16_modes,
            )
        return False

    if not all(hw_flags) or local_dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_topk_bf16_13_hook(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-TOPK-BF16-13] %s=1 disabled: requires homogeneous "
                "exact raw 'NVIDIA H200' 132-SM SM90 CUDA devices across all ranks (%r).",
                H200_P_TOPK_BF16_13_ENV,
                hw_flags,
            )
        return False

    # Phase 2: sync-before-free staged prewarm + mandatory outcome barrier.
    dev_idx: Optional[int] = None
    local_warm_ok = False
    local_fatal = False
    local_warm_err = ""
    local_exc: Optional[BaseException] = None
    cleanup_sync_errs: list[BaseException] = []
    try:
        dev_idx = _device_index_of(local_dev)
        local_warm_ok = _prewarm_w22_p_topk_bf16_13_staged(
            local_dev, _sync_errors_out=cleanup_sync_errs
        )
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
            local_fatal = not _is_recoverable_topk_bf16_13_prelaunch_error(exc)
            local_warm_err = _safe_format_exc(exc)

    warm_payload = (local_warm_ok, local_fatal, local_warm_err)
    try:
        warm_statuses = (
            tp_group.all_gather_object(warm_payload)
            if tp_group is not None
            else [warm_payload]
        )
    except BaseException as barrier_exc:
        reset_w22_p_topk_bf16_13_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W22 Top-K BF16-13 startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(warm_statuses) != expected_world:
        reset_w22_p_topk_bf16_13_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W22 P Top-K BF16-13 warmup consensus gathered {len(warm_statuses)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in warm_statuses):
        reset_w22_p_topk_bf16_13_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, err)
            for r, (ok, fatal, err) in enumerate(warm_statuses)
            if fatal or not ok
        ]
        raise RuntimeError(
            "W22 P Top-K BF16-13 aborted due to non-recoverable fault during "
            f"startup warmup: {errs!r}"
        )

    if not all(bool(ok) for ok, _, _ in warm_statuses):
        reset_w22_p_topk_bf16_13_state()
        if tp_rank == 0:
            failed = [
                (r, err)
                for r, (ok, _, err) in enumerate(warm_statuses)
                if not ok
            ]
            logger.warning(
                "[W22-P-TOPK-BF16-13] Startup warmup failed on >=1 rank (%r); "
                "rolled back symmetrically on all %d rank(s) -> staying on "
                "stock active_bf16_topk_hist_bits().",
                failed,
                expected_world,
            )
        return False

    assert dev_idx is not None
    _WARMED_DEVICES.clear()
    _WARMED_DEVICES.add(dev_idx)
    _AUTHORIZED_DEVICES.clear()
    _AUTHORIZED_DEVICES.add(dev_idx)
    _FROZEN_ROLE = agreed_role
    _FROZEN_ENABLED = True
    _publish_w22_topk_bf16_13_hook(True)
    if tp_rank == 0:
        logger.info(
            "[W22-P-TOPK-BF16-13] Approved & prewarmed lossless BF16-13 Top-K "
            "(hist_bits=13, 32 KiB SMEM) on %s (dev_idx=%d, world_size=%d, "
            "prefill-only, exact_topk_parity=True).",
            local_dev,
            dev_idx,
            expected_world,
        )
    return True
