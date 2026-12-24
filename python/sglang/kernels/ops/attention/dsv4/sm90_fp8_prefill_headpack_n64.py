"""Opt-in Wave 20 H200 SM90 Prefill-only HEAD 3L Indexer HeadPack N=64 (`b3_hp_n64_w16_bk256_sb_co`).

Stacks cleanly on top of Wave 19 ``SGLANG_OPT_H200_P_INDEXER_K128`` (``W19 v2``),
upgrading the ``HEAD 3L`` ``Sm90FullTopKIndexer`` scorer from narrow ``N=32``
(1 head / WGMMA) to ``PACK_H=2`` ``N=64`` (2 consecutive heads / ``m64n64k32``
WGMMA, single-buffered, coalesced ``STG.E.128`` BF16 store / direct FP32 store,
unconditional ``-inf`` invisible-tile fill).

Numeric semantics:
  - Bitwise identical to Wave 19 ``k128_rs_fp32`` (sequential ``h = 0..31`` FP32
    ReLU + FP32 FMA accumulation before final output rounding).
  - NOT bitwise identical to stock ``sm90_fp8_prefill_keys_major`` / tiled
    (which round per-head dot and weighted product to BF16).
  - Requires independent target-hardware compilation, resource, accuracy, and
    top-k recall acceptance before rollout; Batch 20a single-GPU metrics
    (128 regs, 0 spills, 217/201 KiB SMEM, up to 1,118.6 TFLOPS) are historical
    design reference only.

Design invariants:
  1. Single opt-in switch ``SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64`` (default
     ``False``, strict fail-fast boolean, 0 sub-switches). When OFF (unset or
     ``0``): 100% identical runtime path to ``W19 v2`` (0 HeadPack Gluon import,
     0 HeadPack prewarm, 0 extra persistent HBM, 0 hot-path ``os.getenv``).
  2. Strict hardware & role gating:
     - Prefill-only (``role == "prefill"`` + live ``disaggregation_mode == "prefill"``;
       vetoes decode, mix, and ``encoder_only`` on runtime context, model, or config).
     - Exact raw unstripped ``props.name == "NVIDIA H200"`` with 132 SMs and
       SM 9.0 CUDA (rejects trailing/leading whitespace like ``"NVIDIA H200 "``,
       ``"NVIDIA H200 NVL"``, ``"NVIDIA H2000"``, H100, H20-3e, SM100, and HIP).
     - Requires active & authorized ``SGLANG_OPT_H200_P_INDEXER_K128=1`` on all
       participating ranks (``K128=0, HEADPACK_N64=1`` disables symmetrically
       across all ranks with 0 HeadPack Gluon import and 0 extra HBM).
  3. Non-throwing exception packaging & two-phase startup consensus:
     - Resolves TP CPU group FIRST (singleton-safe for unwritten derived fields
       via ``_safe_parallel_attr``, fail-closed for multi-rank jobs; pre-dist
       unset env returns ``False`` without freezing or crashing).
     - Packages local discovery errors and warmup errors through never-throwing
       bounded ``_safe_format_exc`` / ``_safe_add_note`` (immune to
       ``RuntimeError(10**5000)`` digit limits or broken ``__str__``/``__name__``)
       so neither startup barrier can ever hang peers.
     - Phase 2 staged prewarm runs inside ``_scoped_cuda_device(dev_idx)``,
       refuses ``torch.compile`` and CUDA graph capture before allocation, and
       ALWAYS calls ``torch.cuda.synchronize(device)`` BEFORE freeing transient
       buffers (even on partial-launch / OOM failures), then exchanges outcomes
       across all TP ranks before committing or symmetrically rolling back.
  4. Runtime fault isolation & zero-duplication inheritance from ``W19 v2``:
     - Inherits ``sm90_fp8_prefill_k128`` single-slab ``<= 1024 MiB`` lifetime,
       bounded consumer windows, cross-device capture allocation, full padded
       ``rows * stride(0)`` backing & tail anti-aliasing, and release-before-grow
       shared ``prefix_buf``.
     - Outside capture, recoverable eager pre-launch failure retracts W20 hooks
       and returns ``False`` so ``sm90_fp8_prefill_k128`` falls back cleanly to
       ``W19 k128_rs_fp32`` (and then stock ``keys_major``) reusing valid ``out``.
       Sticky async CUDA faults, capture-time failures, and internal bugs
       retract hooks and re-raise immediately without retrying.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Callable, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128 import (
    W19_BLOCK_R,
    W19_DIM,
    W19_HEADS,
    W19_MIN_SCORES,
    _NON_RECOVERABLE_PROGRAMMING_EXC_TYPES,
    _acquire_prefix_buf,
    _device_index_of,
    _has_padded_output_backing,
    _is_cuda_async_or_capture_fault,
    _is_torch_compiling,
    _live_is_prefill_mode,
    _padded_output_byte_span,
    _safe_is_recoverable_eager_prelaunch_error,
    _scoped_cuda_device,
    _spans_overlap,
    _storage_byte_span,
    w19_p_indexer_k128_enabled,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_INDEXER_HEADPACK_N64_ENV = "SGLANG_OPT_H200_P_INDEXER_HEADPACK_N64"

W20_H200_EXACT_DEVICE_NAME = "NVIDIA H200"
W20_H200_SM_COUNT = 132
W20_BLOCK_R = W19_BLOCK_R  # 32
W20_BLOCK_K = 256
W20_HEADS = W19_HEADS  # 32
W20_DIM = W19_DIM  # 128

# Complete Triton 3.8 TensorDescriptor + OUT_L + lens_ptr alignment startup
# prewarm matrix (0 online cubin compilation on S1 / S4 / S4H / S5 1M):
#   - multi-row: rows in (64 [div16], 33 [non-div16]) x offset in (0, 1) -> 20 specs
#     covering full chunks (480/512/1216/6144), non-16-divisible tails (33/65/1220),
#     and both 16B / 8B ``lens_ptr`` alignment.
#   - single-row: rows = 1 (``equal_to_1`` TensorDescriptor specialization, e.g.
#     1-token cached-prefix S4H/S1 request) x offset = 0 -> +5 specs (25 total).
#   - (width, out_width) covers ALL 4 (rows_div16, width_div16) TensorDescriptor
#     quadrants x BF16 coalesced (OUT_L div16: 131072/131360/262144/524288/991232)
#     and FP32 direct (OUT_L div16: 98304 & non-div16: 65676).
#   - Peak transient warmup HBM ~0.52 MiB (~535,188 bytes before allocator
#     rounding; strict sync-before-free -> 0 B persistent).
W20_HEADPACK_PREWARM_ROWS: tuple[int, int] = (W20_BLOCK_R * 2, W20_BLOCK_R + 1)  # (64, 33)
W20_HEADPACK_PREWARM_ROW_SPECS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (W20_BLOCK_R * 2, (0, 1)),  # rows=64 (div16, >1)
    (W20_BLOCK_R + 1, (0, 1)),  # rows=33 (non-div16, >1)
    (1, (0,)),  # rows=1 (equal_to_1 single-token cached prefill)
)
W20_HEADPACK_PREWARM_WIDTH_SPECS: tuple[tuple[str, int, int], ...] = (
    ("bfloat16", W20_BLOCK_K * 2, W20_BLOCK_K * 2),  # (512, 512): BF16 width div16, OUT_L div16
    ("bfloat16", W20_BLOCK_K * 2 + 1, ((W20_BLOCK_K * 2 + 1 + 15) // 16) * 16),  # (513, 528): BF16 width non-div16, OUT_L div16
    ("float32", W20_BLOCK_K * 2, W20_BLOCK_K * 2),  # (512, 512): FP32 width div16, OUT_L div16
    ("float32", W20_BLOCK_K * 2 + 1, ((W20_BLOCK_K * 2 + 1 + 15) // 16) * 16),  # (513, 528): FP32 width non-div16, OUT_L div16
    ("float32", W20_BLOCK_K * 2 + 1, ((W20_BLOCK_K * 2 + 1 + 3) // 4) * 4),  # (513, 516): FP32 width non-div16, OUT_L non-div16
)

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))
_UNSET = object()
_W20_MAX_EXC_DIAG_CHARS = 512
_W20_MAX_EXC_CHAIN_DEPTH = 16

# Process-wide startup-frozen state (never mutated on hot path unless retracted on fault).
_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_NUM_SMS_BY_DEV: dict[int, int] = {}
_LOGGED_ACTIVATION: bool = False
_W22_HEADPACK_N128_HOOKS: Optional[tuple[Any, Any]] = None


def _set_w22_headpack_n128_hooks(hooks: Optional[tuple[Any, Any]]) -> None:
    global _W22_HEADPACK_N128_HOOKS
    _W22_HEADPACK_N128_HOOKS = hooks


def _retract_w22_headpack_n128_hook_on_fault() -> None:
    """Unconditionally revoke global W22 HeadPack N=128 hook and all W22 state."""
    global _W22_HEADPACK_N128_HOOKS
    _W22_HEADPACK_N128_HOOKS = None
    w22_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128"
    )
    if w22_mod is not None:
        w22_retract_all = getattr(w22_mod, "_retract_all_on_runtime_failure", None)
        if callable(w22_retract_all):
            try:
                w22_retract_all()
                return
            except Exception:
                pass
        w22_retract = getattr(w22_mod, "_retract_device_on_runtime_failure", None)
        if callable(w22_retract):
            try:
                w22_retract(None)
            except Exception:
                pass


_w22_hp_mod = sys.modules.get(
    "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128"
)
_w22_hp_installed_fn = getattr(
    _w22_hp_mod, "w22_p_indexer_headpack_n128_hooks_installed", None
)
_w22_hp_hooks_fn = getattr(
    _w22_hp_mod, "get_w22_p_indexer_headpack_n128_hooks", None
)
if (
    callable(_w22_hp_installed_fn)
    and callable(_w22_hp_hooks_fn)
    and _w22_hp_installed_fn()
):
    _set_w22_headpack_n128_hooks(_w22_hp_hooks_fn())


def _safe_format_exc(
    exc: BaseException, *, max_chars: int = _W20_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded exception diagnostic with literal fallback.

    Never raises even on ``RuntimeError(10**5000)`` (Python 3.12 int-to-str
    digit limit) or broken custom ``__str__`` / ``__name__``. Always returns a
    plain built-in ``str`` safe for ``all_gather_object``.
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


def _iter_exception_chain(
    root: BaseException, *, max_nodes: int = _W20_MAX_EXC_CHAIN_DEPTH
) -> Optional[list[BaseException]]:
    """Cycle-safe bounded BFS over ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions``.

    Returns ``None`` (fail-closed -> fatal) if the chain exceeds ``max_nodes``
    or if inspecting chain attributes raises unexpectedly.
    """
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


def _is_recoverable_headpack_prelaunch_error(exc: BaseException) -> bool:
    """Never-throwing chain-aware strict allowlist check (fails closed to fatal).

    Traverses ``exc``, ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions`` (cycle-safe, bounded depth 16). Classifies
    EVERY node on its full untruncated message via W19 v5's fatal-first rules
    (failing closed above 64 KiB or on unreadable metadata/strings): if ANY
    chained cause/context/sub-exception is fatal, mixed-CUDA, programming-bug,
    or non-allowlisted, returns ``False`` (fatal -> zero retry / all-rank abort).
    """
    try:
        nodes = _iter_exception_chain(exc)
        if not nodes:
            return False
        for node in nodes:
            if _is_cuda_async_or_capture_fault(node):
                return False
            if isinstance(node, _NON_RECOVERABLE_PROGRAMMING_EXC_TYPES):
                return False
            if not _safe_is_recoverable_eager_prelaunch_error(node):
                return False
        return True
    except BaseException:
        return False


def parse_w20_p_indexer_headpack_n64_env(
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


def _resolve_live_role(model: Any) -> str:
    """Resolve effective role; any encoder or non-prefill signal vetoes prefill."""
    if _model_is_encoder_only(model):
        return "encoder"
    sm90_role = str(dsv41_sm90_role() or "")
    try:
        disagg = get_disagg()
    except RuntimeError:
        disagg = None
    if disagg is None:
        return sm90_role
    if bool(getattr(disagg, "encoder_only", False)):
        return "encoder"
    mode = str(getattr(disagg, "disaggregation_mode", ""))
    live_role = mode if mode in ("prefill", "decode") else "mix"
    if sm90_role and sm90_role != live_role:
        return live_role if live_role != "prefill" else sm90_role
    return sm90_role or live_role


def _query_is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Strict per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 CUDA query.

    Propagates CUDA driver / ``get_device_properties()`` / ``current_device()``
    exceptions so hardware-query failures are surfaced as discovery/startup
    faults rather than silently turned into hardware mismatches.
    Explicitly rejects trailing/leading whitespace (e.g. ``"NVIDIA H200 "``),
    ``"NVIDIA H200 NVL"``, ``"NVIDIA H2000"``, H100, H20/H20-3e, SM100, and HIP.
    Zero Triton/Gluon imports.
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
        and sm_count == W20_H200_SM_COUNT
        and name == W20_H200_EXACT_DEVICE_NAME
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


def _publish_w20_headpack_hooks(active: bool) -> None:
    """Atomically publish or retract HeadPack N=64 hook into ``sm90_fp8_prefill_k128``."""
    hooks = get_w20_p_indexer_headpack_n64_hooks() if active else None
    k128_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128"
    )
    if k128_mod is not None:
        setter = getattr(k128_mod, "_set_w20_headpack_n64_hooks", None)
        if callable(setter):
            setter(hooks)


def reset_w20_p_indexer_headpack_n64_state() -> None:
    """Clear frozen consensus, authorization, warmup, and hot-path hooks."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION, _W22_HEADPACK_N128_HOOKS
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _LOGGED_ACTIVATION = False
    _W22_HEADPACK_N128_HOOKS = None
    _publish_w20_headpack_hooks(False)
    w22_mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128"
    )
    if w22_mod is not None:
        w22_reset = getattr(w22_mod, "reset_w22_p_indexer_headpack_n128_state", None)
        if callable(w22_reset):
            w22_reset()


def _retract_device_on_runtime_failure(dev_idx: int) -> None:
    """Retract unusable HeadPack N=64 authorization/warmup for ``dev_idx``."""
    global _FROZEN_ENABLED
    _AUTHORIZED_DEVICES.discard(dev_idx)
    _WARMED_DEVICES.discard(dev_idx)
    _retract_w22_headpack_n128_hook_on_fault()
    if not _AUTHORIZED_DEVICES or not _WARMED_DEVICES:
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)


def w20_p_indexer_headpack_n64_hooks_installed() -> bool:
    """True iff startup consensus approved HeadPack N=64 and prewarmed >= 1 device."""
    return (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and bool(_AUTHORIZED_DEVICES)
        and bool(_WARMED_DEVICES)
    )


def w20_p_indexer_headpack_n64_enabled(
    device: Optional[torch.device] = None,
) -> bool:
    """True iff HeadPack N=64 is approved, live role is prefill, W19 K128 is
    still active, and (when ``device`` is provided) ``device`` is authorized & warmed."""
    if not (
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and _live_is_prefill_mode()
        and w19_p_indexer_k128_enabled(device)
    ):
        return False
    if device is None:
        return bool(_AUTHORIZED_DEVICES) and bool(_WARMED_DEVICES)
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    return dev_idx in _AUTHORIZED_DEVICES and dev_idx in _WARMED_DEVICES


def get_w20_p_indexer_headpack_n64_hooks() -> tuple[Any, Any]:
    """Return hot-path ``(can_use_fn, try_run_fn)`` tuple for ``sm90_fp8_prefill_k128``."""
    return (
        can_use_w20_p_indexer_headpack_n64,
        try_run_w20_p_indexer_headpack_n64,
    )


def can_use_w20_p_indexer_headpack_n64(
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

    Enforces prefix-only ``ks == 0`` (rejects non-None ``row_starts``), active
    ``W19 K128`` + live prefill mode, per-device authorization/warmup, and full
    padded ``rows * out.stride(0)`` backing capacity & anti-aliasing.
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
    if not w19_p_indexer_k128_enabled(q.device):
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
    if heads != W20_HEADS or dim != W20_DIM or k_dim != W20_DIM:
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

    out_span = _padded_output_byte_span(out)
    for inp in (q, weights, keys, lens):
        if _spans_overlap(out_span, _storage_byte_span(inp)):
            return False

    return True


def run_w20_p_indexer_headpack_n64(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    prefix_buf_fn: Optional[Callable[[torch.device, int, int], torch.Tensor]] = None,
    _log_activation: bool = True,
) -> None:
    """Execute ``b3_hp_n64_w16_bk256_sb_co`` scorer into ``out`` (full invisible fill)."""
    global _LOGGED_ACTIVATION
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64_gluon import (
        launch_w20_headpack_n64,
    )

    device = q.device
    dev_idx = _device_index_of(device)
    rows = int(q.shape[0])
    n_row_blocks = (rows + W20_BLOCK_R - 1) // W20_BLOCK_R
    num_sms = _NUM_SMS_BY_DEV.get(dev_idx)
    if num_sms is None:
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _NUM_SMS_BY_DEV[dev_idx] = num_sms

    acquire_fn = prefix_buf_fn if callable(prefix_buf_fn) else _acquire_prefix_buf
    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing() and dev_idx not in _WARMED_DEVICES:
            raise RuntimeError(
                f"W20 P Indexer HeadPack N=64 called during CUDA graph capture on "
                f"un-warmed device {dev_idx}"
            )
        prefix = acquire_fn(device, dev_idx, n_row_blocks)
        launch_w20_headpack_n64(
            q, weights, keys, lens, out, prefix, num_sms=num_sms
        )

    if _log_activation and not _LOGGED_ACTIVATION:
        _LOGGED_ACTIVATION = True
        logger.info(
            "[W20-P-INDEXER-HEADPACK-N64] First active launch on dev=%d "
            "(rows=%d, width=%d, out_dtype=%s, kernel=b3_hp_n64_w16_bk256_sb_co).",
            dev_idx,
            rows,
            int(keys.shape[0]),
            out.dtype,
        )


def try_run_w20_p_indexer_headpack_n64(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    prefix_buf_fn: Optional[Callable[[torch.device, int, int], torch.Tensor]] = None,
    _log_activation: bool = True,
) -> bool:
    """Execute HeadPack N=64 with allowlisted eager fallback & capture retraction.

    Returns ``True`` on launch success, ``False`` ONLY on an allowlisted
    recoverable eager pre-launch failure (outside capture) after retracting
    W20 device state so ``sm90_fp8_prefill_k128`` falls back cleanly to W19
    ``k128_rs_fp32`` / stock reusing valid ``out``. During CUDA graph capture
    or on any non-allowlisted / async CUDA / internal programming fault:
    retracts W20 hooks/state WITHOUT additional CUDA queries and re-raises.
    """
    dev_idx = _device_index_of(q.device)
    with _scoped_cuda_device(dev_idx):
        capturing = bool(torch.cuda.is_current_stream_capturing())
        hp128_hooks = _W22_HEADPACK_N128_HOOKS
        if hp128_hooks is not None:
            try:
                if hp128_hooks[0](
                    q, weights, keys, lens, out, is_full_topk_only=True
                ) and hp128_hooks[1](
                    q,
                    weights,
                    keys,
                    lens,
                    out,
                    prefix_buf_fn=prefix_buf_fn,
                    _log_activation=_log_activation,
                ):
                    return True
            except Exception:
                _retract_w22_headpack_n128_hook_on_fault()
                _AUTHORIZED_DEVICES.clear()
                _WARMED_DEVICES.clear()
                _NUM_SMS_BY_DEV.clear()
                _retract_device_on_runtime_failure(dev_idx)
                raise
        try:
            run_w20_p_indexer_headpack_n64(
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
            _retract_device_on_runtime_failure(dev_idx)
            if capturing or not _is_recoverable_headpack_prelaunch_error(exc):
                logger.error(
                    "[W20-P-INDEXER-HEADPACK-N64] Non-recoverable %s fault on "
                    "dev=%d (%s); retracted hooks/state and aborting without fallback.",
                    "capture" if capturing else "CUDA/internal",
                    dev_idx,
                    _safe_format_exc(exc),
                )
                raise
            logger.warning(
                "[W20-P-INDEXER-HEADPACK-N64] Allowlisted recoverable eager "
                "pre-launch failure on dev=%d (%s); retracted HeadPack N=64 "
                "state and falling back to W19 k128_rs_fp32 / stock.",
                dev_idx,
                _safe_format_exc(exc),
            )
            return False


@torch.no_grad()
def _prewarm_w20_p_indexer_headpack_n64_staged(
    device: torch.device,
    *,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> Optional[int]:
    """Run complete 25-spec BF16/FP32 warmups + sync-before-free WITHOUT publishing globals.

    Covers every ``(rows in {64, 33, 1}, width_div16, out_dtype, out_stride_div16,
    lens_ptr_align)`` specialization observed across S1 / S4 / S4H / S5 1M using
    tiny ``<= 64 x 528`` transient buffers (``~0.52 MiB`` / ``~535,188 bytes``
    before allocator rounding; 0 B persistent HBM) so serving hits
    ``d_cubin == 0`` from the first request.
    Refuses ``torch.compile`` and CUDA graph capture before any allocation.
    Keeps all transient backings AND launched tensor views alive in
    ``kept_views`` until ``torch.cuda.synchronize(device)`` completes inside
    ``_scoped_cuda_device(dev_idx)``, then releases them. Records any cleanup
    synchronize failure into ``_sync_errors_out`` so callers always treat failed
    cleanup sync as fatal independently of any recoverable primary failure.
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "_prewarm_w20_p_indexer_headpack_n64_staged must be called outside torch.compile"
        )
    if not _query_is_verified_h200_sm90_device(device):
        return None
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES and dev_idx in _NUM_SMS_BY_DEV:
        return _NUM_SMS_BY_DEV[dev_idx]

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "_prewarm_w20_p_indexer_headpack_n64_staged must be called outside CUDA graph capture"
            )

        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64_gluon import (
            launch_w20_headpack_n64,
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
                max_rows = max(r for r, _ in W20_HEADPACK_PREWARM_ROW_SPECS)  # 64
                max_width = max(w for _, w, _ in W20_HEADPACK_PREWARM_WIDTH_SPECS)  # 513
                max_out_w = max(ow for _, _, ow in W20_HEADPACK_PREWARM_WIDTH_SPECS)  # 528
                # Mark pending BEFORE torch.zeros/full fill kernels so even a
                # partial-allocation OOM syncs before freeing earlier buffers.
                gpu_work_may_be_pending = True
                q_buf = torch.zeros(
                    (max_rows, W20_HEADS, W20_DIM),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                )
                keys_buf = torch.zeros(
                    (max_width, W20_DIM), device=device, dtype=torch.float8_e4m3fn
                )
                weights_buf = torch.ones(
                    (max_rows, W20_HEADS), device=device, dtype=torch.bfloat16
                )
                lengths_buf = torch.full(
                    (max_rows + 1,), max_width, device=device, dtype=torch.int64
                )
                max_row_blocks = (max_rows + W20_BLOCK_R - 1) // W20_BLOCK_R
                prefix = torch.empty(
                    (max_row_blocks + 1,), dtype=torch.int32, device=device
                )
                storage_bf16 = torch.empty(
                    (max_rows * max_out_w,), device=device, dtype=torch.bfloat16
                )
                storage_fp32 = torch.empty(
                    (max_rows * max_out_w,), device=device, dtype=torch.float32
                )

                for rows, offsets in W20_HEADPACK_PREWARM_ROW_SPECS:
                    q_view = q_buf[:rows]
                    w_view = weights_buf[:rows]
                    kept_views.extend((q_view, w_view))
                    for dt_name, width, out_w in W20_HEADPACK_PREWARM_WIDTH_SPECS:
                        keys_view = keys_buf[:width]
                        backing = (
                            storage_bf16 if dt_name == "bfloat16" else storage_fp32
                        )
                        out_view = backing[: rows * out_w].view(rows, out_w)[:, :width]
                        kept_views.extend((keys_view, out_view))
                        for offset in offsets:
                            lens_view = lengths_buf[offset : offset + rows]
                            kept_views.append(lens_view)
                            launch_w20_headpack_n64(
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
                            f"W20 HeadPack cleanup synchronize(cuda:{dev_idx}) also failed",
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
def precompile_w20_p_indexer_headpack_n64(device: torch.device) -> bool:
    """Prewarm all BF16 & FP32 HeadPack N=64 serving specs outside capture."""
    num_sms = _prewarm_w20_p_indexer_headpack_n64_staged(device)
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
                    "W20 P Indexer HeadPack N=64 startup consensus requires "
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
                    "W20 P Indexer HeadPack N=64 startup consensus cannot skip "
                    f"tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return None, tp_rank, 1, False

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W20 P Indexer HeadPack N=64 tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return cand_group, tp_rank, cand_world, False
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W20 P Indexer HeadPack N=64 startup consensus got single-rank "
                f"tp_group under distributed world_size={dist_world}"
            )
        return None, tp_rank, 1, False

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        if raw_env is None:
            return None, 0, 1, True
        raise RuntimeError(
            "W20 P Indexer HeadPack N=64 startup consensus cannot freeze as "
            f"singleton before torch.distributed is initialized "
            f"(configured world_size={configured_world})"
        )
    return None, 0, 1, False


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, bool, Optional[torch.device], Optional[str]]:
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
        return (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_k128_ready,
            local_dev,
            None,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, False, None, _safe_format_exc(exc))


def coordinate_and_precompile_w20_p_indexer_headpack_n64(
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
    3. Phase 1: exception-safe local discovery packaged into ONE startup-only
       ``tp_group.all_gather_object`` BEFORE strict boolean parsing. When OFF:
       returns ``False`` immediately (0 Gather #2, 0 HeadPack Gluon import,
       0 HBM) regardless of local discovery probes.
    4. When ON: requires uniform ``role == "prefill"``, active ``indexer``,
       active & authorized ``W19 K128`` on all ranks (``K128=0, HEADPACK=1``
       disables symmetrically across all ranks), and homogeneous raw unstripped
       ``"NVIDIA H200"`` 132-SM SM90 CUDA.
    5. Phase 2: runs sync-before-free staged prewarm without publishing hooks,
       packages any exception via never-throwing ``_safe_format_exc``, and
       exchanges outcomes across all participating TP ranks before committing
       or symmetrically rolling back.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_INDEXER_HEADPACK_N64_ENV)
    try:
        tp_group, tp_rank, expected_world, early_predist_off = _resolve_tp_group(
            model, _tp_group, raw_env=local_raw
        )
    except Exception:
        reset_w20_p_indexer_headpack_n64_state()
        raise

    if early_predist_off:
        return False

    if tp_group is None and local_raw is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        return False

    (
        local_role,
        local_hw_ok,
        local_idx_on,
        local_k128_ready,
        local_dev,
        local_disc_err,
    ) = _probe_local_eligibility(model)
    local_payload = (
        local_raw,
        local_role,
        local_hw_ok,
        local_idx_on,
        local_k128_ready,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w20_p_indexer_headpack_n64_state()
        raise RuntimeError(
            f"W20 P Indexer HeadPack N=64 consensus gathered {len(gathered)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    k128_flags: list[bool] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            raw_val, role_val, hw_val, idx_val, k128_val, derr_val = item
            parsed_flags.append(
                parse_w20_p_indexer_headpack_n64_env(
                    f"{H200_P_INDEXER_HEADPACK_N64_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            k128_flags.append(bool(k128_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w20_p_indexer_headpack_n64_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w20_p_indexer_headpack_n64_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_INDEXER_HEADPACK_N64_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        return False

    if disc_errs:
        reset_w20_p_indexer_headpack_n64_state()
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W20 P Indexer HeadPack N=64 local discovery failed with "
            f"{H200_P_INDEXER_HEADPACK_N64_ENV}=1: {summary}"
        )

    if len(set(roles)) != 1:
        reset_w20_p_indexer_headpack_n64_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_INDEXER_HEADPACK_N64_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W20-P-INDEXER-HEADPACK-N64] %s=1 disabled on role=%s "
                "(strictly prefill-only; decode/mix/encoder forbidden).",
                H200_P_INDEXER_HEADPACK_N64_ENV,
                agreed_role,
            )
        return False

    if not all(idx_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W20-P-INDEXER-HEADPACK-N64] %s=1 disabled: dsv41_sm90 'indexer' "
                "subsystem is not active across all ranks (%r).",
                H200_P_INDEXER_HEADPACK_N64_ENV,
                idx_flags,
            )
        return False

    if not all(k128_flags):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        if tp_rank == 0:
            logger.warning(
                "[W20-P-INDEXER-HEADPACK-N64] %s=1 requires active & authorized "
                "SGLANG_OPT_H200_P_INDEXER_K128=1 across all %d rank(s) (%r); "
                "disabled symmetrically (0 HeadPack Gluon import, 0 extra HBM).",
                H200_P_INDEXER_HEADPACK_N64_ENV,
                expected_world,
                k128_flags,
            )
        return False

    if not all(hw_flags) or local_dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w20_headpack_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W20-P-INDEXER-HEADPACK-N64] %s=1 disabled: requires homogeneous "
                "exact raw 'NVIDIA H200' 132-SM SM90 CUDA devices across all ranks (%r).",
                H200_P_INDEXER_HEADPACK_N64_ENV,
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
        staged_num_sms = _prewarm_w20_p_indexer_headpack_n64_staged(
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
            # Strict never-throwing chain-aware allowlist: unrecognized / mixed /
            # long-suffix / chained-cause / driver / programming faults are fatal!
            local_fatal = not _is_recoverable_headpack_prelaunch_error(exc)
            local_warm_err = _safe_format_exc(exc)

    warm_payload = (local_warm_ok, local_fatal, local_warm_err)
    try:
        warm_statuses = (
            tp_group.all_gather_object(warm_payload)
            if tp_group is not None
            else [warm_payload]
        )
    except BaseException as barrier_exc:
        reset_w20_p_indexer_headpack_n64_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W20 HeadPack startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(warm_statuses) != expected_world:
        reset_w20_p_indexer_headpack_n64_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W20 P Indexer HeadPack N=64 warmup consensus gathered "
            f"{len(warm_statuses)} payloads, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in warm_statuses):
        reset_w20_p_indexer_headpack_n64_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, err)
            for r, (ok, fatal, err) in enumerate(warm_statuses)
            if fatal or not ok
        ]
        raise RuntimeError(
            "W20 P Indexer HeadPack N=64 aborted due to non-recoverable fault "
            f"during startup warmup: {errs!r}"
        )

    if not all(bool(ok) for ok, _, _ in warm_statuses):
        # Symmetric rollback on ALL ranks (cleanly retryable; stays on W19 K128).
        reset_w20_p_indexer_headpack_n64_state()
        if tp_rank == 0:
            failed = [
                (r, err)
                for r, (ok, _, err) in enumerate(warm_statuses)
                if not ok
            ]
            logger.warning(
                "[W20-P-INDEXER-HEADPACK-N64] Startup warmup failed on >=1 rank "
                "(%r); rolled back symmetrically on all %d rank(s) -> staying on "
                "W19 k128_rs_fp32.",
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
    _publish_w20_headpack_hooks(True)
    if tp_rank == 0:
        logger.info(
            "[W20-P-INDEXER-HEADPACK-N64] Precompiled & warmed HeadPack N=64 "
            "scorer (b3_hp_n64_w16_bk256_sb_co) on %s (dev_idx=%d, world_size=%d, "
            "min_scores=%d, prefill-only, full_invisible_fill=True, "
            "bitwise_vs_w19_k128=True).",
            local_dev,
            dev_idx,
            expected_world,
            W19_MIN_SCORES,
        )
    return True
