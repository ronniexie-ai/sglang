"""Wave 30 Prefill-Only Mid-Forward `process_batch_result` Flush (`#78 v4`).

Eliminates NVIDIA Hopper's 1,024-entry CUDA hardware launch pushbuffer overrun
(`+147..+232 ms` post-GPU delay on `send_kv_chunk(B_k, last_chunk=True)`) on
heavy eager-HEAD prefill batches (`> 18,432` tokens on CP8/TP8) while preserving
a `0.0 ms` GPU bubble by enqueuing `K` eager HEAD layers (`~8-16 ms` of dense
GPU compute at default `K=2`, 5-10x the measured `0.54-1.60 ms` post-sync PBR
CPU time in `E044a`) BEFORE flushing `process_batch_result(B_{k-1})` on
`schedule_stream`.

Design & Safety Guarantees:
- Strictly opt-in (`SGLANG_W30_MIDFORWARD_PBR_FLUSH=0` default OFF) and
  Prefill-only (`DisaggregationMode.PREFILL`, `pp_size == 1`, `attn_dp_size == 1`,
  `enable_overlap == True`, not decode/idle/capture/CG/piecewise-CG/staging/
  unified_memory/fpm/dllm). Zero env reads and zero collectives on D1 Decode.
- Single pre-validated `ReduceOp.MIN` TP startup consensus on `device="cpu"`
  (no rank-local raise before collective, uniform `ValueError` on malformed or
  out-of-range env strings including >4,300-digit strings, fail-closed OFF on
  any cross-rank mismatch in `enabled`/`layer`/`min_tokens`/eligibility).
- Per-thread `threading.local()` slot arming (zero `ContextVar` / zero
  `copy_context()` capture / zero process-wide counter) with explicit
  `slot.expired` invalidation on exit, rollback on interrupted `__enter__`,
  and re-entrancy disarm around callback execution.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

ENV_W30_MIDFORWARD_PBR_FLUSH = "SGLANG_W30_MIDFORWARD_PBR_FLUSH"
ENV_W30_MIDFORWARD_PBR_LAYER = "SGLANG_W30_MIDFORWARD_PBR_LAYER"
ENV_W30_MIDFORWARD_PBR_MIN_TOKENS = "SGLANG_W30_MIDFORWARD_PBR_MIN_TOKENS"
ENV_W30_MIDFORWARD_PBR_PROFILE = "SGLANG_W30_MIDFORWARD_PBR_PROFILE"

# E044a silicon forensics: post-sync PBR CPU time is 0.54 ms (S4) / 1.60 ms (S4H),
# while Layers 0..1 on >=16K eager batches enqueue ~8-16 ms of dense GPU compute
# (5-10x cushion -> 0.0 ms GPU bubble, while cutting S4H t_enter_cb by ~20 ms vs K=3).
# Overrideable via SGLANG_W30_MIDFORWARD_PBR_LAYER (1..1024) with zero re-patching.
DEFAULT_W30_MIDFORWARD_PBR_LAYER = 2
DEFAULT_W30_MIDFORWARD_PBR_MIN_TOKENS = 16384

_MAX_W30_LAYER = 1024
_MAX_W30_MIN_TOKENS = 1_000_000_000

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_STRICT_UINT_RE = re.compile(r"^\+?[0-9]+\Z")
_MAX_RAW_PREVIEW = 64


def _preview_raw(raw: Any) -> str:
    if isinstance(raw, str):
        if len(raw) > _MAX_RAW_PREVIEW:
            return f"{raw[:_MAX_RAW_PREVIEW]!r}...({len(raw)} chars)"
        return repr(raw)
    return f"<{type(raw).__name__}>"


def _strict_int_not_bool(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


_INVALID_STREAM_HANDLE = object()


def _extract_stream_handle(stream: Any) -> Any:
    """Return integer stream handle, None (no handle attrs present), or
    `_INVALID_STREAM_HANDLE` if stream is None or an explicit handle attr
    carries an invalid value (e.g. bool, None, str, float)."""
    if stream is None:
        return _INVALID_STREAM_HANDLE
    for attr in ("cuda_stream", "stream_id"):
        if hasattr(stream, attr):
            h = getattr(stream, attr)
            if isinstance(h, bool) or not isinstance(h, int):
                return _INVALID_STREAM_HANDLE
            return h
    return None


def streams_alias_or_invalid(sched_stream: Any, fwd_stream: Any) -> bool:
    """Return True if `sched_stream` is missing, either stream carries an
    invalid handle (e.g. bool/non-int), or `sched_stream` aliases `fwd_stream`
    by object identity OR underlying device stream handle."""
    if sched_stream is None:
        return True
    sched_h = _extract_stream_handle(sched_stream)
    if sched_h is _INVALID_STREAM_HANDLE:
        return True
    if fwd_stream is None:
        return False
    if sched_stream is fwd_stream:
        return True
    fwd_h = _extract_stream_handle(fwd_stream)
    if fwd_h is _INVALID_STREAM_HANDLE:
        return True
    if sched_h is not None and fwd_h is not None and sched_h == fwd_h:
        return True
    return False


@dataclass(frozen=True)
class W30MidforwardPbrConfig:
    """Resolved, TP-consensus-verified startup configuration for W30 #78."""

    enabled: bool = False
    layer: int = DEFAULT_W30_MIDFORWARD_PBR_LAYER
    min_tokens: int = DEFAULT_W30_MIDFORWARD_PBR_MIN_TOKENS
    profile: bool = False


@dataclass
class MidforwardPbrSlot:
    """Per-batch single-shot mid-forward flush slot armed around `run_batch`."""

    layer: int
    min_tokens: int
    callback: Callable[[int, int], None]
    batch_tokens: Optional[int] = None
    profile: bool = False
    fired: bool = False
    expired: bool = False
    pbr_executed: bool = False
    war_barrier_applied: bool = False
    fired_layer: int = -1
    fired_num_tokens: int = 0
    t_enter_cb_ns: int = 0
    t_exit_cb_ns: int = 0


_W30_TLS = threading.local()


def is_midforward_pbr_armed() -> bool:
    """Per-thread fast gate: True ONLY while THIS thread has an active,
    non-expired, non-fired PREFILL mid-forward PBR slot armed."""
    slot = getattr(_W30_TLS, "slot", None)
    return slot is not None and not slot.expired and not slot.fired


def parse_strict_bool_env(name: str, *, default: bool = False) -> bool:
    """Parse a strict boolean environment variable (`0/1/true/false/yes/no/on/off`)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(
            f"[W30-P-MIDFORWARD-PBR] Invalid boolean type for {name}: {_preview_raw(raw)}"
        )
    norm = raw.strip().lower()
    if norm == "":
        return default
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"[W30-P-MIDFORWARD-PBR] Invalid boolean value for {name}: {_preview_raw(raw)} "
        "(expected one of 0/1/true/false/yes/no/on/off)"
    )


def parse_strict_int_env(
    name: str,
    *,
    default: int,
    min_value: int,
    max_value: int,
) -> int:
    """Parse a strict non-negative ASCII base-10 integer environment variable.

    Immune to Python 3.12's 4,300-decimal-digit `int()` DoS limit: strips
    leading zeros before checking digit length against `max_value`.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(
            f"[W30-P-MIDFORWARD-PBR] Invalid integer type for {name}: {_preview_raw(raw)}"
        )
    norm = raw.strip()
    if norm == "":
        return default
    if not _STRICT_UINT_RE.match(norm):
        raise ValueError(
            f"[W30-P-MIDFORWARD-PBR] Invalid integer value for {name}: {_preview_raw(raw)} "
            f"(expected integer in [{min_value}, {max_value}])"
        )
    digits = norm[1:] if norm.startswith("+") else norm
    digits = digits.lstrip("0") or "0"
    if len(digits) > len(str(max_value)):
        raise ValueError(
            f"[W30-P-MIDFORWARD-PBR] Out-of-range integer value for {name}: {_preview_raw(raw)} "
            f"(expected [{min_value}, {max_value}])"
        )
    val = int(digits, 10)
    if val < min_value or val > max_value:
        raise ValueError(
            f"[W30-P-MIDFORWARD-PBR] Out-of-range integer value for {name}: {val} "
            f"(expected [{min_value}, {max_value}])"
        )
    return val


def _is_cuda_stream_capturing() -> bool:
    """Query CUDA stream capture state fail-closed: propagate any unexpected
    capture-query error rather than treating unknown capture state as False."""
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is None:
        return False
    if not cuda_mod.is_available() or not cuda_mod.is_initialized():
        return False
    return bool(cuda_mod.is_current_stream_capturing())


def get_active_midforward_pbr() -> Optional[MidforwardPbrSlot]:
    """Return this thread's active non-expired mid-forward PBR slot, or `None`."""
    slot = getattr(_W30_TLS, "slot", None)
    if slot is None or slot.expired:
        return None
    return slot


class _ArmMidforwardPbr:
    """Per-thread scope guard that arms a single `MidforwardPbrSlot` and
    unconditionally restores the prior TLS slot and expires `slot` on exit
    or interrupted entry."""

    __slots__ = ("_slot", "_prev_slot")

    def __init__(self, slot: MidforwardPbrSlot) -> None:
        self._slot = slot
        self._prev_slot: Optional[MidforwardPbrSlot] = None

    def __enter__(self) -> MidforwardPbrSlot:
        if self._slot.expired:
            raise RuntimeError(
                "[W30-P-MIDFORWARD-PBR] Cannot re-arm an expired MidforwardPbrSlot"
            )
        prev_slot = getattr(_W30_TLS, "slot", None)
        try:
            self._prev_slot = prev_slot
            _W30_TLS.slot = self._slot
            return self._slot
        except BaseException:
            try:
                _W30_TLS.slot = prev_slot
            finally:
                self._slot.expired = True
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            _W30_TLS.slot = self._prev_slot
            self._slot.expired = True
        finally:
            _W30_TLS.slot = self._prev_slot
            self._slot.expired = True
        return False


def arm_midforward_pbr(slot: MidforwardPbrSlot) -> _ArmMidforwardPbr:
    """Arm `slot` on this thread for one `run_batch` call, always disarming
    and expiring `slot` on exit."""
    return _ArmMidforwardPbr(slot)


def compute_midforward_target_layer(
    *,
    start_layer: int,
    head_end: int,
    configured_layer: int,
) -> Optional[int]:
    """Return the exact eager HEAD layer index before which to flush, or `None`."""
    if head_end <= start_layer + 1:
        return None
    if configured_layer < 1:
        return None
    return min(start_layer + configured_layer, head_end - 1)


def maybe_fire_midforward_pbr(
    slot: Optional[MidforwardPbrSlot],
    *,
    layer_idx: int,
    target_layer: int,
    num_tokens: int,
    is_decode_or_idle: bool,
    is_capturing: bool,
) -> bool:
    """Invoke the armed single-shot mid-forward PBR flush if all guards hold.

    Marks `slot.fired = True` AND disarms `_W30_TLS.slot` strictly BEFORE
    invoking `slot.callback`, so the callback can never re-enter, leak the
    slot into nested helpers, or run after expiry even if an exception fires.
    """
    if slot is None or slot.expired or slot.fired:
        return False
    if layer_idx != target_layer:
        return False
    if is_decode_or_idle or is_capturing:
        return False
    if num_tokens < slot.min_tokens:
        return False
    if _is_cuda_stream_capturing():
        return False

    slot.fired = True
    slot.fired_layer = layer_idx
    slot.fired_num_tokens = num_tokens
    if slot.profile:
        slot.t_enter_cb_ns = time.monotonic_ns()
    prev_slot = getattr(_W30_TLS, "slot", None)
    try:
        _W30_TLS.slot = None
        slot.callback(layer_idx, num_tokens)
    finally:
        _W30_TLS.slot = prev_slot
        if slot.profile:
            slot.t_exit_cb_ns = time.monotonic_ns()
    return True


def resolve_w30_midforward_pbr_config(
    scheduler: Any,
    *,
    all_reduce_min_fn: Optional[Callable[[torch.Tensor, Any], None]] = None,
    world_size_fn: Optional[Callable[[Any], int]] = None,
) -> W30MidforwardPbrConfig:
    """Resolve and TP-consensus-verify W30 #78 config once at Prefill startup.

    On non-Prefill roles (e.g., D1 Decode, NULL), returns disabled immediately
    with zero env reads and zero collectives.
    """
    disagg_mode = getattr(scheduler, "disaggregation_mode", None)
    if disagg_mode != DisaggregationMode.PREFILL:
        return W30MidforwardPbrConfig(enabled=False)

    # 1. Evaluate ALL env vars & local eligibility checks strictly BEFORE any
    # collective so malformed values, warnings, or unwritten Derived properties
    # can never split TP ranks or strand peers in Gloo.
    parse_error: Optional[Exception] = None
    local_flag = False
    local_layer = DEFAULT_W30_MIDFORWARD_PBR_LAYER
    local_min_tokens = DEFAULT_W30_MIDFORWARD_PBR_MIN_TOKENS
    local_profile = False

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        try:
            local_flag = parse_strict_bool_env(
                ENV_W30_MIDFORWARD_PBR_FLUSH, default=False
            )
            local_layer = parse_strict_int_env(
                ENV_W30_MIDFORWARD_PBR_LAYER,
                default=DEFAULT_W30_MIDFORWARD_PBR_LAYER,
                min_value=1,
                max_value=_MAX_W30_LAYER,
            )
            local_min_tokens = parse_strict_int_env(
                ENV_W30_MIDFORWARD_PBR_MIN_TOKENS,
                default=DEFAULT_W30_MIDFORWARD_PBR_MIN_TOKENS,
                min_value=0,
                max_value=_MAX_W30_MIN_TOKENS,
            )
            local_profile = parse_strict_bool_env(
                ENV_W30_MIDFORWARD_PBR_PROFILE, default=False
            )
        except Exception as exc:
            parse_error = exc

    tp_cpu_group = getattr(scheduler, "tp_cpu_group", None)
    use_injected = all_reduce_min_fn is not None and world_size_fn is not None

    parallel_ok = True
    pp_size: Optional[int] = 1
    attn_dp_size: Optional[int] = 1
    expected_tp_size_raw = getattr(scheduler, "tp_size", None)
    try:
        parallel = get_parallel()
        pp_size = _strict_int_not_bool(getattr(parallel, "pp_size", 1))
        attn_dp_size = _strict_int_not_bool(getattr(parallel, "attn_dp_size", 1))
        if expected_tp_size_raw is None:
            expected_tp_size_raw = getattr(parallel, "tp_size", 1)
    except Exception:
        if use_injected:
            pp_size = _strict_int_not_bool(getattr(scheduler, "pp_size", 1))
            attn_dp_size = _strict_int_not_bool(getattr(scheduler, "attn_dp_size", 1))
            if expected_tp_size_raw is None:
                expected_tp_size_raw = 1
        else:
            # Fail closed if RuntimeContext parallel state is unavailable or raises.
            parallel_ok = False
            if expected_tp_size_raw is None:
                expected_tp_size_raw = 1

    established_tp_size = _strict_int_not_bool(expected_tp_size_raw)
    if pp_size is None or attn_dp_size is None or established_tp_size is None:
        parallel_ok = False

    dist_ready = use_injected or (
        tp_cpu_group is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )

    if established_tp_size is not None and established_tp_size > 1:
        if tp_cpu_group is None or not dist_ready:
            raise RuntimeError(
                "[W30-P-MIDFORWARD-PBR] Multi-rank TP prefill startup "
                f"(tp_size={established_tp_size}) requires an initialized "
                "tp_cpu_group for lockstep consensus; aborting startup."
            )

    ws: Optional[int] = None
    ws_query_failed = False
    if tp_cpu_group is not None and dist_ready:
        try:
            raw_ws = (
                world_size_fn(tp_cpu_group)
                if use_injected
                else torch.distributed.get_world_size(tp_cpu_group)
            )
            ws = _strict_int_not_bool(raw_ws)
            if ws is None:
                ws_query_failed = True
                parallel_ok = False
        except Exception:
            ws = None
            ws_query_failed = True
            parallel_ok = False

    topo_ok = (
        parallel_ok
        and not ws_query_failed
        and established_tp_size is not None
        and established_tp_size >= 1
    )
    if topo_ok:
        assert established_tp_size is not None
        if established_tp_size > 1:
            if ws is None or ws != established_tp_size:
                topo_ok = False
        elif ws is not None and ws > 1:
            topo_ok = False

    runtime_ok = (
        pp_size == 1
        and attn_dp_size == 1
        and bool(getattr(scheduler, "enable_overlap", False))
        and not getattr(scheduler, "enable_staging", False)
        and not getattr(scheduler, "enable_unified_memory", False)
        and not getattr(scheduler, "enable_fpm", False)
        and bool(getattr(scheduler, "is_generation", True))
        and getattr(scheduler, "dllm_config", None) is None
        and topo_ok
    )

    local_eligible = 1 if (local_flag and parse_error is None and runtime_ok) else 0
    local_err = 1 if parse_error is not None else 0
    local_prof_i = 1 if local_profile else 0

    # 2. Single lockstep MIN collective across tp_cpu_group based on established
    # TP membership / group presence so a rank-local `get_world_size` or
    # `get_parallel` error NEVER skips MIN while peers enter it.
    # All entries are strictly bounded (|x| <= 1e9) so signed int64 negation
    # cannot overflow.
    enter_collective = bool(
        tp_cpu_group is not None
        and dist_ready
        and (
            (established_tp_size is not None and established_tp_size > 1)
            or (ws is not None and ws > 1)
            or ws_query_failed
        )
    )
    if enter_collective:
        packed = torch.tensor(
            [
                local_eligible,
                local_layer,
                local_min_tokens,
                local_prof_i,
                -local_eligible,
                -local_layer,
                -local_min_tokens,
                -local_prof_i,
                -local_err,
            ],
            dtype=torch.int64,
            device="cpu",
        )
        if use_injected:
            all_reduce_min_fn(packed, tp_cpu_group)
        else:
            torch.distributed.all_reduce(
                packed,
                op=torch.distributed.ReduceOp.MIN,
                group=tp_cpu_group,
            )
        vals = [int(x) for x in packed.tolist()]
        min_elig, min_layer, min_tok_lo, min_prof = vals[0], vals[1], vals[2], vals[3]
        max_elig, max_layer, min_tok_hi, max_prof = (
            -vals[4],
            -vals[5],
            -vals[6],
            -vals[7],
        )
        any_err = (-vals[8]) > 0
    else:
        min_elig = max_elig = local_eligible
        min_layer = max_layer = local_layer
        min_tok_lo = min_tok_hi = local_min_tokens
        min_prof = max_prof = local_prof_i
        any_err = local_err > 0

    if any_err:
        if parse_error is not None:
            raise ValueError(str(parse_error)) from parse_error
        raise ValueError(
            "[W30-P-MIDFORWARD-PBR] Peer TP rank encountered invalid W30 "
            "mid-forward PBR environment variable configuration; failing fast "
            "uniformly across all ranks."
        )

    if (
        min_elig == 1
        and max_elig == 1
        and min_layer == max_layer
        and min_tok_lo == min_tok_hi
    ):
        return W30MidforwardPbrConfig(
            enabled=True,
            layer=min_layer,
            min_tokens=min_tok_lo,
            profile=(min_prof == 1 and max_prof == 1),
        )

    if max_elig == 1:
        logger.warning(
            "[W30-P-MIDFORWARD-PBR] Failing closed OFF uniformly across TP ranks "
            "due to cross-rank config/eligibility mismatch "
            "(elig=[%d,%d], layer=[%d,%d], min_tokens=[%d,%d]).",
            min_elig,
            max_elig,
            min_layer,
            max_layer,
            min_tok_lo,
            min_tok_hi,
        )
    return W30MidforwardPbrConfig(
        enabled=False,
        layer=min_layer,
        min_tokens=min_tok_lo,
        profile=False,
    )
