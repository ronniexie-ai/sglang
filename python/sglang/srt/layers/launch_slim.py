"""Wave 17 H200 P-side pure-CPU launch slimming & exclusive-lane CUDA Event reuse.

Controlled by strict fail-fast boolean ``SGLANG_OPT_H200_P_RUN_BATCH_LAUNCH_SLIM``
(default OFF). Zero GPU HBM increment, 100% bitwise lossless, zero CUDA graph
capture interference, zero D1/decode contamination.

Design invariants:
1. Worker-init validation & positive H200 Prefill selection ONLY:
   ``configure_launch_slim(...)`` runs once at worker initialization
   (``initialize_dsv41_sm90``) and validates the master switch fail-fast.
   It publishes an immutable ``LaunchSlimSnapshot`` ONLY when ALL hold:
     - ``SGLANG_OPT_H200_P_RUN_BATCH_LAUNCH_SLIM`` is enabled;
     - ``sm90_active`` is True and ``model_type == "deepseek_v41"``;
     - ``role == "prefill"`` (OFF, decode, mix, encoder, unknown -> ``None``);
     - GPU is H200 (never H20-3e or non-H200) and CUDA is initialized in worker;
     - ``torch.cuda.is_current_stream_capturing`` is callable.
   Runtime role transitions away from prefill call ``deactivate_launch_slim()``
   before any new launch. D1 switches and runtime role predicates are NEVER
   cached or altered.
2. True default-OFF / D1 full bypass:
   When ``get_active_launch_slim()`` is ``None``, callers execute stock E031
   code paths directly with zero extra CUDA event construction, zero eager
   dtype-map creation, zero runner-core memo allocation, and zero activation
   function caching.
3. Exclusive non-reentrant event lanes & recording-device allocation:
   Preallocated CUDA Events live in per-context / per-layer
   ``ExclusiveEventLane`` bundles (never a shared global mutable site pool).
   Each lane atomically claims ownership under a per-lane state lock from
   fork/record through final wait submission, and owner-checks ``release()``;
   any concurrent or reentrant entry falls back to stock ``wait_stream`` /
   ``record_event`` so an unwaited event can NEVER be overwritten. Every event
   is allocated strictly on its **recording** (source) stream's device.
4. Exception-safe side-stream cleanup:
   Every slim multi-stream fork/work/join region protects BOTH work and normal
   joins (pooled and active fallback paths) with an exception-only
   ``except BaseException`` handler that best-effort stock-joins all relevant
   side streams (innermost first, protecting current-stream lookup too) before
   re-raising the primary exception, retiring the lane if cleanup cannot
   complete and releasing ownership in ``finally``.
5. Zero warm ``os.getenv`` across prefill hot paths including mHC:
   All prefill-scoped environment policies are validated and frozen once inside
   the immutable ``LaunchSlimSnapshot`` at worker initialization.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-CPU unit tests without torch
    torch = None

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Constants duplicated as read-only defaults to keep startup snapshot parsing
# zero-import and cycle-free against model/layer modules.
_H200_WO_A_DEFAULT_MAX_M = 384
_H200_WO_A_ALLOWED_MAX_M = frozenset((384, 408, 432, 456))
_MOE_SYMM_MIN_ROWS_DEFAULT = 2048
_H200_LOCAL_ROUTER_ROWS_BASE = {
    (1024, 8): 2048,
    (2048, 4): 2048,
    (2048, 8): 2048,
    (4096, 4): 4096,
    (4096, 8): 4096,
}
_H200_LOCAL_ROUTER_6K_KEY = (6144, 8)
_H200_LOCAL_ROUTER_PAD_BUCKET_CAP = 6144


@dataclass(frozen=True)
class LaunchSlimSnapshot:
    """Immutable per-generation P-side policy snapshot built once at worker init."""

    generation: int
    device_name: str
    # dsv4 / indexer / mHC envs (all prefill-scoped; zero D1/verify switches)
    dsv4_nonpaged_indexer: bool
    dsv4_bf16_kv_quant_source: bool
    dsv4_multi_stream_overlap: bool
    mhc_use_flashinfer: bool
    mhc_use_tilelang_pre: bool
    mhc_use_tilelang_post: bool
    mhc_mega_prefill: bool
    dsv4_deepgemm_hc_prenorm: bool
    dsv4_deepgemm_mega_gate: bool
    # CP symmetric comm & MoE envs
    cp_balanced_runs: bool
    cp_moe_symm_min_rows: int
    cp_local_router: bool
    cp_local_router_6k: Optional[int]
    cp_local_router_table: Mapping[Tuple[int, int], int]
    cp_local_router_pad_buckets: Tuple[int, ...]
    cp_overlap_quant: bool
    cp_single_shot_max_rows: int
    cp_overlap_quant_min_rows: int
    cp_prefer_bf16_gather: bool
    cp_tp1_local_shared: bool
    cp_tp1_fp8_gather: bool
    # Humming & FP8 block32 prefill envs (zero D1 cliff / S3 / decode role)
    humming_moe_gemm_type_str: str
    humming_moe02_dual_align: bool
    fp8_wo_a_swapab: bool
    fp8_wo_a_swapab_max_m: int


_ACTIVE_SNAPSHOT: Optional[LaunchSlimSnapshot] = None
_GENERATION: int = 0
_LANE_INIT_LOCK = threading.Lock()
_WOA_PRIMARY_LANE: Optional["ExclusiveEventLane"] = None
_MHC_LANES: dict[Tuple[int, int, int], "ExclusiveEventLane"] = {}
_MAX_MHC_LANES = 64


def get_active_launch_slim() -> Optional[LaunchSlimSnapshot]:
    """Return the active H200 Prefill snapshot, or ``None`` (100% stock bypass)."""
    return _ACTIVE_SNAPSHOT


def is_launch_slim_active() -> bool:
    """Return True iff H200 Prefill launch slimming is positively active."""
    return _ACTIVE_SNAPSHOT is not None


def get_launch_slim_generation() -> int:
    """Return the monotonic configuration generation counter."""
    return _GENERATION


def _parse_flag_env(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _parse_nonneg_int_env(name: str, default: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {name}={raw!r}: expected non-negative integer"
        ) from exc
    if val < 0:
        raise ValueError(f"Invalid {name}={val}: expected non-negative integer")
    return val


def _parse_strict_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false/yes/no/on/off")


def _parse_wo_a_swapab_max_m() -> int:
    raw = os.getenv("SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M", "").strip()
    if not raw:
        return _H200_WO_A_DEFAULT_MAX_M
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            "SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M must be an integer in verified "
            f"H200 whitelist {sorted(_H200_WO_A_ALLOWED_MAX_M)}, got {raw!r}"
        ) from exc
    if val not in _H200_WO_A_ALLOWED_MAX_M:
        raise ValueError(
            "SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M must be in verified H200 "
            f"whitelist {sorted(_H200_WO_A_ALLOWED_MAX_M)}, got {val}"
        )
    return val


def _parse_moe_symm_min_rows() -> int:
    raw = os.getenv("SGLANG_DSV4_MOE_SYMM_MIN_ROWS")
    if raw is None or not raw.strip():
        return _MOE_SYMM_MIN_ROWS_DEFAULT
    return max(1, int(raw))


def _parse_local_router_6k() -> Optional[int]:
    raw = os.getenv("SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return None
    if raw in ("1", "true", "yes", "on"):
        return 6144
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K={raw!r}: expected 0, 1, 6144, or a multiple of 6144 <= 24576"
        ) from exc
    if val <= 0 or val % 6144 != 0 or val > 24576:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K={val}: must be a positive multiple of 6144 <= 24576"
        )
    return val


def _parse_local_router_pad_buckets() -> Tuple[int, ...]:
    raw = os.getenv("SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return ()
    buckets = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS={raw!r}: "
                f"expected comma-separated multiples of 128 in [128, {_H200_LOCAL_ROUTER_PAD_BUCKET_CAP}]"
            ) from exc
        if val <= 0 or val % 128 != 0 or val > _H200_LOCAL_ROUTER_PAD_BUCKET_CAP:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS={raw!r}: "
                f"bucket {val} must be a multiple of 128 in [128, {_H200_LOCAL_ROUTER_PAD_BUCKET_CAP}]"
            )
        buckets.add(val)
    return tuple(sorted(buckets))


def _has_callable_capture_api() -> bool:
    if torch is None:
        return False
    cuda = getattr(torch, "cuda", None)
    return callable(getattr(cuda, "is_current_stream_capturing", None))


def _detect_h200_worker_device(
    *, is_h200: Optional[bool], device_name: Optional[str]
) -> Tuple[bool, str]:
    if is_h200 is not None:
        name = device_name or ("NVIDIA H200" if is_h200 else "non-H200")
        return bool(is_h200), name
    if torch is None:
        return False, ""
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False, ""
    is_avail = getattr(cuda, "is_available", None)
    if not callable(is_avail) or not is_avail():
        return False, ""
    # Fork-safety: never initialize CUDA in a pre-fork parent process.
    is_init = getattr(cuda, "is_initialized", None)
    if callable(is_init) and not is_init():
        return False, ""
    get_name = getattr(cuda, "get_device_name", None)
    cur_dev = getattr(cuda, "current_device", None)
    if not callable(get_name):
        return False, ""
    try:
        dev_idx = int(cur_dev()) if callable(cur_dev) else 0
        name = str(get_name(dev_idx) or "")
    except Exception:
        return False, ""
    return ("H200" in name.upper()), name


def deactivate_launch_slim() -> None:
    """Disable launch slimming and advance generation (e.g. role switch / reset)."""
    global _ACTIVE_SNAPSHOT, _GENERATION, _WOA_PRIMARY_LANE
    with _LANE_INIT_LOCK:
        _ACTIVE_SNAPSHOT = None
        _GENERATION += 1
        _WOA_PRIMARY_LANE = None
        _MHC_LANES.clear()


def configure_launch_slim(
    *,
    model_type: str,
    role: str,
    sm90_active: bool,
    is_h200: Optional[bool] = None,
    device_name: Optional[str] = None,
) -> Optional[LaunchSlimSnapshot]:
    """Validate master gate once at worker init and publish an immutable snapshot.

    Binds ``None`` (100% stock bypass) for OFF, decode, mix, encoder, unknown
    role, non-DeepSeek-V4.1 models, non-H200 devices, uninitialized parent
    processes, or missing capture API.
    """
    global _ACTIVE_SNAPSHOT

    # Always reset previous generation first so failed validation cannot leave
    # an old snapshot active.
    deactivate_launch_slim()

    # Strict fail-fast validation of the master switch at startup even when
    # inactive on decode / non-H200 workers.
    requested = bool(envs.SGLANG_OPT_H200_P_RUN_BATCH_LAUNCH_SLIM.get())
    if not requested:
        return None
    if not sm90_active or model_type != "deepseek_v41" or role != "prefill":
        return None
    if not _has_callable_capture_api():
        return None
    ok_h200, resolved_name = _detect_h200_worker_device(
        is_h200=is_h200, device_name=device_name
    )
    if not ok_h200:
        return None

    route_6k = _parse_local_router_6k()
    router_table = dict(_H200_LOCAL_ROUTER_ROWS_BASE)
    if route_6k is not None:
        router_table[_H200_LOCAL_ROUTER_6K_KEY] = route_6k

    snap = LaunchSlimSnapshot(
        generation=_GENERATION,
        device_name=resolved_name,
        dsv4_nonpaged_indexer=bool(envs.SGLANG_OPT_DSV4_NONPAGED_INDEXER.get()),
        dsv4_bf16_kv_quant_source=bool(
            envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
        ),
        dsv4_multi_stream_overlap=bool(
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
        ),
        mhc_use_flashinfer=bool(envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()),
        mhc_use_tilelang_pre=bool(envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get()),
        mhc_use_tilelang_post=bool(envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()),
        mhc_mega_prefill=bool(envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get()),
        dsv4_deepgemm_hc_prenorm=bool(envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()),
        dsv4_deepgemm_mega_gate=bool(envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()),
        cp_balanced_runs=_parse_flag_env("SGLANG_OPT_H200_CP_BALANCED_RUNS"),
        cp_moe_symm_min_rows=_parse_moe_symm_min_rows(),
        cp_local_router=_parse_flag_env("SGLANG_OPT_H200_CP_LOCAL_ROUTER"),
        cp_local_router_6k=route_6k,
        cp_local_router_table=MappingProxyType(router_table),
        cp_local_router_pad_buckets=_parse_local_router_pad_buckets(),
        cp_overlap_quant=_parse_flag_env("SGLANG_OPT_H200_CP_MOE_OVERLAP_QUANT"),
        cp_single_shot_max_rows=_parse_nonneg_int_env(
            "SGLANG_OPT_H200_CP_MOE_SINGLE_SHOT_MAX_ROWS", 0
        ),
        cp_overlap_quant_min_rows=_parse_nonneg_int_env(
            "SGLANG_OPT_H200_CP_MOE_OVERLAP_QUANT_MIN_ROWS", 0
        ),
        cp_prefer_bf16_gather=_parse_flag_env(
            "SGLANG_OPT_H200_CP_MOE_PREFER_BF16_GATHER"
        ),
        cp_tp1_local_shared=_parse_strict_bool_env(
            "SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED", False
        ),
        cp_tp1_fp8_gather=_parse_strict_bool_env(
            "SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED_FP8_GATHER", True
        ),
        humming_moe_gemm_type_str=envs.SGLANG_HUMMING_MOE_GEMM_TYPE.get().lower(),
        humming_moe02_dual_align=_parse_flag_env("SGLANG_OPT_H200_MOE02_DUAL_ALIGN"),
        fp8_wo_a_swapab=_parse_flag_env("SGLANG_OPT_H200_WO_A_SWAPAB"),
        fp8_wo_a_swapab_max_m=_parse_wo_a_swapab_max_m(),
    )
    _ACTIVE_SNAPSHOT = snap
    return snap


# ---------------------------------------------------------------------------
# Capture-safe, non-reentrant, recording-device ExclusiveEventLane
# ---------------------------------------------------------------------------


def is_capturing() -> bool:
    """Return True if CUDA graph capture is active (or capture API missing)."""
    if torch is None:
        return True
    cuda = getattr(torch, "cuda", None)
    fn = getattr(cuda, "is_current_stream_capturing", None)
    if not callable(fn):
        return True
    return bool(fn())


def stream_device_index(stream: Any) -> int:
    """Resolve the integer CUDA device index of ``stream``."""
    dev_idx = getattr(stream, "device_index", None)
    if dev_idx is not None:
        return int(dev_idx)
    dev = getattr(stream, "device", None)
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    if torch is not None:
        cur_dev = getattr(getattr(torch, "cuda", None), "current_device", None)
        if callable(cur_dev):
            return int(cur_dev())
    return 0


def alloc_event_on_device(device_idx: int) -> Any:
    """Allocate a ``torch.cuda.Event`` on ``device_idx`` (the recording device)."""
    cuda = torch.cuda
    dev_ctx = getattr(cuda, "device", None)
    cur_dev_fn = getattr(cuda, "current_device", None)
    if callable(dev_ctx):
        need_switch = True
        if callable(cur_dev_fn):
            try:
                need_switch = int(cur_dev_fn()) != device_idx
            except Exception:
                need_switch = True
        if need_switch:
            with dev_ctx(device_idx):
                return cuda.Event()
    return cuda.Event()


def best_effort_stock_join(
    dst: Any,
    srcs: Sequence[Any],
    *,
    lane: Optional["ExclusiveEventLane"] = None,
) -> None:
    """Best-effort innermost-first stock join of side streams on abnormal exit.

    Never masks the primary exception; retires ``lane`` if any join fails.
    """
    if dst is None:
        if lane is not None:
            lane.retire()
        return
    for src in reversed(srcs):
        if src is None:
            continue
        try:
            dst.wait_stream(src)
        except BaseException:
            if lane is not None:
                lane.retire()
            logger.error(
                "[W17-LAUNCH-SLIM] Best-effort side-stream join failed during exception cleanup",
                exc_info=True,
            )


def best_effort_stock_join_current_stream(
    srcs: Sequence[Any],
    *,
    lane: Optional["ExclusiveEventLane"] = None,
) -> None:
    """Resolve current stream safely and best-effort stock-join ``srcs`` onto it.

    Protects the ``torch.cuda.current_stream()`` lookup itself so a secondary
    lookup failure during abnormal exit retires ``lane`` and never masks the
    primary exception.
    """
    try:
        dst = torch.cuda.current_stream()
    except BaseException:
        if lane is not None:
            lane.retire()
        logger.error(
            "[W17-LAUNCH-SLIM] Best-effort side-stream join failed to resolve current stream",
            exc_info=True,
        )
        return
    best_effort_stock_join(dst, srcs, lane=lane)


class ExclusiveEventLane:
    """Private non-reentrant preallocated CUDA Event bundle for one launch lane.

    - Owned by a specific layer instance, stream tuple, or stats stream (zero
      global mutable site sharing across concurrent model contexts).
    - ``try_acquire(generation)`` atomically claims exclusive ownership under
      ``_state_lock`` (with owner-thread validation on ``release()``): if an
      overlapping, concurrent, or nested producer enters while the lane is held
      or being claimed simultaneously, only one acquires ``True`` and all
      others fall back to private stock ``wait_stream`` / ``record_event`` so
      pending events are NEVER overwritten before their waits are submitted.
    - Every event (fork, deferred record, join) is allocated strictly on the
      **recording** (source) stream's device.
    """

    __slots__ = (
        "generation",
        "_state_lock",
        "_in_use",
        "_owner_tid",
        "_retired",
        "_fork_events",
        "_join_events",
        "_named_events",
    )

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self._state_lock = threading.Lock()
        self._in_use = False
        self._owner_tid: Optional[int] = None
        self._retired = False
        self._fork_events: dict[int, Any] = {}
        self._join_events: dict[Tuple[int, int], Any] = {}
        self._named_events: dict[Tuple[Any, int], Any] = {}

    @property
    def retired(self) -> bool:
        return self._retired

    def try_acquire(self, generation: int) -> bool:
        if self._retired or self.generation != generation or self._in_use:
            return False
        if is_capturing():
            return False
        with self._state_lock:
            if self._retired or self.generation != generation or self._in_use:
                return False
            self._in_use = True
            self._owner_tid = threading.get_ident()
            return True

    def release(self) -> None:
        tid = threading.get_ident()
        with self._state_lock:
            if self._in_use and self._owner_tid == tid:
                self._in_use = False
                self._owner_tid = None

    def retire(self) -> None:
        with self._state_lock:
            self._retired = True

    def _get_fork_event(self, src_dev: int) -> Any:
        ev = self._fork_events.get(src_dev)
        if ev is None:
            ev = alloc_event_on_device(src_dev)
            self._fork_events[src_dev] = ev
        return ev

    def _get_join_event(self, idx: int, src_dev: int) -> Any:
        key = (idx, src_dev)
        ev = self._join_events.get(key)
        if ev is None:
            ev = alloc_event_on_device(src_dev)
            self._join_events[key] = ev
        return ev

    def _get_named_event(self, slot: Any, src_dev: int) -> Any:
        key = (slot, src_dev)
        ev = self._named_events.get(key)
        if ev is None:
            ev = alloc_event_on_device(src_dev)
            self._named_events[key] = ev
        return ev

    def fork(self, src: Any, dsts: Sequence[Any]) -> None:
        """1-to-N fork using 1 event allocated on ``src``'s recording device."""
        if not dsts:
            return
        ev = self._get_fork_event(stream_device_index(src))
        ev.record(src)
        for dst in dsts:
            dst.wait_event(ev)

    def join(self, dst: Any, srcs: Sequence[Any]) -> None:
        """N-to-1 join with each event allocated on its ``src`` recording device."""
        for idx, src in enumerate(srcs):
            ev = self._get_join_event(idx, stream_device_index(src))
            ev.record(src)
            dst.wait_event(ev)

    def record_event(self, src: Any, *, slot: Any) -> Any:
        """Record a private named event allocated on ``src``'s recording device."""
        ev = self._get_named_event(slot, stream_device_index(src))
        ev.record(src)
        return ev

    def wait_stream(self, dst: Any, src: Any, *, slot: Any) -> None:
        """1-to-1 stream dependency allocated on ``src``'s recording device."""
        ev = self._get_named_event(slot, stream_device_index(src))
        ev.record(src)
        dst.wait_event(ev)

    def cleanup_on_error(self, dst: Any, srcs: Sequence[Any]) -> None:
        """Best-effort stock join of side streams on exception; retires on failure."""
        best_effort_stock_join(dst, srcs, lane=self)

    def cleanup_current_stream_on_error(self, srcs: Sequence[Any]) -> None:
        """Resolve current stream safely and stock-join ``srcs`` on exception."""
        best_effort_stock_join_current_stream(srcs, lane=self)


def get_instance_lane(
    owner: Any, attr_name: str, snap: LaunchSlimSnapshot
) -> ExclusiveEventLane:
    """Get or create a generation-bound ``ExclusiveEventLane`` on ``owner``."""
    lane = getattr(owner, attr_name, None)
    if lane is not None and lane.generation == snap.generation:
        return lane
    with _LANE_INIT_LOCK:
        lane = getattr(owner, attr_name, None)
        if lane is None or lane.generation != snap.generation:
            lane = ExclusiveEventLane(snap.generation)
            setattr(owner, attr_name, lane)
        return lane


def get_wo_a_lane(snap: LaunchSlimSnapshot) -> ExclusiveEventLane:
    """Return the generation-bound non-reentrant ``ExclusiveEventLane`` for wo_a.

    Serial calls (including calls with fresh stream wrapper objects) reuse the
    preallocated lane with 0 steady-state Event allocations. Any nested or
    concurrent caller sees ``lane.try_acquire(...) == False`` and falls back to
    stock ``wait_stream`` without ever overwriting an in-flight event.
    """
    global _WOA_PRIMARY_LANE
    lane = _WOA_PRIMARY_LANE
    if lane is not None and lane.generation == snap.generation:
        return lane
    with _LANE_INIT_LOCK:
        lane = _WOA_PRIMARY_LANE
        if lane is None or lane.generation != snap.generation:
            lane = ExclusiveEventLane(snap.generation)
            _WOA_PRIMARY_LANE = lane
        return lane


def get_mhc_stats_lane(
    snap: LaunchSlimSnapshot, stats_stream: Any
) -> Optional[ExclusiveEventLane]:
    """Return a per-``stats_stream`` ``ExclusiveEventLane`` (bounded, C-stream safe)."""
    dev = stream_device_index(stats_stream)
    raw = getattr(stats_stream, "cuda_stream", None)
    handle = int(raw) if raw is not None else id(stats_stream)
    key = (snap.generation, dev, handle)
    lane = _MHC_LANES.get(key)
    if lane is not None:
        return lane
    with _LANE_INIT_LOCK:
        lane = _MHC_LANES.get(key)
        if lane is not None:
            return lane
        if len(_MHC_LANES) >= _MAX_MHC_LANES:
            return None
        lane = ExclusiveEventLane(snap.generation)
        _MHC_LANES[key] = lane
        return lane
