"""Wave 17 P-side pre-launch index snapshot & bounded static pinned pools (v7).

Eliminates synchronous GPU->CPU D2H stalls in ``process_batch_result`` and
repeated ``pin_memory=True`` host allocations in ``maybe_send_cached_prefix_chunk``
WITHOUT scheduling any GPU compute kernel after Batch N+1 starts on
``forward_stream`` (strictly orthogonal to the permanently dropped #52 v2/v3).

Key v7 safety & lifecycle guarantees:
- **Protected stock classes untouched & zero OFF snapshot tracking (P1-1 / P2-1)**:
  Stock ``ReqToTokenPool`` (including ``HybridMambaDecodeReqToTokenPool``),
  ``SWATokenToKVPoolAllocator``, ``CommonKVSender``, ``SWAComponent``, and all
  28/28 protected JSONs are 0-diff. When disabled (after the mandatory 1x startup
  vote) or on Decode, OFF installs no new snapshot trackers, history deques,
  pinned pools/budgets, capture calls, or instance wrappers. Transport executor
  future/token tracking in ``MooncakeKVManager`` remains active independently of
  this switch, and any earlier ON failed-sync quarantine persists across role
  changes.
- **Single canonical 8-rank startup consensus**: Enforces
  ``REQUIRED_PREFILL_TP_SIZE == 8`` on the canonical full ``tp_cpu_group`` once
  at startup with a single 2-int ``[enabled, parse_error]`` ``all_reduce(SUM)``
  (0 per-step Gloo).
- **Release-before-clear exit-safe RLock/Condition & TLS depth guards (P0-1 / P1-2)**:
  ``_SafeLockGuard`` and ``_SafeCondGuard`` release RLock-backed locks BEFORE
  clearing ``held`` with idempotent outer fallback; ``_TLSDepthScope`` restores
  the saved absolute ``prev_depth`` BEFORE clearing ``active`` with outer
  ``_TLSDepthFallback`` at every production call site (0 uncovered NOPs).
- **Writer-token Seqlock + pre-mutation Triton provenance + joint publication
  revalidation (P0-2 / P0-3)**:
  Every ``ReqToTokenPool`` write/clear, Triton ``write_cache_indices`` launch,
  and SWA mapping mutation registers an active writer token and advances epochs
  STRICTLY BEFORE mutating state, then advances epochs and discards its token
  idempotently on exit. Capture rejects any active writer or mid-capture change;
  publication jointly revalidates KV provenance + SWA epochs before ``send()``.
- **Single-source-of-truth per-allocation budget ledger (P1-3)**:
  ``PinnedHostByteBudget`` tracks every pinned allocation by unique token
  through ``ACTIVE -> QUARANTINED -> RETIRED``. State transitions are single
  atomic mutations (never zeroing live quarantined bytes), and pools retire
  tokens in the budget strictly BEFORE dropping slot/overflow references.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover - runtime always includes NumPy
    np = None

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-CPU unit tests without torch
    torch = None

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Canonical H200 CP8/TP8 prefill group size strictly enforced at startup (P1-1).
REQUIRED_PREFILL_TP_SIZE = 8

# Unified hard pinned host byte ceiling across BOTH pools + overflow + quarantine.
DEFAULT_MAX_PINNED_BYTES = 8 * 1024 * 1024  # 8 MiB hard cap (<< 16 MiB)

DEFAULT_PRELAUNCH_RING_SLOTS = 4
DEFAULT_PRELAUNCH_SLOT_CAPACITY = 65536  # 65,536 int32 = 256 KiB / slot (1.0 MiB max)

DEFAULT_EARLY_SEND_MAX_SLOTS = 32
DEFAULT_EARLY_SEND_SLOT_CAPACITY = 4096  # 4,096 int32 = 16 KiB / slot
DEFAULT_EARLY_SEND_MAX_POOLED_NUMEL = 32768  # max 128 KiB / slot (<= 4.0 MiB pooled)


def _dtype_itemsize(dtype: object) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    np_dt = getattr(dtype, "np_dtype", None)
    if np_dt is not None and np is not None:
        return int(np.dtype(np_dt).itemsize)
    if torch is not None:
        if dtype in (getattr(torch, "int64", None), getattr(torch, "float64", None)):
            return 8
        if dtype in (getattr(torch, "int32", None), getattr(torch, "float32", None)):
            return 4
        if dtype in (getattr(torch, "int16", None), getattr(torch, "float16", None)):
            return 2
        if dtype in (getattr(torch, "int8", None), getattr(torch, "uint8", None)):
            return 1
    return 4


def parse_prelaunch_snapshot_env() -> bool:
    """Strictly parse ``SGLANG_OPT_H200_P_PRELAUNCH_INDEX_SNAPSHOT`` once at startup."""
    return bool(envs.SGLANG_OPT_H200_P_PRELAUNCH_INDEX_SNAPSHOT.get())


def resolve_and_verify_prelaunch_snapshot_gate(
    *,
    tp_cpu_group: object = None,
    expected_tp_size: Optional[int] = None,
    expected_cp_size: Optional[int] = None,
    expected_attn_tp_size: Optional[int] = None,
    required_world_size: int = REQUIRED_PREFILL_TP_SIZE,
    tp_group_ranks: Optional[Any] = None,
    subgroup_ranks: tuple[Any, ...] = (),
    all_reduce_sum_fn: Optional[Callable[[list[int], object], list[int]]] = None,
    world_size_fn: Optional[Callable[[object], int]] = None,
) -> bool:
    """Resolve the master gate once at startup with a SINGLE canonical TP SUM vote.

    - Strictly enforces ``required_world_size`` (default ``REQUIRED_PREFILL_TP_SIZE == 8``)
      and rejects missing/singleton/mismatched groups fail-closed when ON.
    - Never gates collective participation on the local flag or topology checks
      when a multi-rank ``tp_cpu_group`` exists (prevents rank hangs on OFF/ON
      or peer parse errors).
    - Encodes local parse errors in the same 2-int ``SUM`` vote so all ranks
      fail synchronously on invalid configuration.
    - Strictly accepts ``total_enabled == 0`` (OFF) or ``total_enabled == group_ws``
      (all ranks ON), with zero per-step Gloo collectives and zero hot-path env reads.
    """
    if required_world_size is None or int(required_world_size) <= 0:
        raise ValueError(
            f"required_world_size must be positive, got {required_world_size!r}"
        )
    required_ws = int(required_world_size)

    parse_cap = _CatchExc(ValueError)
    local_flag = False
    with parse_cap:
        local_flag = parse_prelaunch_snapshot_env()
    parse_error = parse_cap.exc

    if tp_cpu_group is None:
        if parse_error is not None:
            raise parse_error
        if not local_flag:
            return False
        logger.warning(
            "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: canonical tp_cpu_group "
            "is missing (expected_tp_size=%s, required_world_size=%s).",
            expected_tp_size,
            required_ws,
        )
        return False

    use_torch_dist = all_reduce_sum_fn is None or world_size_fn is None
    if use_torch_dist:
        dist_mod = getattr(torch, "distributed", None) if torch is not None else None
        if (
            dist_mod is None
            or not dist_mod.is_available()
            or not dist_mod.is_initialized()
        ):
            if parse_error is not None:
                raise parse_error
            if local_flag:
                logger.warning(
                    "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: "
                    "torch.distributed is not initialized."
                )
            return False
        world_size_fn = dist_mod.get_world_size

        def _torch_sum(vals: list[int], group: object) -> list[int]:
            t = torch.tensor(vals, dtype=torch.int32, device="cpu")
            dist_mod.all_reduce(t, op=dist_mod.ReduceOp.SUM, group=group)
            return [int(x) for x in t.tolist()]

        all_reduce_sum_fn = _torch_sum

    group_ws = int(world_size_fn(tp_cpu_group))
    vote = [1 if local_flag else 0, 1 if parse_error is not None else 0]
    if group_ws > 1:
        total_enabled, total_errors = all_reduce_sum_fn(vote, tp_cpu_group)
    else:
        total_enabled, total_errors = vote

    if total_errors > 0:
        if parse_error is not None:
            raise parse_error
        raise ValueError(
            "SGLANG_OPT_H200_P_PRELAUNCH_INDEX_SNAPSHOT failed strict boolean "
            "parsing on a peer rank; all ranks aborting synchronously."
        )

    if total_enabled == 0:
        return False

    if total_enabled != group_ws:
        raise RuntimeError(
            "SGLANG_OPT_H200_P_PRELAUNCH_INDEX_SNAPSHOT mismatch across canonical "
            f"TP group: enabled={total_enabled}/{group_ws}, local={local_flag}. "
            "All ranks must agree."
        )

    if group_ws != required_ws:
        logger.warning(
            "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: canonical tp_cpu_group "
            "world_size=%s != required_world_size=%s.",
            group_ws,
            required_ws,
        )
        return False
    if expected_tp_size is None or int(expected_tp_size) != group_ws:
        logger.warning(
            "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: canonical tp_cpu_group "
            "world_size=%s != expected_tp_size=%s.",
            group_ws,
            expected_tp_size,
        )
        return False
    if (
        expected_cp_size is None
        or expected_attn_tp_size is None
        or int(expected_cp_size) * int(expected_attn_tp_size) != group_ws
    ):
        logger.warning(
            "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: cp(%s) * attn_tp(%s) "
            "!= canonical tp_cpu_group world_size(%s).",
            expected_cp_size,
            expected_attn_tp_size,
            group_ws,
        )
        return False
    if tp_group_ranks is not None:
        tp_rank_set = set(tp_group_ranks)
        if len(tp_rank_set) != group_ws:
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: tp_group_ranks "
                "len=%s != canonical world_size=%s.",
                len(tp_rank_set),
                group_ws,
            )
            return False
        for sub in subgroup_ranks:
            if sub is not None and not set(sub).issubset(tp_rank_set):
                logger.warning(
                    "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: subgroup ranks "
                    "%s not contained in canonical tp_group_ranks %s.",
                    sub,
                    sorted(tp_rank_set),
                )
                return False
    return True


# ---------------------------------------------------------------------------
# Zero-NOP exit-safe lock and thread-local depth scope primitives (P0-1/P1-2)
# ---------------------------------------------------------------------------

class _IgnoreUnlocked:
    """Zero-NOP suppressor for idempotent RLock release retry in fallback."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return exc_type is RuntimeError


_IGNORE_UNLOCKED = _IgnoreUnlocked()


class _CatchExc:
    """Zero-NOP exception capture context manager (eliminates CPython 3.12 try: NOP)."""

    __slots__ = ("_exc_types", "exc")

    def __init__(self, exc_types: Any = BaseException):
        self._exc_types = exc_types
        self.exc: Optional[BaseException] = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None and issubclass(exc_type, self._exc_types):
            self.exc = exc_val
            return True
        return False


class _SafeLockGuard:
    """Exit-safe lock guard resilient to line, return, AND C-return (``c_return``)
    interruptions on RLock/Condition without stranding or double-releasing an
    outer re-entrant holder (P1-2)."""

    __slots__ = ("_lock", "_depth_fn", "_entry_depth", "held")

    def __init__(self, lock: Any):
        self._lock = lock
        self.held: list = []
        base = getattr(lock, "_lock", lock)
        rec_fn = getattr(base, "_recursion_count", None)
        if callable(rec_fn):
            self._depth_fn = rec_fn
            self._entry_depth: int = rec_fn()
        else:
            self._depth_fn = self.held.__len__
            self._entry_depth = 0

    def __enter__(self):
        self._entry_depth = self._depth_fn()
        self.held.append(self._lock.acquire())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._depth_fn() > self._entry_depth:
            (self._lock.release(), self.held.clear())


class _FallbackRelease:
    """Outer fallback companion for ``_SafeLockGuard`` (0 uncovered NOPs)."""

    __slots__ = ("_g",)

    def __init__(self, guard: _SafeLockGuard):
        self._g = guard

    def __enter__(self):
        return self._g

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._g._depth_fn() > self._g._entry_depth:
            with _IGNORE_UNLOCKED:
                (self._g._lock.release(), self._g.held.clear())


def _run_locked(lock: Any, fn: Callable[..., Any], *args: Any) -> Any:
    """Execute ``fn(*args)`` holding ``lock`` with 0 uncovered NOPs and
    guaranteed release even if a BaseException hits guard/``with``-exit."""
    g = _SafeLockGuard(lock)
    with _FallbackRelease(g):
        with g:
            res = fn(*args)
    return res


class _TLSDepthScope:
    """Per-thread re-entrant depth scope with restore-before-clear & 0 NOPs (P0-1)."""

    __slots__ = ("_tls", "_attr", "_prev", "active")

    def __init__(self, tls: threading.local, attr: str):
        self._tls = tls
        self._attr = attr
        self._prev = 0
        self.active = False

    def __enter__(self):
        prev = getattr(self._tls, self._attr, 0)
        self._prev = prev
        self.active = True
        setattr(self._tls, self._attr, prev + 1)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.active:
            # Restore absolute saved depth BEFORE clearing active (idempotent!).
            setattr(self._tls, self._attr, self._prev)
            self.active = False


class _TLSDepthFallback:
    """Outer fallback restoring ``_TLSDepthScope`` if exit or ``with``-exit faults."""

    __slots__ = ("_scope",)

    def __init__(self, scope: _TLSDepthScope):
        self._scope = scope

    def __enter__(self):
        return self._scope

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._scope.active:
            setattr(self._scope._tls, self._scope._attr, self._scope._prev)
            self._scope.active = False


# ---------------------------------------------------------------------------
# Instance-scoped ReqToTokenPool write tracker with writer-token seqlock (P0-2/P0-3)
# ---------------------------------------------------------------------------

class _ReqWriteScope:
    """Zero-NOP seqlock scope for ``ReqToTokenWriteTracker`` mutations."""

    __slots__ = ("_tracker", "_targets", "_tok", "active")

    def __init__(
        self,
        tracker: "ReqToTokenWriteTracker",
        targets: tuple[bool, list[tuple[int, Optional[int]]]],
    ):
        self._tracker = tracker
        self._targets = targets
        self._tok = object()
        self.active = False

    def __enter__(self):
        self.active = True
        _run_locked(
            self._tracker._seq_lock,
            self._tracker._begin_write_locked,
            self._targets,
            self._tok,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.active:
            _run_locked(
                self._tracker._seq_lock,
                self._tracker._end_write_locked,
                self._targets,
                self._tok,
            )
            self.active = False


class _ReqWriteFallback:
    """Outer fallback ensuring ``_ReqWriteScope`` finishes seqlock exit cleanly."""

    __slots__ = ("_scope",)

    def __init__(self, scope: _ReqWriteScope):
        self._scope = scope

    def __enter__(self):
        return self._scope

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._scope.active:
            _run_locked(
                self._scope._tracker._seq_lock,
                self._scope._tracker._end_write_locked,
                self._scope._targets,
                self._scope._tok,
            )
            self._scope.active = False


class ReqToTokenWriteTracker:
    """Per-row monotonic seqlock write provenance installed ONLY on enabled Prefill pools."""

    def __init__(self, alloc_size: int):
        self._alloc_size = int(alloc_size)
        self._seq_lock = threading.RLock()
        self._global_write_epoch: int = 0
        self._global_writers: set[object] = set()
        self._global_state: tuple[int, bool] = (0, False)
        self._row_write_seq: list[int] = [0] * self._alloc_size
        self._row_state: list[tuple[int, bool]] = [(0, False)] * self._alloc_size
        self._row_writers: dict[int, set[object]] = {}
        self._row_write_cols: list[deque] = [
            deque(maxlen=16) for _ in range(self._alloc_size)
        ]

    def _classify_indices(
        self, indices: Any
    ) -> tuple[bool, list[tuple[int, Optional[int]]]]:
        int_types = (int, np.integer) if np is not None else (int,)
        if isinstance(indices, tuple) and len(indices) == 2:
            row, col = indices
            if isinstance(row, int_types):
                r = int(row)
                if 0 <= r < self._alloc_size:
                    if isinstance(col, slice):
                        step_ok = col.step is None or (
                            isinstance(col.step, int_types) and int(col.step) > 0
                        )
                        start_ok = col.start is None or (
                            isinstance(col.start, int_types) and int(col.start) >= 0
                        )
                        if step_ok and start_ok:
                            col_start: Optional[int] = (
                                0 if col.start is None else int(col.start)
                            )
                        else:
                            col_start = None
                    elif isinstance(col, int_types) and int(col) >= 0:
                        col_start = int(col)
                    else:
                        col_start = None
                    return (False, [(r, col_start)])
        return (True, [])

    def _classify_triton_rows(
        self, req_pool_indices_cpu: Any, col_start: int
    ) -> tuple[bool, list[tuple[int, Optional[int]]]]:
        if isinstance(req_pool_indices_cpu, (list, tuple)):
            rows = req_pool_indices_cpu
        elif hasattr(req_pool_indices_cpu, "tolist"):
            rows = req_pool_indices_cpu.tolist()
        else:
            rows = list(req_pool_indices_cpu)
        hit_global = False
        row_targets: list[tuple[int, Optional[int]]] = []
        seen: set[int] = set()
        for row in rows:
            r = int(row)
            if 0 <= r < self._alloc_size:
                if r not in seen:
                    seen.add(r)
                    row_targets.append((r, col_start))
            else:
                hit_global = True
        return (hit_global, row_targets)

    def _begin_write_locked(
        self,
        targets: tuple[bool, list[tuple[int, Optional[int]]]],
        tok: object,
    ) -> None:
        hit_global, row_targets = targets
        if hit_global:
            self._global_writers.add(tok)
            self._global_write_epoch += 1
            self._global_state = (self._global_write_epoch, True)
        for r, col_start in row_targets:
            ws = self._row_writers.get(r)
            if ws is None:
                ws = set()
                self._row_writers[r] = ws
            ws.add(tok)
            new_seq = self._row_write_seq[r] + 1
            self._row_write_seq[r] = new_seq
            self._row_write_cols[r].append(col_start)
            self._row_state[r] = (new_seq, True)

    def _end_write_locked(
        self,
        targets: tuple[bool, list[tuple[int, Optional[int]]]],
        tok: object,
    ) -> None:
        hit_global, row_targets = targets
        for r, col_start in row_targets:
            ws = self._row_writers.get(r)
            if ws is not None and tok in ws:
                new_seq = self._row_write_seq[r] + 1
                self._row_write_seq[r] = new_seq
                self._row_write_cols[r].append(col_start)
                ws.discard(tok)
                if not ws:
                    self._row_writers.pop(r, None)
                    self._row_state[r] = (new_seq, False)
                else:
                    self._row_state[r] = (new_seq, True)
        if hit_global and tok in self._global_writers:
            self._global_write_epoch += 1
            self._global_writers.discard(tok)
            self._global_state = (self._global_write_epoch, bool(self._global_writers))

    def run_tracked_write(
        self, indices: Any, write_fn: Callable[..., Any], values: Any
    ) -> Any:
        targets = self._classify_indices(indices)
        sc = _ReqWriteScope(self, targets)
        with _ReqWriteFallback(sc):
            with sc:
                res = write_fn(indices, values)
        return res

    def run_tracked_clear(self, clear_fn: Callable[[], Any]) -> Any:
        sc = _ReqWriteScope(self, (True, []))
        with _ReqWriteFallback(sc):
            with sc:
                res = clear_fn()
        return res

    def run_triton_row_writes(
        self,
        req_pool_indices_cpu: Any,
        launch_fn: Callable[[], Any],
        *,
        col_start: int = 0,
    ) -> Any:
        """Record Triton writes STRICTLY BEFORE dispatch and close seqlock on exit (P0-2/P0-3)."""
        targets = self._classify_triton_rows(req_pool_indices_cpu, col_start)
        sc = _ReqWriteScope(self, targets)
        with _ReqWriteFallback(sc):
            with sc:
                res = launch_fn()
        return res

    def record_write(self, indices: Any) -> None:
        targets = self._classify_indices(indices)
        tok = object()
        _run_locked(self._seq_lock, self._begin_write_locked, targets, tok)
        _run_locked(self._seq_lock, self._end_write_locked, targets, tok)

    def record_triton_row_writes(
        self, req_pool_indices_cpu: Any, *, col_start: int = 0
    ) -> None:
        """Record Triton writes faithfully (always col_start=0 for full-prefix kernels)."""
        targets = self._classify_triton_rows(req_pool_indices_cpu, col_start)
        tok = object()
        _run_locked(self._seq_lock, self._begin_write_locked, targets, tok)
        _run_locked(self._seq_lock, self._end_write_locked, targets, tok)

    def record_clear(self) -> None:
        targets: tuple[bool, list[tuple[int, Optional[int]]]] = (True, [])
        tok = object()
        _run_locked(self._seq_lock, self._begin_write_locked, targets, tok)
        _run_locked(self._seq_lock, self._end_write_locked, targets, tok)

    def row_write_seq(self, req_pool_idx: int) -> int:
        r = int(req_pool_idx)
        if 0 <= r < self._alloc_size:
            return self._row_write_seq[r]
        return -1

    def has_active_writer(self, req_pool_idx: int) -> bool:
        if self._global_writers:
            return True
        r = int(req_pool_idx)
        if r < 0 or r >= self._alloc_size:
            return True
        return bool(self._row_writers.get(r))

    def snapshot_clean_row_state(
        self, pool: Any, req_pool_idx: int
    ) -> Optional[tuple[int, int, int]]:
        """Capture ``(req_gen, global_epoch, row_seq)`` iff NO global or row
        writer is currently in progress (fail-closed P0-3)."""
        r = int(req_pool_idx)
        if r < 0 or r >= self._alloc_size:
            return None
        if self._global_writers or self._row_writers.get(r):
            return None
        req_generation = getattr(pool, "req_generation", None)
        if req_generation is None:
            return None
        req_gen = int(req_generation[r])
        global_epoch = self._global_write_epoch
        row_seq = self._row_write_seq[r]
        if (
            self._global_writers
            or self._row_writers.get(r)
            or self._global_write_epoch != global_epoch
            or self._row_write_seq[r] != row_seq
        ):
            return None
        return (req_gen, global_epoch, row_seq)

    def verified_prefix_clean_row_state(
        self,
        pool: Any,
        *,
        req_pool_idx: int,
        req_gen: int,
        global_epoch: int,
        row_seq: int,
        end_idx: int,
    ) -> Optional[tuple[int, bool]]:
        """Fail-closed seqlock check returning the exact verified ``_row_state[r]``
        tuple ``(cur_seq, False)`` iff ``req_to_token[req_pool_idx, :end_idx]``
        has NO active writer and was not written since ``(req_gen, global_epoch, row_seq)``."""
        r = int(req_pool_idx)
        if r < 0 or r >= self._alloc_size:
            return None
        g_state = self._global_state
        if g_state[1] or g_state[0] != global_epoch:
            return None
        r_state = self._row_state[r]
        if r_state[1]:
            return None
        req_generation = getattr(pool, "req_generation", None)
        if req_generation is None or int(req_generation[r]) != req_gen:
            return None
        cur_seq = r_state[0]
        delta = cur_seq - row_seq
        if delta == 0:
            if (int(req_generation[r]), self._global_state, self._row_state[r]) == (req_gen, g_state, r_state):
                return r_state
            return None
        history = self._row_write_cols[r]
        if delta < 0 or delta > len(history):
            return None
        hist_len = len(history)
        for idx in range(hist_len - delta, hist_len):
            col_start = history[idx]
            if col_start is None or col_start < end_idx:
                return None
        if (int(req_generation[r]), self._global_state, self._row_state[r]) == (req_gen, g_state, r_state):
            return r_state
        return None

    def is_prefix_clean(
        self,
        pool: Any,
        *,
        req_pool_idx: int,
        req_gen: int,
        global_epoch: int,
        row_seq: int,
        end_idx: int,
    ) -> bool:
        """Fail-closed seqlock check that ``req_to_token[req_pool_idx, :end_idx]``
        has NO active writer and was not written since ``(req_gen, global_epoch, row_seq)``."""
        return (
            self.verified_prefix_clean_row_state(
                pool,
                req_pool_idx=req_pool_idx,
                req_gen=req_gen,
                global_epoch=global_epoch,
                row_seq=row_seq,
                end_idx=end_idx,
            )
            is not None
        )


def install_req_to_token_write_tracker(pool: Any) -> Optional[ReqToTokenWriteTracker]:
    """Install write tracking ONLY on an enabled Prefill ``ReqToTokenPool`` instance."""
    existing = getattr(pool, "_w17_write_tracker", None)
    if existing is not None:
        return existing
    alloc_size = getattr(pool, "_alloc_size", None)
    if alloc_size is None:
        req_to_token = getattr(pool, "req_to_token", None)
        if req_to_token is None:
            return None
        alloc_size = int(req_to_token.shape[0])
    if getattr(pool, "req_generation", None) is None:
        return None
    if not callable(getattr(pool, "write", None)) or not callable(
        getattr(pool, "clear", None)
    ):
        return None

    tracker = ReqToTokenWriteTracker(int(alloc_size))
    had_write = "write" in pool.__dict__
    had_clear = "clear" in pool.__dict__
    orig_write = pool.write
    orig_clear = pool.clear

    def _tracked_write(indices, values):
        # Fail-closed seqlock: registers active writer & advances provenance
        # BEFORE orig_write, closes & advances again on exit (P0-3).
        return tracker.run_tracked_write(indices, orig_write, values)

    def _tracked_clear():
        return tracker.run_tracked_clear(orig_clear)

    pool._w17_orig_write = orig_write
    pool._w17_orig_clear = orig_clear
    pool._w17_had_write_attr = had_write
    pool._w17_had_clear_attr = had_clear
    pool._w17_write_tracker = tracker
    pool.write = _tracked_write
    pool.clear = _tracked_clear
    return tracker


def uninstall_req_to_token_write_tracker(pool: Any) -> None:
    """Restore stock methods on ``pool`` (used on role switch / teardown)."""
    if pool is None:
        return
    if hasattr(pool, "_w17_orig_write"):
        if getattr(pool, "_w17_had_write_attr", False):
            pool.write = pool._w17_orig_write
        else:
            pool.__dict__.pop("write", None)
        delattr(pool, "_w17_orig_write")
    if hasattr(pool, "_w17_had_write_attr"):
        delattr(pool, "_w17_had_write_attr")
    if hasattr(pool, "_w17_orig_clear"):
        if getattr(pool, "_w17_had_clear_attr", False):
            pool.clear = pool._w17_orig_clear
        else:
            pool.__dict__.pop("clear", None)
        delattr(pool, "_w17_orig_clear")
    if hasattr(pool, "_w17_had_clear_attr"):
        delattr(pool, "_w17_had_clear_attr")
    if hasattr(pool, "_w17_write_tracker"):
        delattr(pool, "_w17_write_tracker")
    if hasattr(pool, "_w17_swa_tracker"):
        delattr(pool, "_w17_swa_tracker")


# ---------------------------------------------------------------------------
# Instance-scoped SWA mapping owner & 3-epoch seqlock tracker (P0-1/P0-3/P2-3)
# ---------------------------------------------------------------------------

class _SWAWriteScope:
    """Zero-NOP writer-token seqlock scope for ``SWAEpochTracker`` mutations."""

    __slots__ = ("_tracker", "_kinds", "_tok", "active")

    def __init__(self, tracker: "SWAEpochTracker", kinds: tuple[str, ...]):
        self._tracker = tracker
        self._kinds = kinds
        self._tok = object()
        self.active = False

    def __enter__(self):
        if self._kinds:
            self.active = True
            _run_locked(
                self._tracker._seq_lock,
                self._tracker._begin_mutation_locked,
                self._kinds,
                self._tok,
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.active:
            _run_locked(
                self._tracker._seq_lock,
                self._tracker._end_mutation_locked,
                self._kinds,
                self._tok,
            )
            self.active = False


class _SWAWriteFallback:
    """Outer fallback ensuring ``_SWAWriteScope`` completes exit cleanly."""

    __slots__ = ("_scope",)

    def __init__(self, scope: _SWAWriteScope):
        self._scope = scope

    def __enter__(self):
        return self._scope

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._scope.active:
            _run_locked(
                self._scope._tracker._seq_lock,
                self._scope._tracker._end_mutation_locked,
                self._scope._kinds,
                self._scope._tok,
            )
            self._scope.active = False


class SWAEpochTracker:
    """Tracks three orthogonal mutation epochs on a proven SWA mapping owner
    with writer-token seqlocks and thread-local depth scopes (P0-1 / P0-3).

    - ``remap_epoch`` (+ ``_remap_writers``): any ``set_full_to_swa_mapping``
      outside fresh ``alloc*`` and ``clear()``. ALWAYS checked.
    - ``direct_clear_epoch`` (+ ``_direct_clear_writers``): any
      ``clear_full_to_swa_mapping`` or ``free_swa*`` outside a verified
      disjoint-release scope, plus ``clear()``. ALWAYS checked.
    - ``disjoint_free_epoch`` (+ ``_disjoint_free_writers``): ``free_swa*`` /
      ``clear_full_to_swa_mapping`` inside a verified disjoint-release scope.
      Checked whenever ``not private_suffix_guaranteed``.
    """

    def __init__(
        self,
        owner: Any,
        *,
        allocator: Any = None,
        model_window_size: Optional[int] = None,
    ):
        self.owner = owner
        self.allocator = allocator if allocator is not None else owner
        self.model_window_size: Optional[int] = (
            int(model_window_size)
            if model_window_size is not None and int(model_window_size) > 0
            else None
        )
        self._seq_lock = threading.RLock()
        self.remap_epoch: int = 0
        self.direct_clear_epoch: int = 0
        self.disjoint_free_epoch: int = 0
        self._remap_writers: set[object] = set()
        self._direct_clear_writers: set[object] = set()
        self._disjoint_free_writers: set[object] = set()
        self._state: tuple[int, int, int, bool, bool, bool] = (
            0,
            0,
            0,
            False,
            False,
            False,
        )
        self._tls = threading.local()

    @property
    def _alloc_depth(self) -> int:
        return getattr(self._tls, "alloc_depth", 0)

    @property
    def _disjoint_free_depth(self) -> int:
        return getattr(self._tls, "disjoint_free_depth", 0)

    def disjoint_free_scope(self) -> _TLSDepthScope:
        return _TLSDepthScope(self._tls, "disjoint_free_depth")

    def run_in_disjoint_free_scope(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        sc = _TLSDepthScope(self._tls, "disjoint_free_depth")
        with _TLSDepthFallback(sc):
            with sc:
                res = fn(*args, **kwargs)
        return res

    def _sync_state_locked(self) -> None:
        self._state = (
            self.remap_epoch,
            self.direct_clear_epoch,
            self.disjoint_free_epoch,
            bool(self._remap_writers),
            bool(self._direct_clear_writers),
            bool(self._disjoint_free_writers),
        )

    def _begin_mutation_locked(self, kinds: tuple[str, ...], tok: object) -> None:
        for k in kinds:
            if k == "remap":
                self._remap_writers.add(tok)
                self.remap_epoch += 1
            elif k == "direct_clear":
                self._direct_clear_writers.add(tok)
                self.direct_clear_epoch += 1
            elif k == "disjoint_free":
                self._disjoint_free_writers.add(tok)
                self.disjoint_free_epoch += 1
        self._sync_state_locked()

    def _end_mutation_locked(self, kinds: tuple[str, ...], tok: object) -> None:
        for k in kinds:
            if k == "remap" and tok in self._remap_writers:
                self.remap_epoch += 1
                self._remap_writers.discard(tok)
            elif k == "direct_clear" and tok in self._direct_clear_writers:
                self.direct_clear_epoch += 1
                self._direct_clear_writers.discard(tok)
            elif k == "disjoint_free" and tok in self._disjoint_free_writers:
                self.disjoint_free_epoch += 1
                self._disjoint_free_writers.discard(tok)
        self._sync_state_locked()

    def _run_mutation(
        self, kinds: tuple[str, ...], fn: Callable[..., Any], *args: Any
    ) -> Any:
        if not kinds:
            return fn(*args)
        sc = _SWAWriteScope(self, kinds)
        with _SWAWriteFallback(sc):
            with sc:
                res = fn(*args)
        return res

    def run_tracked_set_mapping(
        self, fn: Callable[..., Any], full_indices: Any, swa_indices: Any
    ) -> Any:
        kinds: tuple[str, ...] = (
            ("remap",) if getattr(self._tls, "alloc_depth", 0) == 0 else ()
        )
        return self._run_mutation(kinds, fn, full_indices, swa_indices)

    def run_tracked_clear_mapping(
        self, fn: Callable[..., Any], full_indices: Any
    ) -> Any:
        if getattr(self._tls, "alloc_depth", 0) > 0:
            kinds: tuple[str, ...] = ()
        elif getattr(self._tls, "disjoint_free_depth", 0) > 0:
            kinds = ("disjoint_free",)
        else:
            kinds = ("direct_clear",)
        return self._run_mutation(kinds, fn, full_indices)

    def run_tracked_free_swa(
        self, fn: Callable[..., Any], full_page_representatives: Any
    ) -> Any:
        kinds: tuple[str, ...] = (
            ("disjoint_free",)
            if getattr(self._tls, "disjoint_free_depth", 0) > 0
            else ("direct_clear",)
        )
        return self._run_mutation(kinds, fn, full_page_representatives)

    def run_tracked_pool_clear(self, fn: Callable[[], Any]) -> Any:
        return self._run_mutation(("remap", "direct_clear", "disjoint_free"), fn)

    def record_set_mapping(self) -> None:
        if getattr(self._tls, "alloc_depth", 0) == 0:
            tok = object()
            _run_locked(self._seq_lock, self._begin_mutation_locked, ("remap",), tok)
            _run_locked(self._seq_lock, self._end_mutation_locked, ("remap",), tok)

    def record_clear_mapping(self) -> None:
        if getattr(self._tls, "alloc_depth", 0) > 0:
            return
        k = (
            ("disjoint_free",)
            if getattr(self._tls, "disjoint_free_depth", 0) > 0
            else ("direct_clear",)
        )
        tok = object()
        _run_locked(self._seq_lock, self._begin_mutation_locked, k, tok)
        _run_locked(self._seq_lock, self._end_mutation_locked, k, tok)

    def record_free_swa(self) -> None:
        k = (
            ("disjoint_free",)
            if getattr(self._tls, "disjoint_free_depth", 0) > 0
            else ("direct_clear",)
        )
        tok = object()
        _run_locked(self._seq_lock, self._begin_mutation_locked, k, tok)
        _run_locked(self._seq_lock, self._end_mutation_locked, k, tok)

    def record_pool_clear(self) -> None:
        k = ("remap", "direct_clear", "disjoint_free")
        tok = object()
        _run_locked(self._seq_lock, self._begin_mutation_locked, k, tok)
        _run_locked(self._seq_lock, self._end_mutation_locked, k, tok)

    def snapshot_clean_epochs(
        self, *, private_suffix_guaranteed: bool
    ) -> Optional[tuple[int, int, int]]:
        """Return ``(remap, direct_clear, disjoint_free)`` iff NO relevant SWA
        writer is currently in progress (fail-closed P0-3)."""
        if self._remap_writers or self._direct_clear_writers:
            return None
        if not private_suffix_guaranteed and self._disjoint_free_writers:
            return None
        ep = (
            self.remap_epoch,
            self.direct_clear_epoch,
            self.disjoint_free_epoch,
        )
        if not self.is_clean(
            remap_epoch=ep[0],
            direct_clear_epoch=ep[1],
            disjoint_free_epoch=ep[2],
            private_suffix_guaranteed=private_suffix_guaranteed,
        ):
            return None
        return ep

    def is_clean(
        self,
        *,
        remap_epoch: int,
        direct_clear_epoch: int,
        disjoint_free_epoch: int,
        private_suffix_guaranteed: bool,
    ) -> bool:
        s = self._state
        if s[3] or s[0] != remap_epoch or s[4] or s[1] != direct_clear_epoch:
            return False
        if not private_suffix_guaranteed and (s[5] or s[2] != disjoint_free_epoch):
            return False
        return self._state == s


def resolve_swa_mapping_owner(allocator: Any) -> Optional[Any]:
    """Resolve the concrete ``SWATokenToKVPoolAllocator`` owning the mapping tensor.

    Unwraps known explicit delegates (e.g. ``DeepSeekV4HiSparseTokenToKVPoolAllocator``
    -> ``logical_attn_allocator``). Rejects virtual/unified allocators and
    unproven opaque wrappers fail-closed (returns None -> SWA fast-path OFF).
    """
    if allocator is None:
        return None
    kvcache = None
    get_kvcache = getattr(allocator, "get_kvcache", None)
    if callable(get_kvcache):
        kvcache = get_kvcache()
    if kvcache is None:
        return None
    expected_map = getattr(kvcache, "full_to_swa_index_mapping", None)
    if expected_map is None:
        return None

    cur = allocator
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        mro_names = {cls.__name__ for cls in type(cur).__mro__}
        if "UnifiedSWAAllocatorBase" in mro_names:
            return None
        if (
            "SWATokenToKVPoolAllocator" in mro_names
            and getattr(cur, "full_to_swa_index_mapping", None) is expected_map
            and callable(getattr(cur, "set_full_to_swa_mapping", None))
            and callable(getattr(cur, "clear_full_to_swa_mapping", None))
            and callable(getattr(cur, "clear", None))
        ):
            return cur
        cur = getattr(cur, "logical_attn_allocator", None)
    return None


def install_swa_epoch_tracker(
    allocator: Any,
    *,
    model_window_size: Optional[int] = None,
) -> Optional[SWAEpochTracker]:
    """Bind ``SWAEpochTracker`` on the proven SWA owner (ONLY on enabled Prefill)."""
    owner = resolve_swa_mapping_owner(allocator)
    if owner is None:
        return None
    existing = getattr(owner, "_w17_swa_epoch_tracker", None)
    if existing is not None:
        existing.allocator = allocator
        if model_window_size is not None and int(model_window_size) > 0:
            existing.model_window_size = int(model_window_size)
        return existing

    tracker = SWAEpochTracker(
        owner,
        allocator=allocator,
        model_window_size=model_window_size,
    )
    originals: dict[str, tuple[bool, Any]] = {}

    def _wrap_alloc(method_name: str) -> None:
        fn = getattr(owner, method_name, None)
        if not callable(fn):
            return
        originals[method_name] = (method_name in owner.__dict__, fn)

        def _wrapped(*args, **kwargs):
            sc = _TLSDepthScope(tracker._tls, "alloc_depth")
            with _TLSDepthFallback(sc):
                with sc:
                    res = fn(*args, **kwargs)
            return res

        setattr(owner, method_name, _wrapped)

    for alloc_name in (
        "alloc",
        "alloc_extend",
        "alloc_extend_paged",
        "alloc_extend_swa_tail",
    ):
        _wrap_alloc(alloc_name)

    orig_set = owner.set_full_to_swa_mapping
    originals["set_full_to_swa_mapping"] = (
        "set_full_to_swa_mapping" in owner.__dict__,
        orig_set,
    )

    def _tracked_set(full_indices, swa_indices):
        # Fail-closed seqlock: register active writer + advance remap_epoch
        # BEFORE orig_set, advance + discard on exit (P0-3).
        return tracker.run_tracked_set_mapping(orig_set, full_indices, swa_indices)

    owner.set_full_to_swa_mapping = _tracked_set

    orig_clear_map = owner.clear_full_to_swa_mapping
    originals["clear_full_to_swa_mapping"] = (
        "clear_full_to_swa_mapping" in owner.__dict__,
        orig_clear_map,
    )

    def _tracked_clear_map(full_indices):
        return tracker.run_tracked_clear_mapping(orig_clear_map, full_indices)

    owner.clear_full_to_swa_mapping = _tracked_clear_map

    orig_free_cuda = getattr(owner, "_free_swa_pages_cuda", None)
    if callable(orig_free_cuda):
        originals["_free_swa_pages_cuda"] = (
            "_free_swa_pages_cuda" in owner.__dict__,
            orig_free_cuda,
        )

        def _tracked_free_cuda(full_page_representatives):
            # Fail-closed seqlock: register active writer + advance epoch
            # BEFORE clearing SWA pages on device (P0-3).
            return tracker.run_tracked_free_swa(
                orig_free_cuda, full_page_representatives
            )

        owner._free_swa_pages_cuda = _tracked_free_cuda

    orig_clear = owner.clear
    originals["clear"] = ("clear" in owner.__dict__, orig_clear)

    def _tracked_clear():
        return tracker.run_tracked_pool_clear(orig_clear)

    owner.clear = _tracked_clear
    owner._w17_swa_orig_methods = originals
    owner._w17_swa_epoch_tracker = tracker
    return tracker


def uninstall_swa_epoch_tracker(tracker: Optional[SWAEpochTracker]) -> None:
    """Restore stock methods on the SWA owner (used on role switch / teardown)."""
    if tracker is None:
        return
    owner = tracker.owner
    originals = getattr(owner, "_w17_swa_orig_methods", None)
    if originals is not None:
        for name, (was_instance_attr, fn) in originals.items():
            if was_instance_attr:
                setattr(owner, name, fn)
            else:
                owner.__dict__.pop(name, None)
        delattr(owner, "_w17_swa_orig_methods")
    if hasattr(owner, "_w17_swa_epoch_tracker"):
        delattr(owner, "_w17_swa_epoch_tracker")


# ---------------------------------------------------------------------------
# Unified hard pinned host byte budget with per-allocation ledger (P1-3/P1-6)
# ---------------------------------------------------------------------------

@dataclass
class _BudgetEntry:
    """Single-source-of-truth lifecycle ledger entry for one pinned allocation.

    State transitions:
      ACTIVE (committed=False -> committed=True) -> QUARANTINED -> popped (RETIRED)
    Because ``total_bytes`` sums live entries in ``_ledger`` and ``ACTIVE ->
    QUARANTINED`` is a single atomic attribute flip, a live quarantined buffer
    can NEVER transiently drop to 0 charged bytes on any line interruption (P1-3).
    """

    kind: str  # "pooled" or "overflow"
    nbytes: int
    state: str = "ACTIVE"  # "ACTIVE" or "QUARANTINED"
    committed: bool = False
    pending_legacy_debit: bool = False


class PinnedHostByteBudget:
    """Thread-safe hard byte ceiling across ring, early-send pool, overflow & quarantine."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_PINNED_BYTES):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._ledger: dict[object, _BudgetEntry] = {}
        self._legacy_pooled: int = 0
        self._legacy_overflow: int = 0
        self._legacy_quarantined: int = 0
        self._admission_rejections: int = 0

    def _total_bytes_locked(self) -> int:
        return (
            self._legacy_pooled
            + self._legacy_overflow
            + self._legacy_quarantined
            + sum(e.nbytes for e in self._ledger.values())
        )

    def _pooled_bytes_locked(self) -> int:
        return self._legacy_pooled + sum(
            e.nbytes
            for e in self._ledger.values()
            if e.state == "ACTIVE" and e.kind == "pooled"
        )

    def _overflow_bytes_locked(self) -> int:
        return self._legacy_overflow + sum(
            e.nbytes
            for e in self._ledger.values()
            if e.state == "ACTIVE" and e.kind == "overflow"
        )

    def _quarantined_bytes_locked(self) -> int:
        return self._legacy_quarantined + sum(
            e.nbytes for e in self._ledger.values() if e.state == "QUARANTINED"
        )

    def _active_reservations_locked(self) -> dict[object, tuple[str, int]]:
        return {
            tok: (e.kind, e.nbytes)
            for tok, e in self._ledger.items()
            if not e.committed
        }

    @property
    def _active_reservations(self) -> dict[object, tuple[str, int]]:
        return _run_locked(self._lock, self._active_reservations_locked)

    @property
    def pooled_bytes(self) -> int:
        return _run_locked(self._lock, self._pooled_bytes_locked)

    @property
    def overflow_bytes(self) -> int:
        return _run_locked(self._lock, self._overflow_bytes_locked)

    @property
    def quarantined_bytes(self) -> int:
        return _run_locked(self._lock, self._quarantined_bytes_locked)

    @property
    def total_bytes(self) -> int:
        return _run_locked(self._lock, self._total_bytes_locked)

    @property
    def admission_rejections(self) -> int:
        return _run_locked(self._lock, lambda: self._admission_rejections)

    def try_reserve(self, nbytes: int, *, kind: str) -> bool:
        return self.try_reserve_kind(nbytes, kind=kind) is not None

    def _try_reserve_kind_locked(self, nbytes: int, kind: str) -> Optional[str]:
        if self._total_bytes_locked() + nbytes > self.max_bytes:
            self._admission_rejections += 1
            return None
        if kind == "pooled":
            self._legacy_pooled += nbytes
        else:
            self._legacy_overflow += nbytes
        return kind

    def try_reserve_kind(self, nbytes: int, *, kind: str) -> Optional[str]:
        if kind not in ("pooled", "overflow"):
            raise ValueError(f"Unknown reservation kind: {kind!r}")
        if nbytes <= 0:
            return kind
        return _run_locked(self._lock, self._try_reserve_kind_locked, nbytes, kind)

    def try_reserve_for_token(
        self, token: object, nbytes: int, *, kind: str
    ) -> bool:
        """Reserve ``nbytes`` under caller-owned ``token`` atomically in ``_ledger``."""
        if kind not in ("pooled", "overflow"):
            raise ValueError(f"Unknown reservation kind: {kind!r}")
        if nbytes <= 0:
            return True
        return _run_locked(
            self._lock, self._reserve_for_token_locked, token, nbytes, kind
        )

    def _reserve_for_token_locked(
        self, token: object, nbytes: int, kind: str
    ) -> bool:
        if self._total_bytes_locked() + nbytes > self.max_bytes:
            self._admission_rejections += 1
            return False
        self._ledger[token] = _BudgetEntry(
            kind=kind, nbytes=nbytes, state="ACTIVE", committed=False
        )
        return True

    def _commit_token_locked(self, token: object) -> None:
        entry = self._ledger.get(token)
        if entry is not None:
            entry.committed = True

    def commit_token(self, token: object) -> None:
        """Bind ``token`` to its owning slot/quarantine while keeping its ledger debit live."""
        _run_locked(self._lock, self._commit_token_locked, token)

    def _has_token_locked(self, token: object) -> bool:
        return token in self._ledger

    def has_token(self, token: object) -> bool:
        return _run_locked(self._lock, self._has_token_locked, token)

    def _is_token_quarantined_locked(self, token: object) -> bool:
        entry = self._ledger.get(token)
        return entry is not None and entry.state == "QUARANTINED"

    def is_token_quarantined(self, token: object) -> bool:
        return _run_locked(self._lock, self._is_token_quarantined_locked, token)

    def _retire_token_locked(self, token: object) -> int:
        entry = self._ledger.get(token)
        if entry is None:
            return 0
        if entry.pending_legacy_debit:
            if entry.kind == "pooled":
                self._legacy_pooled, entry.pending_legacy_debit = max(0, self._legacy_pooled - entry.nbytes), False
            else:
                self._legacy_overflow, entry.pending_legacy_debit = max(0, self._legacy_overflow - entry.nbytes), False
        self._ledger.pop(token, None)
        return entry.nbytes

    def retire_token(self, token: object) -> int:
        """Idempotently retire ANY live ledger entry (ACTIVE or QUARANTINED)."""
        return _run_locked(self._lock, self._retire_token_locked, token)

    def _release_token_locked(self, token: object) -> int:
        entry = self._ledger.pop(token, None)
        return 0 if entry is None else entry.nbytes

    def release_token(self, token: object) -> int:
        """Idempotently refund any live debit keyed by ``token`` (returns refunded bytes)."""
        return _run_locked(self._lock, self._release_token_locked, token)

    def _release_locked(self, nbytes: int, kind: str) -> None:
        if kind == "pooled":
            self._legacy_pooled = max(0, self._legacy_pooled - nbytes)
        elif kind == "overflow":
            self._legacy_overflow = max(0, self._legacy_overflow - nbytes)
        else:
            raise ValueError(f"Unknown release kind: {kind!r}")

    def release(self, nbytes: int, *, kind: str) -> None:
        if nbytes <= 0:
            return
        _run_locked(self._lock, self._release_locked, nbytes, kind)

    def _mark_quarantined_locked(
        self, nbytes: int, from_kind: str, token: Optional[object]
    ) -> None:
        if token is not None:
            entry = self._ledger.get(token)
            if entry is not None:
                # Single atomic state flip: total_bytes stays invariant!
                entry.state = "QUARANTINED"
                entry.committed = True
            return
        if from_kind == "pooled":
            self._legacy_quarantined += nbytes
            self._legacy_pooled = max(0, self._legacy_pooled - nbytes)
        elif from_kind == "overflow":
            self._legacy_quarantined += nbytes
            self._legacy_overflow = max(0, self._legacy_overflow - nbytes)
        else:
            raise ValueError(f"Unknown quarantine source kind: {from_kind!r}")

    def mark_quarantined(
        self, nbytes: int, *, from_kind: str, token: Optional[object] = None
    ) -> None:
        if nbytes <= 0:
            return
        _run_locked(
            self._lock, self._mark_quarantined_locked, nbytes, from_kind, token
        )

    def _adopt_legacy_quarantine_token_locked(
        self, token: object, nbytes: int, from_kind: str
    ) -> None:
        if from_kind not in ("pooled", "overflow"):
            raise ValueError(f"Unknown quarantine source kind: {from_kind!r}")
        entry = self._ledger.get(token)
        if entry is None:
            # Insert ledger entry FIRST with pending_legacy_debit=True so
            # total_bytes NEVER dips below live bytes AND any interruption before
            # the single-line debit below is idempotently completed on retire/retry.
            entry = _BudgetEntry(
                kind=from_kind,
                nbytes=nbytes,
                state="QUARANTINED",
                committed=True,
                pending_legacy_debit=True,
            )
            self._ledger[token] = entry
        if entry.pending_legacy_debit:
            if from_kind == "pooled":
                self._legacy_pooled, entry.pending_legacy_debit = max(0, self._legacy_pooled - entry.nbytes), False
            else:
                self._legacy_overflow, entry.pending_legacy_debit = max(0, self._legacy_overflow - entry.nbytes), False

    def adopt_legacy_quarantine_token(
        self, token: object, nbytes: int, *, from_kind: str
    ) -> None:
        """Convert legacy non-token reservation bytes into an idempotent
        per-entry QUARANTINED ledger token (P1-3)."""
        if nbytes <= 0:
            return
        _run_locked(
            self._lock,
            self._adopt_legacy_quarantine_token_locked,
            token,
            nbytes,
            from_kind,
        )

    def _retire_quarantined_locked(self, nbytes: int) -> None:
        self._legacy_quarantined = max(0, self._legacy_quarantined - nbytes)

    def retire_quarantined(self, nbytes: int) -> None:
        if nbytes <= 0:
            return
        _run_locked(self._lock, self._retire_quarantined_locked, nbytes)


# ---------------------------------------------------------------------------
# Pre-launch batch static pinned ring pool & snapshot
# ---------------------------------------------------------------------------

@dataclass
class _BatchRingSlot:
    tensor: object
    event: object
    dtype: object
    nbytes: int
    busy: bool = False
    quarantined: bool = False
    retiring: bool = False
    alloc_token: object = field(default_factory=object)


class _RingAcquireTx:
    """Zero-NOP rollback context manager for ``PrelaunchBatchRingPool.acquire``."""

    __slots__ = ("pool", "res_token", "pending_token", "out_holder", "slot")

    def __init__(
        self,
        pool: "PrelaunchBatchRingPool",
        res_token: object,
        pending_token: object,
        out_holder: Optional[list],
    ):
        self.pool = pool
        self.res_token = res_token
        self.pending_token = pending_token
        self.out_holder = out_holder
        self.slot: Optional[_BatchRingSlot] = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            _run_locked(
                self.pool._lock,
                self.pool._rollback_acquire_locked,
                self.res_token,
                self.pending_token,
                self.out_holder,
                self.slot,
            )


class PrelaunchBatchRingPool:
    """Bounded scheduler-thread-only static pinned ring pool for batch snapshots."""

    def __init__(
        self,
        *,
        num_slots: int = DEFAULT_PRELAUNCH_RING_SLOTS,
        slot_capacity: int = DEFAULT_PRELAUNCH_SLOT_CAPACITY,
        budget: Optional[PinnedHostByteBudget] = None,
        allocator: Optional[Callable[..., object]] = None,
        event_factory: Optional[Callable[[], object]] = None,
    ):
        if num_slots <= 0 or slot_capacity <= 0:
            raise ValueError("num_slots and slot_capacity must be positive")
        self.num_slots = num_slots
        self.slot_capacity = slot_capacity
        self.budget = budget if budget is not None else PinnedHostByteBudget()
        if allocator is None:
            if torch is None:
                raise RuntimeError("PyTorch is required when no allocator is provided")
            allocator = torch.empty
        if event_factory is None:
            if torch is None:
                raise RuntimeError(
                    "PyTorch is required when no event_factory is provided"
                )
            event_factory = torch.cuda.Event
        self._allocator = allocator
        self._event_factory = event_factory
        self._lock = threading.RLock()
        self._slots: list[_BatchRingSlot] = []
        self._pending_tokens: set[object] = set()
        self._pending_retire_tokens: set[object] = set()

    @property
    def _pending_slots(self) -> int:
        return _run_locked(self._lock, lambda: len(self._pending_tokens))

    @property
    def total_slots(self) -> int:
        return _run_locked(self._lock, lambda: len(self._slots))

    @property
    def busy_slots(self) -> int:
        return _run_locked(
            self._lock,
            lambda: sum(
                1 for s in self._slots if s.busy and not s.quarantined and not s.retiring
            ),
        )

    @property
    def quarantined_slots(self) -> int:
        return _run_locked(
            self._lock,
            lambda: sum(
                1
                for s in self._slots
                if s.quarantined or self.budget.is_token_quarantined(s.alloc_token)
            ),
        )

    @property
    def has_retained_allocations(self) -> bool:
        return _run_locked(
            self._lock,
            lambda: (
                bool(self._slots)
                or bool(self._pending_tokens)
                or bool(self._pending_retire_tokens)
            ),
        )

    def _acquire_reserve_locked(
        self,
        dtype: object,
        res_token: object,
        pending_token: object,
        out_holder: Optional[list],
        tx: _RingAcquireTx,
    ) -> Any:
        for existing in self._slots:
            if (
                not existing.busy
                and not existing.quarantined
                and not existing.retiring
                and not self._is_slot_quarantined_locked(existing)
                and existing.tensor is not None
                and existing.dtype == dtype
            ):
                tx.slot = existing
                existing.busy = True
                if out_holder is not None:
                    out_holder.append(existing)
                return existing
        if len(self._slots) + len(self._pending_tokens) >= self.num_slots:
            return None
        nbytes = self.slot_capacity * _dtype_itemsize(dtype)
        if not self.budget.try_reserve_for_token(
            res_token, nbytes, kind="pooled"
        ):
            return None
        self._pending_tokens.add(pending_token)
        return nbytes

    def _acquire_commit_locked(
        self,
        new_slot: _BatchRingSlot,
        res_token: object,
        pending_token: object,
        out_holder: Optional[list],
        tx: _RingAcquireTx,
    ) -> _BatchRingSlot:
        tx.slot = new_slot
        self._slots.append(new_slot)
        self.budget.commit_token(res_token)
        self._pending_tokens.discard(pending_token)
        if out_holder is not None:
            out_holder.append(new_slot)
        return new_slot

    def _rollback_acquire_locked(
        self,
        res_token: object,
        pending_token: object,
        out_holder: Optional[list],
        slot: Optional[_BatchRingSlot],
    ) -> None:
        self._pending_tokens.discard(pending_token)
        if out_holder is not None:
            out_holder.clear()
        if slot is not None and any(s is slot for s in self._slots):
            self.budget.commit_token(res_token)
            if not slot.retiring and not self._is_slot_quarantined_locked(slot):
                slot.busy = False
        else:
            self.budget.release_token(res_token)

    def acquire(
        self, dtype: object, *, out_holder: Optional[list] = None
    ) -> Optional[_BatchRingSlot]:
        """Acquire a pooled ring slot with 0 uncovered NOPs and exit-safe locks,
        protecting the full reservation-to-handoff interval (including budget
        helper returns, slot construction, list registration, and caller handoff
        via ``out_holder``) against any exception or interruption."""
        res_token = object()
        pending_token = object()
        tx = _RingAcquireTx(self, res_token, pending_token, out_holder)
        result: Optional[_BatchRingSlot] = None
        with tx:
            reuse_or_bytes = _run_locked(
                self._lock,
                self._acquire_reserve_locked,
                dtype,
                res_token,
                pending_token,
                out_holder,
                tx,
            )
            if reuse_or_bytes is None:
                result = None
            elif not isinstance(reuse_or_bytes, int):
                result = reuse_or_bytes
            else:
                tensor = self._allocator(
                    (self.slot_capacity,), dtype=dtype, device="cpu", pin_memory=True
                )
                event = self._event_factory()
                new_slot = _BatchRingSlot(
                    tensor=tensor,
                    event=event,
                    dtype=dtype,
                    nbytes=reuse_or_bytes,
                    busy=True,
                    alloc_token=res_token,
                )
                result = _run_locked(
                    self._lock,
                    self._acquire_commit_locked,
                    new_slot,
                    res_token,
                    pending_token,
                    out_holder,
                    tx,
                )
            return result

    def _release_slot_locked(self, slot: _BatchRingSlot) -> None:
        if not slot.retiring and not self._is_slot_quarantined_locked(slot):
            slot.busy = False

    def release(self, slot: Optional[_BatchRingSlot]) -> None:
        if slot is None:
            return
        _run_locked(self._lock, self._release_slot_locked, slot)

    def _quarantine_slot_locked(self, slot: _BatchRingSlot) -> None:
        # Transition budget ledger FIRST (atomic ACTIVE -> QUARANTINED; never 0B!).
        self.budget.mark_quarantined(
            slot.nbytes, from_kind="pooled", token=slot.alloc_token
        )
        slot.quarantined = True
        slot.busy = True

    def quarantine(self, slot: Optional[_BatchRingSlot]) -> None:
        if slot is None:
            return
        # Consistent lock order: pool._lock -> budget._lock (P2-1).
        _run_locked(self._lock, self._quarantine_slot_locked, slot)

    def _is_slot_quarantined_locked(self, slot: _BatchRingSlot) -> bool:
        return slot.quarantined or self.budget.is_token_quarantined(slot.alloc_token)

    def _snapshot_quarantined_locked(self) -> tuple[list[_BatchRingSlot], bool]:
        need_sync = [
            s
            for s in self._slots
            if not s.retiring and self._is_slot_quarantined_locked(s)
        ]
        has_pending = bool(self._pending_retire_tokens) or any(
            s.retiring for s in self._slots
        )
        return need_sync, has_pending

    def _finish_retiring_slots_locked(
        self, retiring: list[_BatchRingSlot], kept: list[_BatchRingSlot]
    ) -> int:
        # Strict tensor-first 5-step order (P1-3):
        # 1) Mark retiring (permanently blocks acquire/release).
        # 2) Clear pinned tensors BEFORE any budget refund (NEVER undercount!).
        # 3) Record alloc_tokens in retry-safe _pending_retire_tokens.
        # 4) Drop retiring slots from _slots (tensors are already None).
        # 5) Refund budget idempotently and discard tokens AFTER refund.
        for slot in retiring:
            slot.retiring = True
        for slot in retiring:
            slot.tensor = None
            slot.event = None
        for slot in retiring:
            self._pending_retire_tokens.add(slot.alloc_token)
        self._slots = kept
        retired_bytes = 0
        for tok in list(self._pending_retire_tokens):
            retired_bytes += self.budget.retire_token(tok)
            self._pending_retire_tokens.discard(tok)
        return retired_bytes

    def _retire_quarantined_locked(self, target_ids: set[int]) -> int:
        retiring: list[_BatchRingSlot] = []
        kept: list[_BatchRingSlot] = []
        for slot in self._slots:
            if slot.retiring or (
                self._is_slot_quarantined_locked(slot) and id(slot) in target_ids
            ):
                retiring.append(slot)
            else:
                kept.append(slot)
        return self._finish_retiring_slots_locked(retiring, kept)

    def retire_quarantined_on_quiescence(
        self, sync_fn: Optional[Callable[[], None]]
    ) -> int:
        """Retire ONLY the pre-sync quarantined ring slots after ``sync_fn()`` succeeds."""
        need_sync, has_pending = _run_locked(
            self._lock, self._snapshot_quarantined_locked
        )
        if not need_sync:
            if not has_pending:
                return 0
            return _run_locked(self._lock, self._retire_quarantined_locked, set())
        if sync_fn is None:
            if has_pending:
                return _run_locked(self._lock, self._retire_quarantined_locked, set())
            return 0
        sync_cap = _CatchExc(BaseException)
        with sync_cap:
            sync_fn()
        if sync_cap.exc is not None:
            logger.warning(
                "Skipping ring quarantine retirement because quiescence sync failed",
                exc_info=sync_cap.exc,
            )
            if has_pending:
                return _run_locked(self._lock, self._retire_quarantined_locked, set())
            return 0
        return _run_locked(
            self._lock, self._retire_quarantined_locked, {id(s) for s in need_sync}
        )

    def _snapshot_destroy_targets_locked(
        self, reclaim_orphaned: bool
    ) -> tuple[list[_BatchRingSlot], list[_BatchRingSlot]]:
        q_slots = [
            s
            for s in self._slots
            if not s.retiring and self._is_slot_quarantined_locked(s)
        ]
        b_slots = (
            [
                s
                for s in self._slots
                if not s.retiring
                and s.busy
                and not self._is_slot_quarantined_locked(s)
            ]
            if reclaim_orphaned
            else []
        )
        return q_slots, b_slots

    def _apply_destroy_locked(
        self,
        quiescence_ok: bool,
        q_target_ids: set[int],
        b_target_ids: set[int],
    ) -> None:
        retiring: list[_BatchRingSlot] = []
        kept: list[_BatchRingSlot] = []
        for slot in self._slots:
            sid = id(slot)
            is_q = self._is_slot_quarantined_locked(slot)
            if slot.retiring:
                retiring.append(slot)
            elif quiescence_ok and is_q and sid in q_target_ids:
                retiring.append(slot)
            elif not slot.busy and not is_q:
                retiring.append(slot)
            elif quiescence_ok and slot.busy and not is_q and sid in b_target_ids:
                retiring.append(slot)
            else:
                kept.append(slot)
        self._finish_retiring_slots_locked(retiring, kept)

    def destroy_on_quiescence(
        self,
        sync_fn: Optional[Callable[[], None]],
        *,
        reclaim_orphaned: bool = False,
    ) -> None:
        """Drop idle + pre-sync quarantined slots (and orphaned busy slots when
        ``reclaim_orphaned=True`` at full teardown) ONLY after verified quiescence."""
        q_targets, b_targets = _run_locked(
            self._lock, self._snapshot_destroy_targets_locked, reclaim_orphaned
        )
        quiescence_ok = False
        if (q_targets or b_targets) and sync_fn is not None:
            sync_cap = _CatchExc(BaseException)
            with sync_cap:
                sync_fn()
            if sync_cap.exc is None:
                quiescence_ok = True
            else:
                logger.warning(
                    "Skipping ring quarantine/orphan retirement because quiescence sync failed",
                    exc_info=sync_cap.exc,
                )
        _run_locked(
            self._lock,
            self._apply_destroy_locked,
            quiescence_ok,
            {id(s) for s in q_targets},
            {id(s) for s in b_targets},
        )


@dataclass
class ReqIndexSnapshot:
    """Provenance-stamped host index snapshot for a single request in Batch N."""

    rid: str
    req_pool_idx: int
    req_gen: int
    global_write_epoch: int
    row_write_seq: int
    swa_remap_epoch: int
    swa_direct_clear_epoch: int
    swa_disjoint_free_epoch: int
    page_size: int
    # KV page slice inside batch slot tensor: [kv_offset : kv_offset + kv_num_pages]
    has_kv: bool
    kv_start_idx: int
    kv_end_idx: int
    kv_offset: int
    kv_num_pages: int
    # SWA page slice inside batch slot tensor: [swa_offset : swa_offset + swa_num_pages]
    has_swa: bool
    seq_len: int
    swa_window_start: int
    swa_private_suffix: bool
    swa_offset: int
    swa_num_pages: int


class PrelaunchBatchSnapshot:
    """Batch-scoped pre-launch snapshot attached to ``GenerationBatchResult``."""

    def __init__(
        self,
        pool: PrelaunchBatchRingPool,
        slot: _BatchRingSlot,
        entries: dict[int, ReqIndexSnapshot],
        *,
        on_dispose: Optional[Callable[["PrelaunchBatchSnapshot"], None]] = None,
    ):
        self._pool = pool
        self._slot: Optional[_BatchRingSlot] = slot
        self.entries = entries
        self._on_dispose = on_dispose
        self._recorded: bool = False
        self._dma_done: bool = False
        self._released: bool = False

    @property
    def event(self):
        return None if self._slot is None else self._slot.event

    @property
    def is_dma_ready(self) -> bool:
        return self._dma_done and not self._released and self._slot is not None

    def record(self, stream: object) -> None:
        assert self._slot is not None and not self._released
        self._slot.event.record(stream)
        self._recorded = True

    def try_mark_dma_ready_nonblocking(self) -> bool:
        """Non-blocking readiness check (``event.query()`` ONLY; never stalls).

        Used before ``_poll_inflight_bootstrap_for_early_send`` (P2-1) so an
        optimistic request finalized mid-flight can read an already-complete
        pre-launch prefix without ever touching unready host memory.
        """
        if self._released or self._slot is None:
            return False
        if self._dma_done:
            return True
        if not self._recorded:
            return False
        query = getattr(self._slot.event, "query", None)
        if query is not None and query():
            self._dma_done = True
            return True
        return False

    def mark_forward_done(self) -> None:
        """Confirm snapshot DMA visibility right after ``copy_done.synchronize()``."""
        if self._released or self._slot is None or not self._recorded or self._dma_done:
            return
        ev = self._slot.event
        query = getattr(ev, "query", None)
        if query is not None and query():
            self._dma_done = True
            return
        ev.synchronize()
        self._dma_done = True

    def get_entry(self, req: object) -> Optional[ReqIndexSnapshot]:
        if self._released or self._slot is None or not self._dma_done:
            return None
        entry = self.entries.get(id(req))
        if entry is None:
            return None
        if getattr(req, "rid", None) != entry.rid:
            return None
        return entry

    def extract_kv_pages_copy(
        self, entry: ReqIndexSnapshot, seg_start: int, seg_end: int
    ):
        """Return a self-owned plain CPU numpy copy for ``[seg_start, seg_end)``."""
        assert self._dma_done and self._slot is not None and not self._released
        if seg_end <= seg_start:
            if np is not None:
                return np.empty((0,), dtype=np.int32)
            return []
        ps = entry.page_size
        rel_start = (seg_start - entry.kv_start_idx) // ps
        n_pages = (seg_end - seg_start + ps - 1) // ps
        lo = entry.kv_offset + rel_start
        hi = lo + n_pages
        arr = self._slot.tensor[lo:hi].numpy()
        return arr.copy() if hasattr(arr, "copy") else list(arr)

    def extract_swa_pages_copy(
        self, entry: ReqIndexSnapshot, *, window_start: Optional[int] = None
    ):
        """Return a self-owned plain CPU numpy copy of SWA transfer page ids.

        Supports page-aligned subviews (P2-1) when ``window_start`` advances
        past ``entry.swa_window_start`` (e.g. optimistic bootstrap updating
        ``disagg_decode_prefix_len``).
        """
        assert self._dma_done and self._slot is not None and not self._released
        eff_start = entry.swa_window_start if window_start is None else window_start
        if eff_start >= entry.seq_len or entry.swa_num_pages == 0:
            if np is not None:
                return np.empty((0,), dtype=np.int32)
            return []
        ps = entry.page_size
        rel_pages = (eff_start - entry.swa_window_start) // ps
        n_pages = (entry.seq_len - eff_start + ps - 1) // ps
        lo = entry.swa_offset + rel_pages
        hi = lo + n_pages
        arr = self._slot.tensor[lo:hi].numpy()
        return arr.copy() if hasattr(arr, "copy") else list(arr)

    def _notify_disposed(self) -> None:
        cb = self._on_dispose
        self._on_dispose = None
        if cb is not None:
            cb(self)

    def release(self) -> None:
        """Idempotently confirm DMA completion (if needed) and return the static slot.

        Keeps ``self._slot`` and ``self._released = False`` intact until the pool
        transition succeeds so an async interruption mid-release remains retryable.
        """
        if self._released:
            return
        slot = self._slot
        if slot is None:
            self._released = True
            self.entries = {}
            self._notify_disposed()
            return
        if self._recorded and not self._dma_done:
            sync_cap = _CatchExc(BaseException)
            with sync_cap:
                ev = slot.event
                query = getattr(ev, "query", None)
                if query is None or not query():
                    ev.synchronize()
                self._dma_done = True
            if sync_cap.exc is not None:
                logger.warning(
                    "Quarantining pre-launch snapshot pinned slot after event "
                    "synchronize failure during release",
                    exc_info=sync_cap.exc,
                )
                self._pool.quarantine(slot)
                self._released = True
                self._slot = None
                self.entries = {}
                self._notify_disposed()
                return
        self._pool.release(slot)
        self._released = True
        self._slot = None
        self.entries = {}
        self._notify_disposed()

    def quarantine(self) -> None:
        """Conservatively quarantine the pinned slot on mid-copy failure."""
        if self._released:
            return
        slot = self._slot
        if slot is not None:
            self._pool.quarantine(slot)
        self._released = True
        self._slot = None
        self.entries = {}
        self._notify_disposed()


# ---------------------------------------------------------------------------
# Early-send bounded static pinned lease pool & irrevocable publication token
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class _QuarantinedOverflow:
    """Identity-addressed quarantined overflow tensor kept alive until verified sync."""

    nbytes: int
    tensor: Optional[object]
    token: Optional[object] = None
    retiring: bool = False
    legacy_from_kind: Optional[str] = None


@dataclass
class _EarlySendSlot:
    tensor: object
    event: object
    dtype: object
    nbytes: int
    busy: bool = False
    quarantined: bool = False
    retiring: bool = False
    alloc_token: object = field(default_factory=object)


class EarlySendIndexEvent:
    """Thread-safe event + irrevocable publication ownership handle (P0-1).

    Ownership protocol:
    1. Created unpublished (``_published = False``, ``_synchronized = False``).
    2. ``FastQueue.put()`` calls ``mark_published()`` atomically under the
       queue condition lock right when publishing the chunk to the worker.
    3. Scheduler cleanup calls ``release_if_unpublished()`` in ``finally:``.
       Once ``mark_published()`` has run, scheduler cleanup is a strict no-op,
       even if post-enqueue accounting or ``trace_slice_end`` raises!
    4. Transfer worker calls ``synchronize()``, copies ``.numpy().copy()``, and
       calls ``release()`` BEFORE RDMA starts. Teardown calls ``release()`` on
       any detached queued chunks.
    """

    def __init__(
        self,
        pool: "EarlySendPinnedLeasePool",
        slot: Optional[_EarlySendSlot],
        event: object,
        *,
        overflow_nbytes: int = 0,
        overflow_tensor: Optional[object] = None,
        overflow_token: Optional[object] = None,
    ):
        self._pool = pool
        self._slot = slot
        self.event = event
        self._overflow_nbytes = int(overflow_nbytes)
        self._overflow_tensor = overflow_tensor
        self._overflow_token = overflow_token
        self._ref_lock = threading.RLock()
        self._sync_lock = threading.RLock()
        self._published: bool = False
        self._synchronized: bool = False
        self._released: bool = False

    def _is_published_locked(self) -> bool:
        return self._published

    @property
    def is_published(self) -> bool:
        return _run_locked(self._ref_lock, self._is_published_locked)

    def _mark_published_locked(self) -> None:
        if self._released:
            raise RuntimeError(
                "Cannot publish an already-released EarlySendIndexEvent"
            )
        self._published = True

    def mark_published(self) -> None:
        """Atomically transfer lease ownership to queue/worker inside ``FastQueue.put``."""
        _run_locked(self._ref_lock, self._mark_published_locked)

    def _synchronize_locked(self) -> None:
        if self._synchronized:
            return
        self.event.synchronize()
        self._synchronized = True

    def synchronize(self) -> None:
        if self._synchronized:
            return
        _run_locked(self._sync_lock, self._synchronize_locked)

    def _peek_lease_locked(self, require_unpublished: bool):
        if self._released or (require_unpublished and self._published):
            return None
        # Deliberately omit self._overflow_tensor from the returned tuple so
        # NO caller stack frame (or saved exception traceback!) retains a
        # strong reference to the pinned overflow tensor after release (P1-3).
        return (
            self._slot,
            self._overflow_nbytes,
            self._overflow_token,
        )

    def _drop_overflow_tensor_locked(self) -> None:
        self._overflow_tensor = None

    def _clear_lease_locked(self) -> None:
        # Clear tensor & fields FIRST, set _released = True STRICTLY LAST so
        # any interruption before completion remains retryable with 0 live tensors.
        self._slot = None
        self._overflow_tensor = None
        self._overflow_nbytes = 0
        self._overflow_token = None
        self._released = True

    def release_unstarted(self) -> bool:
        """Scheduler-side cleanup when interrupted BEFORE any GPU DMA copy started:
        releases pooled slot or overflow debit directly without synchronizing an
        unrecorded event. Drops overflow tensor BEFORE budget refund (P1-3)."""
        snap = _run_locked(self._ref_lock, self._peek_lease_locked, True)
        if snap is None:
            return False
        slot, overflow_nbytes, overflow_token = snap
        if slot is not None:
            self._pool.release(slot)
        elif overflow_nbytes > 0:
            _run_locked(self._ref_lock, self._drop_overflow_tensor_locked)
            self._pool.release_overflow(overflow_nbytes, token=overflow_token)
        _run_locked(self._ref_lock, self._clear_lease_locked)
        return True

    def release_if_unpublished(self) -> bool:
        """Scheduler-side cleanup: release ONLY if queue publication never occurred."""
        snap = _run_locked(self._ref_lock, self._peek_lease_locked, True)
        if snap is None:
            return False
        slot, overflow_nbytes, overflow_token = snap
        self._dispose_slot(slot, overflow_nbytes, overflow_token)
        _run_locked(self._ref_lock, self._clear_lease_locked)
        return True

    def release(self) -> None:
        """Worker/teardown release: idempotent, synchronizes DMA before reuse."""
        snap = _run_locked(self._ref_lock, self._peek_lease_locked, False)
        if snap is None:
            return
        slot, overflow_nbytes, overflow_token = snap
        self._dispose_slot(slot, overflow_nbytes, overflow_token)
        _run_locked(self._ref_lock, self._clear_lease_locked)

    def _dispose_slot(
        self,
        slot: Optional[_EarlySendSlot],
        overflow_nbytes: int,
        overflow_token: Optional[object] = None,
    ) -> None:
        if slot is None and overflow_nbytes == 0:
            return
        if not self._synchronized:
            sync_cap = _CatchExc(BaseException)
            with sync_cap:
                self.synchronize()
            if sync_cap.exc is not None:
                logger.warning(
                    "Quarantining early-send pinned lease after synchronize "
                    "failure during release",
                    exc_info=sync_cap.exc,
                )
                if slot is not None:
                    self._pool.quarantine(slot)
                elif overflow_nbytes > 0:
                    self._pool.quarantine_overflow(
                        overflow_nbytes, self._overflow_tensor, token=overflow_token
                    )
                return
        if slot is not None:
            self._pool.release(slot)
        elif overflow_nbytes > 0:
            # Strict tensor-first order (P1-3): drop overflow tensor ref BEFORE
            # refunding budget (and NEVER hold it in any caller stack frame!)
            # so budget NEVER reads 0B while the tensor is live even if an
            # exception traceback is retained by the caller!
            _run_locked(self._ref_lock, self._drop_overflow_tensor_locked)
            self._pool.release_overflow(overflow_nbytes, token=overflow_token)

    def quarantine(self) -> None:
        """Conservatively quarantine the pinned lease on mid-copy failure."""
        snap = _run_locked(self._ref_lock, self._peek_lease_locked, False)
        if snap is None:
            return
        slot, overflow_nbytes, overflow_token = snap
        if slot is not None:
            self._pool.quarantine(slot)
        elif overflow_nbytes > 0:
            self._pool.quarantine_overflow(
                overflow_nbytes, self._overflow_tensor, token=overflow_token
            )
        _run_locked(self._ref_lock, self._clear_lease_locked)


class _EarlyAcquireTx:
    """Zero-NOP rollback context manager for ``EarlySendPinnedLeasePool.acquire``."""

    __slots__ = (
        "pool",
        "pooled_res_token",
        "pending_token",
        "overflow_token",
        "out_holder",
        "slot",
    )

    def __init__(
        self,
        pool: "EarlySendPinnedLeasePool",
        pooled_res_token: object,
        pending_token: object,
        overflow_token: object,
        out_holder: Optional[list],
    ):
        self.pool = pool
        self.pooled_res_token = pooled_res_token
        self.pending_token = pending_token
        self.overflow_token = overflow_token
        self.out_holder = out_holder
        self.slot: Optional[_EarlySendSlot] = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            _run_locked(
                self.pool._lock,
                self.pool._rollback_acquire_locked,
                self.pooled_res_token,
                self.pending_token,
                self.overflow_token,
                self.out_holder,
                self.slot,
            )


class EarlySendPinnedLeasePool:
    """Hard-budgeted thread-safe static pinned pool for early/fallback async sends."""

    def __init__(
        self,
        *,
        max_slots: int = DEFAULT_EARLY_SEND_MAX_SLOTS,
        slot_capacity: int = DEFAULT_EARLY_SEND_SLOT_CAPACITY,
        max_pooled_numel: int = DEFAULT_EARLY_SEND_MAX_POOLED_NUMEL,
        budget: Optional[PinnedHostByteBudget] = None,
        allocator: Optional[Callable[..., object]] = None,
        event_factory: Optional[Callable[[], object]] = None,
    ):
        if max_slots <= 0 or slot_capacity <= 0 or max_pooled_numel < slot_capacity:
            raise ValueError(
                "max_slots and slot_capacity must be positive and "
                "max_pooled_numel >= slot_capacity"
            )
        self.max_slots = max_slots
        self.slot_capacity = slot_capacity
        self.max_pooled_numel = max_pooled_numel
        self.budget = budget if budget is not None else PinnedHostByteBudget()
        if allocator is None:
            if torch is None:
                raise RuntimeError("PyTorch is required when no allocator is provided")
            allocator = torch.empty
        if event_factory is None:
            if torch is None:
                raise RuntimeError(
                    "PyTorch is required when no event_factory is provided"
                )
            event_factory = torch.cuda.Event
        self._allocator = allocator
        self._event_factory = event_factory
        self._lock = threading.RLock()
        self._slots: list[_EarlySendSlot] = []
        self._pending_tokens: set[object] = set()
        self._active_overflow_tokens: set[object] = set()
        self._fallback_allocations: int = 0
        self._quarantined_overflow: list[_QuarantinedOverflow] = []
        self._pending_retire_tokens: set[object] = set()

    @property
    def _pending_slots(self) -> int:
        return _run_locked(self._lock, lambda: len(self._pending_tokens))

    @property
    def _active_overflow_count(self) -> int:
        return _run_locked(self._lock, lambda: len(self._active_overflow_tokens))

    @property
    def busy_slots(self) -> int:
        return _run_locked(
            self._lock,
            lambda: sum(
                1 for s in self._slots if s.busy and not s.quarantined and not s.retiring
            ),
        )

    @property
    def fallback_allocations(self) -> int:
        return _run_locked(self._lock, lambda: self._fallback_allocations)

    @property
    def quarantined_slots(self) -> int:
        return _run_locked(
            self._lock,
            lambda: sum(
                1
                for s in self._slots
                if s.quarantined or self.budget.is_token_quarantined(s.alloc_token)
            ),
        )

    @property
    def quarantined_overflow_count(self) -> int:
        return _run_locked(self._lock, lambda: len(self._quarantined_overflow))

    @property
    def has_retained_allocations(self) -> bool:
        return _run_locked(
            self._lock,
            lambda: (
                bool(self._slots)
                or bool(self._quarantined_overflow)
                or bool(self._active_overflow_tokens)
                or bool(self._pending_tokens)
                or bool(self._pending_retire_tokens)
            ),
        )

    def _acquire_reserve_locked(
        self,
        numel: int,
        dtype: object,
        itemsize: int,
        pooled_res_token: object,
        pending_token: object,
        overflow_token: object,
        out_holder: Optional[list],
        tx: _EarlyAcquireTx,
    ) -> tuple:
        for existing in self._slots:
            if (
                not existing.busy
                and not existing.quarantined
                and not existing.retiring
                and not self._is_slot_quarantined_locked(existing)
                and existing.tensor is not None
                and existing.dtype == dtype
                and existing.tensor.numel() >= numel
            ):
                tx.slot = existing
                existing.busy = True
                ev = EarlySendIndexEvent(self, existing, existing.event)
                view = existing.tensor[:numel]
                if out_holder is not None:
                    out_holder.append(ev)
                return ("reuse", view, ev)
        if (
            numel <= self.max_pooled_numel
            and len(self._slots) + len(self._pending_tokens) < self.max_slots
        ):
            alloc_numel = max(self.slot_capacity, numel)
            alloc_bytes = alloc_numel * itemsize
            if self.budget.try_reserve_for_token(
                pooled_res_token, alloc_bytes, kind="pooled"
            ):
                self._pending_tokens.add(pending_token)
                return ("pool", alloc_numel, alloc_bytes)
            alloc_numel = numel
            alloc_bytes = numel * itemsize
            if not self.budget.try_reserve_for_token(
                overflow_token, alloc_bytes, kind="overflow"
            ):
                return ("none",)
            self._active_overflow_tokens.add(overflow_token)
            self._fallback_allocations += 1
            return ("overflow", alloc_numel, alloc_bytes)
        alloc_bytes = numel * itemsize
        if not self.budget.try_reserve_for_token(
            overflow_token, alloc_bytes, kind="overflow"
        ):
            return ("none",)
        self._active_overflow_tokens.add(overflow_token)
        self._fallback_allocations += 1
        return ("overflow", numel, alloc_bytes)

    def _acquire_commit_pool_locked(
        self,
        new_slot: _EarlySendSlot,
        ev: EarlySendIndexEvent,
        pooled_res_token: object,
        pending_token: object,
        out_holder: Optional[list],
        tx: _EarlyAcquireTx,
    ) -> None:
        tx.slot = new_slot
        self._slots.append(new_slot)
        self.budget.commit_token(pooled_res_token)
        self._pending_tokens.discard(pending_token)
        if out_holder is not None:
            out_holder.append(ev)

    def _rollback_acquire_locked(
        self,
        pooled_res_token: object,
        pending_token: object,
        overflow_token: object,
        out_holder: Optional[list],
        slot: Optional[_EarlySendSlot],
    ) -> None:
        self._pending_tokens.discard(pending_token)
        self._active_overflow_tokens.discard(overflow_token)
        if out_holder is not None:
            out_holder.clear()
        if slot is not None and any(s is slot for s in self._slots):
            self.budget.commit_token(pooled_res_token)
            if not slot.retiring and not self._is_slot_quarantined_locked(slot):
                slot.busy = False
        else:
            self.budget.release_token(pooled_res_token)
        self.budget.release_token(overflow_token)

    def acquire(
        self,
        numel: int,
        dtype: object,
        *,
        out_holder: Optional[list] = None,
    ) -> Optional[tuple[object, EarlySendIndexEvent]]:
        """Acquire a pinned host tensor slice ``[:numel]`` and lease with 0
        uncovered NOPs and exit-safe locks, or ``None`` if the unified hard
        pinned byte budget is exhausted."""
        if numel <= 0:
            raise ValueError("numel must be positive")
        itemsize = _dtype_itemsize(dtype)
        pooled_res_token = object()
        pending_token = object()
        overflow_token = object()
        tx = _EarlyAcquireTx(
            self, pooled_res_token, pending_token, overflow_token, out_holder
        )
        result: Optional[tuple[object, EarlySendIndexEvent]] = None
        with tx:
            plan = _run_locked(
                self._lock,
                self._acquire_reserve_locked,
                numel,
                dtype,
                itemsize,
                pooled_res_token,
                pending_token,
                overflow_token,
                out_holder,
                tx,
            )
            mode = plan[0]
            if mode == "reuse":
                result = (plan[1], plan[2])
            elif mode == "none":
                result = None
            else:
                alloc_numel = plan[1]
                alloc_bytes = plan[2]
                tensor = self._allocator(
                    (alloc_numel,), dtype=dtype, device="cpu", pin_memory=True
                )
                event = self._event_factory()
                slice_view = tensor[:numel]
                if mode == "pool":
                    new_slot = _EarlySendSlot(
                        tensor=tensor,
                        event=event,
                        dtype=dtype,
                        nbytes=alloc_bytes,
                        busy=True,
                        alloc_token=pooled_res_token,
                    )
                    ev = EarlySendIndexEvent(self, new_slot, event)
                    _run_locked(
                        self._lock,
                        self._acquire_commit_pool_locked,
                        new_slot,
                        ev,
                        pooled_res_token,
                        pending_token,
                        out_holder,
                        tx,
                    )
                    result = (slice_view, ev)
                else:
                    ev = EarlySendIndexEvent(
                        self,
                        None,
                        event,
                        overflow_nbytes=alloc_bytes,
                        overflow_tensor=tensor,
                        overflow_token=overflow_token,
                    )
                    if out_holder is not None:
                        out_holder.append(ev)
                    result = (slice_view, ev)
            return result

    def _release_slot_locked(self, slot: _EarlySendSlot) -> None:
        if not slot.retiring and not self._is_slot_quarantined_locked(slot):
            slot.busy = False

    def release(self, slot: Optional[_EarlySendSlot]) -> None:
        if slot is None:
            return
        _run_locked(self._lock, self._release_slot_locked, slot)

    def _release_overflow_locked(
        self, nbytes: int, token: Optional[object]
    ) -> None:
        if token is not None:
            self.budget.release_token(token)
            self._active_overflow_tokens.discard(token)
            return
        if self._active_overflow_tokens:
            self._active_overflow_tokens.pop()
        self.budget.release(nbytes, kind="overflow")

    def release_overflow(self, nbytes: int, *, token: Optional[object] = None) -> None:
        _run_locked(self._lock, self._release_overflow_locked, nbytes, token)

    def _quarantine_slot_locked(self, slot: _EarlySendSlot) -> None:
        # Transition budget ledger FIRST (atomic ACTIVE -> QUARANTINED; never 0B!).
        self.budget.mark_quarantined(
            slot.nbytes, from_kind="pooled", token=slot.alloc_token
        )
        slot.quarantined = True
        slot.busy = True

    def quarantine(self, slot: Optional[_EarlySendSlot]) -> None:
        if slot is None:
            return
        # Consistent lock order: pool._lock -> budget._lock (P2-1).
        _run_locked(self._lock, self._quarantine_slot_locked, slot)

    def _quarantine_overflow_locked(
        self, nbytes: int, tensor: Optional[object], token: Optional[object]
    ) -> None:
        if token is not None:
            if not self.budget.has_token(token):
                self._active_overflow_tokens.discard(token)
                return
            if not any(q.token is token for q in self._quarantined_overflow):
                self._quarantined_overflow.append(
                    _QuarantinedOverflow(nbytes, tensor, token)
                )
            self.budget.mark_quarantined(
                nbytes, from_kind="overflow", token=token
            )
            self._active_overflow_tokens.discard(token)
            return
        # Convert tokenless legacy overflow quarantine into an idempotent
        # per-entry ledger token: append entry to _quarantined_overflow FIRST
        # (so any fault before/during adoption is idempotently completed during
        # retirement without ever stranding an orphaned token or 32 KiB, P1-3).
        legacy_token = object()
        self._quarantined_overflow.append(
            _QuarantinedOverflow(
                nbytes, tensor, legacy_token, legacy_from_kind="overflow"
            )
        )
        self.budget.adopt_legacy_quarantine_token(
            legacy_token, nbytes, from_kind="overflow"
        )

    def quarantine_overflow(
        self, nbytes: int, tensor: Optional[object], *, token: Optional[object] = None
    ) -> None:
        if nbytes <= 0:
            return
        # Consistent lock order: pool._lock -> budget._lock (P2-1).
        _run_locked(
            self._lock, self._quarantine_overflow_locked, nbytes, tensor, token
        )

    def _is_slot_quarantined_locked(self, slot: _EarlySendSlot) -> bool:
        return slot.quarantined or self.budget.is_token_quarantined(slot.alloc_token)

    def _snapshot_quarantined_locked(
        self,
    ) -> tuple[list[_EarlySendSlot], list[_QuarantinedOverflow], bool]:
        need_slots = [
            s
            for s in self._slots
            if not s.retiring and self._is_slot_quarantined_locked(s)
        ]
        need_ovf = [e for e in self._quarantined_overflow if not e.retiring]
        has_pending = (
            bool(self._pending_retire_tokens)
            or any(s.retiring for s in self._slots)
            or any(e.retiring for e in self._quarantined_overflow)
        )
        return need_slots, need_ovf, has_pending

    def _finish_retiring_locked(
        self,
        retiring_slots: list[_EarlySendSlot],
        kept_slots: list[_EarlySendSlot],
        retiring_ovf: list[_QuarantinedOverflow],
        kept_overflow: list[_QuarantinedOverflow],
        extra_tokens: list[object],
    ) -> int:
        # Strict tensor-first 5-step order (P1-3):
        # 1) Mark retiring (permanently blocks acquire/release).
        # 2) Clear pinned tensors BEFORE any budget refund (NEVER undercount!).
        # 3) Record alloc_tokens in retry-safe _pending_retire_tokens.
        # 4) Drop retiring entries from _slots / _quarantined_overflow.
        # 5) Refund budget idempotently and discard tokens AFTER refund.
        for slot in retiring_slots:
            slot.retiring = True
        for slot in retiring_slots:
            slot.tensor = None
            slot.event = None
        for slot in retiring_slots:
            self._pending_retire_tokens.add(slot.alloc_token)
        self._slots = kept_slots

        for entry in retiring_ovf:
            entry.retiring = True
        for entry in retiring_ovf:
            entry.tensor = None
        for entry in retiring_ovf:
            if entry.token is not None:
                if (
                    entry.legacy_from_kind is not None
                    and not self.budget.has_token(entry.token)
                ):
                    self.budget.adopt_legacy_quarantine_token(
                        entry.token, entry.nbytes, from_kind=entry.legacy_from_kind
                    )
                self._pending_retire_tokens.add(entry.token)
        self._quarantined_overflow = kept_overflow

        for tok in extra_tokens:
            self._pending_retire_tokens.add(tok)

        retired_bytes = 0
        for tok in list(self._pending_retire_tokens):
            retired_bytes += self.budget.retire_token(tok)
            self._active_overflow_tokens.discard(tok)
            self._pending_retire_tokens.discard(tok)
        return retired_bytes

    def _retire_quarantined_locked(
        self, target_slot_ids: set[int], target_overflow_ids: set[int]
    ) -> int:
        retiring_slots: list[_EarlySendSlot] = []
        kept_slots: list[_EarlySendSlot] = []
        for slot in self._slots:
            if slot.retiring or (
                self._is_slot_quarantined_locked(slot) and id(slot) in target_slot_ids
            ):
                retiring_slots.append(slot)
            else:
                kept_slots.append(slot)

        retiring_ovf: list[_QuarantinedOverflow] = []
        kept_overflow: list[_QuarantinedOverflow] = []
        for entry in self._quarantined_overflow:
            if entry.retiring or id(entry) in target_overflow_ids:
                retiring_ovf.append(entry)
            else:
                kept_overflow.append(entry)

        return self._finish_retiring_locked(
            retiring_slots, kept_slots, retiring_ovf, kept_overflow, []
        )

    def retire_quarantined_on_quiescence(
        self, sync_fn: Optional[Callable[[], None]]
    ) -> int:
        """Retire ONLY the exact pre-sync quarantined slots/overflow after verified sync."""
        need_slots, need_ovf, has_pending = _run_locked(
            self._lock, self._snapshot_quarantined_locked
        )
        if not need_slots and not need_ovf:
            if not has_pending:
                return 0
            return _run_locked(
                self._lock, self._retire_quarantined_locked, set(), set()
            )
        if sync_fn is None:
            if has_pending:
                return _run_locked(
                    self._lock, self._retire_quarantined_locked, set(), set()
                )
            return 0
        sync_cap = _CatchExc(BaseException)
        with sync_cap:
            sync_fn()
        if sync_cap.exc is not None:
            logger.warning(
                "Skipping early-send quarantine retirement because quiescence sync failed",
                exc_info=sync_cap.exc,
            )
            if has_pending:
                return _run_locked(
                    self._lock, self._retire_quarantined_locked, set(), set()
                )
            return 0
        return _run_locked(
            self._lock,
            self._retire_quarantined_locked,
            {id(s) for s in need_slots},
            {id(e) for e in need_ovf},
        )

    def _snapshot_destroy_targets_locked(
        self, reclaim_orphaned: bool
    ) -> tuple[
        list[_EarlySendSlot],
        list[_QuarantinedOverflow],
        list[_EarlySendSlot],
        list[object],
    ]:
        q_slots = [
            s
            for s in self._slots
            if not s.retiring and self._is_slot_quarantined_locked(s)
        ]
        q_ovf = [e for e in self._quarantined_overflow if not e.retiring]
        b_slots = (
            [
                s
                for s in self._slots
                if not s.retiring
                and s.busy
                and not self._is_slot_quarantined_locked(s)
            ]
            if reclaim_orphaned
            else []
        )
        ovf_tokens = list(self._active_overflow_tokens) if reclaim_orphaned else []
        return q_slots, q_ovf, b_slots, ovf_tokens

    def _apply_destroy_locked(
        self,
        quiescence_ok: bool,
        q_slot_ids: set[int],
        q_ovf_ids: set[int],
        b_slot_ids: set[int],
        ovf_tokens: list[object],
    ) -> None:
        retiring_slots: list[_EarlySendSlot] = []
        kept: list[_EarlySendSlot] = []
        for slot in self._slots:
            sid = id(slot)
            is_q = self._is_slot_quarantined_locked(slot)
            if slot.retiring:
                retiring_slots.append(slot)
            elif quiescence_ok and is_q and sid in q_slot_ids:
                retiring_slots.append(slot)
            elif not slot.busy and not is_q:
                retiring_slots.append(slot)
            elif quiescence_ok and slot.busy and not is_q and sid in b_slot_ids:
                retiring_slots.append(slot)
            else:
                kept.append(slot)
        retiring_ovf: list[_QuarantinedOverflow] = []
        kept_overflow: list[_QuarantinedOverflow] = []
        for entry in self._quarantined_overflow:
            if entry.retiring or (quiescence_ok and id(entry) in q_ovf_ids):
                retiring_ovf.append(entry)
            else:
                kept_overflow.append(entry)
        self._finish_retiring_locked(
            retiring_slots,
            kept,
            retiring_ovf,
            kept_overflow,
            ovf_tokens if quiescence_ok else [],
        )

    def destroy_on_quiescence(
        self,
        sync_fn: Optional[Callable[[], None]],
        *,
        reclaim_orphaned: bool = False,
    ) -> None:
        """Drop idle + pre-sync quarantined slots/overflow (and orphaned busy
        slots / active overflow tokens when ``reclaim_orphaned=True`` at full
        teardown) ONLY after verified quiescence."""
        q_slots, q_ovf, b_slots, ovf_tokens = _run_locked(
            self._lock, self._snapshot_destroy_targets_locked, reclaim_orphaned
        )
        quiescence_ok = False
        if (q_slots or q_ovf or b_slots or ovf_tokens) and sync_fn is not None:
            sync_cap = _CatchExc(BaseException)
            with sync_cap:
                sync_fn()
            if sync_cap.exc is None:
                quiescence_ok = True
            else:
                logger.warning(
                    "Skipping early-send quarantine/orphan retirement because quiescence sync failed",
                    exc_info=sync_cap.exc,
                )
        _run_locked(
            self._lock,
            self._apply_destroy_locked,
            quiescence_ok,
            {id(s) for s in q_slots},
            {id(e) for e in q_ovf},
            {id(s) for s in b_slots},
            ovf_tokens,
        )


class DummyCPPagesCache:
    """Read-only zero-filled CPU array cache for dummy CP ranks (tp1..tp7)."""

    def __init__(self, initial_capacity: int = 4096):
        self._buf = None
        if np is not None:
            buf = np.zeros((initial_capacity,), dtype=np.int32)
            buf.setflags(write=False)
            self._buf = buf

    def view(self, num_pages: int):
        if np is None:
            return [0] * num_pages
        if self._buf is None or len(self._buf) < num_pages:
            cap = max(
                num_pages,
                (len(self._buf) * 2) if self._buf is not None else 4096,
            )
            buf = np.zeros((cap,), dtype=np.int32)
            buf.setflags(write=False)
            self._buf = buf
        return self._buf[:num_pages]
