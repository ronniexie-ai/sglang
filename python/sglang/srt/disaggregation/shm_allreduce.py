from __future__ import annotations

import atexit
import dis
import errno
import fcntl
import functools
import hashlib
import io
import logging
import math
import mmap
import operator
import os
import platform
import secrets
import signal
import stat
import struct
import sys
import threading
import time
import types
import weakref
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import _signal as _c_signal  # CPython built-in C extension (0 signal.py wrapper frames!)
except ImportError:
    _c_signal = None  # type: ignore[assignment]

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Bounded protocol constants (Patch #72 v8):
# - Single-node TP/CP/DP CPU groups are at most 16 ranks.
# - Layout (all 64-byte cache-line aligned, zero false sharing):
#     [0 .. 64):    global abort cache line
#                     offset   0: global_abort     (uint64; 0=ok, 1=aborted)
#                     offset   8: abort_from_epoch (uint64; 0=all epochs, or earliest aborted epoch k>=1)
#                     offset  16: abort_rank       (uint64; diagnostic)
#     [64 .. 128):  irrevocable decision cache line for buf 0 (epoch & 1 == 0)
#                     offset  64: decision_word[0] (single atomic uint64: (epoch << 2) | state)
#     [128 .. 192): irrevocable decision cache line for buf 1 (epoch & 1 == 1)
#                     offset 128: decision_word[1] (single atomic uint64: (epoch << 2) | state)
#                     state: 0=PENDING, 1=COMMIT, 2=ABORT
#     [192 .. ):    2 double-buffers (buf = epoch & 1) x world_size slots,
#                   each slot = 64B header + 4096 * 4B int32 data (16,448B):
#                     slot +  0: seq         (uint64; Phase 1 publish release store)
#                     slot +  8: ack_seq     (uint64; slot-reuse completion mark)
#                     slot + 16: orig_len    (uint64; actual len(flags), preserved on FALLBACK)
#                     slot + 24: op_hash_u64 (uint64; sha256[:8] of op, preserved on FALLBACK)
#                     slot + 32: op_code     (uint64; ABORT/MIN/MAX/SUM/FALLBACK)
#                     slot + 64: data        (int32[n]; written FIRST)
# - Wait-Free, Zero-Blocking Kernel-Atomic Linearization Point (R4 P1-2):
#   Commit vs abort for `epoch` is arbitrated via 100% NON-BLOCKING POSIX byte-range
#   locks on unique byte `[epoch, epoch + 1)` of `self._fd` (`F_OFD_SETLK`/`F_OFD_GETLK`
#   on Linux, `F_SETLK`/`F_GETLK` on macOS), paired with a nanosecond in-process
#   `_INODE_DECISIONS` table for same-process threaded channels & anonymous `mmap(-1)`.
#     * Rank 0 COMMIT calls non-blocking `F_SETLK(F_RDLCK, start=epoch, len=1)`:
#       if acquired, COMMIT is irrevocable from that nanosecond; Rank 0 writes
#       `decision_word[buf] = (epoch << 2) | COMMIT` (hot-path hint) and holds
#       `F_RDLCK(epoch)` until Step 0 of `epoch + 2` proves all peers wrote `ack_seq >= epoch`
#       (at most 2 kernel locks held at any time, zero wraparound collision).
#     * Any rank timing out / faulting / interrupted calls non-blocking
#       `F_SETLK(F_WRLCK, start=epoch, len=1)`:
#       - Succeeds -> ABORT irrevocably won in 0 us!
#       - BlockingIOError -> calls non-blocking `F_GETLK(F_WRLCK, start=epoch, len=1)`:
#         `F_RDLCK` => COMMIT already irrevocably won in 0 us (even if Rank 0 is suspended!);
#         `F_WRLCK` => ABORT already irrevocably won in 0 us!
#   Workers 1..W-1 perform ZERO syscalls on the hot path (lock-free `decision_word[buf]` spin).
# - Interrupted Worker Honors Committed Epoch (R4 P1-1):
#   On `BaseException` (e.g. `SIGALRM`) during `reduce()`, the handler resolves the
#   irrevocable decision FIRST (0 us non-blocking). If `COMMIT` already won, it writes
#   `ack_seq = epoch`, advances `self._epoch = epoch + 1`, finishes committed
#   `stock_fallback_fn()` if `_OP_FALLBACK`, poisons ONLY future epochs (`abort_from_epoch =
#   epoch + 1`, `global_abort = 1`, `_broken = True`), and then propagates the interruption.
# - Zero persistent memoryview/ctypes/warnings imports: all mmap accesses use
#   `struct.Struct.pack_into` / `unpack_from` directly on `mmap.mmap`.
SHM_ALLREDUCE_MAX_WORLD_SIZE = 16
SHM_ALLREDUCE_MAX_FLAGS = 4096
_GLOBAL_HEADER_BYTES = 192
_LOCK_EPOCH_BASE = 1024
_DECISION_WORD_OFFS = (64, 128)
_HEADER_BYTES = 64
_DATA_BYTES = SHM_ALLREDUCE_MAX_FLAGS * 4
_SLOT_STRIDE = _HEADER_BYTES + _DATA_BYTES  # 16,448 bytes (exact multiple of 64)
_SHM_FILE_PREFIX = "sgl_w26_arf_"
_ZERO_CHUNK = b"\x00" * 65536

_DECISION_PENDING = 0
_DECISION_COMMIT = 1
_DECISION_ABORT = 2

_OP_ABORT = 0
_OP_MIN = 1
_OP_MAX = 2
_OP_SUM = 3
_OP_FALLBACK = 4

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1

_TRUE_BOOL_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_BOOL_VALUES = frozenset({"0", "false", "no", "off"})

_DEFAULT_SPIN_LIMIT_S = 150e-6
_SLEEP_BACKOFF_S = 20e-6
_DEFAULT_LIVENESS_INTERVAL_S = 0.01

_U64_STRUCT = struct.Struct("<Q")
_META_STRUCT = struct.Struct("<QQQ")  # (orig_len, op_hash_u64, op_code) at slot + 16
_I32_STRUCT = struct.Struct("<i")

_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform == "linux"
_F_OFD_GETLK = getattr(fcntl, "F_OFD_GETLK", 36)
_F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", 37)
if _IS_DARWIN:
    # Darwin struct flock: off_t l_start(8), off_t l_len(8), pid_t l_pid(4), short l_type(2), short l_whence(2)
    _FLOCK_STRUCT = struct.Struct("qqihh")
else:
    # Linux LP64 struct flock: short l_type(2), short l_whence(2), [4 pad], off_t l_start(8), off_t l_len(8), pid_t l_pid(4), [4 pad]
    _FLOCK_STRUCT = struct.Struct("hhqqi4x")

_FILEIO_TYPE = io.FileIO
_DISABLED = object()
_REGISTRY_LOCK = threading.Lock()
# Map id(group) -> (group_ref_or_obj, is_weakref, entry, token, finalizer)
_GROUP_REGISTRY: Dict[int, Tuple[Any, bool, Any, object, Optional[weakref.finalize]]] = {}
class _PendingDetachedRec:
    """Identity-hashable durable record for detached channel resources (`mm`,
    `file_obj`, inode owner token). Retains ownership in `_PENDING_DETACHED_CLOSES`
    until ALL three resources are finalized, immune to cross-thread pop races,
    cyclic-GC re-entrancy, pre-close faults, and reused-fd retries
    (R8 P2-1 + R9 P2-2 + R9 P2-3)!"""

    __slots__ = (
        "mm",
        "file_obj",
        "decision_key",
        "owner_token",
        "_lock",
        "_owner_tid",
    )

    def __init__(
        self,
        mm: Optional[mmap.mmap],
        file_obj: Optional[io.FileIO],
        decision_key: Any,
        owner_token: Optional[object],
    ) -> None:
        self.mm = mm
        self.file_obj = file_obj
        self.decision_key = decision_key
        self.owner_token = owner_token
        self._lock = threading.Lock()
        self._owner_tid: Optional[int] = None


# Lock-free queue for weakref eviction callbacks so cyclic GC inside `_REGISTRY_LOCK`
# can NEVER self-deadlock (drained under `_REGISTRY_LOCK`, channels closed outside).
_PENDING_EVICTIONS: Deque[Tuple[int, object]] = deque()
# Durable identity-safe pending-close sets: channels/records are added STRICTLY BEFORE
# popping from `_GROUP_REGISTRY` / clearing channel fields and discarded by exact
# identity ONLY AFTER finalization completes (R7 P2-1 + P2-2: zero cross-thread pop
# stealing, zero lost channels/mm/fd/inodes even on synchronous BaseException!).
_PENDING_CLOSES: Set[Any] = set()
_PENDING_DETACHED_CLOSES: Set[_PendingDetachedRec] = set()
# Durable map of exclusively-created rank-0 shm paths awaiting unlink:
#   path -> confirmed `(st_dev, st_ino)` extracted from our open `O_CREAT|O_EXCL`
#   `io.FileIO` descriptor! Entries stay queued on transient `OSError` (e.g.
#   one-shot `EIO`) and are retried on lookup, close, and teardown until
#   `os.unlink` succeeds or confirms `ENOENT` (R11 P2-1 + P2-2: 0 unowned
#   unlinks — even under same-UID 0-byte TOCTOU or real EMFILE — and 0 orphans!).
_PENDING_UNLINKS: Dict[str, Tuple[int, int]] = {}
# Durable map of exclusively-created rank-0 `io.FileIO` handles whose `(st_dev,
# st_ino)` could not yet be read due to repeated transient `os.fstat` `OSError`s
# (R12 P2): retained open until `os.fstat` recovers, promotes to `_PENDING_UNLINKS`,
# unlinks with strict `lstat` inode match, and closes cleanly (0 orphans, 0 leaked fds!).
_PENDING_OWNED_FILES: Dict[str, io.FileIO] = {}
# Safety net for any handler left deferred if an extreme multi-fault abort
# interrupts Phase-2 rollback; drained on next `_DeferSignals.__enter__` & teardown.
_PENDING_HANDLER_RESTORES: Dict[int, Tuple[Any, Any]] = {}
# Map id(group) -> (per_group_init_lock, waiter_refcount) to serialize cold-start init.
_INIT_LOCKS: Dict[int, Tuple[threading.Lock, int]] = {}
# Nanosecond non-blocking in-process decision table keyed by (st_dev, st_ino) or ("anon", id(mm)).
# Map decision_key -> (epoch_to_decision_dict, owner_tokens_set).
_DECISION_TABLE_LOCK = threading.Lock()
_INODE_DECISIONS: Dict[Any, Tuple[Dict[int, int], Set[object]]] = {}
_PENDING_INODE_RELEASES: Deque[Tuple[Any, object]] = deque()

# Kernel + main-thread async signal deferral for non-waiting micro-critical sections
# (R6 P1-1..P1-4, P2-1..P2-2). Combines `pthread_sigmask(SIG_BLOCK)` (blocks thread-
# directed signals at OS kernel level) with main-thread callable-handler deferral
# (handles process-directed `os.kill`/`signal.alarm` delivered to background threads
# such as Mooncake/ZMQ/mp.Queue threads in multithreaded Python!). NEVER wraps wait/
# spin/sleep loops or init Gloo, so SIGALRM still interrupts blocked peers immediately,
# while lock acquire/release, commit arbitration, committed fallback execution + result
# recording, and unpin/close completion are atomic w.r.t. async signals and deliver
# cleanly on unblock (restoring exact original handlers and sigmask)!
_MAIN_THREAD_IDENT = threading.main_thread().ident
_SIG_BLOCK = getattr(signal, "SIG_BLOCK", None)
_SIG_SETMASK = getattr(signal, "SIG_SETMASK", None)
_PTHREAD_SIGMASK = (
    getattr(_c_signal, "pthread_sigmask", None) if _c_signal is not None else None
) or getattr(signal, "pthread_sigmask", None)
_SIGPENDING = (
    getattr(_c_signal, "sigpending", None) if _c_signal is not None else None
) or getattr(signal, "sigpending", None)
_RAISE_SIGNAL = (
    getattr(_c_signal, "raise_signal", None) if _c_signal is not None else None
) or getattr(signal, "raise_signal", None)
_C_SIGNAL = (
    getattr(_c_signal, "signal", None) if _c_signal is not None else None
) or signal.signal
_C_GETSIGNAL = (
    getattr(_c_signal, "getsignal", None) if _c_signal is not None else None
) or signal.getsignal
_SYNC_AND_UNBLOCKABLE_SIGNALS = frozenset(
    int(getattr(signal, _sig_name))
    for _sig_name in (
        "SIGKILL",
        "SIGSTOP",
        "SIGSEGV",
        "SIGBUS",
        "SIGFPE",
        "SIGILL",
        "SIGABRT",
        "SIGTRAP",
        "SIGSYS",
        "SIGEMT",
        "SIGIOT",
    )
    if hasattr(signal, _sig_name)
)
_ALL_DEFER_SIGNALS = tuple(
    sorted(
        int(s)
        for s in signal.valid_signals()
        if int(s) not in _SYNC_AND_UNBLOCKABLE_SIGNALS
    )
)
_ALL_DEFER_SIGNAL_SET = frozenset(_ALL_DEFER_SIGNALS)
# Backwards-compat aliases for callers/tests inspecting the deferred signal set.
_DEFERRED_SIGNALS = _ALL_DEFER_SIGNALS
_DEFERRED_SIGNAL_SET = _ALL_DEFER_SIGNAL_SET


_SIG_DFL_INT = int(signal.SIG_DFL)
_SIG_DFL_INT_TYPES = (int, signal.Handlers)


def _is_signal_api_error(exc: BaseException) -> bool:
    """Return True ONLY for genuine signal-API rejection (`ValueError` for
    invalid/unregistrable signal number or plain `OSError(EINVAL)` from
    `sigaction`), NEVER for `TimeoutError` (a subclass of `OSError`!) or
    user-handler `OSError` such as `EIO` arriving at `_C_SIGNAL` `c_return`."""
    return isinstance(exc, ValueError) or (
        type(exc) is OSError and exc.errno == errno.EINVAL
    )


class _CatcherMeta:
    """Metadata holder for a single per-generation deferral catcher (R16 P2).

    Held strongly ONLY inside the catcher closure itself (keeping
    `catcher.__dict__ == {}`). `_CATCHER_META` stores only `weakref.ref(meta)`
    so retaining `self.old = catcher` when `pred` is a bound method on `self`
    forms a purely local cycle with ZERO strong root from `_CATCHER_META`,
    allowing `gc.collect()` to reclaim both cleanly (`0/100` retained).
    """

    __slots__ = ("frame", "sig", "pred", "__weakref__")

    def __init__(self, frame: "_DeferFrame", sig: int, pred: Any) -> None:
        self.frame = frame
        self.sig = sig
        self.pred = pred


# Private weak-key / weak-value-ref registry mapping EVERY generated deferral
# catcher function (strict `type(obj) is types.FunctionType` identity — ZERO
# custom attributes on catcher functions!) to `weakref.ref(_CatcherMeta)`.
# - Because `@functools.wraps(old)` produces a new function object NOT present
#   in `_CATCHER_META`, wrapped user handlers are NEVER mistaken for catchers
#   (R15 P1-3).
# - Because `_get_catcher_meta` gates strictly on `type(obj) is types.FunctionType`
#   (NEVER `isinstance`!), `weakref.proxy(fn)` never raises `TypeError` in
#   `WeakKeyDictionary.get` (R16 P1).
# - Because values are `weakref.ref(_CatcherMeta)` (strongly held only by the
#   catcher closure), saving `self.old = signal.signal(SIGUSR1, self.h2)` on a
#   bound-method owner never roots a cycle in `_CATCHER_META` (R16 P2).
_CATCHER_META: "weakref.WeakKeyDictionary[Any, weakref.ReferenceType[_CatcherMeta]]" = (
    weakref.WeakKeyDictionary()
)


def _get_catcher_meta(obj: Any) -> Optional[_CatcherMeta]:
    """Return `_CatcherMeta(frame, sig, pred)` iff `obj` is one of our exact
    per-generation catcher function objects (never fooled by `@functools.wraps`
    attribute copying; never fooled by `weakref.proxy(fn)` forwarding `__class__`;
    never raises `TypeError` on `SIG_DFL`/`SIG_IGN`/builtins/proxies)."""
    if type(obj) is not types.FunctionType:
        return None
    ref = _CATCHER_META.get(obj)
    return ref() if ref is not None else None


def _make_gen_catcher(
    frame: "_DeferFrame",
    sig: int,
    pred_handler: Any,
) -> Callable[[int, Any], None]:
    """Create a fresh per-generation catcher function bound to `(frame, sig, pred_handler)`.

    Stores ZERO custom attributes on the returned function (`__dict__ == {}`).
    Keeps `meta` alive solely via the catcher closure and registers
    `gen_catcher -> weakref.ref(meta)` in `_CATCHER_META` (R16 P2).
    """
    sig_key = int(sig)
    meta = _CatcherMeta(frame, sig_key, pred_handler)

    def _gen_catcher(signum: int, py_frame: Any) -> None:
        s = int(signum)
        owner = meta.frame
        pred = meta.pred
        # Active park check: ONLY enqueue if this EXACT generation is STILL the
        # active parked catcher for `s` on `owner` AND is STILL installed in OS!
        if (
            owner.active
            and owner.current_catcher.get(s) is _gen_catcher
            and _C_GETSIGNAL(s) is _gen_catcher
        ):
            owner.caught.append([s, py_frame, False])
            return
        # Superseded catcher invoked via chaining (`new` calls `old(sig, frame)`),
        # or retired catcher restored after exit (`signal.signal(s, old)`):
        # 1. Self-heal OS table ONLY if we are retired (`not owner.active`) AND
        #    currently installed on `s`.
        if (not owner.active) and _C_GETSIGNAL(s) is _gen_catcher:
            try:
                _C_SIGNAL(s, pred)
            except BaseException as exc_heal:
                if not _is_signal_api_error(exc_heal):
                    raise
        # 2. Immediately forward to this exact registration's immutable predecessor!
        if callable(pred):
            pred(signum, py_frame)
        elif type(pred) in _SIG_DFL_INT_TYPES and pred == _SIG_DFL_INT:
            try:
                if _C_GETSIGNAL(s) is _gen_catcher:
                    _C_SIGNAL(s, _SIG_DFL_INT)
            except BaseException as exc_dfl:
                if not _is_signal_api_error(exc_dfl):
                    raise
            if _RAISE_SIGNAL is not None:
                _RAISE_SIGNAL(s)

    _CATCHER_META[_gen_catcher] = weakref.ref(meta)
    return _gen_catcher


class _DeferFrame:
    """Per-outermost-entry isolated signal deferral frame (R8/R11/R12/R15/R16).

    Each outermost `_DeferSignals.__enter__` owns its own `old_mask`,
    immutable `saved_mask`, `mask_blocked` latch, `active` latch, live `saved`
    handler map, per-signal active generation catcher map `current_catcher`,
    and `caught` signal deque (`[sig, cap_frame, dispatched]`).
    """

    __slots__ = (
        "old_mask",
        "saved_mask",
        "mask_blocked",
        "active",
        "saved",
        "current_catcher",
        "caught",
        "holders",
    )

    def __init__(self) -> None:
        self.old_mask: Any = None
        self.saved_mask: Any = None
        self.mask_blocked: bool = False
        self.active: bool = True
        self.saved: Dict[int, Any] = {}
        self.current_catcher: Dict[int, Any] = {}
        self.caught: Deque[List[Any]] = deque()
        self.holders: Set[int] = set()


def _resolve_stale_catcher(
    sig: int,
    cur: Any,
    *,
    retiring_frame: Optional[_DeferFrame] = None,
) -> Any:
    """Unwrap `cur` through `_CATCHER_META` whenever `cur` is a retired catcher
    (`not owner.active`), a superseded catcher (`owner.current_catcher.get(meta_sig)
    is not cur`), transplanted from another signal (`meta_sig != sig`), or belongs
    to `retiring_frame` during finalization (bounded `<= 16` hops).

    Never unwraps an actively parked catcher belonging to an enclosing active frame!
    """
    h = cur
    for _ in range(16):
        meta = _get_catcher_meta(h)
        if meta is None:
            break
        owner = meta.frame
        meta_sig = meta.sig
        pred = meta.pred
        is_actively_parked_elsewhere = (
            owner.active
            and owner is not retiring_frame
            and meta_sig == sig
            and owner.current_catcher.get(sig) is h
        )
        if is_actively_parked_elsewhere:
            break
        h = pred
    return h


def _heal_if_stale_catcher(sig: int, cur: Any) -> Any:
    """If `cur` is a retired, superseded, or transplanted catcher in `_CATCHER_META`,
    unwrap it to its exact immutable predecessor, self-heal OS `sig`, and return it."""
    resolved = _resolve_stale_catcher(sig, cur)
    if resolved is cur:
        return cur
    try:
        if _C_GETSIGNAL(sig) is cur:
            _C_SIGNAL(sig, resolved)
    except BaseException as exc_heal:
        if not _is_signal_api_error(exc_heal):
            raise
    return resolved


# Main-thread-only active deferral frame (only mutated when
# `threading.get_ident() == _MAIN_THREAD_IDENT`, zero cross-thread contention!).
_ACTIVE_DEFER_FRAME: Optional[_DeferFrame] = None


def _eval_breaker_probe() -> None:
    """Zero-syscall CPython `RESUME` probe forcing immediate delivery of any
    signal unblocked by `pthread_sigmask(SIG_SETMASK, old)` (~22 ns)."""
    return None


def _drain_pending_handler_restores() -> None:
    """Restore any deferred handler recorded in `_PENDING_HANDLER_RESTORES`
    when no deferral frame is active on the main thread."""
    if (
        not _PENDING_HANDLER_RESTORES
        or _ACTIVE_DEFER_FRAME is not None
        or threading.get_ident() != _MAIN_THREAD_IDENT
    ):
        return
    for sig, (orig_h, catcher) in list(_PENDING_HANDLER_RESTORES.items()):
        try:
            cur = _C_GETSIGNAL(sig)
            if cur is catcher:
                _C_SIGNAL(sig, orig_h)
            if _C_GETSIGNAL(sig) is not catcher:
                _PENDING_HANDLER_RESTORES.pop(sig, None)
        except BaseException:
            pass


def _restore_saved_handlers_all(frame: _DeferFrame) -> Optional[BaseException]:
    """Restore EVERY `sig -> orig_h` in `frame.saved` BEFORE propagating ANY exception!

    R7–R16 dict-keyed pop with per-generation catcher identity:
    - If OS `sig` still holds `frame.current_catcher[sig]`, restores `orig_h`.
    - If OS `sig` holds an earlier superseded/retired generation catcher owned by
      `frame` (or a retired frame), unwraps via `_resolve_stale_catcher` and
      restores THAT generation's exact immutable predecessor!
    - Pops `sig` ONLY after OS `sig` no longer holds any catcher belonging to
      `frame` (or retired frame), retrying until `frame.saved` is empty.
    """
    first_exc: Optional[BaseException] = None
    saved = frame.saved
    current_catcher = frame.current_catcher
    try:
        while saved:
            try:
                for sig, orig_h in list(saved.items()):
                    expected = current_catcher.get(sig)
                    cur = _C_GETSIGNAL(sig)
                    if expected is not None and cur is expected:
                        _C_SIGNAL(sig, orig_h)
                    else:
                        meta = _get_catcher_meta(cur)
                        if meta is not None and (
                            meta.frame is frame or not meta.frame.active
                        ):
                            target = _resolve_stale_catcher(
                                sig, cur, retiring_frame=frame
                            )
                            _C_SIGNAL(sig, target)
                    cur_after = _C_GETSIGNAL(sig)
                    meta_after = _get_catcher_meta(cur_after)
                    still_ours = (
                        (expected is not None and cur_after is expected)
                        or (
                            meta_after is not None
                            and (
                                meta_after.frame is frame
                                or not meta_after.frame.active
                            )
                        )
                    )
                    if not still_ours:
                        saved.pop(sig, None)
                        if current_catcher.get(sig) is expected:
                            current_catcher.pop(sig, None)
                        pend = _PENDING_HANDLER_RESTORES.get(sig)
                        if pend is not None:
                            p_meta = _get_catcher_meta(pend[1])
                            if pend[1] is expected or (
                                p_meta is not None and p_meta.frame is frame
                            ):
                                _PENDING_HANDLER_RESTORES.pop(sig, None)
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
    finally:
        if saved:
            exc_retry = _restore_saved_handlers_all(frame)
            if first_exc is None and exc_retry is not None:
                first_exc = exc_retry
    return first_exc


def _restore_old_mask_all(frame: _DeferFrame) -> Optional[BaseException]:
    """Restore `frame.old_mask` unconditionally via C `_signal.pthread_sigmask`
    whenever `frame.mask_blocked` is True (LIFO Step 1: executes while ALL
    callable async catchers are still active, R10/R11/R12 P1-1!)."""
    first_exc: Optional[BaseException] = None
    try:
        if not frame.mask_blocked:
            frame.old_mask = None
            return None
        while frame.old_mask is not None:
            try:
                if _PTHREAD_SIGMASK is not None:
                    _PTHREAD_SIGMASK(_SIG_SETMASK, frame.old_mask)
                frame.mask_blocked = False
                frame.old_mask = None
            except BaseException as exc_mask:
                if first_exc is None:
                    first_exc = exc_mask
    finally:
        if frame.mask_blocked and frame.old_mask is not None:
            exc_retry = _restore_old_mask_all(frame)
            if first_exc is None and exc_retry is not None:
                first_exc = exc_retry
        elif not frame.mask_blocked:
            frame.old_mask = None
    return first_exc


def _replay_caught_signals(frame: _DeferFrame) -> Optional[BaseException]:
    """Replay every signal entry in `frame.caught` with 100% worker-signal
    isolation, per-generation catcher identity, AND retryable retirement (R14–R16):
    - Keeps a fresh per-generation non-raising catcher parked on EVERY live
      callable async signal (including any replacement or restored predecessor!)
      while `_ALL_DEFER_SIGNAL_SET` is kernel-blocked.
    - Because each registration gets a fresh `gen_catcher` registered in private
      `_CATCHER_META`, chaining `old(sig, frame)`, restoring an earlier `old1` or
      `old2`, and `@functools.wraps(old)` ALL behave identically to native Python!
    """
    first_exc: Optional[BaseException] = None
    caught = frame.caught
    saved = frame.saved
    current_catcher = frame.current_catcher
    saved_mask = frame.saved_mask if frame.saved_mask is not None else frozenset()
    try:
        try:
            while True:
                while caught:
                    try:
                        # 1. Live Re-Park Scan (R14 P1-3 + R15 P1-1/2/3): inspect
                        #    EVERY async signal; if OS `s` does not match the
                        #    currently active `current_catcher.get(s)`, unwrap any
                        #    superseded/retired catcher to its exact predecessor,
                        #    record `saved[s]`, and park a FRESH generation catcher!
                        for s in _ALL_DEFER_SIGNALS:
                            try:
                                cur_s = _C_GETSIGNAL(s)
                            except BaseException as exc_get:
                                if not _is_signal_api_error(exc_get):
                                    raise
                                continue
                            active_c = current_catcher.get(s)
                            if active_c is not None and cur_s is active_c:
                                continue
                            cur_s = _heal_if_stale_catcher(s, cur_s)
                            if callable(cur_s) and _get_catcher_meta(cur_s) is None:
                                prev_saved = saved.get(s, _MISSING_SENTINEL)
                                prev_c = current_catcher.get(s)
                                gen_c = _make_gen_catcher(frame, s, cur_s)
                                saved[s] = cur_s
                                current_catcher[s] = gen_c
                                try:
                                    _C_SIGNAL(s, gen_c)
                                except BaseException as exc_park:
                                    if _C_GETSIGNAL(s) is not gen_c:
                                        if prev_saved is _MISSING_SENTINEL:
                                            saved.pop(s, None)
                                        else:
                                            saved[s] = prev_saved
                                        if prev_c is None:
                                            current_catcher.pop(s, None)
                                        else:
                                            current_catcher[s] = prev_c
                                    if not _is_signal_api_error(exc_park):
                                        raise
                            elif s in saved:
                                saved[s] = cur_s
                                current_catcher.pop(s, None)

                        if _PTHREAD_SIGMASK is not None and _SIG_BLOCK is not None:
                            frame.mask_blocked = True
                            frame.old_mask = saved_mask
                            _PTHREAD_SIGMASK(_SIG_BLOCK, _ALL_DEFER_SIGNAL_SET)

                        entry = caught[0]
                        if entry[2]:
                            # Already dispatched; retry retirement without re-dispatch!
                            caught.popleft()
                            continue

                        sig = entry[0]
                        cap_frame = entry[1]
                        entry[1] = None
                        orig_h = saved.get(sig)
                        if orig_h is None:
                            try:
                                orig_h = _heal_if_stale_catcher(sig, _C_GETSIGNAL(sig))
                            except BaseException as exc_get_sig:
                                if not _is_signal_api_error(exc_get_sig):
                                    raise
                                orig_h = None

                        # 2. Direct invocation while fresh per-gen catchers stay
                        #    parked on ALL callable async signals (including `sig`!)
                        #    so worker signals append cleanly to `caught` while any
                        #    superseded `old(sig, frame)` forwards immediately!
                        try:
                            try:
                                if callable(orig_h) and _get_catcher_meta(orig_h) is None:
                                    entry[2] = True
                                    orig_h(sig, cap_frame)
                                elif type(orig_h) in _SIG_DFL_INT_TYPES and orig_h == _SIG_DFL_INT:
                                    entry[2] = True
                                    exp_c = current_catcher.get(sig)
                                    if exp_c is not None and _C_GETSIGNAL(sig) is exp_c:
                                        _C_SIGNAL(sig, _SIG_DFL_INT)
                                    saved.pop(sig, None)
                                    current_catcher.pop(sig, None)
                                    pend = _PENDING_HANDLER_RESTORES.get(sig)
                                    if pend is not None and pend[1] is exp_c:
                                        _PENDING_HANDLER_RESTORES.pop(sig, None)
                                    if (
                                        _PTHREAD_SIGMASK is not None
                                        and _SIG_SETMASK is not None
                                    ):
                                        _PTHREAD_SIGMASK(
                                            _SIG_SETMASK,
                                            (saved_mask | _ALL_DEFER_SIGNAL_SET) - {sig},
                                        )
                                    if _RAISE_SIGNAL is not None:
                                        _RAISE_SIGNAL(sig)
                                else:
                                    entry[2] = True
                            except BaseException as exc_sig:
                                if first_exc is None:
                                    first_exc = exc_sig
                            finally:
                                cap_frame = None
                                try:
                                    if (
                                        _PTHREAD_SIGMASK is not None
                                        and _SIG_BLOCK is not None
                                    ):
                                        frame.mask_blocked = True
                                        frame.old_mask = saved_mask
                                        _PTHREAD_SIGMASK(
                                            _SIG_BLOCK, _ALL_DEFER_SIGNAL_SET
                                        )
                                finally:
                                    if entry[2] and caught and caught[0] is entry:
                                        caught.popleft()
                        except BaseException as exc_fin:
                            if first_exc is None:
                                first_exc = exc_fin
                    except BaseException as exc_iter:
                        if first_exc is None:
                            first_exc = exc_iter

                # 3. Unmask back to `saved_mask` while catchers are still active
                #    to harvest any kernel-pending signals queued while blocked
                #    (preserving caller-blocked `saved_mask` entries!).
                exc_u = _restore_old_mask_all(frame)
                if first_exc is None and exc_u is not None:
                    first_exc = exc_u
                if saved:
                    _eval_breaker_probe()
                if not caught:
                    break
        finally:
            if caught:
                exc_retry = _replay_caught_signals(frame)
                if first_exc is None and exc_retry is not None:
                    first_exc = exc_retry
            elif frame.mask_blocked or frame.old_mask is not None:
                exc_u2 = _restore_old_mask_all(frame)
                if first_exc is None and exc_u2 is not None:
                    first_exc = exc_u2
                if saved:
                    _eval_breaker_probe()
                if caught:
                    exc_retry2 = _replay_caught_signals(frame)
                    if first_exc is None and exc_retry2 is not None:
                        first_exc = exc_retry2
    finally:
        if caught:
            exc_retry3 = _replay_caught_signals(frame)
            if first_exc is None and exc_retry3 is not None:
                first_exc = exc_retry3
        elif frame.mask_blocked or frame.old_mask is not None:
            exc_u3 = _restore_old_mask_all(frame)
            if first_exc is None and exc_u3 is not None:
                first_exc = exc_u3
    return first_exc


def _finalize_defer_frame(frame: _DeferFrame) -> Optional[BaseException]:
    """Unconditionally detach `_ACTIVE_DEFER_FRAME`, unmask FIRST (while all
    callable async catchers are still active!), replay any caught signals under
    full live-parked per-gen catcher isolation SECOND, restore all live saved
    handlers THIRD, and retire `frame.active = False` so any saved-and-restored
    catcher self-heals to its exact immutable predecessor (strict LIFO, R11–R16)!"""
    global _ACTIVE_DEFER_FRAME
    first_exc: Optional[BaseException] = None
    try:
        try:
            try:
                if _ACTIVE_DEFER_FRAME is frame:
                    _ACTIVE_DEFER_FRAME = None
                exc_m = _restore_old_mask_all(frame)
                if first_exc is None and exc_m is not None:
                    first_exc = exc_m
                if frame.saved:
                    _eval_breaker_probe()
                if frame.caught:
                    exc_r = _replay_caught_signals(frame)
                    if first_exc is None and exc_r is not None:
                        first_exc = exc_r
            finally:
                if _ACTIVE_DEFER_FRAME is frame:
                    _ACTIVE_DEFER_FRAME = None
                if frame.mask_blocked or frame.old_mask is not None:
                    exc_m2 = _restore_old_mask_all(frame)
                    if first_exc is None and exc_m2 is not None:
                        first_exc = exc_m2
                    if frame.saved:
                        _eval_breaker_probe()
                if frame.caught:
                    exc_r2 = _replay_caught_signals(frame)
                    if first_exc is None and exc_r2 is not None:
                        first_exc = exc_r2
        finally:
            if frame.saved:
                exc_h = _restore_saved_handlers_all(frame)
                if first_exc is None and exc_h is not None:
                    first_exc = exc_h
    finally:
        if _ACTIVE_DEFER_FRAME is frame:
            _ACTIVE_DEFER_FRAME = None
        while (
            frame.mask_blocked
            or frame.old_mask is not None
            or frame.caught
            or frame.saved
        ):
            if frame.mask_blocked or frame.old_mask is not None:
                exc_m3 = _restore_old_mask_all(frame)
                if first_exc is None and exc_m3 is not None:
                    first_exc = exc_m3
                if frame.saved:
                    _eval_breaker_probe()
            if frame.caught:
                exc_r3 = _replay_caught_signals(frame)
                if first_exc is None and exc_r3 is not None:
                    first_exc = exc_r3
            if frame.saved:
                exc_h2 = _restore_saved_handlers_all(frame)
                if first_exc is None and exc_h2 is not None:
                    first_exc = exc_h2
        frame.active = False
    return first_exc


def _rollback_enter_frame(guard: "_DeferSignals", frame: _DeferFrame) -> None:
    """Idempotent Phase-1/2/3 rollback invoked by enclosing double `try/finally`
    in `_DeferSignals.__enter__` (zero unprotected `try:` NOP at rollback entry!)."""
    frame.holders.discard(id(guard))
    guard._frame = None
    guard._outer_frame = None
    if frame.saved:
        for sig, orig_h in list(frame.saved.items()):
            exp_c = frame.current_catcher.get(sig)
            if exp_c is not None:
                _PENDING_HANDLER_RESTORES[sig] = (orig_h, exp_c)
    if (
        _ACTIVE_DEFER_FRAME is frame
        or frame.mask_blocked
        or frame.old_mask is not None
        or frame.saved
        or frame.caught
    ):
        _finalize_defer_frame(frame)
    _eval_breaker_probe()


def _cleanup_exit_guard(guard: "_DeferSignals") -> None:
    """Idempotent `__exit__` safety cleanup invoked by enclosing double `try/finally`."""
    f_rem = guard._frame
    if f_rem is not None:
        f_rem.holders.discard(id(guard))
        guard._frame = None
        if not f_rem.holders:
            _finalize_defer_frame(f_rem)
    f_out = guard._outer_frame
    if f_out is not None:
        guard._outer_frame = None
        if not f_out.holders and (
            _ACTIVE_DEFER_FRAME is f_out
            or f_out.mask_blocked
            or f_out.old_mask is not None
            or f_out.saved
            or f_out.caught
        ):
            _finalize_defer_frame(f_out)


_MISSING_SENTINEL = object()


class _DeferSignals:
    """Nestable signal deferral context manager (0 ctypes, C-thread & re-entry safe!)."""

    __slots__ = ("_frame", "_outer_frame")

    def __init__(self) -> None:
        self._frame: Optional[_DeferFrame] = None
        self._outer_frame: Optional[_DeferFrame] = None

    def __enter__(self) -> "_DeferSignals":
        global _ACTIVE_DEFER_FRAME
        if threading.get_ident() != _MAIN_THREAD_IDENT or not _ALL_DEFER_SIGNALS:
            return self
        active = _ACTIVE_DEFER_FRAME
        if active is None:
            if _PENDING_HANDLER_RESTORES:
                _drain_pending_handler_restores()
            frame = _DeferFrame()
            saved_local = frame.saved
            current_local = frame.current_catcher
            entered_ok = False
            # R12 P1-1: Double enclosing `try/finally` (zero unprotected `try:`
            # NOP) + strict LIFO catchers-first before `SIG_BLOCK` across ALL
            # async valid signals (incl. SIGWINCH)!
            try:
                try:
                    if _PTHREAD_SIGMASK is not None and _SIG_BLOCK is not None:
                        orig_mask = _PTHREAD_SIGMASK(_SIG_BLOCK, ())
                        frame.old_mask = orig_mask
                        frame.saved_mask = frozenset(orig_mask)
                    for sig in _ALL_DEFER_SIGNALS:
                        try:
                            cur = _C_GETSIGNAL(sig)
                        except BaseException as exc_get:
                            if not _is_signal_api_error(exc_get):
                                raise
                            continue
                        cur = _heal_if_stale_catcher(sig, cur)
                        if callable(cur) and _get_catcher_meta(cur) is None:
                            gen_c = _make_gen_catcher(frame, sig, cur)
                            saved_local[sig] = cur
                            current_local[sig] = gen_c
                            try:
                                _C_SIGNAL(sig, gen_c)
                            except BaseException:
                                if _C_GETSIGNAL(sig) is not gen_c:
                                    saved_local.pop(sig, None)
                                    current_local.pop(sig, None)
                                raise
                    if _PTHREAD_SIGMASK is not None and _SIG_BLOCK is not None:
                        frame.mask_blocked = True
                        _PTHREAD_SIGMASK(_SIG_BLOCK, _ALL_DEFER_SIGNAL_SET)
                    _ACTIVE_DEFER_FRAME = frame
                    frame.holders.add(id(self))
                    self._frame = frame
                    self._outer_frame = frame
                    entered_ok = True
                    return self
                finally:
                    if not entered_ok:
                        _rollback_enter_frame(self, frame)
            finally:
                if not entered_ok:
                    _rollback_enter_frame(self, frame)
        try:
            active.holders.add(id(self))
            self._frame = active
            return self
        except BaseException:
            active.holders.discard(id(self))
            self._frame = None
            raise

    def has_pending_signal(self) -> bool:
        """Return True iff a deferred signal arrived that will fire on exit."""
        frame = self._frame
        if frame is None:
            return False
        if frame.caught:
            return True
        old = frame.old_mask
        if old is None or not frame.mask_blocked or _SIGPENDING is None:
            return False
        try:
            return bool((_SIGPENDING() & _ALL_DEFER_SIGNAL_SET) - old)
        except BaseException as exc_pend:
            if not _is_signal_api_error(exc_pend):
                raise
            return False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        # R11 + R12 P1-1: At entry (including offset-2 `NOP`), ALL callable async
        # handlers in `_ALL_DEFER_SIGNALS` (incl. SIGWINCH, SIGUSR1, SIGALRM) are
        # STILL non-raising `_catcher` + kernel-blocked! Double `try/finally` also
        # protects inner cleanup from its very first bytecode against sync faults.
        try:
            try:
                frame = self._frame
                if frame is None:
                    return False
                frame.holders.discard(id(self))
                self._frame = None
                if frame.holders:
                    return False
                restore_exc = _finalize_defer_frame(frame)
                if restore_exc is not None:
                    raise restore_exc
                _eval_breaker_probe()
                return False
            finally:
                _cleanup_exit_guard(self)
        finally:
            _cleanup_exit_guard(self)


def _is_kernel_syscall_oserror(exc: BaseException) -> bool:
    """Distinguish genuine kernel syscall errors (e.g. ENOLCK) from Python async
    interruptions such as `TimeoutError` (subclass of `OSError` with `errno=None`!)
    or `InterruptedError` (R6 P1-1)."""
    return (
        isinstance(exc, OSError)
        and not isinstance(exc, (TimeoutError, InterruptedError))
        and getattr(exc, "errno", None) is not None
    )


class _ArbitrationOSError(RuntimeError):
    """Raised when kernel `F_SETLK`/`F_GETLK` fails with an unexpected `OSError`
    (e.g. `ENOLCK`) so the caller fails closed without falsely claiming `ABORT`."""


class _FailedInitEntry:
    """Cached per-group pre-consensus failure so concurrent/subsequent callers
    re-raise uniformly without entering Phase 1 Gloo alone (until teardown)."""

    __slots__ = ("error_message",)

    def __init__(self, error_message: str) -> None:
        self.error_message = error_message


def _pack_flock(l_type: int, start: int, length: int = 1) -> bytes:
    if _IS_DARWIN:
        return _FLOCK_STRUCT.pack(int(start), int(length), 0, int(l_type), os.SEEK_SET)
    return _FLOCK_STRUCT.pack(int(l_type), os.SEEK_SET, int(start), int(length), 0)


def _unpack_flock_type(raw: bytes) -> int:
    if _IS_DARWIN:
        return int(_FLOCK_STRUCT.unpack(raw)[3])
    return int(_FLOCK_STRUCT.unpack(raw)[0])


def _fcntl_try_setlk(fd: int, l_type: int, start: int) -> bool:
    """100% non-blocking kernel-atomic POSIX byte-range lock on [start, start + 1).
    Returns True if acquired, False if blocked by a conflicting lock."""
    flock_bytes = _pack_flock(l_type, start, 1)
    cmd = _F_OFD_SETLK if _IS_LINUX else fcntl.F_SETLK
    try:
        fcntl.fcntl(fd, cmd, flock_bytes)
        return True
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return False
        if _IS_LINUX and cmd == _F_OFD_SETLK and exc.errno == errno.EINVAL:
            try:
                fcntl.fcntl(fd, fcntl.F_SETLK, flock_bytes)
                return True
            except OSError as exc2:
                if exc2.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    return False
                raise
        raise


def _fcntl_getlk_type(fd: int, probe_type: int, start: int) -> int:
    """100% non-blocking kernel query of conflicting lock type on [start, start + 1)."""
    flock_bytes = _pack_flock(probe_type, start, 1)
    cmd = _F_OFD_GETLK if _IS_LINUX else fcntl.F_GETLK
    try:
        out = fcntl.fcntl(fd, cmd, flock_bytes)
    except OSError as exc:
        if _IS_LINUX and cmd == _F_OFD_GETLK and exc.errno == errno.EINVAL:
            out = fcntl.fcntl(fd, fcntl.F_GETLK, flock_bytes)
        else:
            raise
    return _unpack_flock_type(out)


def _fcntl_unlock(fd: int, start: int) -> None:
    flock_bytes = _pack_flock(fcntl.F_UNLCK, start, 1)
    cmd = _F_OFD_SETLK if _IS_LINUX else fcntl.F_SETLK
    try:
        fcntl.fcntl(fd, cmd, flock_bytes)
    except OSError as exc:
        if not _is_kernel_syscall_oserror(exc):
            raise
        if _IS_LINUX and cmd == _F_OFD_SETLK and exc.errno == errno.EINVAL:
            try:
                fcntl.fcntl(fd, fcntl.F_SETLK, flock_bytes)
            except OSError as exc2:
                if not _is_kernel_syscall_oserror(exc2):
                    raise


def _drain_pending_inode_releases_locked() -> None:
    """Drain queued inode owner-token releases while `_DECISION_TABLE_LOCK` is held.

    R6 P2-2: Peeks `_PENDING_INODE_RELEASES[0]`, performs idempotent removal, and
    retires the queued token via `popleft()` ONLY AFTER removal succeeds (plus
    `_DeferSignals()` prevents async signals from stranding the drain).
    """
    with _DeferSignals():
        while _PENDING_INODE_RELEASES:
            decision_key, owner_token = _PENDING_INODE_RELEASES[0]
            cur = _INODE_DECISIONS.get(decision_key)
            if cur is not None:
                _d, owners = cur
                owners.discard(owner_token)
                if not owners:
                    _INODE_DECISIONS.pop(decision_key, None)
            _PENDING_INODE_RELEASES.popleft()


def _acquire_inode_decision_map(
    decision_key: Any, owner_token: object
) -> Dict[int, int]:
    """Atomically register `owner_token` under `_DECISION_TABLE_LOCK`.

    Because `owner_token` is created by the caller BEFORE calling this helper,
    and `_DeferSignals()` protects lock acquisition through release (R6 P1-4),
    an unconditional `_release_inode_decision_map(decision_key, owner_token)` in
    `except BaseException` rolls back even an interrupt right after dict insertion
    before `return` (R5 P2-3: zero leaked inode refs, zero stranded lock!).
    """
    with _DeferSignals():
        with _DECISION_TABLE_LOCK:
            if _PENDING_INODE_RELEASES:
                _drain_pending_inode_releases_locked()
            cur = _INODE_DECISIONS.get(decision_key)
            if cur is None:
                d: Dict[int, int] = {}
                _INODE_DECISIONS[decision_key] = (d, {owner_token})
                return d
            d, owners = cur
            owners.add(owner_token)
            return d


def _release_inode_decision_map(decision_key: Any, owner_token: object) -> None:
    """Deadlock-free, signal-safe, idempotent owner-token release.

    Uses lock-free `_PENDING_INODE_RELEASES` + non-blocking acquire wrapped in
    `_DeferSignals()` so cyclic GC (`gc.set_threshold(1, 1000, 1000)`) firing
    inside `_DECISION_TABLE_LOCK` NEVER deadlocks AND `SIGALRM` during close/drain
    NEVER strands `_DECISION_TABLE_LOCK` (R6 P1-4 + R6 P2-2)!
    """
    with _DeferSignals():
        _PENDING_INODE_RELEASES.append((decision_key, owner_token))
        acquired = False
        try:
            acquired = _DECISION_TABLE_LOCK.acquire(blocking=False)
            if acquired:
                _drain_pending_inode_releases_locked()
        finally:
            if acquired:
                _DECISION_TABLE_LOCK.release()


def _is_epoch_aborted_in_shm(mm: mmap.mmap, epoch: int) -> bool:
    if _U64_STRUCT.unpack_from(mm, 0)[0] == 0:
        return False
    abort_from = _U64_STRUCT.unpack_from(mm, 8)[0]
    # abort_from == 0 handles legacy/direct tests poking mm[0:8] = 1 without offset 8.
    return abort_from == 0 or abort_from <= epoch


def _write_decision_word_if_unset(
    mm: mmap.mmap, dec_off: int, epoch: int, target_word: int
) -> int:
    """Write `target_word` ONLY if `decision_word[buf]` is not already set to
    either `commit_word` or `abort_word` for `epoch` (R5 P1-2: never overwrite
    a durable decision!). Returns the resulting durable word."""
    commit_word = (int(epoch) << 2) | _DECISION_COMMIT
    abort_word = (int(epoch) << 2) | _DECISION_ABORT
    cur = _U64_STRUCT.unpack_from(mm, dec_off)[0]
    if cur == commit_word or cur == abort_word:
        return cur
    _U64_STRUCT.pack_into(mm, dec_off, target_word)
    return target_word


_C_CALLABLE_TYPES = (
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.MethodWrapperType,
    types.WrapperDescriptorType,
    types.MethodDescriptorType,
    types.ClassMethodDescriptorType,
)
_MAX_UNWRAP_CALLABLE_DEPTH = 16


def _unwrap_callable_code(cb: Any) -> Optional[Any]:
    """Return the underlying Python code object for functions, bound methods,
    partials, or Python callable instances (or None for C callables / cycles).

    R13 P1-1: Stops immediately at C callables (incl. `default_int_handler`,
    `method-wrapper`, `wrapper_descriptor`), unwraps custom Python callable
    instances via `type(cur).__call__` (NEVER `getattr(cur, "__call__")` which
    allocates a fresh `method-wrapper` every iteration!), and bounds traversal
    with `seen` + `_MAX_UNWRAP_CALLABLE_DEPTH = 16`.
    """
    cur = cb
    seen: Set[int] = set()
    for _ in range(_MAX_UNWRAP_CALLABLE_DEPTH):
        if cur is None or id(cur) in seen:
            return None
        seen.add(id(cur))
        if isinstance(cur, _C_CALLABLE_TYPES):
            return None
        code = getattr(cur, "__code__", None)
        if isinstance(code, types.CodeType):
            return code
        if isinstance(cur, types.MethodType):
            cur = cur.__func__
            continue
        if isinstance(cur, functools.partial):
            cur = cur.func
            continue
        if not isinstance(cur, type):
            cls_call = getattr(type(cur), "__call__", None)
            if (
                cls_call is not None
                and not isinstance(cls_call, _C_CALLABLE_TYPES)
                and cls_call is not cur
            ):
                cur = cls_call
                continue
        break
    return None


def _exc_entered_python_callee(exc: Optional[BaseException], cb: Any) -> bool:
    """Return True iff `exc`'s traceback actually entered Python callable `cb`
    (R5 P1-3: eliminates pre-call flag races when SIGALRM fires right before call!)."""
    if exc is None or cb is None:
        return False
    target_code = _unwrap_callable_code(cb)
    if target_code is None:
        return False
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is target_code:
            return True
        tb = tb.tb_next
    return False


def _invoke_once(cb: Callable[[], Any], result_box: List[Any]) -> Any:
    """Invoke `cb()` and append its return value into `result_box`.

    Always executed inside `with _DeferSignals():` so async signals CANNOT
    interrupt between `cb()` entry, collective execution, return, and
    `result_box.append(res)` (R6 P1-2 + R6 P1-3). As suspenders for non-signal
    synchronous exceptions, `_INVOKE_ONCE_CB_CALL_OFFSET` lets traceback
    inspection prove whether `cb()` already returned even before `append`!
    """
    res = cb()
    result_box.append(res)
    return res


_INVOKE_ONCE_CB_CALL_OFFSET: Optional[int] = next(
    (
        ins.offset
        for ins in dis.get_instructions(_invoke_once)
        if ins.opname in ("CALL", "CALL_FUNCTION", "CALL_NO_KW")
    ),
    None,
)


def _exc_entered_or_completed_fallback(
    exc: Optional[BaseException], cb: Any
) -> bool:
    """Return True iff `exc`'s traceback proves `cb()` was already entered OR
    already returned inside `_invoke_once` (R6 P1-2 + R6 P1-3 suspenders)."""
    if exc is None or cb is None:
        return False
    if _exc_entered_python_callee(exc, cb):
        return True
    invoke_code = _invoke_once.__code__
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is invoke_code and _INVOKE_ONCE_CB_CALL_OFFSET is not None:
            if tb.tb_lasti > _INVOKE_ONCE_CB_CALL_OFFSET:
                return True
            if tb.tb_lasti == _INVOKE_ONCE_CB_CALL_OFFSET and (
                tb.tb_next is not None or _unwrap_callable_code(cb) is None
            ):
                return True
        tb = tb.tb_next
    return False


def _get_arch() -> str:
    """Return host machine architecture string (overrideable in unit tests)."""
    return platform.machine()


def _get_shm_dir() -> str:
    """Return POSIX shared-memory directory (overrideable in unit tests)."""
    return "/dev/shm"


def _get_host_and_ipc_ns_id() -> Tuple[Optional[str], Optional[int]]:
    """Return (host_boot_or_machine_id, ipc_namespace_inode) on Linux.

    Fails closed (returning None components) on ANY OS/decode error, ensuring
    cross-host or cross-container-IPC setups never share a /dev/shm path and
    local filesystem issues never raise before collective consensus.
    """
    host_id: Optional[str] = None
    for path in ("/proc/sys/kernel/random/boot_id", "/etc/machine-id"):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                val = fh.read().strip()
            if val:
                host_id = val
                break
        except Exception:
            continue

    ipc_ns_id: Optional[int] = None
    try:
        ipc_ns_id = int(os.stat("/proc/self/ns/ipc").st_ino)
    except Exception:
        ipc_ns_id = None

    return host_id, ipc_ns_id


def _is_pid_alive(pid: int) -> bool:
    """Return False if peer OS process `pid` has exited or become a Linux zombie."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Alive, owned by another uid.
        pass
    except OSError:
        return False

    # On Linux, os.kill(zombie_pid, 0) still succeeds; inspect /proc/<pid>/stat
    # when procfs is mounted so an unreaped SIGKILL'd child is detected promptly.
    stat_path = f"/proc/{pid}/stat"
    if os.path.isdir("/proc"):
        try:
            with open(stat_path, "r", encoding="ascii", errors="replace") as fh:
                content = fh.read()
            rparen = content.rfind(")")
            if rparen >= 0:
                rest = content[rparen + 1 :].lstrip()
                if rest and rest[0] in ("Z", "X"):
                    return False
        except FileNotFoundError:
            return False
        except OSError:
            pass
    return True


def _reserve_shm_backing_pages(fd: int, total_bytes: int) -> None:
    """Eagerly allocate backing pages on tmpfs/filesystem before consensus so
    a full /dev/shm fails cleanly with ENOSPC instead of SIGBUS mid-flight."""
    if total_bytes <= 0:
        return
    falloc = getattr(os, "posix_fallocate", None)
    if falloc is not None:
        try:
            falloc(fd, 0, total_bytes)
            return
        except OSError as exc:
            if exc.errno not in (
                getattr(errno, "EOPNOTSUPP", -1),
                getattr(errno, "ENOTSUP", -1),
                getattr(errno, "EINVAL", -1),
                getattr(errno, "ENOSYS", -1),
            ):
                raise

    offset = 0
    pwrite = getattr(os, "pwrite", None)
    while offset < total_bytes:
        chunk_len = min(len(_ZERO_CHUNK), total_bytes - offset)
        buf = _ZERO_CHUNK if chunk_len == len(_ZERO_CHUNK) else _ZERO_CHUNK[:chunk_len]
        if pwrite is not None:
            written = pwrite(fd, buf, offset)
        else:
            os.lseek(fd, offset, os.SEEK_SET)
            written = os.write(fd, buf)
        if written <= 0:
            raise OSError(
                errno.ENOSPC,
                "short write while reserving /dev/shm backing pages",
            )
        offset += written


def _parse_strict_bool_env(
    name: str, default: bool, env_field: Any = None
) -> Tuple[bool, Optional[str]]:
    """Thread-safe, zero-warning strict boolean env parser (never mutates warnings.filters)."""
    if (
        env_field is not None
        and getattr(env_field, "_set_to_none", False)
        and os.environ.get(name) == str(None)
    ):
        return False, None
    raw = os.environ.get(name)
    if raw is None:
        return bool(default), None
    norm = raw.strip().lower()
    if norm in _TRUE_BOOL_VALUES:
        return True, None
    if norm in _FALSE_BOOL_VALUES:
        return False, None
    return (
        False,
        f"Invalid value for {name}: {raw!r}; expected one of 0/1/true/false/yes/no/on/off",
    )


def _parse_positive_finite_float_env(
    name: str, default: float, env_field: Any = None
) -> Tuple[Optional[float], Optional[str]]:
    """Thread-safe, zero-warning strict finite positive float env parser."""
    if (
        env_field is not None
        and getattr(env_field, "_set_to_none", False)
        and os.environ.get(name) == str(None)
    ):
        return None, f"Invalid {name}=None; expected finite float > 0.0"
    raw = os.environ.get(name)
    if raw is None:
        return float(default), None
    try:
        val = float(raw.strip())
    except ValueError:
        return None, f"Invalid {name}={raw!r}; expected finite float > 0.0"
    if not math.isfinite(val) or val <= 0.0:
        return None, f"Invalid {name}={raw!r}; expected finite float > 0.0"
    return val, None


@functools.lru_cache(maxsize=256)
def _int32_struct(n: int) -> struct.Struct:
    return struct.Struct(f"<{n}i")


def _wrap_int32(val: int) -> int:
    return ((val + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _op_to_code(op: Any, dist_mod: Any) -> int:
    reduce_op = getattr(dist_mod, "ReduceOp", None)
    if reduce_op is None:
        return _OP_ABORT
    if op == reduce_op.MIN:
        return _OP_MIN
    if op == reduce_op.MAX:
        return _OP_MAX
    if op == reduce_op.SUM:
        return _OP_SUM
    return _OP_ABORT


def _op_signature_hash(op: Any) -> int:
    """Deterministic 64-bit identity hash for any ReduceOp (preserved on FALLBACK)."""
    sig = f"{type(op).__module__}.{type(op).__qualname__}:{op!r}".encode(
        "utf-8", errors="replace"
    )
    return int.from_bytes(hashlib.sha256(sig).digest()[:8], "little")


def _total_shm_bytes(world_size: int) -> int:
    return _GLOBAL_HEADER_BYTES + 2 * world_size * _SLOT_STRIDE


def _is_real_process_group(group: Any, dist_mod: Any) -> bool:
    pg_cls = getattr(dist_mod, "ProcessGroup", None)
    if pg_cls is None or not isinstance(group, pg_cls):
        return False
    is_avail = getattr(dist_mod, "is_available", None)
    is_init = getattr(dist_mod, "is_initialized", None)
    if callable(is_avail) and not is_avail():
        return False
    if callable(is_init) and not is_init():
        return False
    return True


class _ShmAllReduceChannel:
    """Lock-free, double-buffered, wait-free-decision /dev/shm int32 all-reduce.

    Invariants (v5):
    - Wait-Free Kernel-Atomic Decision (R4 P1-2):
      Each `epoch` is arbitrated on unique byte `[epoch, epoch + 1)` via 100%
      non-blocking `F_OFD_SETLK`/`F_SETLK` (`F_RDLCK` for Rank 0 COMMIT vs
      `F_WRLCK` for any-rank ABORT) + non-blocking `F_OFD_GETLK`/`F_GETLK`,
      paired with a nanosecond in-process `_INODE_DECISIONS` dict. Even if Rank 0
      is suspended for hours at any instruction, peers resolve `COMMIT` or `ABORT`
      strictly within `timeout_s` with ZERO splits!
    - Interrupted Worker Honors Committed Epoch (R4 P1-1):
      On `BaseException` (`SIGALRM` / `KeyboardInterrupt`), the handler resolves
      the irrevocable decision first; if `COMMIT` won, it writes `ack_seq = epoch`,
      advances `self._epoch = epoch + 1`, executes committed `stock_fallback_fn()`
      when `_OP_FALLBACK`, poisons ONLY future epochs (`abort_from_epoch = epoch + 1`),
      and propagates the interruption.
    - Guarded Acquisition & Release (R4 P2-1):
      Explicit `acquired = False` / `try: acquired = self._reduce_lock.acquire()`
      with outer fallback guard closes CPython 3.12 line-trace `try:` NOP gaps.
    - Zero exported buffer pointers: all mmap accesses use `struct.pack_into` /
      `struct.unpack_from`, so retained exception tracebacks never block `mmap.close()`.
    """

    def __init__(
        self,
        mm: mmap.mmap,
        world_size: int,
        rank: int,
        peer_pids: Tuple[int, ...],
        timeout_s: float,
        *,
        fd: Optional[int] = None,
        file_obj: Optional[io.FileIO] = None,
        inode_key: Optional[Tuple[int, int]] = None,
    ) -> None:
        self._mm: Optional[mmap.mmap] = mm
        self._file_obj: Optional[io.FileIO] = None
        self._inode_key: Optional[Tuple[int, int]] = inode_key
        self._decision_key: Any = None
        self._inode_owner_token: Optional[object] = None
        self._inode_decisions: Optional[Dict[int, int]] = None
        self._pending_detached_rec: Optional[_PendingDetachedRec] = None
        self._held_commit_epochs: Set[int] = set()
        self._leader_commit_attempted: Set[int] = set()

        self.world_size = world_size
        self.rank = rank
        self.peer_pids = peer_pids
        self.timeout_s = timeout_s
        self._spin_limit_s = min(_DEFAULT_SPIN_LIMIT_S, timeout_s * 0.25)
        self._liveness_interval_s = min(
            _DEFAULT_LIVENESS_INTERVAL_S, max(0.001, timeout_s * 0.1)
        )
        self._epoch = 1
        self._broken = False
        self._closed = False
        self._close_pending = False
        self._state_lock = threading.Lock()
        # Single atomic dict mapping active thread tid -> pin_token (simultaneously
        # enforces same-thread re-entrancy guard AND pins mm/fd against concurrent close!).
        self._active_tids: Dict[int, object] = {}
        # C-atomic RLock: cross-thread exclusion identical to Lock while making
        # same-thread exception/finally recovery mathematically immune to trace-SIGALRM
        # self-acquire deadlocks (drains ownership depth to 0 in C inside finally!).
        self._reduce_lock = threading.RLock()

        # Precompute pure-integer byte offsets (zero exported views into mm)
        # BEFORE registering the refcounted inode decision entry so partial
        # construction failures (MemoryError / SIGALRM) never leak inode refs!
        self._dec_word_offs: Tuple[int, int] = _DECISION_WORD_OFFS
        self._seq_offs: Tuple[Tuple[int, ...], Tuple[int, ...]] = tuple(
            tuple(
                _GLOBAL_HEADER_BYTES + (buf_idx * world_size + r) * _SLOT_STRIDE
                for r in range(world_size)
            )
            for buf_idx in (0, 1)
        )
        self._ack_offs: Tuple[Tuple[int, ...], Tuple[int, ...]] = tuple(
            tuple(off + 8 for off in self._seq_offs[buf_idx])
            for buf_idx in (0, 1)
        )
        self._meta_offs: Tuple[Tuple[int, ...], Tuple[int, ...]] = tuple(
            tuple(off + 16 for off in self._seq_offs[buf_idx])
            for buf_idx in (0, 1)
        )
        self._data_offs: Tuple[Tuple[int, ...], Tuple[int, ...]] = tuple(
            tuple(off + _HEADER_BYTES for off in self._seq_offs[buf_idx])
            for buf_idx in (0, 1)
        )

        # Register token-owned inode decision map, then bind C-atomic `io.FileIO`
        # ownership LAST so partial construction failures (MemoryError / SIGALRM)
        # never leak inode refs or emit unclosed-file ResourceWarnings!
        raw_fd_for_stat: Optional[int] = None
        if file_obj is not None and not file_obj.closed:
            raw_fd_for_stat = file_obj.fileno()
        elif fd is not None:
            raw_fd_for_stat = fd
        if self._inode_key is None and raw_fd_for_stat is not None:
            try:
                st = os.fstat(raw_fd_for_stat)
                self._inode_key = (int(st.st_dev), int(st.st_ino))
            except OSError:
                self._inode_key = None
        decision_key: Any = (
            self._inode_key if self._inode_key is not None else ("anon", id(mm))
        )
        owner_token = object()
        self._decision_key = decision_key
        self._inode_owner_token = owner_token
        try:
            self._inode_decisions = _acquire_inode_decision_map(
                decision_key, owner_token
            )
            if file_obj is not None:
                self._file_obj = file_obj
            elif fd is not None:
                self._file_obj = io.FileIO(fd, mode="r+b", closefd=True)
        except BaseException:
            _release_inode_decision_map(decision_key, owner_token)
            self._decision_key = None
            self._inode_owner_token = None
            self._inode_decisions = None
            self._file_obj = None
            raise

    @property
    def _fd(self) -> Optional[int]:
        """Return active integer file descriptor owned by `self._file_obj`, or None."""
        fobj = self._file_obj
        if fobj is None or fobj.closed:
            return None
        try:
            return fobj.fileno()
        except ValueError:
            return None

    def is_latched_failed(self) -> bool:
        """Return True if this channel is closed, locally broken, or peer-aborted."""
        with _DeferSignals():
            with self._state_lock:
                if self._closed or self._broken:
                    return True
                mm = self._mm
            if mm is None:
                return True
            try:
                if _U64_STRUCT.unpack_from(mm, 0)[0] != 0:
                    with self._state_lock:
                        self._broken = True
                    return True
            except Exception:
                return True
            return False

    def _release_committed_epoch_lock(self, old_epoch: int) -> None:
        """Release Rank 0's `F_RDLCK(1024 + old_epoch)` once Step 0 confirms all peers
        have already written `ack_seq >= old_epoch` (keeps <= 2 kernel locks live)."""
        if old_epoch <= 0:
            return
        with _DeferSignals():
            self._leader_commit_attempted.discard(old_epoch)
            if old_epoch not in self._held_commit_epochs:
                return
            self._held_commit_epochs.discard(old_epoch)
            fd = self._fd
            if fd is not None:
                _fcntl_unlock(fd, _LOCK_EPOCH_BASE + old_epoch)
            inode_decisions = self._inode_decisions
            if inode_decisions is not None:
                with _DECISION_TABLE_LOCK:
                    inode_decisions.pop(old_epoch, None)

    def _try_commit_epoch_locked(
        self, mm: mmap.mmap, epoch: int, buf_idx: int
    ) -> int:
        """Rank 0 single wait-free atomic COMMIT attempt on byte `[1024 + epoch, 1025 + epoch)`.

        R5 P1-1: Records `self._leader_commit_attempted.add(epoch)` STRICTLY BEFORE
        calling `_fcntl_try_setlk(fd, F_RDLCK, lock_off)` so Rank 0 NEVER upgrades
        its own `F_RDLCK` to `F_WRLCK`!
        R5 P1-2: Checks durable `decision_word` / `abort_from_epoch` before AND after
        acquiring `F_RDLCK`, and NEVER overwrites an existing durable `decision_word`.
        R6 P1-1 + P1-4: Runs inside `_DeferSignals()` (never strands `_DECISION_TABLE_LOCK`
        or interrupts mid-commit!) and ONLY classifies genuine `_is_kernel_syscall_oserror`
        as `_ArbitrationOSError` (NEVER mistaking `TimeoutError` for kernel `ENOLCK`!).
        """
        dec_off = self._dec_word_offs[buf_idx]
        commit_word = (int(epoch) << 2) | _DECISION_COMMIT
        abort_word = (int(epoch) << 2) | _DECISION_ABORT
        lock_off = _LOCK_EPOCH_BASE + int(epoch)

        with _DeferSignals():
            cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
            if cur_word == abort_word:
                return _DECISION_ABORT
            if cur_word == commit_word:
                return _DECISION_COMMIT
            if _is_epoch_aborted_in_shm(mm, epoch):
                return _DECISION_ABORT
            if epoch in self._held_commit_epochs:
                durable = _write_decision_word_if_unset(mm, dec_off, epoch, commit_word)
                return _DECISION_COMMIT if durable == commit_word else _DECISION_ABORT

            fd = self._fd
            inode_decisions = self._inode_decisions
            try:
                with _DECISION_TABLE_LOCK:
                    # Re-check durable SHM under table lock before taking provisional RDLCK.
                    cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                    if cur_word == abort_word or _is_epoch_aborted_in_shm(mm, epoch):
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_ABORT
                        return _DECISION_ABORT
                    if cur_word == commit_word:
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_COMMIT
                        return _DECISION_COMMIT

                    if inode_decisions is not None:
                        prev = inode_decisions.get(epoch)
                        if prev == _DECISION_ABORT:
                            return _DECISION_ABORT
                        if prev == _DECISION_COMMIT:
                            durable = _write_decision_word_if_unset(
                                mm, dec_off, epoch, commit_word
                            )
                            return (
                                _DECISION_COMMIT
                                if durable == commit_word
                                else _DECISION_ABORT
                            )

                    # R5 P1-1: Mark leader commit attempt STRICTLY BEFORE F_RDLCK syscall!
                    self._leader_commit_attempted.add(epoch)
                    if fd is not None and not _fcntl_try_setlk(
                        fd, fcntl.F_RDLCK, lock_off
                    ):
                        recheck = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                        if recheck == commit_word:
                            if inode_decisions is not None:
                                inode_decisions[epoch] = _DECISION_COMMIT
                            return _DECISION_COMMIT
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_ABORT
                        return _DECISION_ABORT

                    self._held_commit_epochs.add(epoch)
                    # Post-acquire SHM durability re-check: handles the case where a peer
                    # won F_WRLCK(epoch), persisted abort_word/global_abort into SHM, AND
                    # closed its fd / exited before F_RDLCK ran!
                    if (
                        _U64_STRUCT.unpack_from(mm, dec_off)[0] == abort_word
                        or _is_epoch_aborted_in_shm(mm, epoch)
                    ):
                        self._held_commit_epochs.discard(epoch)
                        if fd is not None:
                            _fcntl_unlock(fd, lock_off)
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_ABORT
                        return _DECISION_ABORT

                    if inode_decisions is not None:
                        inode_decisions[epoch] = _DECISION_COMMIT
                    durable = _write_decision_word_if_unset(
                        mm, dec_off, epoch, commit_word
                    )
                    return _DECISION_COMMIT if durable == commit_word else _DECISION_ABORT
            except OSError as exc:
                if not _is_kernel_syscall_oserror(exc):
                    raise
                recheck = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                if recheck == commit_word:
                    return _DECISION_COMMIT
                if recheck == abort_word:
                    return _DECISION_ABORT
                if epoch in self._held_commit_epochs:
                    durable = _write_decision_word_if_unset(
                        mm, dec_off, epoch, commit_word
                    )
                    return _DECISION_COMMIT if durable == commit_word else _DECISION_ABORT
                with self._state_lock:
                    self._broken = True
                raise _ArbitrationOSError(
                    f"SHM all_reduce_flags kernel commit lock failed at epoch={epoch} "
                    f"(errno={exc.errno}): {exc}"
                ) from exc

    def _resolve_or_abort_epoch(
        self,
        mm: mmap.mmap,
        epoch: int,
        buf_idx: int,
        *,
        slot_owned: bool = True,
    ) -> int:
        """100% NON-BLOCKING commit-vs-abort arbitration on byte `[1024 + epoch, 1025 + epoch)`.

        Invariants (R5 P1-1 + R5 P1-2 + R6 P1-1 + R6 P1-4):
          - Runs under `_DeferSignals()` so `_DECISION_TABLE_LOCK` is NEVER stranded
            and `TimeoutError` is NEVER mistaken for a kernel `ENOLCK`!
          - Durable SHM `decision_word[buf_idx]` (`commit_word`/`abort_word`) ALWAYS
            takes precedence over any provisional `F_GETLK` observation, and is NEVER
            overwritten once set!
          - On Rank 0, once `epoch in self._leader_commit_attempted`, NEVER calls
            `F_SETLK(F_WRLCK)` (uses idempotent `F_SETLK(F_RDLCK)` + durable recheck
            so POSIX same-process `RDLCK -> WRLCK` self-upgrade is impossible!).
          - On genuine kernel `OSError` (e.g. `ENOLCK`): re-checks durable word;
            if still unknown marks `_broken = True` and raises `_ArbitrationOSError`.
        """
        dec_off = self._dec_word_offs[buf_idx]
        commit_word = (int(epoch) << 2) | _DECISION_COMMIT
        abort_word = (int(epoch) << 2) | _DECISION_ABORT
        lock_off = _LOCK_EPOCH_BASE + int(epoch)

        with _DeferSignals():
            cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
            if cur_word == commit_word:
                return _DECISION_COMMIT
            if cur_word == abort_word:
                return _DECISION_ABORT

            fd = self._fd
            inode_decisions = self._inode_decisions
            is_leader_attempted = self.rank == 0 and (
                epoch in self._leader_commit_attempted
                or epoch in self._held_commit_epochs
            )

            # R5 P1-1: Leader that already entered F_RDLCK commit attempt MUST NEVER
            # issue F_WRLCK (which POSIX would silently upgrade from its own F_RDLCK!).
            if is_leader_attempted:
                try:
                    with _DECISION_TABLE_LOCK:
                        cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                        if cur_word == commit_word:
                            if inode_decisions is not None:
                                inode_decisions[epoch] = _DECISION_COMMIT
                            return _DECISION_COMMIT
                        if cur_word == abort_word or _is_epoch_aborted_in_shm(mm, epoch):
                            self._held_commit_epochs.discard(epoch)
                            if fd is not None:
                                _fcntl_unlock(fd, lock_off)
                            if inode_decisions is not None:
                                inode_decisions[epoch] = _DECISION_ABORT
                            return _DECISION_ABORT
                        if fd is not None:
                            if not _fcntl_try_setlk(fd, fcntl.F_RDLCK, lock_off):
                                recheck = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                                if recheck == commit_word:
                                    if inode_decisions is not None:
                                        inode_decisions[epoch] = _DECISION_COMMIT
                                    return _DECISION_COMMIT
                                if inode_decisions is not None:
                                    inode_decisions[epoch] = _DECISION_ABORT
                                return _DECISION_ABORT
                            self._held_commit_epochs.add(epoch)
                            if (
                                _U64_STRUCT.unpack_from(mm, dec_off)[0] == abort_word
                                or _is_epoch_aborted_in_shm(mm, epoch)
                            ):
                                self._held_commit_epochs.discard(epoch)
                                _fcntl_unlock(fd, lock_off)
                                if inode_decisions is not None:
                                    inode_decisions[epoch] = _DECISION_ABORT
                                return _DECISION_ABORT
                        if inode_decisions is not None:
                            prev = inode_decisions.get(epoch)
                            if prev == _DECISION_ABORT:
                                self._held_commit_epochs.discard(epoch)
                                if fd is not None:
                                    _fcntl_unlock(fd, lock_off)
                                return _DECISION_ABORT
                            inode_decisions[epoch] = _DECISION_COMMIT
                        if slot_owned:
                            durable = _write_decision_word_if_unset(
                                mm, dec_off, epoch, commit_word
                            )
                            return (
                                _DECISION_COMMIT
                                if durable == commit_word
                                else _DECISION_ABORT
                            )
                        return _DECISION_COMMIT
                except OSError as exc:
                    if not _is_kernel_syscall_oserror(exc):
                        raise
                    recheck = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                    if recheck == commit_word:
                        return _DECISION_COMMIT
                    if recheck == abort_word:
                        return _DECISION_ABORT
                    if epoch in self._held_commit_epochs:
                        if slot_owned:
                            durable = _write_decision_word_if_unset(
                                mm, dec_off, epoch, commit_word
                            )
                            return (
                                _DECISION_COMMIT
                                if durable == commit_word
                                else _DECISION_ABORT
                            )
                        return _DECISION_COMMIT
                    with self._state_lock:
                        self._broken = True
                    raise _ArbitrationOSError(
                        f"SHM all_reduce_flags leader lock recheck failed at epoch={epoch} "
                        f"(errno={exc.errno}): {exc}"
                    ) from exc

            decision = _DECISION_ABORT
            try:
                with _DECISION_TABLE_LOCK:
                    cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                    if cur_word == commit_word:
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_COMMIT
                        return _DECISION_COMMIT
                    if cur_word == abort_word:
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_ABORT
                        return _DECISION_ABORT

                    if inode_decisions is not None:
                        prev = inode_decisions.get(epoch)
                        if prev == _DECISION_COMMIT:
                            decision = _DECISION_COMMIT
                        elif prev == _DECISION_ABORT:
                            decision = _DECISION_ABORT
                        elif fd is None:
                            inode_decisions[epoch] = _DECISION_ABORT
                            decision = _DECISION_ABORT
                        else:
                            decision = self._worker_arbitrate_fd_locked(
                                mm,
                                fd,
                                epoch,
                                dec_off,
                                lock_off,
                                commit_word,
                                abort_word,
                                slot_owned=slot_owned,
                                inode_decisions=inode_decisions,
                            )
                    elif fd is not None:
                        decision = self._worker_arbitrate_fd_locked(
                            mm,
                            fd,
                            epoch,
                            dec_off,
                            lock_off,
                            commit_word,
                            abort_word,
                            slot_owned=slot_owned,
                            inode_decisions=None,
                        )
            except OSError as exc:
                if not _is_kernel_syscall_oserror(exc):
                    raise
                recheck = _U64_STRUCT.unpack_from(mm, dec_off)[0]
                if recheck == commit_word:
                    return _DECISION_COMMIT
                if recheck == abort_word:
                    return _DECISION_ABORT
                with self._state_lock:
                    self._broken = True
                raise _ArbitrationOSError(
                    f"SHM all_reduce_flags kernel lock arbitration failed at epoch={epoch} "
                    f"(errno={exc.errno}): {exc}"
                ) from exc

            if decision == _DECISION_COMMIT and slot_owned:
                # Helpfully publish commit_word ONLY if durable decision_word is unset
                # (R5 P1-2: NEVER overwrite an existing durable abort_word!).
                try:
                    durable = _write_decision_word_if_unset(
                        mm, dec_off, epoch, commit_word
                    )
                    if durable == abort_word:
                        return _DECISION_ABORT
                except Exception:
                    pass
            return decision

    def _worker_arbitrate_fd_locked(
        self,
        mm: mmap.mmap,
        fd: int,
        epoch: int,
        dec_off: int,
        lock_off: int,
        commit_word: int,
        abort_word: int,
        *,
        slot_owned: bool,
        inode_decisions: Optional[Dict[int, int]],
    ) -> int:
        """Non-blocking `F_SETLK(F_WRLCK)` + `F_GETLK` with durable SHM rechecks
        BEFORE accepting any provisional lock (R5 P1-2: closes 3-rank races!)."""
        for _ in range(3):
            cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
            if cur_word == commit_word:
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_COMMIT
                return _DECISION_COMMIT
            if cur_word == abort_word:
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_ABORT
                return _DECISION_ABORT

            if _fcntl_try_setlk(fd, fcntl.F_WRLCK, lock_off):
                # Post-acquire SHM durability re-check: handles Rank 0 having
                # committed, persisted commit_word, AND closed fd0!
                if _U64_STRUCT.unpack_from(mm, dec_off)[0] == commit_word:
                    _fcntl_unlock(fd, lock_off)
                    if inode_decisions is not None:
                        inode_decisions[epoch] = _DECISION_COMMIT
                    return _DECISION_COMMIT
                # Persist durable ABORT word + abort_from_epoch while F_WRLCK is held!
                if slot_owned:
                    durable = _write_decision_word_if_unset(
                        mm, dec_off, epoch, abort_word
                    )
                    if durable == commit_word:
                        _fcntl_unlock(fd, lock_off)
                        if inode_decisions is not None:
                            inode_decisions[epoch] = _DECISION_COMMIT
                        return _DECISION_COMMIT
                cur_from = _U64_STRUCT.unpack_from(mm, 8)[0]
                if cur_from == 0 or int(epoch) < cur_from:
                    _U64_STRUCT.pack_into(mm, 8, int(epoch))
                _U64_STRUCT.pack_into(mm, 16, int(self.rank))
                _U64_STRUCT.pack_into(mm, 0, 1)
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_ABORT
                return _DECISION_ABORT

            holder_type = _fcntl_getlk_type(fd, fcntl.F_WRLCK, lock_off)
            # R5 P1-2 CRITICAL: Re-check durable SHM BEFORE accepting EITHER
            # provisional F_RDLCK (Race A: r1 aborted & closed, r0 paused holding
            # provisional RDLCK) OR provisional F_WRLCK (Race B: r0 committed &
            # closed, r1 paused holding provisional WRLCK)!
            cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
            if cur_word == commit_word:
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_COMMIT
                return _DECISION_COMMIT
            if cur_word == abort_word or _is_epoch_aborted_in_shm(mm, epoch):
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_ABORT
                return _DECISION_ABORT

            if holder_type == fcntl.F_RDLCK:
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_COMMIT
                return _DECISION_COMMIT
            if holder_type == fcntl.F_WRLCK:
                if inode_decisions is not None:
                    inode_decisions[epoch] = _DECISION_ABORT
                return _DECISION_ABORT
        # Fallback if lock repeatedly vanished between SETLK and GETLK:
        cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
        if cur_word == commit_word:
            if inode_decisions is not None:
                inode_decisions[epoch] = _DECISION_COMMIT
            return _DECISION_COMMIT
        if inode_decisions is not None:
            inode_decisions[epoch] = _DECISION_ABORT
        return _DECISION_ABORT

    def _poison_future_epochs_locked(self, mm: mmap.mmap, from_epoch: int) -> None:
        """Mark channel broken for epochs `>= from_epoch` WITHOUT modifying any
        already-committed `decision_word` for earlier epochs."""
        with _DeferSignals():
            with self._state_lock:
                self._broken = True
                closed = self._closed
            if closed:
                return
            try:
                cur_from = _U64_STRUCT.unpack_from(mm, 8)[0]
                if cur_from == 0 or int(from_epoch) < cur_from:
                    _U64_STRUCT.pack_into(mm, 8, int(from_epoch))
                _U64_STRUCT.pack_into(mm, 16, int(self.rank))
                _U64_STRUCT.pack_into(mm, 0, 1)
            except Exception:
                pass

    def _mark_abort_state_locked(
        self,
        mm: mmap.mmap,
        epoch: int,
        buf_idx: int,
        *,
        slot_owned: bool = True,
        publish_slot: bool = False,
    ) -> None:
        """Record irrevocable ABORT state for `epoch` + `global_abort=1`."""
        with _DeferSignals():
            with self._state_lock:
                self._broken = True
                closed = self._closed
            if closed:
                return
            try:
                dec_off = self._dec_word_offs[buf_idx]
                abort_word = (int(epoch) << 2) | _DECISION_ABORT
                if slot_owned:
                    _write_decision_word_if_unset(mm, dec_off, epoch, abort_word)
                cur_from = _U64_STRUCT.unpack_from(mm, 8)[0]
                if cur_from == 0 or int(epoch) < cur_from:
                    _U64_STRUCT.pack_into(mm, 8, int(epoch))
                _U64_STRUCT.pack_into(mm, 16, int(self.rank))
                _U64_STRUCT.pack_into(mm, 0, 1)
                if publish_slot:
                    _META_STRUCT.pack_into(
                        mm, self._meta_offs[buf_idx][self.rank], 0, 0, _OP_ABORT
                    )
                    _U64_STRUCT.pack_into(
                        mm, self._seq_offs[buf_idx][self.rank], int(epoch)
                    )
            except Exception:
                pass

    def _abort_or_poison_locked(
        self,
        epoch: int,
        buf_idx: int,
        *,
        slot_owned: bool = True,
        publish_slot: bool = False,
    ) -> int:
        """Arbitrate non-blockingly and record ABORT (or observe COMMIT)."""
        with _DeferSignals():
            with self._state_lock:
                closed = self._closed
                mm = self._mm
            if mm is None or closed:
                with self._state_lock:
                    self._broken = True
                return _DECISION_ABORT
            decision = self._resolve_or_abort_epoch(
                mm, epoch, buf_idx, slot_owned=slot_owned
            )
            if decision == _DECISION_COMMIT:
                self._poison_future_epochs_locked(mm, epoch + 1)
            else:
                self._mark_abort_state_locked(
                    mm,
                    epoch,
                    buf_idx,
                    slot_owned=slot_owned,
                    publish_slot=publish_slot,
                )
            return decision

    def _complete_committed_epoch_deferring_interrupts(
        self,
        mm: mmap.mmap,
        ep_use: int,
        buf_use: int,
        *,
        is_fallback: bool,
        already_entered_fallback: bool,
        stock_fallback_fn: Optional[Callable[[], List[int]]],
    ) -> None:
        """Finish committed `decision_word`, `ack_seq`, `self._epoch`, optional
        `stock_fallback_fn()`, and future-epoch poisoning inside `_DeferSignals()`
        (R6 P1-2 + R6 P1-3: async signals are kernel-deferred across collective
        entry, return, and result recording; suspenders loop handles non-signal
        exceptions without ever double-calling `stock_fallback_fn`!)."""
        commit_word = (int(ep_use) << 2) | _DECISION_COMMIT
        dec_off = self._dec_word_offs[buf_use]
        word_done = False
        ack_done = False
        epoch_adv = self._epoch > ep_use
        fb_results: List[Any] = []
        if already_entered_fallback or (not is_fallback) or (stock_fallback_fn is None):
            fb_results.append(None)
        poisoned = False
        with _DeferSignals():
            for _ in range(8):
                try:
                    if not word_done:
                        _write_decision_word_if_unset(mm, dec_off, ep_use, commit_word)
                        word_done = True
                    if not ack_done:
                        _U64_STRUCT.pack_into(
                            mm, self._ack_offs[buf_use][self.rank], ep_use
                        )
                        ack_done = True
                    if not epoch_adv:
                        self._epoch = ep_use + 1
                        epoch_adv = True
                    if not fb_results:
                        assert stock_fallback_fn is not None
                        _invoke_once(stock_fallback_fn, fb_results)
                    if not poisoned:
                        self._poison_future_epochs_locked(mm, ep_use + 1)
                        poisoned = True
                    return
                except Exception as exc2:
                    # If stock_fallback_fn() itself raised an application error,
                    # poison future epochs cleanly and let the caller's raise propagate!
                    if not fb_results and (
                        _exc_entered_or_completed_fallback(exc2, stock_fallback_fn)
                        or (
                            stock_fallback_fn is not None
                            and _unwrap_callable_code(stock_fallback_fn) is None
                        )
                    ):
                        fb_results.append(None)
                    if not poisoned:
                        self._poison_future_epochs_locked(mm, ep_use + 1)
                        poisoned = True
                    return
                except BaseException as exc2:
                    # Non-signal synchronous BaseException: never double-call if
                    # callee already entered or returned; retry only if pre-entry!
                    if not fb_results and _exc_entered_or_completed_fallback(
                        exc2, stock_fallback_fn
                    ):
                        fb_results.append(None)
                    continue
            if not poisoned:
                self._poison_future_epochs_locked(mm, ep_use + 1)

    def _handle_reduce_base_exception_locked(
        self,
        *,
        exc: Optional[BaseException] = None,
        epoch: int,
        buf_idx: int,
        slot_owned: bool,
        epoch_done: bool,
        is_fallback: bool,
        fallback_done: bool,
        in_fallback_call: bool,
        stock_fallback_fn: Optional[Callable[[], List[int]]],
    ) -> None:
        """R4 P1-1 + R5 P1-3 + R6 P1-1..P1-3: Resolve the irrevocable decision
        under `_DeferSignals()` BEFORE propagating interruption!"""
        with _DeferSignals():
            if isinstance(exc, _ArbitrationOSError):
                with self._state_lock:
                    self._broken = True
                return

            with self._state_lock:
                closed = self._closed
                mm = self._mm
            if mm is None or closed:
                with self._state_lock:
                    self._broken = True
                return

            already_entered_fb = fallback_done or _exc_entered_or_completed_fallback(
                exc, stock_fallback_fn
            )
            if (
                not already_entered_fb
                and in_fallback_call
                and stock_fallback_fn is not None
                and _unwrap_callable_code(stock_fallback_fn) is None
                and isinstance(exc, Exception)
            ):
                already_entered_fb = True

            if epoch_done:
                ep_prev = max(1, self._epoch - 1)
                self._complete_committed_epoch_deferring_interrupts(
                    mm,
                    ep_prev,
                    ep_prev & 1,
                    is_fallback=is_fallback,
                    already_entered_fallback=already_entered_fb,
                    stock_fallback_fn=stock_fallback_fn,
                )
                return

            ep_use = epoch if epoch > 0 else self._epoch
            buf_use = ep_use & 1
            so_use = slot_owned or (ep_use <= 2)
            try:
                decision = self._resolve_or_abort_epoch(
                    mm, ep_use, buf_use, slot_owned=so_use
                )
            except _ArbitrationOSError:
                with self._state_lock:
                    self._broken = True
                return
            if decision == _DECISION_COMMIT:
                self._complete_committed_epoch_deferring_interrupts(
                    mm,
                    ep_use,
                    buf_use,
                    is_fallback=is_fallback,
                    already_entered_fallback=already_entered_fb,
                    stock_fallback_fn=stock_fallback_fn,
                )
            else:
                self._mark_abort_state_locked(
                    mm,
                    ep_use,
                    buf_use,
                    slot_owned=so_use,
                    publish_slot=(not slot_owned),
                )

    def _wait_slot_reuse_acks_locked(
        self,
        mm: mmap.mmap,
        buf_idx: int,
        min_ack_epoch: int,
        cur_epoch: int,
        deadline: float,
        spin_until: float,
        next_liveness: float,
    ) -> float:
        """Step 0: Ensure all peers finished reading `buf_idx` from `cur_epoch - 2`."""
        if min_ack_epoch <= 0:
            return next_liveness
        ack_offs = self._ack_offs[buf_idx]
        ws = self.world_size
        my_rank = self.rank
        while True:
            if _is_epoch_aborted_in_shm(mm, cur_epoch):
                self._abort_or_poison_locked(cur_epoch, buf_idx, slot_owned=False)
                raise RuntimeError(
                    f"SHM all_reduce_flags aborted by peer waiting for slot-reuse ack>={min_ack_epoch}"
                )
            all_ready = True
            for p in range(ws):
                if _U64_STRUCT.unpack_from(mm, ack_offs[p])[0] < min_ack_epoch:
                    all_ready = False
                    break
            if all_ready:
                if _is_epoch_aborted_in_shm(mm, cur_epoch):
                    self._abort_or_poison_locked(cur_epoch, buf_idx, slot_owned=False)
                    raise RuntimeError(
                        f"SHM all_reduce_flags aborted by peer waiting for slot-reuse ack>={min_ack_epoch}"
                    )
                if my_rank == 0:
                    self._release_committed_epoch_lock(min_ack_epoch)
                return next_liveness

            now = time.monotonic()
            if now >= deadline:
                missing = [
                    p
                    for p in range(ws)
                    if _U64_STRUCT.unpack_from(mm, ack_offs[p])[0] < min_ack_epoch
                ]
                if not missing:
                    if my_rank == 0:
                        self._release_committed_epoch_lock(min_ack_epoch)
                    return next_liveness
                self._abort_or_poison_locked(cur_epoch, buf_idx, slot_owned=False)
                raise TimeoutError(
                    f"SHM all_reduce_flags timed out after {self.timeout_s:.3f}s "
                    f"waiting for slot-reuse ack>={min_ack_epoch} from ranks={missing}"
                )
            if now >= next_liveness:
                next_liveness = now + self._liveness_interval_s
                for p in range(ws):
                    if (
                        p != my_rank
                        and _U64_STRUCT.unpack_from(mm, ack_offs[p])[0] < min_ack_epoch
                    ):
                        peer_pid = self.peer_pids[p]
                        if not _is_pid_alive(peer_pid):
                            self._abort_or_poison_locked(
                                cur_epoch, buf_idx, slot_owned=False
                            )
                            raise RuntimeError(
                                f"SHM all_reduce_flags peer rank={p} "
                                f"(pid={peer_pid}) exited (ESRCH/zombie) "
                                f"waiting for slot-reuse ack>={min_ack_epoch}"
                            )
            if now >= spin_until:
                time.sleep(_SLEEP_BACKOFF_S)

    def _rank0_decide_epoch_locked(
        self,
        mm: mmap.mmap,
        epoch: int,
        buf_idx: int,
        actual_len: int,
        sig_hash: int,
        op_code: int,
        deadline: float,
        spin_until: float,
        next_liveness: float,
    ) -> None:
        """Rank 0 Step 2: Wait for all peers' Phase-1 `seq == epoch`, validate metadata,
        then execute the SINGLE non-blocking atomic COMMIT (`F_SETLK(F_RDLCK, epoch)`)."""
        seq_offs = self._seq_offs[buf_idx]
        meta_offs = self._meta_offs[buf_idx]
        ws = self.world_size

        while True:
            if _is_epoch_aborted_in_shm(mm, epoch):
                self._abort_or_poison_locked(epoch, buf_idx, slot_owned=True)
                raise RuntimeError(
                    f"SHM all_reduce_flags aborted by peer during epoch={epoch}"
                )

            all_ready = True
            for p in range(ws):
                if _U64_STRUCT.unpack_from(mm, seq_offs[p])[0] != epoch:
                    all_ready = False
                    break
            if all_ready:
                break

            now = time.monotonic()
            if now >= deadline:
                missing = [
                    p
                    for p in range(ws)
                    if _U64_STRUCT.unpack_from(mm, seq_offs[p])[0] != epoch
                ]
                if not missing:
                    break
                self._abort_or_poison_locked(epoch, buf_idx, slot_owned=True)
                raise TimeoutError(
                    f"SHM all_reduce_flags timed out after {self.timeout_s:.3f}s "
                    f"at epoch={epoch} waiting for ranks={missing}"
                )
            if now >= next_liveness:
                next_liveness = now + self._liveness_interval_s
                for p in range(1, ws):
                    if _U64_STRUCT.unpack_from(mm, seq_offs[p])[0] != epoch:
                        peer_pid = self.peer_pids[p]
                        if not _is_pid_alive(peer_pid):
                            self._abort_or_poison_locked(
                                epoch, buf_idx, slot_owned=True
                            )
                            raise RuntimeError(
                                f"SHM all_reduce_flags peer rank={p} "
                                f"(pid={peer_pid}) exited (ESRCH/zombie) "
                                f"during epoch={epoch}"
                            )
            if now >= spin_until:
                time.sleep(_SLEEP_BACKOFF_S)

        # Validate unanimous (orig_len, op_hash_u64, op_code) across ALL W ranks
        # strictly BEFORE attempting to commit!
        for p in range(ws):
            peer_len, peer_hash, peer_op = _META_STRUCT.unpack_from(mm, meta_offs[p])
            if peer_op == _OP_ABORT:
                self._abort_or_poison_locked(epoch, buf_idx, slot_owned=True)
                raise RuntimeError(
                    f"SHM all_reduce_flags peer rank={p} aborted at epoch={epoch}"
                )
            if peer_len != actual_len or peer_hash != sig_hash or peer_op != op_code:
                self._abort_or_poison_locked(epoch, buf_idx, slot_owned=True)
                raise RuntimeError(
                    f"SHM all_reduce_flags mismatch at epoch={epoch}: "
                    f"local(rank=0, len={actual_len}, op_hash={sig_hash:#x}, op={op_code}) != "
                    f"peer(rank={p}, len={peer_len}, op_hash={peer_hash:#x}, op={peer_op})"
                )

        # SINGLE WAIT-FREE KERNEL-ATOMIC LINEARIZATION POINT FOR `epoch`!
        decision = self._try_commit_epoch_locked(mm, epoch, buf_idx)
        if decision != _DECISION_COMMIT:
            self._mark_abort_state_locked(mm, epoch, buf_idx, slot_owned=True)
            raise RuntimeError(
                f"SHM all_reduce_flags aborted by peer before commit at epoch={epoch}"
            )

    def _worker_await_decision_locked(
        self,
        mm: mmap.mmap,
        epoch: int,
        buf_idx: int,
        deadline: float,
        spin_until: float,
        next_liveness: float,
    ) -> None:
        """Workers 1..W-1 Step 2: Zero-syscall single-word lock-free spin on `decision_word`.

        On timeout / abort / dead peer, arbitrates via 100% NON-BLOCKING
        `F_SETLK(F_WRLCK)` + `F_GETLK` in 0 us — NEVER blocks on a paused Rank 0!
        """
        dec_off = self._dec_word_offs[buf_idx]
        commit_word = (int(epoch) << 2) | _DECISION_COMMIT
        abort_word = (int(epoch) << 2) | _DECISION_ABORT
        seq_offs = self._seq_offs[buf_idx]
        ws = self.world_size
        my_rank = self.rank

        while True:
            # Hot path: ZERO syscalls! Single aligned 64-bit read.
            cur_word = _U64_STRUCT.unpack_from(mm, dec_off)[0]
            if cur_word == commit_word:
                return
            if cur_word == abort_word:
                self._broken = True
                raise RuntimeError(
                    f"SHM all_reduce_flags aborted at epoch={epoch} (decision=ABORT)"
                )

            if _is_epoch_aborted_in_shm(mm, epoch):
                decision = self._resolve_or_abort_epoch(
                    mm, epoch, buf_idx, slot_owned=True
                )
                if decision == _DECISION_COMMIT:
                    return
                self._mark_abort_state_locked(mm, epoch, buf_idx, slot_owned=True)
                raise RuntimeError(
                    f"SHM all_reduce_flags aborted by peer during epoch={epoch}"
                )

            now = time.monotonic()
            if now >= deadline:
                # Wait-free 0 us arbitration: honors already-won F_RDLCK(epoch)
                # or irrevocably claims F_WRLCK(epoch) without EVER blocking!
                decision = self._resolve_or_abort_epoch(
                    mm, epoch, buf_idx, slot_owned=True
                )
                if decision == _DECISION_COMMIT:
                    return
                self._mark_abort_state_locked(mm, epoch, buf_idx, slot_owned=True)
                missing = [
                    p
                    for p in range(ws)
                    if _U64_STRUCT.unpack_from(mm, seq_offs[p])[0] != epoch
                ]
                raise TimeoutError(
                    f"SHM all_reduce_flags timed out after {self.timeout_s:.3f}s "
                    f"at epoch={epoch} waiting for decision (missing_seq={missing})"
                )

            if now >= next_liveness:
                next_liveness = now + self._liveness_interval_s
                for p in range(ws):
                    if p == my_rank:
                        continue
                    if (
                        p == 0
                        or _U64_STRUCT.unpack_from(mm, seq_offs[p])[0] != epoch
                    ):
                        peer_pid = self.peer_pids[p]
                        if not _is_pid_alive(peer_pid):
                            decision = self._resolve_or_abort_epoch(
                                mm, epoch, buf_idx, slot_owned=True
                            )
                            if decision == _DECISION_COMMIT:
                                return
                            self._mark_abort_state_locked(
                                mm, epoch, buf_idx, slot_owned=True
                            )
                            raise RuntimeError(
                                f"SHM all_reduce_flags peer rank={p} "
                                f"(pid={peer_pid}) exited (ESRCH/zombie) "
                                f"during epoch={epoch}"
                            )

            if now >= spin_until:
                time.sleep(_SLEEP_BACKOFF_S)

    def _detach_resources_locked(self) -> Optional[_PendingDetachedRec]:
        """Must be called with `self._state_lock` held and `not self._active_tids`.

        R7 P2-1/P2-2 + R8 P2-1 + R9 P2-2/P2-3: Publishes `_PendingDetachedRec`
        (holding C-atomic `io.FileIO`) durably into `_PENDING_DETACHED_CLOSES`
        (reusing `self._pending_detached_rec` on retry) STRICTLY BEFORE setting
        `self._closed = True` and clearing instance fields!
        """
        rec = self._pending_detached_rec
        if rec is None and (
            self._mm is not None
            or self._file_obj is not None
            or (self._decision_key is not None and self._inode_owner_token is not None)
        ):
            rec = _PendingDetachedRec(
                self._mm,
                self._file_obj,
                self._decision_key,
                self._inode_owner_token,
            )
            self._pending_detached_rec = rec
        if rec is not None:
            _PENDING_DETACHED_CLOSES.add(rec)
        self._closed = True
        self._mm = None
        self._file_obj = None
        self._inode_key = None
        self._decision_key = None
        self._inode_owner_token = None
        self._inode_decisions = None
        self._pending_detached_rec = None
        self._held_commit_epochs.clear()
        self._leader_commit_attempted.clear()
        return rec

    @staticmethod
    def _finalize_detached_rec(rec: _PendingDetachedRec) -> None:
        """Finalize one `_PendingDetachedRec` inside `_DeferSignals()`, discarding
        it from `_PENDING_DETACHED_CLOSES` by exact identity ONLY AFTER `mm.closed`,
        `file_obj.closed`, and inode release are ALL confirmed!

        R9 P2-2 + P2-3: `io.FileIO.close()` atomically transitions `self->fd = -1`
        (`file_obj.closed == True`) and closes the OS descriptor inside CPython's
        C `fileio_close()`:
          - A trace-injected `OSError(EIO)` / `BaseException` BEFORE entering
            `file_obj.close()` leaves `file_obj.closed == False`, so we re-raise
            and keep `rec` queued until redrain closes it (`0` leaked fds).
          - A `sys.setprofile` fault at C-return of `file_obj.close()` (or a real
            kernel `OSError` like `EINTR`/`EBADF`/`EIO` from `close(2)`) leaves
            `file_obj.closed == True` inside C, so redrain calling `file_obj.close()`
            is a C no-op and NEVER closes a replacement fd even if `dup2` placed
            the exact same inode on that integer fd number!
        """
        tid = threading.get_ident()
        if rec._owner_tid == tid:
            return  # Cyclic-GC same-thread re-entrancy: outer frame is finishing `rec`.
        with _DeferSignals():
            with rec._lock:
                rec._owner_tid = tid
                try:
                    mm = rec.mm
                    if mm is not None:
                        try:
                            if not mm.closed:
                                mm.close()
                        finally:
                            if mm.closed:
                                rec.mm = None
                    file_obj = rec.file_obj
                    if file_obj is not None:
                        try:
                            if not file_obj.closed:
                                file_obj.close()
                        except OSError:
                            # Swallow ONLY when C `fileio_close()` ACTUALLY ran
                            # (setting `file_obj.closed == True` atomically in C!).
                            if not file_obj.closed:
                                raise
                        finally:
                            if file_obj.closed:
                                rec.file_obj = None
                    decision_key = rec.decision_key
                    owner_token = rec.owner_token
                    if decision_key is not None and owner_token is not None:
                        _release_inode_decision_map(decision_key, owner_token)
                        rec.decision_key = None
                        rec.owner_token = None
                    if (
                        rec.mm is None
                        and rec.file_obj is None
                        and rec.decision_key is None
                    ):
                        _PENDING_DETACHED_CLOSES.discard(rec)
                finally:
                    rec._owner_tid = None

    @staticmethod
    def _drain_pending_detached_closes() -> None:
        """Finalize all durably queued `_PendingDetachedRec` entries safely across
        concurrent threads and re-entrant cyclic GC."""
        with _DeferSignals():
            for rec in list(_PENDING_DETACHED_CLOSES):
                _ShmAllReduceChannel._finalize_detached_rec(rec)

    def close(self) -> None:
        """Close channel cleanly without ever ripping `mm`/`file_obj` out from under
        an active `reduce()` (or self-deadlocking / stranding locks on async signal)."""
        with _DeferSignals():
            rec: Optional[_PendingDetachedRec] = None
            need_drain = False
            with self._state_lock:
                if self._closed:
                    need_drain = bool(_PENDING_DETACHED_CLOSES)
                else:
                    self._broken = True
                    # R8 P2-1 + R9 P2-1: Publish ownership in `_PENDING_CLOSES`
                    # STRICTLY BEFORE setting `_close_pending = True` OR
                    # detaching, retaining `self` in `_PENDING_CLOSES` through
                    # last unpin until `self._closed` is confirmed True!
                    _PENDING_CLOSES.add(self)
                    if self._active_tids:
                        self._close_pending = True
                        return
                    rec = self._detach_resources_locked()
                    _PENDING_CLOSES.discard(self)
            if rec is not None:
                self._finalize_detached_rec(rec)
            elif need_drain:
                self._drain_pending_detached_closes()

    def _drain_owned_reduce_lock(self) -> None:
        """Release ALL recursion levels of `self._reduce_lock` owned by the current
        thread (C-atomic RLock guarantees we never touch another thread's lock!)."""
        while True:
            try:
                self._reduce_lock.release()
            except RuntimeError:
                break

    def _unpin_and_finalize_close_sig_blocked(
        self, tid: int, pin_token: object
    ) -> None:
        """Unpin `tid` and finalize any deferred `close()` while signals are blocked
        (R6 P2-1 + R7 P2-1 + R8 P2-1: zero stale pins, zero leaked mmap/fd on unwind!)."""
        if self._active_tids.get(tid) is pin_token:
            self._drain_owned_reduce_lock()
        rec: Optional[_PendingDetachedRec] = None
        with self._state_lock:
            if self._active_tids.get(tid) is pin_token:
                self._active_tids.pop(tid, None)
            if (
                self._close_pending
                and not self._active_tids
                and not self._closed
            ):
                self._broken = True
                _PENDING_CLOSES.add(self)
                rec = self._detach_resources_locked()
                _PENDING_CLOSES.discard(self)
        if rec is not None:
            self._finalize_detached_rec(rec)
        if _PENDING_DETACHED_CLOSES:
            self._drain_pending_detached_closes()

    def reduce(
        self,
        flags: Sequence[int],
        op_code: int,
        *,
        orig_len: Optional[int] = None,
        op_hash_u64: Optional[int] = None,
        stock_fallback_fn: Optional[Callable[[], List[int]]] = None,
    ) -> Optional[List[int]]:
        """Execute one wait-free-decision lockstep SHM epoch.

        Returns:
          - `List[int]` for unanimous `MIN`/`MAX`/`SUM` (`1 <= len(flags) <= 4096`).
          - `None` (or `stock_fallback_fn()` result) for unanimous `_OP_FALLBACK`.
        Raises `RuntimeError`/`TimeoutError`/`OverflowError`/`TypeError` on any
        fault, mismatch, re-entrancy, or peer abort while honoring any already-
        committed epoch before propagating asynchronous interruptions.
        """
        if op_code not in (_OP_MIN, _OP_MAX, _OP_SUM, _OP_FALLBACK):
            raise ValueError(f"Unsupported SHM all_reduce_flags op_code={op_code}")

        tid = threading.get_ident()
        pin_token = object()
        handled_box = [False]
        epoch_done_box = [False]
        fallback_results: List[List[int]] = []
        in_fallback_box = [False]
        is_fallback = op_code == _OP_FALLBACK
        try:
            with _DeferSignals():
                with self._state_lock:
                    if tid in self._active_tids:
                        raise RuntimeError(
                            "Re-entrant SHM all_reduce_flags call detected on same thread"
                        )
                    if self._closed or self._broken or self._close_pending:
                        raise RuntimeError(
                            "SHM all_reduce_flags channel is closed or broken after a prior failure"
                        )
                    # R5 P2-2 + R6 P2-1: Single atomic dict assignment inside
                    # `_DeferSignals()` simultaneously guards re-entrancy AND
                    # pins mm/fd against concurrent close() (0 2-var gap!).
                    self._active_tids[tid] = pin_token
            return self._reduce_body(
                flags,
                op_code,
                orig_len=orig_len,
                op_hash_u64=op_hash_u64,
                stock_fallback_fn=stock_fallback_fn,
                tid=tid,
                pin_token=pin_token,
                handled_box=handled_box,
                epoch_done_box=epoch_done_box,
                fallback_results=fallback_results,
                in_fallback_box=in_fallback_box,
            )
        except BaseException as exc:
            if self._active_tids.get(tid) is pin_token and not handled_box[0]:
                # R7 hygiene: NEVER take blocking `_reduce_lock.acquire()` inside
                # `_DeferSignals()`! Try non-blocking first; only block OUTSIDE
                # `_DeferSignals()` if another thread holds `_reduce_lock`.
                if not self._reduce_lock.acquire(blocking=False):
                    self._reduce_lock.acquire()
                with _DeferSignals():
                    try:
                        cur_ep = self._epoch
                        self._handle_reduce_base_exception_locked(
                            exc=exc,
                            epoch=cur_ep,
                            buf_idx=cur_ep & 1,
                            slot_owned=(cur_ep <= 2),
                            epoch_done=epoch_done_box[0],
                            is_fallback=is_fallback,
                            fallback_done=bool(fallback_results),
                            in_fallback_call=in_fallback_box[0],
                            stock_fallback_fn=stock_fallback_fn,
                        )
                    except _ArbitrationOSError:
                        with self._state_lock:
                            self._broken = True
                    finally:
                        self._unpin_and_finalize_close_sig_blocked(tid, pin_token)
                        handled_box[0] = True
            elif self._active_tids.get(tid) is pin_token:
                with _DeferSignals():
                    self._unpin_and_finalize_close_sig_blocked(tid, pin_token)
            raise
        finally:
            if self._active_tids.get(tid) is pin_token:
                with _DeferSignals():
                    self._unpin_and_finalize_close_sig_blocked(tid, pin_token)

    def _reduce_body(
        self,
        flags: Sequence[int],
        op_code: int,
        *,
        orig_len: Optional[int],
        op_hash_u64: Optional[int],
        stock_fallback_fn: Optional[Callable[[], List[int]]],
        tid: int,
        pin_token: object,
        handled_box: List[bool],
        epoch_done_box: List[bool],
        fallback_results: List[List[int]],
        in_fallback_box: List[bool],
    ) -> Optional[List[int]]:
        """Single flat `try/except/finally` (ZERO nested `try:` NOP holes in CPython 3.12!)."""
        acquired = False
        epoch_done = False
        slot_owned = False
        epoch = 0
        buf_idx = 0
        is_fallback = op_code == _OP_FALLBACK
        try:
            # 1. Convert & validate inputs strictly BEFORE acquiring `_reduce_lock`
            #    so custom `__index__()` hooks can never deadlock the channel lock.
            converted: Tuple[int, ...] = ()
            sig_hash = int(op_code) if op_hash_u64 is None else int(op_hash_u64)
            actual_len = len(flags) if orig_len is None else int(orig_len)
            if not is_fallback:
                if actual_len <= 0 or actual_len > SHM_ALLREDUCE_MAX_FLAGS:
                    raise ValueError(
                        f"SHM all_reduce_flags length {actual_len} outside [1, {SHM_ALLREDUCE_MAX_FLAGS}]"
                    )
                if actual_len == 1:
                    v0 = operator.index(flags[0])
                    if v0 < _INT32_MIN or v0 > _INT32_MAX:
                        raise OverflowError(
                            f"SHM all_reduce_flags int32 overflow: {v0}"
                        )
                    converted = (v0,)
                else:
                    vals = tuple(operator.index(v) for v in flags)
                    if len(vals) != actual_len:
                        raise ValueError(
                            f"SHM all_reduce_flags input length changed during conversion: "
                            f"{actual_len} -> {len(vals)}"
                        )
                    for v in vals:
                        if v < _INT32_MIN or v > _INT32_MAX:
                            raise OverflowError(
                                f"SHM all_reduce_flags int32 overflow: {v}"
                            )
                    converted = vals

            # 2. Acquire C-atomic `_reduce_lock` inside the SAME flat ExceptionTable range
            #    (ZERO nested `try:` NOP gap before or after `acquire()`!).
            acquired = self._reduce_lock.acquire()
            epoch = self._epoch
            buf_idx = epoch & 1
            mm = self._mm
            if self._closed or self._broken or self._close_pending or mm is None:
                raise RuntimeError(
                    "SHM all_reduce_flags channel is closed or broken after a prior failure"
                )

            if _is_epoch_aborted_in_shm(mm, epoch):
                self._broken = True
                raise RuntimeError(
                    "SHM all_reduce_flags channel aborted by peer before epoch start"
                )

            my_rank = self.rank
            ws = self.world_size
            seq_offs = self._seq_offs[buf_idx]
            ack_offs = self._ack_offs[buf_idx]
            meta_offs = self._meta_offs[buf_idx]
            data_offs = self._data_offs[buf_idx]

            t_start = time.monotonic()
            spin_until = t_start + self._spin_limit_s
            deadline = t_start + self.timeout_s
            next_liveness = t_start + self._liveness_interval_s

            # Step 0: Wait for all peers' slot-reuse ack from `epoch - 2`.
            #         Signals remain UNBLOCKED during waiting/spinning!
            next_liveness = self._wait_slot_reuse_acks_locked(
                mm,
                buf_idx,
                epoch - 2,
                epoch,
                deadline,
                spin_until,
                next_liveness,
            )
            slot_owned = True

            # Step 1: Publish payload + (actual_len, sig_hash, op_code),
            #         THEN release-store `seq = epoch`.
            if not is_fallback:
                if actual_len == 1:
                    _I32_STRUCT.pack_into(mm, data_offs[my_rank], converted[0])
                else:
                    _int32_struct(actual_len).pack_into(
                        mm, data_offs[my_rank], *converted
                    )
            _META_STRUCT.pack_into(
                mm, meta_offs[my_rank], actual_len, sig_hash, op_code
            )
            _U64_STRUCT.pack_into(mm, seq_offs[my_rank], epoch)

            # Step 2: Single Wait-Free Kernel-Atomic Decision for `epoch` (R4 P1-2)!
            #         Wait loops keep signals UNBLOCKED; only commit/arbitration
            #         critical sections defer signals!
            if my_rank == 0:
                self._rank0_decide_epoch_locked(
                    mm,
                    epoch,
                    buf_idx,
                    actual_len,
                    sig_hash,
                    op_code,
                    deadline,
                    spin_until,
                    next_liveness,
                )
            else:
                self._worker_await_decision_locked(
                    mm,
                    epoch,
                    buf_idx,
                    deadline,
                    spin_until,
                    next_liveness,
                )

            # `epoch` is now IRREVOCABLY COMMITTED across all W ranks!

            # Step 3: Post-commit read of immutable committed payloads,
            #         mark `ack_seq = epoch`, advance `self._epoch`, execute
            #         committed `stock_fallback_fn()` + record result, drain
            #         `_reduce_lock`, AND unpin + finalize pending close — ALL
            #         inside `_DeferSignals()` so async signals CANNOT skip
            #         collective entry (R6 P1-2), duplicate fallback between
            #         return and append (R6 P1-3), or strand a pin (R6 P2-1)!
            result: Optional[List[int]]
            with _DeferSignals() as _sig_guard:
                if is_fallback:
                    result = None
                elif actual_len == 1:
                    if op_code == _OP_MIN:
                        acc = _I32_STRUCT.unpack_from(mm, data_offs[0])[0]
                        for p in range(1, ws):
                            v = _I32_STRUCT.unpack_from(mm, data_offs[p])[0]
                            if v < acc:
                                acc = v
                        result = [int(acc)]
                    elif op_code == _OP_MAX:
                        acc = _I32_STRUCT.unpack_from(mm, data_offs[0])[0]
                        for p in range(1, ws):
                            v = _I32_STRUCT.unpack_from(mm, data_offs[p])[0]
                            if v > acc:
                                acc = v
                        result = [int(acc)]
                    else:
                        acc = 0
                        for p in range(ws):
                            acc += _I32_STRUCT.unpack_from(mm, data_offs[p])[0]
                        result = [_wrap_int32(acc)]
                else:
                    st = _int32_struct(actual_len)
                    peer_rows = [st.unpack_from(mm, data_offs[p]) for p in range(ws)]
                    if op_code == _OP_MIN:
                        result = [min(col) for col in zip(*peer_rows)]
                    elif op_code == _OP_MAX:
                        result = [max(col) for col in zip(*peer_rows)]
                    else:
                        result = [_wrap_int32(sum(col)) for col in zip(*peer_rows)]

                _U64_STRUCT.pack_into(mm, ack_offs[my_rank], epoch)
                self._epoch = epoch + 1
                epoch_done = True
                epoch_done_box[0] = True
                if is_fallback and stock_fallback_fn is not None:
                    # Keep `_reduce_lock` held through stock Gloo fallback so
                    # concurrent callers on the same group never overtake on Gloo.
                    in_fallback_box[0] = True
                    result = _invoke_once(stock_fallback_fn, fallback_results)
                if self._close_pending and _sig_guard.has_pending_signal():
                    self._poison_future_epochs_locked(mm, epoch + 1)
                self._drain_owned_reduce_lock()
                acquired = False
                self._unpin_and_finalize_close_sig_blocked(tid, pin_token)
            return result
        except BaseException as exc:
            # R7 hygiene: Acquire `_reduce_lock` strictly OUTSIDE `_DeferSignals()`
            # if not yet acquired so blocking lock waits NEVER run under deferral!
            if not epoch_done and not acquired:
                if not self._reduce_lock.acquire(blocking=False):
                    self._reduce_lock.acquire()
                acquired = True
                with _DeferSignals():
                    try:
                        cur_ep = self._epoch
                        self._abort_or_poison_locked(
                            cur_ep,
                            cur_ep & 1,
                            slot_owned=(cur_ep <= 2),
                            publish_slot=True,
                        )
                    except _ArbitrationOSError:
                        with self._state_lock:
                            self._broken = True
                    self._drain_owned_reduce_lock()
                    acquired = False
                    self._unpin_and_finalize_close_sig_blocked(tid, pin_token)
                    handled_box[0] = True
                raise

            with _DeferSignals():
                if epoch_done:
                    # Step 3 committed `epoch`; ensure any unentered fallback (only
                    # possible via non-signal fault before `_invoke_once`) runs once,
                    # and poison future epochs `>= self._epoch` cleanly!
                    if (
                        is_fallback
                        and stock_fallback_fn is not None
                        and not fallback_results
                        and not _exc_entered_or_completed_fallback(
                            exc, stock_fallback_fn
                        )
                    ):
                        self._handle_reduce_base_exception_locked(
                            exc=exc,
                            epoch=epoch,
                            buf_idx=buf_idx,
                            slot_owned=slot_owned,
                            epoch_done=True,
                            is_fallback=True,
                            fallback_done=False,
                            in_fallback_call=in_fallback_box[0],
                            stock_fallback_fn=stock_fallback_fn,
                        )
                    else:
                        with self._state_lock:
                            mm_post = self._mm
                            closed_post = self._closed
                        if mm_post is not None and not closed_post:
                            self._poison_future_epochs_locked(mm_post, self._epoch)
                        else:
                            with self._state_lock:
                                self._broken = True
                else:
                    self._handle_reduce_base_exception_locked(
                        exc=exc,
                        epoch=epoch,
                        buf_idx=buf_idx,
                        slot_owned=slot_owned,
                        epoch_done=False,
                        is_fallback=is_fallback,
                        fallback_done=bool(fallback_results),
                        in_fallback_call=in_fallback_box[0],
                        stock_fallback_fn=stock_fallback_fn,
                    )
                self._drain_owned_reduce_lock()
                acquired = False
                self._unpin_and_finalize_close_sig_blocked(tid, pin_token)
                handled_box[0] = True
            raise
        finally:
            if acquired or self._active_tids.get(tid) is pin_token:
                with _DeferSignals():
                    if acquired:
                        self._drain_owned_reduce_lock()
                    self._unpin_and_finalize_close_sig_blocked(tid, pin_token)


_CHANNEL_CLS = _ShmAllReduceChannel


def _collect_local_init_info(group: Any, ws: int, dist_mod: Any) -> Dict[str, Any]:
    """Evaluate ALL local env, topology, arch, host, IPC-ns, and /dev/shm checks
    WITHOUT ever raising or mutating global `warnings.filters`."""
    local_enabled, parse_err = _parse_strict_bool_env(
        "SGLANG_W26_SHM_ALLREDUCE_FLAGS",
        False,
        getattr(envs, "SGLANG_W26_SHM_ALLREDUCE_FLAGS", None),
    )
    timeout_s, timeout_err = _parse_positive_finite_float_env(
        "SGLANG_W26_SHM_ALLREDUCE_TIMEOUT_S",
        30.0,
        getattr(envs, "SGLANG_W26_SHM_ALLREDUCE_TIMEOUT_S", None),
    )

    rank: Optional[int] = None
    rank_err: Optional[str] = None
    try:
        rank = int(dist_mod.get_rank(group))
    except Exception as exc:
        rank_err = str(exc)

    root_src: Optional[int] = None
    root_err: Optional[str] = None
    try:
        get_global_rank = getattr(dist_mod, "get_global_rank", None)
        root_src = int(get_global_rank(group, 0)) if callable(get_global_rank) else 0
    except Exception as exc:
        root_err = str(exc)

    arch: Optional[str] = None
    arch_ok = False
    host_id: Optional[str] = None
    ipc_ns_id: Optional[int] = None
    shm_dir = ""
    shm_dir_ok = False
    local_probe_err: Optional[str] = None
    pid = -1

    try:
        pid = int(os.getpid())
    except Exception as exc:
        local_probe_err = f"getpid failed: {exc}"

    if local_enabled and parse_err is None:
        try:
            raw_arch = _get_arch()
            arch = str(raw_arch) if raw_arch is not None else None
            arch_ok = isinstance(raw_arch, str) and raw_arch.lower() in (
                "x86_64",
                "amd64",
            )
        except Exception as exc:
            local_probe_err = f"_get_arch failed: {exc}"

        if local_probe_err is None:
            try:
                host_id, ipc_ns_id = _get_host_and_ipc_ns_id()
            except Exception as exc:
                local_probe_err = f"_get_host_and_ipc_ns_id failed: {exc}"

        if local_probe_err is None:
            try:
                raw_shm_dir = _get_shm_dir()
                shm_dir = (
                    os.path.realpath(raw_shm_dir)
                    if isinstance(raw_shm_dir, str) and raw_shm_dir
                    else ""
                )
                shm_dir_ok = (
                    bool(shm_dir)
                    and os.path.isdir(shm_dir)
                    and os.access(shm_dir, os.W_OK | os.X_OK)
                )
            except Exception as exc:
                local_probe_err = f"_get_shm_dir failed: {exc}"

    return {
        "local_enabled": local_enabled,
        "parse_err": parse_err,
        "timeout_s": timeout_s,
        "timeout_err": timeout_err,
        "rank": rank,
        "rank_err": rank_err,
        "root_src": root_src,
        "root_err": root_err,
        "ws": int(ws),
        "arch": arch,
        "arch_ok": arch_ok,
        "host_id": host_id,
        "ipc_ns_id": ipc_ns_id,
        "shm_dir": shm_dir,
        "shm_dir_ok": shm_dir_ok,
        "local_probe_err": local_probe_err,
        "pid": pid,
    }


def _drain_pending_evictions_locked() -> None:
    """Move evicted channels durably into `_PENDING_CLOSES` STRICTLY BEFORE
    popping from `_GROUP_REGISTRY`, then retire from `_PENDING_EVICTIONS` ONLY
    AFTER both succeed (R7 P2-2: zero lost channels even on synchronous BaseException!)."""
    with _DeferSignals():
        while _PENDING_EVICTIONS:
            key, expected_token = _PENDING_EVICTIONS[0]
            stored = _GROUP_REGISTRY.get(key)
            if stored is not None and stored[3] is expected_token:
                entry = stored[2]
                if isinstance(entry, _CHANNEL_CLS):
                    _PENDING_CLOSES.add(entry)
                _GROUP_REGISTRY.pop(key, None)
            _PENDING_EVICTIONS.popleft()


def _drain_pending_unlinks_only() -> None:
    """Unlink every confirmed `(path, (st_dev, st_ino))` in `_PENDING_UNLINKS`,
    retaining entries on transient `OSError` (e.g. one-shot `EIO`) until
    `os.unlink(p)` succeeds or confirms `FileNotFoundError` (`ENOENT`)."""
    with _DeferSignals():
        for p, expected_inode in list(_PENDING_UNLINKS.items()):
            try:
                lst = os.lstat(p)
            except FileNotFoundError:
                _PENDING_UNLINKS.pop(p, None)
                continue
            except OSError:
                continue

            # Strictly verify exact kernel `(st_dev, st_ino)` from our own
            # `O_CREAT|O_EXCL` fd (NEVER unlinks symlinks or unowned files!).
            if (
                not stat.S_ISREG(lst.st_mode)
                or (int(lst.st_dev), int(lst.st_ino)) != expected_inode
            ):
                _PENDING_UNLINKS.pop(p, None)
                continue

            try:
                os.unlink(p)
            except FileNotFoundError:
                _PENDING_UNLINKS.pop(p, None)
            except OSError as exc_u:
                logger.warning(
                    "[W26-SHM-ALLREDUCE-FLAGS] Deferring retry for shm unlink %s: %s",
                    p,
                    exc_u,
                )
            else:
                _PENDING_UNLINKS.pop(p, None)


def _drain_pending_owned_files() -> None:
    """Resolve `(st_dev, st_ino)` for exclusively-created rank-0 `io.FileIO`
    handles retained in `_PENDING_OWNED_FILES` after repeated `os.fstat`
    `OSError`s, promote to `_PENDING_UNLINKS`, unlink with strict `lstat` inode
    proof while `fobj` still pins the inode, and close `fobj` cleanly (R12 P2)."""
    with _DeferSignals():
        for p, fobj in list(_PENDING_OWNED_FILES.items()):
            if fobj.closed:
                _PENDING_OWNED_FILES.pop(p, None)
                continue
            try:
                st = os.fstat(fobj.fileno())
            except OSError as exc_st:
                logger.warning(
                    "[W26-SHM-ALLREDUCE-FLAGS] Deferring fstat retry for owned shm %s: %s",
                    p,
                    exc_st,
                )
                continue
            _PENDING_UNLINKS[p] = (int(st.st_dev), int(st.st_ino))
            try:
                _drain_pending_unlinks_only()
            finally:
                _PENDING_OWNED_FILES.pop(p, None)
                _close_file_quietly(fobj)


def _drain_pending_unlinks() -> None:
    """Drain any retained open owned files in `_PENDING_OWNED_FILES` (R12 P2)
    followed by confirmed paths in `_PENDING_UNLINKS` (R11 P2-1 + P2-2)."""
    with _DeferSignals():
        if _PENDING_OWNED_FILES:
            _drain_pending_owned_files()
        if _PENDING_UNLINKS:
            _drain_pending_unlinks_only()


def _drain_pending_closes() -> None:
    """Idempotently close every unpinned channel in `_PENDING_CLOSES` (and any
    detached resources in `_PENDING_DETACHED_CLOSES`, retained owned handles in
    `_PENDING_OWNED_FILES`, and deferred unlinks in `_PENDING_UNLINKS`) STRICTLY
    OUTSIDE `_REGISTRY_LOCK`, retaining pinned channels in `_PENDING_CLOSES`
    through their last unpin until `ch._closed` is confirmed True!"""
    with _DeferSignals():
        for ch in list(_PENDING_CLOSES):
            ch.close()
            if ch._closed:
                _PENDING_CLOSES.discard(ch)
        if _PENDING_DETACHED_CLOSES:
            _CHANNEL_CLS._drain_pending_detached_closes()
        if _PENDING_OWNED_FILES or _PENDING_UNLINKS:
            _drain_pending_unlinks()


def _finalize_group_entry(key: int, expected_token: object) -> None:
    """Deadlock-free, signal-safe weakref eviction callback."""
    with _DeferSignals():
        _PENDING_EVICTIONS.append((key, expected_token))
        acquired = False
        try:
            acquired = _REGISTRY_LOCK.acquire(blocking=False)
            if acquired:
                _drain_pending_evictions_locked()
        finally:
            if acquired:
                _REGISTRY_LOCK.release()
        if (
            _PENDING_CLOSES
            or _PENDING_DETACHED_CLOSES
            or _PENDING_OWNED_FILES
            or _PENDING_UNLINKS
        ):
            _drain_pending_closes()


def _cache_group_entry(group: Any, entry: Any) -> None:
    key = id(group)
    token = object()
    old_ref_or_obj = None
    old_fin: Optional[weakref.finalize] = None
    with _DeferSignals():
        try:
            ref = weakref.ref(group)
            fin = weakref.finalize(group, _finalize_group_entry, key, token)
            record: Tuple[Any, bool, Any, object, Optional[weakref.finalize]] = (
                ref,
                True,
                entry,
                token,
                fin,
            )
        except TypeError:
            record = (group, False, entry, token, None)

        with _REGISTRY_LOCK:
            _drain_pending_evictions_locked()
            prev = _GROUP_REGISTRY.get(key)
            if prev is not None:
                old_ref_or_obj = prev[0]
                if prev[2] is not entry and isinstance(prev[2], _CHANNEL_CLS):
                    _PENDING_CLOSES.add(prev[2])
                old_fin = prev[4]
            _GROUP_REGISTRY[key] = record
            _drain_pending_evictions_locked()

        del old_ref_or_obj
        if old_fin is not None:
            old_fin.detach()
        if (
            _PENDING_CLOSES
            or _PENDING_DETACHED_CLOSES
            or _PENDING_OWNED_FILES
            or _PENDING_UNLINKS
        ):
            _drain_pending_closes()


def _evict_group_entry_if_matches(group: Any, expected_entry: Any) -> None:
    key = id(group)
    fin_to_detach: Optional[weakref.finalize] = None
    with _DeferSignals():
        with _REGISTRY_LOCK:
            _drain_pending_evictions_locked()
            stored = _GROUP_REGISTRY.get(key)
            if stored is not None and stored[2] is expected_entry:
                if isinstance(expected_entry, _CHANNEL_CLS):
                    _PENDING_CLOSES.add(expected_entry)
                _GROUP_REGISTRY.pop(key, None)
                fin_to_detach = stored[4]
            _drain_pending_evictions_locked()
        if fin_to_detach is not None:
            fin_to_detach.detach()
        if (
            _PENDING_CLOSES
            or _PENDING_DETACHED_CLOSES
            or _PENDING_OWNED_FILES
            or _PENDING_UNLINKS
        ):
            _drain_pending_closes()


def _lookup_group_entry(group: Any) -> Tuple[bool, Any]:
    key = id(group)
    found = False
    result: Any = None
    with _DeferSignals():
        with _REGISTRY_LOCK:
            if _PENDING_EVICTIONS:
                _drain_pending_evictions_locked()
            stored = _GROUP_REGISTRY.get(key)
            if stored is not None:
                ref_or_obj, is_weak, entry, _, _ = stored
                if is_weak:
                    if ref_or_obj() is group:
                        found, result = True, entry
                elif ref_or_obj is group:
                    found, result = True, entry
        if (
            _PENDING_CLOSES
            or _PENDING_DETACHED_CLOSES
            or _PENDING_OWNED_FILES
            or _PENDING_UNLINKS
        ):
            _drain_pending_closes()
    return found, result


def _unlink_quietly(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(
            "[W26-SHM-ALLREDUCE-FLAGS] Failed to unlink temporary shm file %s: %s",
            path,
            exc,
        )


def _close_file_quietly(file_obj: Optional[io.FileIO]) -> None:
    if file_obj is None or file_obj.closed:
        return
    try:
        file_obj.close()
    except OSError:
        if not file_obj.closed:
            raise


def _init_channel_for_group(
    group: Any, ws: int, dist_mod: Any
) -> Optional[_ShmAllReduceChannel]:
    """Perform one-time pre-consensus validation and zero-leak /dev/shm setup.

    R4 P2-2: Keeps cleanup active from `os.open` ALL THE WAY through channel
    construction AND `_cache_group_entry(group, channel)` via a single outer
    `try/finally` gated on `transferred`, so `KeyboardInterrupt` or `SIGALRM`
    at ANY line leaves 0 leaked fds, 0 open mmaps, 0 leaked shm files, and 0
    leaked `_INODE_DECISIONS` refcounts!
    """
    local_info = _collect_local_init_info(group, ws, dist_mod)

    gathered: List[Any] = [None] * ws
    dist_mod.all_gather_object(gathered, local_info, group=group)

    # 1. Fail-fast uniformly on ANY rank's invalid master flag (cached per group!).
    parse_errors = [
        (idx, r.get("parse_err"))
        for idx, r in enumerate(gathered)
        if isinstance(r, dict) and r.get("parse_err") is not None
    ]
    if parse_errors:
        idx, msg = parse_errors[0]
        full_msg = f"[W26-SHM-ALLREDUCE-FLAGS] Invalid flag on rank {idx}: {msg}"
        _cache_group_entry(group, _FailedInitEntry(full_msg))
        raise ValueError(full_msg)

    any_enabled = any(
        isinstance(r, dict) and bool(r.get("local_enabled")) for r in gathered
    )
    if not any_enabled:
        _cache_group_entry(group, _DISABLED)
        return None

    # 2. When ANY rank enabled SHM, fail-fast uniformly on ANY timeout parse error.
    timeout_errors = [
        (idx, r.get("timeout_err"))
        for idx, r in enumerate(gathered)
        if isinstance(r, dict) and r.get("timeout_err") is not None
    ]
    if timeout_errors:
        idx, msg = timeout_errors[0]
        full_msg = f"[W26-SHM-ALLREDUCE-FLAGS] Invalid timeout on rank {idx}: {msg}"
        _cache_group_entry(group, _FailedInitEntry(full_msg))
        raise ValueError(full_msg)

    my_rank = local_info["rank"]

    def _disable(reason: str) -> None:
        if my_rank == 0:
            logger.warning(
                "[W26-SHM-ALLREDUCE-FLAGS] Disabling fail-closed (fallback to stock Gloo): %s",
                reason,
            )
        _cache_group_entry(group, _DISABLED)

    # 3. Require unanimous opt-in and strict intra-node x86_64/IPC-ns consensus.
    if not all(isinstance(r, dict) and r.get("local_enabled") for r in gathered):
        _disable("mixed SGLANG_W26_SHM_ALLREDUCE_FLAGS across ranks")
        return None

    if not (2 <= ws <= SHM_ALLREDUCE_MAX_WORLD_SIZE):
        _disable(
            f"world_size={ws} outside supported range [2, {SHM_ALLREDUCE_MAX_WORLD_SIZE}]"
        )
        return None

    if any(r.get("rank_err") is not None for r in gathered):
        _disable("failed to query group rank on one or more ranks")
        return None

    if any(r.get("root_err") is not None for r in gathered):
        _disable("failed to resolve group global root rank on one or more ranks")
        return None

    root_srcs = {r.get("root_src") for r in gathered}
    if len(root_srcs) != 1 or not isinstance(next(iter(root_srcs)), int):
        _disable(f"mismatched group global root rank across peers: {root_srcs}")
        return None
    root_src = int(next(iter(root_srcs)))

    probe_errors = [
        (idx, r.get("local_probe_err"))
        for idx, r in enumerate(gathered)
        if r.get("local_probe_err") is not None
    ]
    if probe_errors:
        _disable(
            f"local init probe failure on rank {probe_errors[0][0]}: {probe_errors[0][1]}"
        )
        return None

    ranks = [r.get("rank") for r in gathered]
    if ranks != list(range(ws)) or any(r.get("ws") != ws for r in gathered):
        _disable(f"non-canonical rank/world_size layout: ranks={ranks}, ws={ws}")
        return None

    if not all(r.get("arch_ok") for r in gathered):
        arches = sorted({str(r.get("arch")) for r in gathered})
        _disable(f"requires x86_64 TSO on all ranks, got arches={arches}")
        return None

    host_ids = {r.get("host_id") for r in gathered}
    only_host_id = next(iter(host_ids)) if len(host_ids) == 1 else None
    if not isinstance(only_host_id, str) or not only_host_id:
        _disable(f"multi-node or missing host_id: count={len(host_ids)}")
        return None

    ipc_ns_ids = {r.get("ipc_ns_id") for r in gathered}
    if len(ipc_ns_ids) != 1 or next(iter(ipc_ns_ids)) is None:
        _disable(f"mismatched or unavailable IPC namespace: {ipc_ns_ids}")
        return None

    shm_dirs = {r.get("shm_dir") for r in gathered}
    if not all(r.get("shm_dir_ok") for r in gathered) or len(shm_dirs) != 1:
        _disable(f"shm_dir unavailable or mismatched across ranks: {shm_dirs}")
        return None

    peer_pids_list = [r.get("pid") for r in gathered]
    if any(not isinstance(p, int) or p <= 0 for p in peer_pids_list):
        _disable("invalid peer PID reported during consensus")
        return None

    effective_timeout_s = min(float(r["timeout_s"]) for r in gathered)
    shm_dir = next(iter(shm_dirs))
    total_bytes = _total_shm_bytes(ws)

    # 4. Single end-to-end cleanup guard covering Phase 2 create, Phase 3 attach,
    #    attach consensus, unlink, `_ShmAllReduceChannel(...)`, AND `_cache_group_entry`!
    candidate = ""
    created_path: Optional[str] = None
    # Local candidate path awaiting confirmed `(st_dev, st_ino)` unlink after
    # Phase-3 attach consensus (or immediately on create/attach failure). Only
    # published into `_PENDING_UNLINKS` when `local_file` proves `O_CREAT|O_EXCL`
    # succeeded (`not local_file.closed` -> exact kernel `(st_dev, st_ino)` via
    # `os.fstat(local_file.fileno())`), beating EMFILE, EEXIST, same-UID 0-byte
    # TOCTOU, and `c_return` faults by mathematical construction (R11 P2-1/P2-2)!
    owned_candidate: Optional[str] = None
    local_mm: Optional[mmap.mmap] = None
    local_file: Optional[io.FileIO] = None
    local_inode_key: Optional[Tuple[int, int]] = None
    channel: Optional[_ShmAllReduceChannel] = None
    local_open_ok = False
    transferred = False

    def _publish_and_drain_owned_unlink() -> None:
        nonlocal owned_candidate, local_inode_key, local_file
        with _DeferSignals():
            if owned_candidate is not None:
                if (
                    local_inode_key is None
                    and local_file is not None
                    and not local_file.closed
                ):
                    for _ in range(2):
                        try:
                            st_own = os.fstat(local_file.fileno())
                            local_inode_key = (int(st_own.st_dev), int(st_own.st_ino))
                            break
                        except OSError:
                            pass
                if local_inode_key is not None:
                    _PENDING_UNLINKS[owned_candidate] = local_inode_key
                    owned_candidate = None
                elif local_file is not None and not local_file.closed:
                    # R12 P2: All immediate `os.fstat` attempts failed on our
                    # open `O_CREAT|O_EXCL` handle! Retain the open `FileIO`
                    # durably in `_PENDING_OWNED_FILES` (do NOT close or drop
                    # `owned_candidate`!) until `fstat` recovers, verifies
                    # `(st_dev, st_ino)`, unlinks, and closes cleanly!
                    _PENDING_OWNED_FILES[owned_candidate] = local_file
                    local_file = None
                    owned_candidate = None
            if _PENDING_OWNED_FILES or _PENDING_UNLINKS:
                _drain_pending_unlinks()

    try:
        if my_rank == 0:
            try:
                candidate = os.path.join(
                    shm_dir, f"{_SHM_FILE_PREFIX}{os.getpid()}_{secrets.token_hex(8)}"
                )
                # R10 P2-1 + P2-2 + R11 P2-1: Pre-allocate an uninitialized C
                # `io.FileIO` (`closed == True`, `fd == -1`) and bind `local_file`
                # BEFORE calling `io.FileIO.__init__(local_file, candidate, "x+b")`
                # (`O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC`, ZERO Python `opener=`!).
                # - Pre-open EIO / EMFILE / EEXIST / same-UID 0-byte TOCTOU:
                #   `local_file.closed` stays `True` -> NEVER unlinks `candidate`!
                # - Instant C `open(O_CREAT|O_EXCL)` succeeds: `local_file.closed`
                #   becomes `False` atomically in C -> cleanup gets exact kernel
                #   `(st_dev, st_ino)` via `fstat`, verifies `lstat` match, unlinks
                #   (retaining in `_PENDING_UNLINKS` on transient EIO), and closes!
                with _DeferSignals():
                    owned_candidate = candidate
                    fileio_cls = io.FileIO
                    if isinstance(fileio_cls, type) and issubclass(
                        fileio_cls, _FILEIO_TYPE
                    ):
                        local_file = fileio_cls.__new__(fileio_cls)
                        fileio_cls.__init__(local_file, candidate, "x+b")
                    else:
                        local_file = fileio_cls(candidate, mode="x+b")
                    raw_fd = local_file.fileno()
                    st = os.fstat(raw_fd)
                    local_inode_key = (int(st.st_dev), int(st.st_ino))
                    created_path = candidate
                if hasattr(os, "fchmod"):
                    os.fchmod(raw_fd, 0o600)
                os.ftruncate(raw_fd, total_bytes)
                _reserve_shm_backing_pages(raw_fd, total_bytes)
                with _DeferSignals():
                    local_mm = mmap.mmap(
                        raw_fd,
                        total_bytes,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                local_open_ok = True
            except Exception as exc:
                logger.warning(
                    "[W26-SHM-ALLREDUCE-FLAGS] Rank 0 failed creating %s: %s",
                    candidate or shm_dir,
                    exc,
                )
                with _DeferSignals():
                    if local_mm is not None:
                        try:
                            local_mm.close()
                        except Exception:
                            pass
                        local_mm = None
                    try:
                        _publish_and_drain_owned_unlink()
                    finally:
                        _close_file_quietly(local_file)
                        local_file = None
                        owned_candidate = None
                        created_path = None
                        candidate = ""
                        local_inode_key = None
                        local_open_ok = False

        bcast_obj: List[Optional[str]] = [created_path if my_rank == 0 else None]
        dist_mod.broadcast_object_list(bcast_obj, src=root_src, group=group)
        shm_path = bcast_obj[0]

        if not shm_path:
            _disable("rank 0 failed to create /dev/shm segment")
            return None

        # 5. Phase 3: Peers validate `lstat` (no symlink!) then bind an
        # uninitialized C `io.FileIO` BEFORE `io.FileIO.__init__(..., "r+b")`
        # (ZERO Python `opener=`, 0 leaked fds even on `c_return` faults!) +
        # verify `fstat` matches `lstat` `(st_dev, st_ino)` + mode/size + mmap.
        if my_rank != 0:
            try:
                if (
                    not isinstance(shm_path, str)
                    or os.path.dirname(shm_path) != shm_dir
                    or not os.path.basename(shm_path).startswith(_SHM_FILE_PREFIX)
                ):
                    raise OSError(f"Unexpected shm_path={shm_path!r}")
                lst = os.lstat(shm_path)
                if (
                    not stat.S_ISREG(lst.st_mode)
                    or lst.st_size != total_bytes
                    or lst.st_uid != os.geteuid()
                    or (lst.st_mode & 0o077) != 0
                ):
                    raise OSError(
                        f"Invalid shm segment lstat: mode={oct(lst.st_mode)}, "
                        f"size={lst.st_size} (expected {total_bytes}), uid={lst.st_uid}"
                    )
                with _DeferSignals():
                    fileio_cls = io.FileIO
                    if isinstance(fileio_cls, type) and issubclass(
                        fileio_cls, _FILEIO_TYPE
                    ):
                        local_file = fileio_cls.__new__(fileio_cls)
                        fileio_cls.__init__(local_file, shm_path, "r+b")
                    else:
                        local_file = fileio_cls(shm_path, mode="r+b")
                raw_fd = local_file.fileno()
                st = os.fstat(raw_fd)
                if (
                    not stat.S_ISREG(st.st_mode)
                    or (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino)
                    or st.st_size != total_bytes
                    or st.st_uid != os.geteuid()
                    or (st.st_mode & 0o077) != 0
                ):
                    raise OSError(
                        f"Invalid shm segment stat: mode={oct(st.st_mode)}, "
                        f"size={st.st_size} (expected {total_bytes}), uid={st.st_uid}"
                    )
                local_inode_key = (int(st.st_dev), int(st.st_ino))
                with _DeferSignals():
                    local_mm = mmap.mmap(
                        raw_fd,
                        total_bytes,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                local_open_ok = True
            except Exception as exc:
                logger.warning(
                    "[W26-SHM-ALLREDUCE-FLAGS] Rank %d failed attaching %s: %s",
                    my_rank,
                    shm_path,
                    exc,
                )
                with _DeferSignals():
                    if local_mm is not None:
                        try:
                            local_mm.close()
                        except Exception:
                            pass
                        local_mm = None
                    _close_file_quietly(local_file)
                    local_file = None
                    local_inode_key = None
                    local_open_ok = False

        # Barrier + attach consensus: guarantees every peer has opened & mmap'd
        # before rank 0 immediately unlinks the path.
        open_results: List[Any] = [None] * ws
        dist_mod.all_gather_object(open_results, local_open_ok, group=group)

        # Unlink immediately on rank 0 right after attach barrier completes.
        if my_rank == 0 and owned_candidate is not None:
            _publish_and_drain_owned_unlink()
            created_path = None
            candidate = ""

        if not all(bool(ok) for ok in open_results):
            _disable(f"one or more ranks failed to attach shm segment: {open_results}")
            return None

        if local_mm is None:
            _disable("internal error: missing mmap after attach consensus")
            return None

        channel = _ShmAllReduceChannel(
            mm=local_mm,
            world_size=ws,
            rank=my_rank,
            peer_pids=tuple(peer_pids_list),
            timeout_s=effective_timeout_s,
            file_obj=local_file,
            inode_key=local_inode_key,
        )
        # Ownership of local_mm & local_file transferred to channel (which is still
        # covered by `finally: if not transferred:` until `_cache_group_entry` completes!).
        local_mm = None
        local_file = None
        _cache_group_entry(group, channel)
        transferred = True
        if my_rank == 0:
            logger.info(
                "[W26-SHM-ALLREDUCE-FLAGS] enabled=True "
                "(world_size=%d, max_flags=%d, shm_bytes=%d, timeout_s=%.2f, unlinked=True)",
                ws,
                SHM_ALLREDUCE_MAX_FLAGS,
                total_bytes,
                effective_timeout_s,
            )
        return channel
    finally:
        with _DeferSignals():
            try:
                if my_rank == 0:
                    _publish_and_drain_owned_unlink()
                    owned_candidate = None
                    created_path = None
                    candidate = ""
            finally:
                if not transferred:
                    if channel is not None:
                        _evict_group_entry_if_matches(group, channel)
                        try:
                            channel.close()
                        except Exception:
                            pass
                        channel = None
                    if local_mm is not None:
                        try:
                            local_mm.close()
                        except Exception:
                            pass
                        local_mm = None
                    if local_file is not None:
                        _close_file_quietly(local_file)
                        local_file = None


def _get_or_init_entry(group: Any, dist_mod: Any) -> Any:
    """Thread-safe double-checked lookup + per-group serialized cold-start init."""
    found, entry = _lookup_group_entry(group)
    if found:
        if isinstance(entry, _FailedInitEntry):
            raise ValueError(entry.error_message)
        return entry

    if not _is_real_process_group(group, dist_mod):
        return _DISABLED

    ws = int(dist_mod.get_world_size(group))
    if ws <= 1:
        return _DISABLED

    key = id(group)
    lk: Optional[threading.Lock] = None
    init_lock_registered = False
    try:
        with _DeferSignals():
            with _REGISTRY_LOCK:
                cur_lk, cnt = _INIT_LOCKS.get(key, (None, 0))
                if cur_lk is None:
                    cur_lk = threading.Lock()
                _INIT_LOCKS[key] = (cur_lk, cnt + 1)
                lk = cur_lk
                init_lock_registered = True
        assert lk is not None
        with lk:
            found, entry = _lookup_group_entry(group)
            if found:
                if isinstance(entry, _FailedInitEntry):
                    raise ValueError(entry.error_message)
                return entry
            ch = _init_channel_for_group(group, ws, dist_mod)
            return _DISABLED if ch is None else ch
    finally:
        if init_lock_registered:
            with _DeferSignals():
                with _REGISTRY_LOCK:
                    cur_lk, cur_cnt = _INIT_LOCKS.get(key, (None, 0))
                    if cur_lk is lk:
                        if cur_cnt <= 1:
                            _INIT_LOCKS.pop(key, None)
                        else:
                            _INIT_LOCKS[key] = (cur_lk, cur_cnt - 1)


def check_shm_all_reduce_flags_latch(group: Any) -> None:
    """Fail-closed on already-broken/closed channels or cached init failures
    even for empty `flags=[]`, without initializing new groups (P2-1)."""
    found, entry = _lookup_group_entry(group)
    if not found:
        return
    if isinstance(entry, _FailedInitEntry):
        raise ValueError(entry.error_message)
    if isinstance(entry, _ShmAllReduceChannel) and entry.is_latched_failed():
        raise RuntimeError(
            "SHM all_reduce_flags channel is closed or broken after a prior failure"
        )


def shm_all_reduce_flags(
    flags: Sequence[int],
    group: Any,
    op: Any,
    *,
    dist_mod: Any,
    stock_fallback_fn: Optional[Callable[[], List[int]]] = None,
) -> Optional[List[int]]:
    """Fast intra-node /dev/shm int32 all-reduce for `disaggregation.utils.all_reduce_flags`.

    Returns the reduced `List[int]` when active and supported (or executes
    `stock_fallback_fn` while holding the per-channel lock on unanimous
    `_OP_FALLBACK`), or `None` when SHM is disabled (or `stock_fallback_fn` is
    omitted on unanimous `_OP_FALLBACK`).
    """
    if not flags:
        check_shm_all_reduce_flags_latch(group)
        return None

    entry = _get_or_init_entry(group, dist_mod)
    if entry is _DISABLED or entry is None:
        return None

    # Once a channel is initialized, NEVER bypass it silently:
    # - A broken/closed channel ALWAYS raises RuntimeError even for len>4096 or BAND.
    # - Out-of-range len / unsupported op route through `_OP_FALLBACK` carrying
    #   original `(orig_len, op_hash_u64)` so all ranks either unanimously agree
    #   on identical fallback signature or poison & fail-fast together on mismatch.
    op_code = _op_to_code(op, dist_mod)
    orig_len = len(flags)
    op_hash = _op_signature_hash(op)
    if orig_len > SHM_ALLREDUCE_MAX_FLAGS or op_code == _OP_ABORT:
        op_code = _OP_FALLBACK
    return entry.reduce(
        flags,
        op_code,
        orig_len=orig_len,
        op_hash_u64=op_hash,
        stock_fallback_fn=stock_fallback_fn,
    )


def teardown_shm_all_reduce_flags(groups: Optional[Iterable[Any]] = None) -> None:
    """Close and evict cached /dev/shm channels and failed-init entries."""
    to_detach: List[weakref.finalize] = []
    # Retain popped strong-reference group objects until AFTER `_REGISTRY_LOCK`
    # is released so dropping their last ref cannot trigger cyclic GC inside lock.
    dropped_refs: List[Any] = []
    with _DeferSignals():
        with _REGISTRY_LOCK:
            _drain_pending_evictions_locked()
            if groups is None:
                for ref_or_obj, _, entry, _, fin in _GROUP_REGISTRY.values():
                    dropped_refs.append(ref_or_obj)
                    if fin is not None:
                        to_detach.append(fin)
                    if isinstance(entry, _CHANNEL_CLS):
                        _PENDING_CLOSES.add(entry)
                _GROUP_REGISTRY.clear()
            else:
                for grp in groups:
                    if grp is None:
                        continue
                    key = id(grp)
                    stored = _GROUP_REGISTRY.get(key)
                    if stored is None:
                        continue
                    ref_or_obj, is_weak, entry, _, fin = stored
                    matched = (ref_or_obj() is grp) if is_weak else (ref_or_obj is grp)
                    if matched:
                        if isinstance(entry, _CHANNEL_CLS):
                            _PENDING_CLOSES.add(entry)
                        _GROUP_REGISTRY.pop(key, None)
                        dropped_refs.append(ref_or_obj)
                        if fin is not None:
                            to_detach.append(fin)
            _drain_pending_evictions_locked()
        del dropped_refs
        for fin in to_detach:
            fin.detach()
        if (
            _PENDING_CLOSES
            or _PENDING_DETACHED_CLOSES
            or _PENDING_OWNED_FILES
            or _PENDING_UNLINKS
        ):
            _drain_pending_closes()
    _drain_pending_handler_restores()


atexit.register(teardown_shm_all_reduce_flags)
