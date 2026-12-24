import ctypes
import dataclasses
import struct
import threading
from collections import deque
from typing import List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
)


@dataclasses.dataclass
class TransferKVChunk:
    """Work unit for KV cache transfer from prefill to decode."""

    room: int
    prefill_kv_indices: npt.NDArray[np.int32]
    index_slice: slice
    is_last_chunk: bool
    prefill_aux_index: Optional[int]
    state_indices: Optional[List]
    num_kv_tokens: Optional[int] = None
    trace_ctx: Union[TraceReqContext, TraceNullContext] = dataclasses.field(
        default_factory=TraceNullContext
    )
    # Set when the staging worker first counts this chunk toward the per-room
    # outstanding count; stays set across re-enqueue on a watermark defer.
    staging_counted: bool = False
    # Early-send: GPU event to synchronize before reading KV (optional).
    wait_event: Optional[object] = None
    # Must complete before reading asynchronously copied host indices.
    indices_event: Optional[object] = None


def pack_list_of_buffers(buffers: List[bytes]) -> bytes:
    if not buffers:
        return b""
    n = len(buffers)
    header = struct.pack(f"<{n + 1}I", n, *(len(b) for b in buffers))
    return header + b"".join(buffers)


def unpack_list_of_buffers(buf: bytes) -> List[bytes]:
    if buf == b"":
        return []
    (n,) = struct.unpack("<I", buf[:4])
    lens = struct.unpack(f"<{n}I", buf[4 : 4 + 4 * n])
    out = []
    offset = 4 + 4 * n
    for length in lens:
        out.append(buf[offset : offset + length])
        offset += length
    return out


def pack_int_lists(lists, fmt: str) -> bytes:
    return pack_list_of_buffers([struct.pack(f"<{len(a)}{fmt}", *a) for a in lists])


def unpack_int_lists(buf: bytes, fmt: str) -> List[List[int]]:
    width = struct.calcsize(fmt)
    return [
        list(struct.unpack(f"<{len(b) // width}{fmt}", b))
        for b in unpack_list_of_buffers(buf)
    ]


class _IgnoreCondUnlocked:
    """Zero-NOP context manager suppressing RuntimeError from an idempotent
    RLock-backed Condition release retry after an interrupted guard exit."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return exc_type is RuntimeError


_IGNORE_COND_UNLOCKED = _IgnoreCondUnlocked()


class _IgnoreNotifyFault:
    """Zero-NOP context manager suppressing secondary notify faults on unwind."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return exc_type is not None


_IGNORE_NOTIFY_FAULT = _IgnoreNotifyFault()


class _SafeCondGuard:
    """Exit-safe Condition lock guard resilient to line, return, AND C-return
    (``c_return``) interruptions on RLock-backed Conditions without stranding
    or double-releasing an outer re-entrant holder (P1-2).

    Records the thread's C RLock recursion count via ``_recursion_count()``
    before ``acquire()`` so both ``__exit__`` and ``_CondFallbackRelease``
    release iff the current thread's recursion depth still exceeds
    ``_entry_depth`` (100% immune to ``c_return`` after C ``acquire`` or C
    ``release``, and returns 0 when another thread owns the lock).
    """

    __slots__ = ("_cond", "_depth_fn", "_entry_depth", "held")

    def __init__(self, cond: threading.Condition):
        self._cond = cond
        self.held: list = []
        base = getattr(cond, "_lock", cond)
        rec_fn = getattr(base, "_recursion_count", None)
        if callable(rec_fn):
            self._depth_fn = rec_fn
            self._entry_depth: int = rec_fn()
        else:
            self._depth_fn = self.held.__len__
            self._entry_depth = 0

    def __enter__(self):
        self._entry_depth = self._depth_fn()
        self.held.append(self._cond.acquire())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._depth_fn() > self._entry_depth:
            (self._cond.release(), self.held.clear())


class _CondFallbackRelease:
    __slots__ = ("_g",)

    def __init__(self, guard: _SafeCondGuard):
        self._g = guard

    def __enter__(self):
        return self._g

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._g._depth_fn() > self._g._entry_depth:
            with _IGNORE_COND_UNLOCKED:
                (self._g._cond.release(), self._g.held.clear())


def _run_cond_locked(cond: threading.Condition, fn, *args):
    g = _SafeCondGuard(cond)
    with _CondFallbackRelease(g):
        with g:
            res = fn(*args)
    return res


class _QueuePublishTx:
    """Zero-NOP atomic publication transaction for ``FastQueue._put_locked`` (P2-1)."""

    __slots__ = ("_queue", "_item", "_ev", "_prev_len")

    def __init__(self, queue: "FastQueue", item, ev):
        self._queue = queue
        self._item = item
        self._ev = ev
        self._prev_len = len(queue._buf)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return
        buf = self._queue._buf
        if len(buf) > self._prev_len and buf[-1] is self._item:
            if not getattr(self._ev, "is_published", False):
                # Roll back uncommitted tail BEFORE releasing _cond so
                # no consumer can ever observe an unpublished lease.
                buf.pop()
            else:
                # Ownership already committed; preserve item and retry
                # wake under _cond so a parked consumer NEVER stays asleep.
                with _IGNORE_NOTIFY_FAULT:
                    self._queue._cond.notify()


class FastQueue:
    def __init__(self):
        self._buf = deque()
        self._cond = threading.Condition()
        self._closed = False

    def put(self, item):
        ev = getattr(item, "indices_event", None)
        mark = getattr(ev, "mark_published", None) if ev is not None else None
        # Zero uncovered NOPs & exit-safe lock release even on guard/with-exit faults.
        _run_cond_locked(self._cond, self._put_locked, item, ev, mark)

    def _put_locked(self, item, ev, mark):
        if getattr(self, "_closed", False) and item is not None:
            return
        if mark is None:
            self._buf.append(item)
            # wake up a thread of wait()
            self._cond.notify()
            return
        with _QueuePublishTx(self, item, ev):
            self._buf.append(item)
            mark()
            # wake up a thread of wait() inside the protected transaction
            self._cond.notify()

    def get(self):
        with self._cond:
            # if queue is empty  ,block until is notified()
            while not self._buf:
                self._cond.wait()
            return self._buf.popleft()

    def close_and_drain(self, *, live_consumers: int = 1):
        """Atomically stop non-sentinel publications, detach pending tasks, and
        preserve/insert a ``None`` stop sentinel per live consumer (P1-5)."""
        with self._cond:
            self._closed = True
            detached = [item for item in self._buf if item is not None]
            self._buf.clear()
            for _ in range(max(0, live_consumers)):
                self._buf.append(None)
            self._cond.notify_all()
            return detached

    def ensure_stop_sentinel(self, *, min_sentinels: int = 1):
        """Ensure at least ``min_sentinels`` stop tokens exist for live consumers."""
        with self._cond:
            self._closed = True
            existing = sum(1 for item in self._buf if item is None)
            for _ in range(max(0, min_sentinels - existing)):
                self._buf.append(None)
            self._cond.notify_all()


class AuxDataCodec:
    """Handles serialization and deserialization of auxiliary data buffers."""

    @staticmethod
    def serialize_data_from_buffer(src_addr, data_length):
        """Serialize data from memory buffer to bytes."""
        buffer = (ctypes.c_byte * data_length).from_address(src_addr)
        return bytes(buffer)

    @staticmethod
    def deserialize_data_to_buffer(kv_args, buffer_index, aux_index, data):
        """Deserialize bytes into target memory buffer."""
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        buffer[:] = data
        return


def group_concurrent_contiguous(
    src_indices: npt.NDArray[np.int32], dst_indices: npt.NDArray[np.int32]
) -> Tuple[List[npt.NDArray[np.int32]], List[npt.NDArray[np.int32]]]:
    """Vectorised NumPy implementation."""
    # src/dst indices are transferred pairwise, so an empty side means there is
    # nothing to transfer. Guarding both sides (not just src) avoids a cryptic
    # NumPy broadcast error from np.diff() below when only one side is empty, e.g.
    # a non-empty prefill DSA/SWA state list paired with an empty decode registration.
    if src_indices.size == 0 or dst_indices.size == 0:
        return [], []

    if src_indices.size != dst_indices.size:
        raise ValueError(
            "group_concurrent_contiguous requires equal-length src/dst index arrays, "
            f"got {src_indices.size} and {dst_indices.size}"
        )

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


@dataclasses.dataclass(frozen=True)
class DCPTokenTransferPlan:
    target_src_token_indices: npt.NDArray[np.int64]
    target_dst_token_indices: npt.NDArray[np.int64]
    draft_src_token_indices: npt.NDArray[np.int64]
    draft_dst_token_indices: npt.NDArray[np.int64]

    def empty(self) -> bool:
        return (
            self.target_src_token_indices.size == 0
            and self.draft_src_token_indices.size == 0
        )


def build_dcp_token_transfer_plan(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
) -> DCPTokenTransferPlan:
    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    virtual_page_size = physical_page_size * dcp_size
    if decode_prefix_len % virtual_page_size != 0:
        raise ValueError(
            "PD DCP transfer requires decode_prefix_len to align to the virtual "
            f"DCP page size ({virtual_page_size}), got {decode_prefix_len}"
        )
    if num_kv_tokens is None:
        num_kv_tokens = src_pages.size * physical_page_size
    if num_kv_tokens == 0:
        empty = np.empty((0,), dtype=np.int64)
        return DCPTokenTransferPlan(empty, empty.copy(), empty.copy(), empty.copy())

    def rows(offsets, dst_page_size, dst_local):
        return (
            src_pages[offsets // physical_page_size] * physical_page_size
            + offsets % physical_page_size,
            dst_pages[dst_local // dst_page_size] * dst_page_size
            + dst_local % dst_page_size,
        )

    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_local = src_page_offset * physical_page_size + draft_offsets
    chunk_start = decode_prefix_len + src_page_offset * physical_page_size
    target_offsets = np.arange(
        (dcp_rank - chunk_start) % dcp_size,
        num_kv_tokens,
        dcp_size,
        dtype=np.int64,
    )
    target_local = (src_page_offset * physical_page_size + target_offsets) // dcp_size
    target_src, target_dst = rows(target_offsets, physical_page_size, target_local)
    draft_src, draft_dst = rows(draft_offsets, virtual_page_size, draft_local)
    return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)
