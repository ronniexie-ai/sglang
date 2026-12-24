from __future__ import annotations

from array import array
import copy
import logging
import os
import sys
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Union,
)

try:
    import msgspec
except ImportError:  # pragma: no cover - msgspec is installed in serving image
    msgspec = None
try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is installed in serving image
    np = None
import torch
import zmq
from torch.distributed import (
    ReduceOp,
    all_gather_object,
    all_reduce,
    barrier,
)

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    MMInputsProcessError,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
)
from sglang.srt.managers.mm_utils import (
    discard_shm_features,
    has_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.w16_ingest_phase1 import (
    decode_w16_data_only_payload,
    deserialize_w16_ipc_payload,
    format_w16_bounded_error,
    format_w16_frame_preview,
    get_w16_static_dp_rank_limit,
    is_valid_w16_ipc_obj,
    is_w16_reserved_tag_frame,
    is_w16d_payload,
    parse_w16_p_ingest_phase1_enabled,
    should_log_w16_malformed,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang.srt.utils import (
    broadcast_pyobj,
    point_to_point_pyobj,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.rust_server.server import RustServer
    from sglang.srt.server_args import ServerArgs
    from sglang.test.scripted_runtime.scheduler_hook import ScriptedSchedulerHook
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )

logger = logging.getLogger(__name__)

_COMPACT_IPC_MIN_LEN = 4096
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_INT_TYPE_SET = {int}
_SINGLE_TOKENIZED_REQ_TYPES = (
    TokenizedGenerateReqInput,
    TokenizedEmbeddingReqInput,
)
_BATCH_TOKENIZED_REQ_TYPES = (
    BatchTokenizedGenerateReqInput,
    BatchTokenizedEmbeddingReqInput,
)


def parse_compact_ipc_ids_enabled(
    override: Optional[bool] = None, *, raw_env: Optional[str] = None
) -> bool:
    """Resolve and validate SGLANG_OPT_H200_P_COMPACT_IPC_IDS (default False)."""
    if override is not None:
        if type(override) is not bool:
            raise ValueError(
                f"compact_ipc_ids must be a bool or None, got {override!r}"
            )
        return override
    raw = (
        raw_env
        if raw_env is not None
        else os.environ.get("SGLANG_OPT_H200_P_COMPACT_IPC_IDS")
    )
    if raw is not None:
        return bool(envs.SGLANG_OPT_H200_P_COMPACT_IPC_IDS.parse(raw))
    return bool(envs.SGLANG_OPT_H200_P_COMPACT_IPC_IDS.get())


def parse_ingest_max_tokens_per_tick(
    override: Optional[int] = None, *, raw_env: Optional[str] = None
) -> int:
    """Resolve and validate SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK (default 0)."""
    if override is not None:
        val = override
    else:
        raw = (
            raw_env
            if raw_env is not None
            else os.environ.get("SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK")
        )
        if raw is not None:
            val = envs.SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK.parse(raw)
        else:
            val = envs.SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK.get()
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(
            "SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK must be a non-negative "
            f"integer, got {val!r}"
        )
    return val


def _resolve_config_sync_groups() -> List[tuple]:
    """Return initialized CPU process groups for startup W11 config consensus."""
    is_init = getattr(torch.distributed, "is_initialized", None)
    if callable(is_init) and not is_init():
        return []
    try:
        parallel = get_parallel()
    except Exception:
        return []
    if parallel is None:
        return []

    def _extract(pg: Any) -> Optional[tuple]:
        if pg is None:
            return None
        ws = getattr(pg, "world_size", None)
        if ws is None:
            ranks = getattr(pg, "ranks", None)
            ws = len(ranks) if ranks is not None else 1
        cpu_grp = getattr(pg, "cpu_group", None)
        if ws > 1 and cpu_grp is not None:
            return (cpu_grp, int(ws))
        return None

    for attr in ("world_group", "tp_group"):
        pair = _extract(getattr(parallel, attr, None))
        if pair is not None:
            return [pair]

    groups: List[tuple] = []
    for attr in ("attn_cp_group", "attn_tp_group"):
        pair = _extract(getattr(parallel, attr, None))
        if pair is not None:
            groups.append(pair)
    return groups


def _collect_local_ingest_config_entry(
    compact_override: Optional[bool],
    max_tokens_override: Optional[int],
    ingest_phase1_override: Optional[bool] = None,
) -> tuple:
    """Capture raw local env strings and validation status without raising early."""
    raw_c = (
        None
        if compact_override is not None
        else os.environ.get("SGLANG_OPT_H200_P_COMPACT_IPC_IDS")
    )
    raw_t = (
        None
        if max_tokens_override is not None
        else os.environ.get("SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK")
    )
    raw_p1 = (
        None
        if ingest_phase1_override is not None
        else os.environ.get("SGLANG_OPT_H200_P_INGEST_PHASE1")
    )
    try:
        c_val = parse_compact_ipc_ids_enabled(compact_override, raw_env=raw_c)
        c_err = None
    except ValueError as exc:
        c_val = None
        c_err = str(exc)
    try:
        t_val = parse_ingest_max_tokens_per_tick(max_tokens_override, raw_env=raw_t)
        t_err = None
    except ValueError as exc:
        t_val = None
        t_err = str(exc)
    try:
        p1_val = parse_w16_p_ingest_phase1_enabled(
            ingest_phase1_override, raw_env=raw_p1
        )
        p1_err = None
    except ValueError as exc:
        p1_val = None
        p1_err = str(exc)
    return (raw_c, raw_t, raw_p1, c_val, t_val, p1_val, c_err, t_err, p1_err)


def _collect_local_w11_config_entry(
    compact_override: Optional[bool],
    max_tokens_override: Optional[int],
) -> tuple:
    """Backward-compatible W11 local config entry capture."""
    raw_c, raw_t, _, c_val, t_val, _, c_err, t_err, _ = (
        _collect_local_ingest_config_entry(
            compact_override, max_tokens_override, ingest_phase1_override=False
        )
    )
    return (raw_c, raw_t, c_val, t_val, c_err, t_err)


def _sync_and_validate_ingest_config(
    compact_override: Optional[bool],
    max_tokens_override: Optional[int],
    ingest_phase1_override: Optional[bool] = None,
) -> tuple[bool, int, bool]:
    """Exchange raw W11+W16 ingest config across all ranks in one startup collective.

    All ranks validate the gathered list in deterministic rank=0..world-1 order
    and verify unanimous agreement on
    ``(compact_ipc_ids, max_ingest_tokens_per_tick, ingest_phase1)``.
    Any invalid rank or cross-rank mismatch raises an identical ``ValueError`` on
    every participating rank (zero hang, zero extra startup collectives).
    """
    local_entry = _collect_local_ingest_config_entry(
        compact_override, max_tokens_override, ingest_phase1_override
    )
    sync_groups = _resolve_config_sync_groups()

    if not sync_groups:
        _, _, _, c_val, t_val, p1_val, c_err, t_err, p1_err = local_entry
        if c_err is not None:
            raise ValueError(c_err)
        if t_err is not None:
            raise ValueError(t_err)
        if p1_err is not None:
            raise ValueError(p1_err)
        return c_val, t_val, p1_val

    entries: List[tuple] = [local_entry]
    for cpu_grp, world_size in sync_groups:
        gathered: List[Any] = [None] * world_size
        all_gather_object(gathered, tuple(entries), group=cpu_grp)
        merged: List[tuple] = []
        for chunk in gathered:
            merged.extend(chunk)
        entries = merged

    parsed: List[tuple[bool, int, bool]] = []
    for r_idx, entry in enumerate(entries):
        raw_c, raw_t, raw_p1, c_val, t_val, p1_val, c_err, t_err, p1_err = entry
        if c_err is not None:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_P_COMPACT_IPC_IDS on rank {r_idx} "
                f"(raw={raw_c!r}): {c_err}"
            )
        if raw_c is not None:
            # Defense-in-depth re-validation of raw env string across ranks.
            c_val = parse_compact_ipc_ids_enabled(None, raw_env=raw_c)
        if t_err is not None:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_P_INGEST_MAX_TOKENS_PER_TICK on rank {r_idx} "
                f"(raw={raw_t!r}): {t_err}"
            )
        if raw_t is not None:
            t_val = parse_ingest_max_tokens_per_tick(None, raw_env=raw_t)
        if p1_err is not None:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_P_INGEST_PHASE1 on rank {r_idx} "
                f"(raw={raw_p1!r}): {p1_err}"
            )
        if raw_p1 is not None:
            p1_val = parse_w16_p_ingest_phase1_enabled(None, raw_env=raw_p1)
        parsed.append((bool(c_val), int(t_val), bool(p1_val)))

    first = parsed[0]
    if any(p != first for p in parsed[1:]):
        raise ValueError(
            "Cross-rank mismatch for W11/W16 ingest configuration "
            f"across {len(parsed)} ranks: {parsed!r}"
        )
    return first


def _sync_and_validate_w11_config(
    compact_override: Optional[bool],
    max_tokens_override: Optional[int],
) -> tuple[bool, int]:
    """Backward-compatible wrapper returning (compact_ipc_ids, max_ingest_tokens_per_tick)."""
    c_val, t_val, _ = _sync_and_validate_ingest_config(
        compact_override, max_tokens_override, ingest_phase1_override=False
    )
    return c_val, t_val


def _reconstruct_compact_input_ids(kind: str, raw_bytes: bytes) -> Union[array, List[int]]:
    """Unpickle hook that restores compact int32 wire bytes to exact native type."""
    if len(raw_bytes) % 4 != 0:
        raise ValueError(
            f"Corrupt compact input_ids payload ({kind}): byte length {len(raw_bytes)} is not a multiple of 4"
        )
    if kind == "array_q_i32le":
        arr = array("q")
        if raw_bytes:
            if np is not None:
                arr.frombytes(
                    memoryview(
                        np.frombuffer(raw_bytes, dtype="<i4").astype(np.int64)
                    ).cast("B")
                )
            else:
                tmp = array("i")
                tmp.frombytes(raw_bytes)
                if sys.byteorder != "little":
                    tmp.byteswap()
                return array("q", tmp)
        return arr
    if kind == "list_i32le":
        if not raw_bytes:
            return []
        arr_i = array("i")
        if arr_i.itemsize == 4:
            arr_i.frombytes(raw_bytes)
            if sys.byteorder != "little":
                arr_i.byteswap()
            return arr_i.tolist()
        if np is not None:
            return np.frombuffer(raw_bytes, dtype="<i4").tolist()
        raise RuntimeError("Cannot decode list_i32le without 4-byte array('i') or numpy")
    raise ValueError(f"Unknown compact input_ids wire kind: {kind!r}")


class _CompactInputIds:
    """Transient wire-only wrapper for 100% lossless int32 input_ids broadcast.

    Implementing ``__reduce__`` guarantees every receiving rank reconstructs the
    exact original ``array('q')`` or ``list[int]`` directly during ``pickle.loads``,
    leaving zero wrapper objects in live request trees even across multi-hop CP/TP
    broadcasts.
    """

    __slots__ = ("kind", "data")

    def __init__(self, kind: str, data: bytes) -> None:
        self.kind = kind
        self.data = data

    def __reduce__(self):
        return (_reconstruct_compact_input_ids, (self.kind, self.data))


def _try_compact_input_ids(
    ids: Any, *, nonnegative_only: bool = False
) -> Optional[_CompactInputIds]:
    """Pack eligible long int32-range input_ids without mutating the input."""
    min_val = 0 if nonnegative_only else _INT32_MIN
    if type(ids) is array and ids.typecode == "q" and len(ids) >= _COMPACT_IPC_MIN_LEN:
        if np is not None and ids.itemsize == 8:
            view = np.frombuffer(ids, dtype=np.int64)
            if int(view.min()) >= min_val and int(view.max()) <= _INT32_MAX:
                return _CompactInputIds(
                    "array_q_i32le",
                    view.astype("<i4", copy=False).tobytes(),
                )
            return None
        if nonnegative_only and min(ids) < 0:
            return None
        try:
            arr_i = array("i", ids)
        except (TypeError, OverflowError):
            return None
        if arr_i.itemsize == 4:
            if sys.byteorder != "little":
                arr_i.byteswap()
            return _CompactInputIds("array_q_i32le", arr_i.tobytes())
        return None
    if type(ids) is list and len(ids) >= _COMPACT_IPC_MIN_LEN:
        # Exact C-speed type check: rejects bool (int subclass), float, None, int subclasses.
        if set(map(type, ids)) != _INT_TYPE_SET:
            return None
        if nonnegative_only and min(ids) < 0:
            return None
        try:
            arr_i = array("i", ids)
        except (TypeError, OverflowError):
            return None
        if arr_i.itemsize == 4:
            if sys.byteorder != "little":
                arr_i.byteswap()
            return _CompactInputIds("list_i32le", arr_i.tobytes())
        if np is not None:
            arr_np = np.asarray(ids, dtype=np.int64)
            if int(arr_np.min()) >= min_val and int(arr_np.max()) <= _INT32_MAX:
                return _CompactInputIds("list_i32le", arr_np.astype("<i4").tobytes())
    return None


def _shallow_copy_with_field(obj: Any, field: str, value: Any) -> Any:
    if msgspec is not None and isinstance(obj, msgspec.Struct):
        return msgspec.structs.replace(obj, **{field: value})
    cloned = copy.copy(obj)
    setattr(cloned, field, value)
    return cloned


def _pack_compact_ipc_reqs(
    reqs: Optional[List], *, nonnegative_only: bool = False
) -> Optional[List]:
    """Return a shallow-copied request list with eligible input_ids compacted.

    Never mutates caller-owned request objects. Non-tokenized / control requests
    and ineligible input_ids pass through verbatim by identity.
    """
    if not reqs:
        return reqs

    packed: Optional[List] = None
    for idx, req in enumerate(reqs):
        replacement = req
        if isinstance(req, _SINGLE_TOKENIZED_REQ_TYPES):
            compact = _try_compact_input_ids(
                req.input_ids, nonnegative_only=nonnegative_only
            )
            if compact is not None:
                replacement = _shallow_copy_with_field(req, "input_ids", compact)
        elif isinstance(req, _BATCH_TOKENIZED_REQ_TYPES):
            sub_batch = req.batch
            packed_sub: Optional[List] = None
            for sub_idx, sub_req in enumerate(sub_batch):
                if isinstance(sub_req, _SINGLE_TOKENIZED_REQ_TYPES):
                    compact = _try_compact_input_ids(
                        sub_req.input_ids, nonnegative_only=nonnegative_only
                    )
                    if compact is not None:
                        if packed_sub is None:
                            packed_sub = list(sub_batch)
                        packed_sub[sub_idx] = _shallow_copy_with_field(
                            sub_req, "input_ids", compact
                        )
            if packed_sub is not None:
                replacement = _shallow_copy_with_field(req, "batch", packed_sub)

        if replacement is not req:
            if packed is None:
                packed = list(reqs)
            packed[idx] = replacement

    return packed if packed is not None else reqs


def _count_req_input_tokens(req: Any) -> int:
    """Count prompt tokens for tokenized work requests; control requests return 0."""
    if isinstance(req, _SINGLE_TOKENIZED_REQ_TYPES):
        if req.input_ids is not None:
            return len(req.input_ids)
        if getattr(req, "input_embeds", None) is not None:
            return len(req.input_embeds)
        return 0
    if isinstance(req, _BATCH_TOKENIZED_REQ_TYPES):
        return sum(_count_req_input_tokens(sub) for sub in req.batch)
    return 0


def _is_active_overlap_batch(last_batch: Any) -> bool:
    """True only when a non-empty, non-idle batch is actively running on GPU."""
    if last_batch is None:
        return False
    is_empty = getattr(last_batch, "is_empty", None)
    if callable(is_empty) and is_empty():
        return False
    fwd_mode = getattr(last_batch, "forward_mode", None)
    is_idle = getattr(fwd_mode, "is_idle", None)
    if callable(is_idle) and is_idle():
        return False
    return True


def num_dispatched_reqs(recv_reqs: Optional[List]) -> int:
    """Requests the DP controller counts as sent: each generate / embedding
    request, a batch by its sub-requests."""
    num_reqs = 0
    for req in recv_reqs or ():
        if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
            num_reqs += 1
        elif isinstance(
            req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
        ):
            num_reqs += len(req)
    return num_reqs


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerRequestReceiver:
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    recv_from_rpc: Optional[zmq.Socket]
    recv_skipper: Any
    input_blocker: Any
    mm_receiver: Any
    server_args: ServerArgs
    model_config: ModelConfig
    max_recv_per_poll: int
    stream_output: Callable[..., None]
    get_last_batch: Callable[[], Any]
    # PD prefill only: tells decode about a request retired before its handoff.
    fail_before_handoff: Optional[Callable[[Any, str], None]] = None
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None
    # Told how many dispatched requests arrived, before the EPD receiver can hold
    # or abort one and before a busy rank skips a health check.
    count_received_reqs: Optional[Callable[[int], None]] = None
    compact_ipc_ids: Optional[bool] = None
    max_ingest_tokens_per_tick: Optional[int] = None
    ingest_phase1: Optional[bool] = None
    _w16_malformed_drop_counter: List[int] = field(
        default_factory=lambda: [0], init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        compact_val, max_tokens_val, ingest_phase1_val = (
            _sync_and_validate_ingest_config(
                self.compact_ipc_ids,
                self.max_ingest_tokens_per_tick,
                self.ingest_phase1,
            )
        )
        object.__setattr__(self, "compact_ipc_ids", compact_val)
        object.__setattr__(self, "max_ingest_tokens_per_tick", max_tokens_val)
        object.__setattr__(self, "ingest_phase1", ingest_phase1_val)

    def _record_w16_malformed_drop(
        self,
        reason: str,
        *,
        frame: Any = None,
        num_frames: Optional[int] = None,
        exc: Optional[BaseException] = None,
    ) -> None:
        self._w16_malformed_drop_counter[0] += 1
        drop_count = self._w16_malformed_drop_counter[0]
        if not should_log_w16_malformed(drop_count):
            return
        parts: List[str] = []
        if num_frames is not None:
            parts.append(f"num_frames={num_frames}")
        if frame is not None:
            parts.append(f"frame_len={len(frame)}")
            parts.append(f"prefix={format_w16_frame_preview(frame)!r}")
        if exc is not None:
            parts.append(f"err={format_w16_bounded_error(exc)}")
        detail = ", ".join(parts)
        logger.warning(
            "SchedulerRequestReceiver dropped malformed tokenizer IPC "
            "message (reason=%s, dropped=%d%s)",
            reason,
            drop_count,
            f", {detail}" if detail else "",
        )

    def _active_ingest_token_budget(self) -> int:
        if not self.max_ingest_tokens_per_tick:
            return 0
        if not _is_active_overlap_batch(self.get_last_batch()):
            return 0
        return self.max_ingest_tokens_per_tick

    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        if self.max_recv_per_poll < 0:
            return False
        return num_recv_reqs >= self.max_recv_per_poll

    @scheduler_stage_method(SCHEDULER_STAGE_RECV_REQUESTS)
    def recv_requests(
        self, local_reqs: Optional[List[AbortReq]] = None
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput, Any]]:
        """Receive results at tp_rank = 0 and broadcast it to all other TP ranks.

        local_reqs are aborts the caller decided on this rank; they ride the
        same broadcast as the pulled requests.
        """

        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.step()

        if self.recv_skipper is not None:
            if not self.recv_skipper.handle(self.get_last_batch()):
                return []

        recv_reqs = self._pull_raw_reqs()

        if self.input_blocker is not None:
            recv_reqs = self.input_blocker.handle(recv_reqs)

        recv_reqs = self._broadcast_reqs_across_ranks(recv_reqs, local_reqs)
        if self.count_received_reqs is not None:
            self.count_received_reqs(num_dispatched_reqs(recv_reqs))

        if get_parallel().pp_rank == 0:
            self.unwrap_pickle_wrapper(recv_reqs)

        recv_reqs = self._apply_mm_receiver(recv_reqs)

        self._finalize_shm_features(recv_reqs)

        return recv_reqs

    def _pull_raw_reqs(self) -> Optional[List]:
        if get_parallel().pp_rank == 0:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                recv_reqs = []

                # Rust ringbuffer backend: drain the in-process ring fed by the
                # embedded Rust TokenizerManager instead of a zmq socket. Same
                # non-blocking, msgpack-decoded contract as the zmq path below.
                if envs.SGLANG_RUST_SERVER.get():
                    recv_reqs.extend(
                        self.recv_from_tokenizer.drain(self.max_recv_per_poll)
                    )
                    return recv_reqs

                token_budget = self._active_ingest_token_budget()
                ingested_tokens = 0
                has_recv_multipart = bool(self.ingest_phase1) and hasattr(
                    self.recv_from_tokenizer, "recv_multipart"
                )
                vocab_size = (
                    getattr(self.model_config, "vocab_size", None)
                    if self.ingest_phase1
                    else None
                )
                max_dp_ranks: Optional[int] = None
                if self.ingest_phase1:
                    try:
                        exec_moe = getattr(get_exec(), "moe", None)
                    except RuntimeError:
                        exec_moe = None
                    max_dp_ranks = get_w16_static_dp_rank_limit(
                        num_dp_ranks=getattr(get_parallel(), "num_dp_ranks", None),
                        ep_join_mode=getattr(exec_moe, "ep_join_mode", None),
                        elastic_ep_backend=getattr(
                            exec_moe, "elastic_ep_backend", None
                        ),
                    )
                while True:
                    if token_budget > 0 and ingested_tokens >= token_budget:
                        break
                    if self.recv_limit_reached(len(recv_reqs)):
                        break
                    if has_recv_multipart:
                        try:
                            frames = self.recv_from_tokenizer.recv_multipart(
                                zmq.NOBLOCK
                            )
                        except zmq.ZMQError:
                            break
                        if len(frames) != 1:
                            self._record_w16_malformed_drop(
                                "multipart",
                                frame=frames[0] if frames else b"",
                                num_frames=len(frames),
                            )
                            continue
                        frame = frames[0]
                        if is_w16_reserved_tag_frame(frame):
                            self._record_w16_malformed_drop(
                                "reserved_tag",
                                frame=frame,
                            )
                            continue
                        try:
                            if is_w16d_payload(frame):
                                recv_req = decode_w16_data_only_payload(
                                    frame, vocab_size=vocab_size
                                )
                            else:
                                recv_req = deserialize_w16_ipc_payload(frame)
                        except zmq.ZMQError:
                            raise
                        except Exception as exc:
                            self._record_w16_malformed_drop(
                                "decode",
                                frame=frame,
                                exc=exc,
                            )
                            continue
                        if not is_valid_w16_ipc_obj(
                            recv_req, max_dp_ranks=max_dp_ranks
                        ):
                            self._record_w16_malformed_drop(
                                "invalid_ipc_obj",
                                frame=frame,
                                exc=ValueError(
                                    f"Malformed IPC object: {type(recv_req).__name__[:64]}"
                                ),
                            )
                            continue
                    elif self.ingest_phase1:
                        try:
                            recv_req = sock_recv(
                                self.recv_from_tokenizer, zmq.NOBLOCK
                            )
                        except zmq.ZMQError:
                            break
                        except Exception as exc:
                            self._record_w16_malformed_drop("sock_recv", exc=exc)
                            continue
                        if not is_valid_w16_ipc_obj(
                            recv_req, max_dp_ranks=max_dp_ranks
                        ):
                            self._record_w16_malformed_drop(
                                "invalid_ipc_obj",
                                exc=ValueError(
                                    f"Malformed IPC object: {type(recv_req).__name__[:64]}"
                                ),
                            )
                            continue
                    else:
                        try:
                            recv_req = sock_recv(
                                self.recv_from_tokenizer, zmq.NOBLOCK
                            )
                        except zmq.ZMQError:
                            break
                    recv_reqs.append(recv_req)
                    if token_budget > 0:
                        ingested_tokens += _count_req_input_tokens(recv_req)

                # When L2 burst-ingest token budgeting is enabled, always drain
                # recv_from_rpc in the same tick regardless of tokenizer
                # token_budget or max_recv_per_poll so RPC control requests
                # (AbortReq, FlushCache, SetInternalState, etc.) are never
                # delayed by tokenizer traffic. Items queued behind the token
                # budget on the shared recv_from_tokenizer ZMQ stream remain in
                # strict FIFO order and are drained on the next tick.
                bypass_rpc_limit = bool(self.max_ingest_tokens_per_tick)
                while True:
                    try:
                        if not bypass_rpc_limit and self.recv_limit_reached(
                            len(recv_reqs)
                        ):
                            break
                        recv_rpc = sock_recv(self.recv_from_rpc, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_rpc)
            else:
                recv_reqs = None
        else:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                dp_offset = (
                    get_parallel().attn_dp_rank
                    * get_parallel().attn_cp_size
                    * get_parallel().attn_tp_size
                )
                recv_reqs = point_to_point_pyobj(
                    [],
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    get_parallel().world_group.cpu_group,
                    (get_parallel().pp_rank - 1) * get_parallel().tp_size + dp_offset,
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                )
            else:
                recv_reqs = None
        return recv_reqs

    def _broadcast_reqs_across_ranks(
        self, recv_reqs: Optional[List], local_reqs: Optional[List] = None
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        local_reqs = local_reqs or []
        if get_parallel().attn_dp_enabled:
            parallel = get_parallel()
            is_work_sender = parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
            if is_work_sender:
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            use_fast_ipc = bool(self.compact_ipc_ids or self.ingest_phase1)
            has_work_bcast = parallel.attn_cp_size > 1 or parallel.attn_tp_size > 1
            if use_fast_ipc and is_work_sender and has_work_bcast and work_reqs:
                wire_work_reqs = _pack_compact_ipc_reqs(
                    work_reqs, nonnegative_only=bool(self.ingest_phase1)
                )
                attn_cp_tp_broadcast_pyobj(wire_work_reqs, use_fast_ipc=True)
            else:
                work_reqs = attn_cp_tp_broadcast_pyobj(
                    work_reqs, use_fast_ipc=use_fast_ipc
                )

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            _local_ctrl = (
                get_parallel().enable_dp_attention_local_control_broadcast
                or get_exec().moe.is_ep_scale_joiner
            )
            if _local_ctrl:
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs)
            elif get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                )
            recv_reqs = work_reqs + control_reqs
        else:
            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            if get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                use_fast_ipc = bool(self.compact_ipc_ids or self.ingest_phase1)
                is_sender = tp_group.rank == tp_group.ranks[0]
                if use_fast_ipc and is_sender and recv_reqs:
                    wire_reqs = _pack_compact_ipc_reqs(
                        recv_reqs, nonnegative_only=bool(self.ingest_phase1)
                    )
                    broadcast_pyobj(
                        wire_reqs,
                        tp_group.rank,
                        tp_group.cpu_group,
                        src=tp_group.ranks[0],
                        use_fast_ipc=True,
                    )
                else:
                    recv_reqs = broadcast_pyobj(
                        recv_reqs,
                        tp_group.rank,
                        tp_group.cpu_group,
                        src=tp_group.ranks[0],
                        use_fast_ipc=use_fast_ipc,
                    )
        return recv_reqs

    def unwrap_pickle_wrapper(self, recv_reqs: Optional[List]) -> None:
        if not recv_reqs:
            return

        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                req.unwrap_pickle_fields()
            elif isinstance(
                req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
            ):
                for sub_req in req:
                    sub_req.unwrap_pickle_fields()

    def _apply_mm_receiver(self, recv_reqs: List) -> List:
        # Process MM requests under EPD-disaggregation mode
        if (
            get_parallel().pp_rank == 0
            and get_disagg().language_only
            and get_disagg().encoder_transfer_backend
            in ["zmq_to_scheduler", "mooncake"]
        ):
            recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
            for req, error_msg, error_code in abort_reqs:
                if error_code is None:
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                elif isinstance(error_code, HTTPStatus):
                    status_code = error_code
                else:
                    status_code = HTTPStatus(int(error_code))
                prepare_abort(req, error_msg, status_code=status_code)
                self.stream_output([req], req.return_logprob)
                if self.fail_before_handoff is not None:
                    self.fail_before_handoff(req, req.finished_reason.message)
        return recv_reqs

    def _finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Materialize SHM features or mark the request failed on every rank."""
        if not recv_reqs or not self.model_config.is_multimodal:
            return

        tokenized_reqs = []
        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                tokenized_reqs.append(req)
            elif isinstance(
                req,
                (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
            ):
                tokenized_reqs.extend(req.batch)
        if not tokenized_reqs or not has_shm_features(tokenized_reqs):
            return

        # 1. wait until every rank has opened the shared feature segments
        parallel = get_parallel()
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                barrier(group=parallel.attn_tp_group.cpu_group)
            if parallel.attn_cp_size > 1:
                barrier(group=parallel.attn_cp_group.cpu_group)
        elif parallel.tp_size > 1:
            barrier(group=parallel.tp_group.cpu_group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            if not has_shm_features([req]):
                continue
            try:
                unwrap_shm_features(req)
            except Exception:
                logger.exception(
                    "Failed to materialize shared-memory multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = 1

        # 3. all ranks reject the same requests before entering model collectives
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_tp_group.cpu_group
                )
            if parallel.attn_cp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_cp_group.cpu_group
                )
        elif parallel.tp_size > 1:
            all_reduce(failed, op=ReduceOp.MAX, group=parallel.tp_group.cpu_group)

        error = MMInputsProcessError(
            "Failed to materialize shared-memory multimodal features on a scheduler rank."
        )
        for index, req in enumerate(tokenized_reqs):
            if failed[index].item():
                discard_shm_features(req)
                req.mm_inputs = error

    def _split_work_and_control_reqs(self, recv_reqs: List):
        work_reqs = [
            req
            for req in recv_reqs
            if isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                ),
            )
        ]
        control_reqs = [
            req
            for req in recv_reqs
            if not isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                ),
            )
        ]
        return work_reqs, control_reqs
