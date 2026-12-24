"""Wave 16 Phase 1 P-side ingest helpers (dead input_text strip, W16D router zero-copy, compact int32).

All behavior is gated behind a single strict fail-fast switch:
``SGLANG_OPT_H200_P_INGEST_PHASE1`` (default False). Callers validate and freeze
this boolean once at process/worker startup so hot paths perform zero env reads.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import pickle
import re
import struct
import sys
from array import array
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import msgspec
except ImportError:  # pragma: no cover - installed in serving image
    msgspec = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - installed in serving image
    np = None

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct as _io_struct
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)

# 2-frame ZMQ envelope tag for MultiTokenizerRouter zero-copy passthrough.
W16_ROUTER_PASSTHROUGH_TAG: bytes = b"W16P"

# Unforgeable data-only wire format (W16D v1) used on the W16P fast path.
# MultiTokenizerRouter validates only the 16-byte header in O(1) (zero-copy,
# zero pickle/msgpack/input_ids decode), while SchedulerRequestReceiver decodes
# W16D frames strictly through the data-only schema (never bare pickle.loads)
# so only TokenizedGenerateReqInput / BatchTokenizedGenerateReqInput with
# schema-valid field types and invariants can ever be reconstructed.
W16D_MAGIC: bytes = b"W16D\x01"
W16D_HEADER_SIZE: int = 16
_W16D_HEADER_STRUCT = struct.Struct("<5sBBBII")
_W16D_KIND_SINGLE: int = 1
_W16D_KIND_BATCH: int = 2
_W16D_MAX_BATCH_ITEMS: int = 65536
_W16D_MAX_DEPTH: int = 16
_W16D_MAX_CONTAINER_LEN: int = 1 << 20
_W16D_MAX_BIGINT_BYTES: int = 128
_W16_MAX_DIAG_TEXT_LEN: int = 128
_W16_MAX_FIELD_NAME_LOG_LEN: int = 32

_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_I64 = struct.Struct("<q")
_F64 = struct.Struct("<d")

_VAL_NONE: int = 0x00
_VAL_FALSE: int = 0x01
_VAL_TRUE: int = 0x02
_VAL_INT64: int = 0x03
_VAL_BIGINT: int = 0x04
_VAL_FLOAT: int = 0x05
_VAL_STR: int = 0x06
_VAL_BYTES: int = 0x07
_VAL_LIST: int = 0x08
_VAL_TUPLE: int = 0x09
_VAL_SET: int = 0x0A
_VAL_DICT: int = 0x0B
_VAL_INPUT_IDS: int = 0x0C
_VAL_SAMPLING_PARAMS: int = 0x0D
_VAL_TIME_STATS: int = 0x0E

_IDS_ARRAY_Q_I32LE: int = 1
_IDS_ARRAY_Q_I64LE: int = 2
_IDS_LIST_I32LE: int = 3
_IDS_LIST_I64LE: int = 4

_STATS_API_SERVER: int = 1
_STATS_DP_CONTROLLER: int = 2

_W16D_API_STATS_TIME_KEYS = frozenset(
    {
        "diff_realtime_monotonic",
        "created_time",
        "finished_time",
        "first_token_time",
        "last_time",
        "tokenize_finish_time",
        "api_server_dispatch_time",
        "api_server_dispatch_finish_time",
        "response_sent_to_client_time",
    }
)
_W16D_DPC_STATS_TIME_KEYS = frozenset(
    {
        "diff_realtime_monotonic",
        "created_time",
        "api_server_dispatch_time",
        "dpc_dispatch_time",
        "dpc_dispatch_finish_time",
    }
)
_W16D_TIME_STATS_TIME_KEYS = _W16D_API_STATS_TIME_KEYS | _W16D_DPC_STATS_TIME_KEYS
_W16D_TIME_STATS_REQUIRED_KEYS = frozenset(
    {
        "disagg_mode",
        "enable_metrics",
        "trace_ctx",
        "diff_realtime_monotonic",
    }
)
_W16D_TIME_STATS_ALLOWED_KEYS = (
    _W16D_TIME_STATS_TIME_KEYS | _W16D_TIME_STATS_REQUIRED_KEYS
)
_W16D_TIME_STATS_ALLOWED_BY_KIND = {
    _STATS_API_SERVER: _W16D_API_STATS_TIME_KEYS | _W16D_TIME_STATS_REQUIRED_KEYS,
    _STATS_DP_CONTROLLER: _W16D_DPC_STATS_TIME_KEYS | _W16D_TIME_STATS_REQUIRED_KEYS,
}
_W16D_DISAGG_MODES = frozenset({"null", "prefill", "decode"})
_W16D_SAMPLING_LOGPROBS_MODES = frozenset({"selected", "support"})
_W16_VALID_PAUSE_MODES = frozenset({"abort", "retract", "in_place"})

# Sampling limits matching sglang/srt/sampling/sampling_params.py
_W16_SAMPLING_EPS: float = 1e-6
_W16_MAX_STOP_COUNT: int = 32
_W16_MAX_STOP_REGEX_COUNT: int = 32
_W16_MAX_STOP_REGEX_LEN: int = 256
_W16_REASONING_END_KEY: str = "__sglang_reasoning_end_token_ids"
_W16_MAX_REASONING_END_IDS: int = 32

_W16_COMPACT_IPC_MIN_LEN: int = 4096
_W16_TOKEN_ID_MIN: int = 0
_W16_INT32_MAX: int = (1 << 31) - 1
_W16_INT64_MIN: int = -(1 << 63)
_W16_INT64_MAX: int = (1 << 63) - 1
_W16_INT_TYPE_SET = {int}
_W16_IMMUTABLE_DEFAULT_TYPES = (type(None), bool, int, float, str, bytes)
_W16_JSON_SCALAR_TYPES = (type(None), bool, int, float, str)
_W16_PRIMITIVE_TYPES = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    bytearray,
    list,
    tuple,
    set,
    dict,
)

_SCHEMA_CACHE: Dict[type, Tuple[Tuple[str, ...], frozenset[str], Dict[str, Any]]] = {}


class _W16DUnsupportedValue(Exception):
    """Internal signal that a request contains non-data fields and should use 1-frame IPC."""


def parse_w16_p_ingest_phase1_enabled(
    override: Optional[bool] = None, *, raw_env: Optional[str] = None
) -> bool:
    """Resolve and strictly validate SGLANG_OPT_H200_P_INGEST_PHASE1 (default False)."""
    if override is not None:
        if type(override) is not bool:
            raise ValueError(
                f"ingest_phase1 must be a bool or None, got {override!r}"
            )
        return override
    raw = (
        raw_env
        if raw_env is not None
        else os.environ.get("SGLANG_OPT_H200_P_INGEST_PHASE1")
    )
    if raw is not None:
        return bool(envs.SGLANG_OPT_H200_P_INGEST_PHASE1.parse(raw))
    return bool(envs.SGLANG_OPT_H200_P_INGEST_PHASE1.get())


def can_use_w16d_router_passthrough(
    *,
    enabled: bool,
    num_dp_ranks: int,
    ep_join_mode: Optional[str],
) -> bool:
    """True iff W16D 2-frame router passthrough targets SchedulerRequestReceiver directly.

    Matches Engine._launch_scheduler_processes: when ``num_dp_ranks > 1`` or
    ``ep_join_mode == "scale"``, a DataParallelController owns
    ``scheduler_input_ipc_name`` and expects ordinary 1-frame IPC.
    """
    return bool(enabled) and num_dp_ranks <= 1 and ep_join_mode != "scale"


def get_w16_static_dp_rank_limit(
    *,
    num_dp_ranks: Any,
    ep_join_mode: Optional[str] = None,
    elastic_ep_backend: Any = None,
) -> Optional[int]:
    """Return the fixed local DP rank upper bound when DP membership is static.

    Returns ``None`` when elastic DP membership may change at runtime
    (``ep_join_mode == "scale"`` or ``elastic_ep_backend is not None``), in
    which case DataParallelController validates destinations against its live
    active slots.
    """
    if ep_join_mode == "scale" or elastic_ep_backend is not None:
        return None
    if type(num_dp_ranks) is int and num_dp_ranks > 0:
        return num_dp_ranks
    return None


def _is_valid_vocab_size(vocab_size: Any) -> bool:
    """Require an exact positive integer vocab_size (rejects None, 0, <0, bool)."""
    return type(vocab_size) is int and vocab_size > 0


def _is_health_check_req(req: Any) -> bool:
    rid = getattr(req, "rid", None)
    return isinstance(rid, str) and rid.startswith(HEALTH_CHECK_RID_PREFIX)


def should_log_w16_malformed(drop_count: int) -> bool:
    """Rate-limit malformed-frame diagnostics (first 16, powers of 2, every 1000)."""
    return (
        drop_count <= 16
        or (drop_count > 0 and (drop_count & (drop_count - 1)) == 0)
        or drop_count % 1000 == 0
    )


def _as_readonly_memoryview(raw: Any) -> memoryview:
    if isinstance(raw, memoryview):
        mv = raw
    elif isinstance(raw, (bytes, bytearray)):
        mv = memoryview(raw)
    elif hasattr(raw, "buffer") and isinstance(raw.buffer, memoryview):
        mv = raw.buffer
    elif hasattr(raw, "bytes"):
        mv = memoryview(raw.bytes)
    else:
        mv = memoryview(raw)
    return mv.cast("B") if mv.format != "B" or mv.ndim != 1 else mv


def is_w16_reserved_tag_frame(raw: Any) -> bool:
    """Return True iff raw is the exact bare reserved W16P tag (O(1), zero-copy)."""
    try:
        mv = _as_readonly_memoryview(raw)
    except TypeError:
        return False
    return (
        len(mv) == len(W16_ROUTER_PASSTHROUGH_TAG)
        and mv == W16_ROUTER_PASSTHROUGH_TAG
    )


def format_w16_frame_preview(frame: Any, max_bytes: int = 16) -> bytes:
    """Return a bounded byte preview of a ZMQ frame for safe diagnostic logging."""
    try:
        mv = _as_readonly_memoryview(frame)
    except TypeError:
        return b""
    return mv[:max_bytes].tobytes()


def format_w16_bounded_error(
    exc: BaseException, max_len: int = _W16_MAX_DIAG_TEXT_LEN
) -> str:
    """Format exception class + message strictly bounded to <= max_len characters."""
    name = type(exc).__name__
    msg = str(exc).replace("\n", " ").replace("\r", " ")
    text = f"{name}: {msg}" if msg else name
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


def _bounded_field_label(name: str) -> str:
    if len(name) <= _W16_MAX_FIELD_NAME_LOG_LEN:
        return repr(name)
    return f"{name[:_W16_MAX_FIELD_NAME_LOG_LEN]!r}...(len={len(name)})"


def _v_routed_dp_rank(
    rank: Any,
    *,
    max_dp_ranks: Optional[int] = None,
    workers: Any = None,
    active_workers: Any = None,
) -> bool:
    """Validate a local ``routed_dp_rank`` against static bounds and/or live DP slots.

    Never applied to remote ``disagg_prefill_dp_rank`` hints.
    """
    if rank is None:
        return True
    if not _v_nonneg_int(rank):
        return False
    if (
        max_dp_ranks is not None
        and type(max_dp_ranks) is int
        and max_dp_ranks > 0
        and rank >= max_dp_ranks
    ):
        return False
    if workers is not None:
        if rank >= len(workers) or workers[rank] is None:
            return False
    if active_workers is not None and rank not in active_workers:
        return False
    return True


def is_valid_w16_ipc_obj(
    recv_obj: Any,
    *,
    max_dp_ranks: Optional[int] = None,
    workers: Any = None,
    active_workers: Any = None,
) -> bool:
    """Validate common inherited BaseReq/BaseBatchReq, control & DP-routing fields.

    Enforced at MultiTokenizerRouter (before registration, pause/continue
    broadcast, or forwarding), DataParallelController (before dispatching any
    single or batch item), and SchedulerRequestReceiver (before TP broadcast
    or dispatch).
    """
    if type(recv_obj) in _W16_PRIMITIVE_TYPES:
        return False
    rid = getattr(recv_obj, "rid", None)
    if rid is not None and type(rid) is not str:
        return False
    http_worker_ipc = getattr(recv_obj, "http_worker_ipc", None)
    if http_worker_ipc is not None and not (
        type(http_worker_ipc) is str and len(http_worker_ipc) > 0
    ):
        return False
    rids = getattr(recv_obj, "rids", None)
    if rids is not None and not (
        type(rids) is list and all(type(x) is str for x in rids)
    ):
        return False
    http_worker_ipcs = getattr(recv_obj, "http_worker_ipcs", None)
    if http_worker_ipcs is not None and not (
        type(http_worker_ipcs) is list
        and all(x is None or (type(x) is str and len(x) > 0) for x in http_worker_ipcs)
    ):
        return False
    routed_dp_rank = getattr(recv_obj, "routed_dp_rank", None)
    if not _v_routed_dp_rank(
        routed_dp_rank,
        max_dp_ranks=max_dp_ranks,
        workers=workers,
        active_workers=active_workers,
    ):
        return False
    # disagg_prefill_dp_rank is a remote prefill hint: validate non-negative int64
    # only, never clamp against local DP size or local active slots.
    disagg_prefill_dp_rank = getattr(recv_obj, "disagg_prefill_dp_rank", None)
    if disagg_prefill_dp_rank is not None and not _v_nonneg_int(disagg_prefill_dp_rank):
        return False

    reg_cls = getattr(_io_struct, "TokenizerWorkerRegistrationReq", None)
    if isinstance(reg_cls, type) and isinstance(recv_obj, reg_cls):
        ipc_name = getattr(recv_obj, "worker_ipc_name", None)
        return type(ipc_name) is str and len(ipc_name) > 0
    if hasattr(recv_obj, "worker_ipc_name"):
        ipc_name = getattr(recv_obj, "worker_ipc_name", None)
        if not (type(ipc_name) is str and len(ipc_name) > 0):
            return False

    pause_cls = getattr(_io_struct, "PauseGenerationReqInput", None)
    if isinstance(pause_cls, type) and isinstance(recv_obj, pause_cls):
        mode = getattr(recv_obj, "mode", None)
        return type(mode) is str and mode in _W16_VALID_PAUSE_MODES

    cont_cls = getattr(_io_struct, "ContinueGenerationReqInput", None)
    if isinstance(cont_cls, type) and isinstance(recv_obj, cont_cls):
        torch_empty_cache = getattr(recv_obj, "torch_empty_cache", True)
        return type(torch_empty_cache) is bool

    abort_cls = getattr(_io_struct, "AbortReq", None)
    if isinstance(abort_cls, type) and isinstance(recv_obj, abort_cls):
        abort_all = getattr(recv_obj, "abort_all", False)
        if type(abort_all) is not bool:
            return False
        if not abort_all and not (type(rid) is str and len(rid) > 0):
            return False
        return True

    batch_gen_cls = getattr(_io_struct, "BatchTokenizedGenerateReqInput", None)
    batch_emb_cls = getattr(_io_struct, "BatchTokenizedEmbeddingReqInput", None)
    single_gen_cls = getattr(_io_struct, "TokenizedGenerateReqInput", None)
    single_emb_cls = getattr(_io_struct, "TokenizedEmbeddingReqInput", None)
    expected_sub_cls: Optional[type] = None
    if isinstance(batch_gen_cls, type) and isinstance(recv_obj, batch_gen_cls):
        expected_sub_cls = single_gen_cls if isinstance(single_gen_cls, type) else None
    elif isinstance(batch_emb_cls, type) and isinstance(recv_obj, batch_emb_cls):
        expected_sub_cls = single_emb_cls if isinstance(single_emb_cls, type) else None
    if expected_sub_cls is not None:
        batch = getattr(recv_obj, "batch", None)
        if type(batch) is not list:
            return False
        if rids is not None and len(rids) != len(batch):
            return False
        if http_worker_ipcs is not None and len(http_worker_ipcs) != len(batch):
            return False
        for sub in batch:
            if not isinstance(sub, expected_sub_cls):
                return False
            sub_rid = getattr(sub, "rid", None)
            if sub_rid is not None and type(sub_rid) is not str:
                return False
            sub_ipc = getattr(sub, "http_worker_ipc", None)
            if sub_ipc is not None and not (type(sub_ipc) is str and len(sub_ipc) > 0):
                return False
            sub_dp = getattr(sub, "routed_dp_rank", None)
            if not _v_routed_dp_rank(
                sub_dp,
                max_dp_ranks=max_dp_ranks,
                workers=workers,
                active_workers=active_workers,
            ):
                return False
            sub_pdp = getattr(sub, "disagg_prefill_dp_rank", None)
            if sub_pdp is not None and not _v_nonneg_int(sub_pdp):
                return False
    return True


def is_valid_w16_router_control_msg(
    recv_obj: Any, *, max_dp_ranks: Optional[int] = None
) -> bool:
    """Backward-compatible alias delegating to ``is_valid_w16_ipc_obj``."""
    return is_valid_w16_ipc_obj(recv_obj, max_dp_ranks=max_dp_ranks)


def can_strip_w16_tokenized_input_text(
    *,
    enabled: bool,
    obj: Any,
    tokenized_generate_req_type: type,
    disaggregation_mode: Optional[str],
    disagg_language_only: bool,
    disagg_encoder_urls: Any,
    is_multimodal: bool,
    is_audio_model: bool,
    input_ids_arr: Optional[array],
    input_embeds: Any,
    mm_inputs: Any,
    sampling_params: Any,
    session_params: Any,
    log_requests: bool,
    dump_requests_folder: str,
    crash_dump_folder: Optional[str],
    enable_trace: bool,
) -> bool:
    """Return True iff TokenizedGenerateReqInput.input_text has zero downstream consumers.

    Conservative fail-closed predicate: only strips when running PD prefill pure-text
    generation with no multimodal/EPD, grammar/structured output, custom logit processor,
    logprobs/text-logprobs, logging/dump/trace, session, LoRA, or health-check consumers.
    """
    if not enabled:
        return False
    if not isinstance(obj, GenerateReqInput):
        return False
    if tokenized_generate_req_type is not TokenizedGenerateReqInput:
        return False
    if disaggregation_mode != "prefill":
        return False
    if _is_health_check_req(obj):
        return False
    # Exclude EPD (--language-only) where encoder/receiver.py reads recv_req.input_text,
    # and any multimodal or audio model configuration.
    if (
        disagg_language_only
        or bool(disagg_encoder_urls)
        or is_multimodal
        or is_audio_model
    ):
        return False
    # Require pure pre-tokenized token IDs with zero multimodal/embedding payloads.
    if (
        input_ids_arr is None
        or mm_inputs is not None
        or input_embeds is not None
        or obj.positional_embed_overrides is not None
        or obj.contains_mm_input()
        or obj.image_data is not None
        or obj.audio_data is not None
        or obj.video_data is not None
        or bool(obj.need_wait_for_mm_inputs)
        or obj.encoder_req_id is not None
        or bool(obj.encoder_urls)
    ):
        return False
    # Exclude custom logit processors and grammar/structured output constraints.
    if (
        obj.custom_logit_processor is not None
        or sampling_params.json_schema is not None
        or sampling_params.regex is not None
        or sampling_params.ebnf is not None
        or sampling_params.structural_tag is not None
    ):
        return False
    # Exclude logprobs, logging/dumping/tracing, sessions, and LoRA requests.
    if (
        bool(obj.return_logprob)
        or bool(obj.return_text_in_logprobs)
        or bool(log_requests)
        or bool(dump_requests_folder)
        or bool(crash_dump_folder)
        or bool(enable_trace)
        or session_params is not None
        or obj.session_id is not None
        or obj.lora_id is not None
        or obj.lora_path is not None
    ):
        return False
    return True


def is_w16_router_passthrough_req(obj: Any) -> bool:
    """True only for ordinary tokenized generate requests safe for router zero-copy.

    Strictly excludes all control messages (registration, pause/continue, abort,
    flush_cache, update_weights, get_load, health-check, sessions, shutdown) and
    embedding requests so MultiTokenizerRouter always parses control traffic normally.
    """
    obj_type = type(obj)
    if obj_type is _io_struct.TokenizedGenerateReqInput:
        return not _is_health_check_req(obj)
    if obj_type is _io_struct.BatchTokenizedGenerateReqInput:
        batch = obj.batch
        return bool(batch) and all(
            type(sub) is _io_struct.TokenizedGenerateReqInput
            and not _is_health_check_req(sub)
            for sub in batch
        )
    return False


def reconstruct_w16_compact_input_ids(
    kind: str, raw_bytes: Union[bytes, memoryview]
) -> Union[array, List[int]]:
    """Unpickle/W16D hook restoring compact little-endian int32 wire bytes to exact native type."""
    if len(raw_bytes) % 4 != 0:
        raise ValueError(
            f"Corrupt compact input_ids payload ({kind}): "
            f"byte length {len(raw_bytes)} is not a multiple of 4"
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
        raise RuntimeError(
            "Cannot decode list_i32le without 4-byte array('i') or numpy"
        )
    raise ValueError(f"Unknown compact input_ids wire kind: {kind!r}")


class _W16CompactInputIds:
    """Transient wire-only int32 wrapper for lossless tokenizer -> scheduler IPC.

    ``__reduce__`` guarantees TP0 ``pickle.loads`` restores the exact native
    ``array('q')`` or ``list[int]`` with zero wrapper leakage into scheduler state.
    """

    __slots__ = ("kind", "data")

    def __init__(self, kind: str, data: bytes) -> None:
        self.kind = kind
        self.data = data

    def __reduce__(self):
        return (reconstruct_w16_compact_input_ids, (self.kind, self.data))


def try_w16_compact_input_ids(ids: Any) -> Optional[_W16CompactInputIds]:
    """Pack eligible long non-negative int32 input_ids (0 <= tok <= 0x7FFFFFFF).

    Negative token IDs (e.g. -1, -2147483648) and values > 0x7FFFFFFF strictly
    fall back (return None) without mutating the input or raising OverflowError.
    """
    if (
        type(ids) is array
        and ids.typecode == "q"
        and len(ids) >= _W16_COMPACT_IPC_MIN_LEN
    ):
        if np is not None and ids.itemsize == 8:
            view = np.frombuffer(ids, dtype=np.int64)
            if (
                int(view.min()) >= _W16_TOKEN_ID_MIN
                and int(view.max()) <= _W16_INT32_MAX
            ):
                return _W16CompactInputIds(
                    "array_q_i32le",
                    view.astype("<i4", copy=False).tobytes(),
                )
            return None
        if min(ids) < _W16_TOKEN_ID_MIN or max(ids) > _W16_INT32_MAX:
            return None
        try:
            arr_i = array("i", ids)
        except (TypeError, OverflowError):
            return None
        if arr_i.itemsize == 4:
            if sys.byteorder != "little":
                arr_i.byteswap()
            return _W16CompactInputIds("array_q_i32le", arr_i.tobytes())
        return None
    if type(ids) is list and len(ids) >= _W16_COMPACT_IPC_MIN_LEN:
        if set(map(type, ids)) != _W16_INT_TYPE_SET:
            return None
        if min(ids) < _W16_TOKEN_ID_MIN or max(ids) > _W16_INT32_MAX:
            return None
        try:
            arr_i = array("i", ids)
        except (TypeError, OverflowError):
            return None
        if arr_i.itemsize == 4:
            if sys.byteorder != "little":
                arr_i.byteswap()
            return _W16CompactInputIds("list_i32le", arr_i.tobytes())
        if np is not None:
            arr_np = np.asarray(ids, dtype=np.int64)
            if (
                int(arr_np.min()) >= _W16_TOKEN_ID_MIN
                and int(arr_np.max()) <= _W16_INT32_MAX
            ):
                return _W16CompactInputIds("list_i32le", arr_np.astype("<i4").tobytes())
    return None


def _shallow_copy_with_field(obj: Any, field: str, value: Any) -> Any:
    if msgspec is not None and isinstance(obj, msgspec.Struct):
        return msgspec.structs.replace(obj, **{field: value})
    cloned = copy.copy(obj)
    setattr(cloned, field, value)
    return cloned


def prepare_w16_wire_req(obj: Any) -> Any:
    """Return a wire-ready shallow copy with compact int32 input_ids on pickle IPC.

    Never mutates caller-owned objects. Leaves msgpack wire mode completely unchanged.
    """
    if not _io_struct._USE_PICKLE_IPC:
        return obj
    obj_type = type(obj)
    if obj_type is _io_struct.TokenizedGenerateReqInput:
        compact = try_w16_compact_input_ids(obj.input_ids)
        if compact is not None:
            return _shallow_copy_with_field(obj, "input_ids", compact)
        return obj
    if obj_type is _io_struct.BatchTokenizedGenerateReqInput:
        sub_batch = obj.batch
        packed_sub: Optional[List[Any]] = None
        for idx, sub_req in enumerate(sub_batch):
            if type(sub_req) is _io_struct.TokenizedGenerateReqInput:
                compact = try_w16_compact_input_ids(sub_req.input_ids)
                if compact is not None:
                    if packed_sub is None:
                        packed_sub = list(sub_batch)
                    packed_sub[idx] = _shallow_copy_with_field(
                        sub_req, "input_ids", compact
                    )
        if packed_sub is not None:
            return _shallow_copy_with_field(obj, "batch", packed_sub)
    return obj


# ---------------------------------------------------------------------------
# W16D v1: Strict Data-Only Binary Wire Contract & Per-Field Type Validators
# ---------------------------------------------------------------------------


def _v_none_only(v: Any) -> bool:
    return v is None


def _v_true_only(v: Any) -> bool:
    return v is True


def _v_bool(v: Any) -> bool:
    return type(v) is bool


def _v_opt_bool(v: Any) -> bool:
    return v is None or type(v) is bool


def _v_int(v: Any) -> bool:
    return type(v) is int and _W16_INT64_MIN <= v <= _W16_INT64_MAX


def _v_nonneg_int(v: Any) -> bool:
    return type(v) is int and 0 <= v <= _W16_INT64_MAX


def _v_nonneg_int32(v: Any) -> bool:
    return type(v) is int and 0 <= v <= _W16_INT32_MAX


def _v_pos_int(v: Any) -> bool:
    return type(v) is int and 1 <= v <= _W16_INT64_MAX


def _v_pos_int32(v: Any) -> bool:
    return type(v) is int and 1 <= v <= _W16_INT32_MAX


def _v_logprob_start_len(v: Any) -> bool:
    return type(v) is int and -1 <= v <= _W16_INT64_MAX


def _v_opt_int(v: Any) -> bool:
    return v is None or _v_int(v)


def _v_opt_nonneg_int(v: Any) -> bool:
    return v is None or _v_nonneg_int(v)


def _v_opt_pos_int(v: Any) -> bool:
    return v is None or _v_pos_int(v)


def _v_opt_pos_int32(v: Any) -> bool:
    return v is None or _v_pos_int32(v)


def _v_opt_port(v: Any) -> bool:
    return v is None or (type(v) is int and 0 <= v <= 65535)


def _v_finite_number(v: Any) -> bool:
    """Validate finite float or int64 without float coercion OverflowError."""
    vt = type(v)
    if vt is float:
        return math.isfinite(v)
    if vt is int:
        return _W16_INT64_MIN <= v <= _W16_INT64_MAX
    return False


def _v_temperature(v: Any) -> bool:
    return _v_finite_number(v) and v >= _W16_SAMPLING_EPS


def _v_top_p(v: Any) -> bool:
    return _v_finite_number(v) and 0.0 < v <= 1.0


def _v_min_p(v: Any) -> bool:
    return _v_finite_number(v) and 0.0 <= v <= 1.0


def _v_penalty_signed_2(v: Any) -> bool:
    return _v_finite_number(v) and -2.0 <= v <= 2.0


def _v_repetition_penalty(v: Any) -> bool:
    return _v_finite_number(v) and 0.0 < v <= 2.0


def _v_nonempty_str(v: Any) -> bool:
    return type(v) is str and len(v) > 0


def _v_opt_str(v: Any) -> bool:
    return v is None or type(v) is str


def _v_opt_nonempty_str(v: Any) -> bool:
    return v is None or (type(v) is str and len(v) > 0)


def _v_list_str(v: Any) -> bool:
    return type(v) is list and all(type(x) is str for x in v)


def _v_opt_list_str(v: Any) -> bool:
    return v is None or (type(v) is list and all(type(x) is str for x in v))


def _v_opt_list_nonempty_str(v: Any) -> bool:
    return v is None or (
        type(v) is list and all(type(x) is str and len(x) > 0 for x in v)
    )


def _v_opt_list_opt_nonempty_str(v: Any) -> bool:
    return v is None or (
        type(v) is list
        and all(x is None or (type(x) is str and len(x) > 0) for x in v)
    )


def _v_opt_list_int(v: Any) -> bool:
    return v is None or (type(v) is list and all(_v_int(x) for x in v))


def _v_opt_list_nonneg_int(v: Any) -> bool:
    return v is None or (type(v) is list and all(_v_nonneg_int(x) for x in v))


def _v_opt_set_nonneg_int(v: Any) -> bool:
    return v is None or (
        type(v) is set
        and all(type(x) is int and 0 <= x <= _W16_INT32_MAX for x in v)
    )


def _v_input_text(v: Any) -> bool:
    if v is None or type(v) is str:
        return True
    if type(v) is not list:
        return False
    for item in v:
        if type(item) is str:
            continue
        if type(item) is list and all(type(sub) is str for sub in item):
            continue
        return False
    return True


def _v_input_ids(v: Any) -> bool:
    """W16D strictly requires non-null, non-empty native int64-range input_ids."""
    if type(v) is array and v.typecode == "q" and v.itemsize == 8:
        return len(v) > 0
    if type(v) is list and len(v) > 0:
        if set(map(type, v)) != _W16_INT_TYPE_SET:
            return False
        return min(v) >= _W16_INT64_MIN and max(v) <= _W16_INT64_MAX
    return False


def _v_return_hidden_states(v: Any) -> bool:
    return type(v) is bool or (type(v) is str and v == "last")


def _v_sampling_logprobs_mode(v: Any) -> bool:
    return type(v) is str and v in _W16D_SAMPLING_LOGPROBS_MODES


def _v_valid_logit_bias_dict(v: Any, vocab_size: Optional[int]) -> bool:
    if v is None:
        return True
    # Fail-closed when vocab_size context is unavailable for token-id bounds.
    if type(vocab_size) is not int or vocab_size <= 0:
        return False
    if type(v) is not dict:
        return False
    for k, val in v.items():
        if type(k) is not str or not k or len(k) > 10 or not (k.isascii() and k.isdigit()):
            return False
        tid = int(k)
        if not (0 <= tid < vocab_size):
            return False
        if not _v_finite_number(val):
            return False
    return True


def _v_json_scalar(v: Any) -> bool:
    vt = type(v)
    if vt not in _W16_JSON_SCALAR_TYPES:
        return False
    if vt is float:
        return math.isfinite(v)
    if vt is int:
        return _W16_INT64_MIN <= v <= _W16_INT64_MAX
    return True


def _v_opt_custom_params(v: Any, vocab_size: Optional[int] = None) -> bool:
    if v is None:
        return True
    if type(v) is not dict:
        return False
    for k, val in v.items():
        if type(k) is not str:
            return False
        if _v_json_scalar(val):
            continue
        if type(val) is list and all(_v_json_scalar(x) for x in val):
            continue
        if type(val) is dict and all(
            type(dk) is str and _v_json_scalar(dv) for dk, dv in val.items()
        ):
            continue
        return False
    if _W16_REASONING_END_KEY in v:
        if type(vocab_size) is not int or vocab_size <= 0:
            return False
        tids = v[_W16_REASONING_END_KEY]
        if (
            type(tids) is not list
            or not tids
            or len(tids) > _W16_MAX_REASONING_END_IDS
            or any(type(tid) is not int or not (0 <= tid < vocab_size) for tid in tids)
        ):
            return False
    return True


# Strict field validators for normalized SamplingParams on W16D.
# Any object-bearing field (e.g. watermark) or unrecognized field is restricted to None.
_W16D_SAMPLING_PARAM_VALIDATORS: Dict[str, Callable[[Any], bool]] = {
    "max_new_tokens": _v_opt_nonneg_int,
    "stop": _v_none_only,
    "stop_token_ids": _v_opt_set_nonneg_int,
    "stop_regex": _v_none_only,
    "temperature": _v_temperature,
    "top_p": _v_top_p,
    "top_k": _v_pos_int32,
    "min_p": _v_min_p,
    "frequency_penalty": _v_penalty_signed_2,
    "presence_penalty": _v_penalty_signed_2,
    "repetition_penalty": _v_repetition_penalty,
    "min_new_tokens": _v_nonneg_int,
    "n": _v_pos_int,
    "beam_width": _v_opt_pos_int32,
    "json_schema": _v_opt_nonempty_str,
    "regex": _v_opt_nonempty_str,
    "ebnf": _v_opt_nonempty_str,
    "structural_tag": _v_opt_nonempty_str,
    "ignore_eos": _v_bool,
    "skip_special_tokens": _v_bool,
    "spaces_between_special_tokens": _v_bool,
    "no_stop_trim": _v_bool,
    "stream_interval": _v_opt_pos_int,
    "sampling_seed": _v_opt_int,
    "watermark": _v_none_only,
    "stop_strs": _v_list_str,
    "stop_regex_strs": _v_list_str,
    "stop_str_max_len": _v_nonneg_int,
    "stop_regex_max_len": _v_nonneg_int,
    "is_normalized": _v_true_only,
    "ebnf_full_assistant": _v_bool,
}

# Strict field validators for TokenizedGenerateReqInput on W16D.
# All object-bearing / serialized-callable fields (mm_inputs, positional_embed_overrides,
# session_params, kv_hints, num_items_assigned, input_embeds, custom_logit_processor)
# are strictly None-only on W16D (sender falls back to 1-frame; receiver rejects).
_W16D_TOKENIZED_REQ_FIELD_VALIDATORS: Dict[str, Callable[[Any], bool]] = {
    "rid": _v_nonempty_str,
    "http_worker_ipc": _v_opt_nonempty_str,
    "input_text": _v_input_text,
    "input_ids": _v_input_ids,
    "input_embeds": _v_none_only,
    "mm_inputs": _v_none_only,
    "token_type_ids": _v_opt_list_int,
    "return_logprob": _v_bool,
    "logprob_start_len": _v_logprob_start_len,
    "top_logprobs_num": _v_nonneg_int32,
    "token_ids_logprob": _v_opt_list_nonneg_int,
    "stream": _v_bool,
    "return_sampling_mask": _v_bool,
    "return_flat_raw_top_logprobs": _v_bool,
    "return_hidden_states": _v_return_hidden_states,
    "return_routed_experts": _v_bool,
    "routed_experts_start_len": _v_nonneg_int,
    "return_indexer_topk": _v_bool,
    "session_id": _v_opt_str,
    "session_params": _v_none_only,
    "lora_id": _v_opt_str,
    "lora_name": _v_opt_str,
    "custom_logit_processor": _v_none_only,
    "positional_embed_overrides": _v_none_only,
    "bootstrap_host": _v_opt_str,
    "bootstrap_port": _v_opt_port,
    "bootstrap_room": _v_opt_int,
    "bootstrap_pair_key": _v_opt_str,
    "decode_tp_size": _v_opt_pos_int,
    "routed_dp_rank": _v_opt_nonneg_int,
    "disagg_prefill_dp_rank": _v_opt_nonneg_int,
    "routing_key": _v_opt_str,
    "require_reasoning": _v_bool,
    "priority": _v_opt_int,
    "extra_key": _v_opt_str,
    "no_logs": _v_bool,
    "return_bytes": _v_bool,
    "return_entropy": _v_bool,
    "need_wait_for_mm_inputs": _v_opt_bool,
    "num_items_assigned": _v_none_only,
    "encoder_urls": _v_opt_list_str,
    "encoder_req_id": _v_opt_str,
    "multi_item_delimiter_indices": _v_opt_list_nonneg_int,
    "token_indices_to_pool": _v_opt_list_nonneg_int,
    "cache_salt": _v_opt_str,
    "kv_hints": _v_none_only,
    "pp_prefetch_ticketed": _v_bool,
    "sampling_logprobs_mode": _v_sampling_logprobs_mode,
}

_W16D_BATCH_EXTRA_VALIDATORS: Dict[str, Callable[[Any], bool]] = {
    "rids": _v_opt_list_nonempty_str,
    "http_worker_ipcs": _v_opt_list_opt_nonempty_str,
}


def _validate_tokenized_req_field(
    name: str, val: Any, *, vocab_size: Optional[int] = None
) -> bool:
    if name in ("sampling_params", "time_stats"):
        return True
    validator = _W16D_TOKENIZED_REQ_FIELD_VALIDATORS.get(name, _v_none_only)
    if not validator(val):
        return False
    if name == "token_ids_logprob" and val is not None:
        if type(vocab_size) is not int or vocab_size <= 0:
            return False
        if any(tid >= vocab_size for tid in val):
            return False
    return True


def _validate_sampling_param_field(
    name: str, val: Any, *, vocab_size: Optional[int] = None
) -> bool:
    if name == "logit_bias":
        return _v_valid_logit_bias_dict(val, vocab_size)
    if name == "custom_params":
        return _v_opt_custom_params(val, vocab_size=vocab_size)
    validator = _W16D_SAMPLING_PARAM_VALIDATORS.get(name, _v_none_only)
    if not validator(val):
        return False
    if name == "stop_token_ids" and val is not None:
        if not _is_valid_vocab_size(vocab_size):
            return False
        if any(tid >= vocab_size for tid in val):
            return False
    return True


def _validate_sampling_params_invariants(
    sp: Any, *, vocab_size: Optional[int] = None
) -> bool:
    """Enforce cross-field normalized SamplingParams invariants matching verify()/normalize()."""
    if not _is_valid_vocab_size(vocab_size):
        return False
    min_new = getattr(sp, "min_new_tokens", 0)
    max_new = getattr(sp, "max_new_tokens", None)
    if max_new is not None and min_new > max_new:
        return False

    grammars = (
        getattr(sp, "json_schema", None),
        getattr(sp, "regex", None),
        getattr(sp, "ebnf", None),
        getattr(sp, "structural_tag", None),
    )
    if sum(x is not None for x in grammars) > 1:
        return False

    if hasattr(sp, "is_normalized"):
        if sp.is_normalized is not True:
            return False
        if (
            getattr(sp, "stop", None) is not None
            or getattr(sp, "stop_regex", None) is not None
        ):
            return False
        stop_strs = getattr(sp, "stop_strs", None)
        if type(stop_strs) is not list or len(stop_strs) > _W16_MAX_STOP_COUNT:
            return False
        stop_regex_strs = getattr(sp, "stop_regex_strs", None)
        if (
            type(stop_regex_strs) is not list
            or len(stop_regex_strs) > _W16_MAX_STOP_REGEX_COUNT
        ):
            return False
        for pat in stop_regex_strs:
            try:
                if len(pat.encode("utf-8")) > _W16_MAX_STOP_REGEX_LEN:
                    return False
                re.compile(pat)
            except (UnicodeEncodeError, re.error, OverflowError):
                return False

    verify_fn = getattr(sp, "verify", None)
    if callable(verify_fn):
        try:
            verify_fn(vocab_size)
        except (ValueError, TypeError):
            return False
    return True


def _validate_time_stats_state(
    state: Any, *, stats_kind: Optional[int] = None
) -> bool:
    """Strictly require the canonical inactive-trace, metrics-disabled state."""
    if type(state) is not dict:
        return False
    if not _W16D_TIME_STATS_REQUIRED_KEYS.issubset(state.keys()):
        return False
    allowed_keys = (
        _W16D_TIME_STATS_ALLOWED_BY_KIND.get(stats_kind, _W16D_TIME_STATS_ALLOWED_KEYS)
        if stats_kind is not None
        else _W16D_TIME_STATS_ALLOWED_KEYS
    )
    for k, v in state.items():
        if type(k) is not str or k not in allowed_keys:
            return False
        if k == "disagg_mode":
            if v is not None and not (type(v) is str and v in _W16D_DISAGG_MODES):
                return False
        elif k == "enable_metrics":
            if v is not False:
                return False
        elif k == "trace_ctx":
            if not (
                type(v) is dict
                and len(v) == 1
                and "tracing_enable" in v
                and v["tracing_enable"] is False
            ):
                return False
        elif k in _W16D_TIME_STATS_TIME_KEYS:
            if not _v_finite_number(v):
                return False
    return True


def _verify_reconstructed_time_stats(
    obj: Any, *, stats_kind: Optional[int] = None
) -> bool:
    """Verify reconstructed ReqTimeStats is metrics-safe, trace-safe, finite, and picklable."""
    if getattr(obj, "enable_metrics", None) is not False:
        return False
    trace_ctx = getattr(obj, "trace_ctx", None)
    if trace_ctx is None:
        return False
    if type(trace_ctx) is dict:
        if not (
            len(trace_ctx) == 1
            and "tracing_enable" in trace_ctx
            and trace_ctx["tracing_enable"] is False
        ):
            return False
    elif getattr(trace_ctx, "tracing_enable", None) is not False:
        return False
    for k in _W16D_TIME_STATS_TIME_KEYS:
        if hasattr(obj, k) and not _v_finite_number(getattr(obj, k)):
            return False
    try:
        re_state = obj.__getstate__()
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return _validate_time_stats_state(re_state, stats_kind=stats_kind)


def _get_struct_schema(
    cls: type,
) -> Tuple[Tuple[str, ...], frozenset[str], Dict[str, Any]]:
    cached = _SCHEMA_CACHE.get(cls)
    if cached is not None:
        return cached
    if msgspec is not None and isinstance(cls, type) and issubclass(cls, msgspec.Struct):
        names: List[str] = []
        defaults: Dict[str, Any] = {}
        for fi in msgspec.structs.fields(cls):
            names.append(fi.name)
            if fi.default is not msgspec.NODEFAULT:
                defaults[fi.name] = fi.default
    elif dataclasses.is_dataclass(cls):
        names = []
        defaults = {}
        for f in dataclasses.fields(cls):
            names.append(f.name)
            if f.default is not dataclasses.MISSING:
                defaults[f.name] = f.default
    else:
        raise TypeError(f"Unsupported struct class for W16D codec: {cls!r}")
    entry = (tuple(names), frozenset(names), defaults)
    if len(_SCHEMA_CACHE) < 16:
        _SCHEMA_CACHE[cls] = entry
    return entry


def _resolve_trusted_sampling_params_cls() -> Optional[type]:
    cls = getattr(_io_struct, "SamplingParams", None)
    if isinstance(cls, type):
        return cls
    mod = sys.modules.get("sglang.srt.sampling.sampling_params")
    if mod is not None:
        cls = getattr(mod, "SamplingParams", None)
        if isinstance(cls, type):
            return cls
    return None


def _resolve_trusted_time_stats_classes() -> Tuple[Optional[type], Optional[type]]:
    mod = sys.modules.get("sglang.srt.observability.req_time_stats")
    if mod is None:
        try:
            from sglang.srt.observability import req_time_stats as mod
        except ImportError:
            mod = None
    if mod is None:
        return (None, None)
    api_cls = getattr(mod, "APIServerReqTimeStats", None)
    dpc_cls = getattr(mod, "DPControllerReqTimeStats", None)
    return (
        api_cls if isinstance(api_cls, type) else None,
        dpc_cls if isinstance(dpc_cls, type) else None,
    )


def _matches_immutable_default(val: Any, default: Any) -> bool:
    vt = type(val)
    if vt is not type(default) or vt not in _W16_IMMUTABLE_DEFAULT_TYPES:
        return False
    if vt is float:
        if math.isnan(val) or math.isnan(default):
            return False
        return val == default and math.copysign(1.0, val) == math.copysign(1.0, default)
    return val == default


def _encode_str_bytes(out: bytearray, s: str) -> None:
    try:
        b = s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _W16DUnsupportedValue("non-UTF-8 string requires 1-frame fallback") from exc
    out.extend(_U32.pack(len(b)))
    out.extend(b)


def _encode_value(out: bytearray, val: Any, depth: int) -> None:
    if depth > _W16D_MAX_DEPTH:
        raise _W16DUnsupportedValue("depth exceeded")
    if val is None:
        out.append(_VAL_NONE)
        return
    vt = type(val)
    if vt is bool:
        out.append(_VAL_TRUE if val else _VAL_FALSE)
        return
    if vt is int:
        if _W16_INT64_MIN <= val <= _W16_INT64_MAX:
            out.append(_VAL_INT64)
            out.extend(_I64.pack(val))
        else:
            nbytes = (val.bit_length() + 8) // 8
            if nbytes > _W16D_MAX_BIGINT_BYTES:
                raise _W16DUnsupportedValue("bigint too large")
            raw_int = val.to_bytes(nbytes, "little", signed=True)
            out.append(_VAL_BIGINT)
            out.extend(_U32.pack(len(raw_int)))
            out.extend(raw_int)
        return
    if vt is float:
        out.append(_VAL_FLOAT)
        out.extend(_F64.pack(val))
        return
    if vt is str:
        out.append(_VAL_STR)
        _encode_str_bytes(out, val)
        return
    if vt is bytes:
        out.append(_VAL_BYTES)
        out.extend(_U32.pack(len(val)))
        out.extend(val)
        return
    if vt is list:
        if len(val) > _W16D_MAX_CONTAINER_LEN:
            raise _W16DUnsupportedValue("list too large")
        out.append(_VAL_LIST)
        out.extend(_U32.pack(len(val)))
        for item in val:
            _encode_value(out, item, depth + 1)
        return
    if vt is tuple:
        if len(val) > _W16D_MAX_CONTAINER_LEN:
            raise _W16DUnsupportedValue("tuple too large")
        out.append(_VAL_TUPLE)
        out.extend(_U32.pack(len(val)))
        for item in val:
            _encode_value(out, item, depth + 1)
        return
    if vt is set:
        if len(val) > _W16D_MAX_CONTAINER_LEN:
            raise _W16DUnsupportedValue("set too large")
        out.append(_VAL_SET)
        out.extend(_U32.pack(len(val)))
        for item in val:
            if type(item) not in _W16_IMMUTABLE_DEFAULT_TYPES:
                raise _W16DUnsupportedValue("non-scalar set item")
            _encode_value(out, item, depth + 1)
        return
    if vt is dict:
        if len(val) > _W16D_MAX_CONTAINER_LEN:
            raise _W16DUnsupportedValue("dict too large")
        out.append(_VAL_DICT)
        out.extend(_U32.pack(len(val)))
        for k, v in val.items():
            kt = type(k)
            if kt is not str and kt is not int:
                raise _W16DUnsupportedValue("unsupported dict key type")
            _encode_value(out, k, depth + 1)
            _encode_value(out, v, depth + 1)
        return
    raise _W16DUnsupportedValue(f"unsupported type: {vt!r}")


def _encode_input_ids_field(out: bytearray, ids: Any) -> None:
    if not _v_input_ids(ids):
        raise _W16DUnsupportedValue("W16D requires non-null non-empty int64 input_ids")
    compact = try_w16_compact_input_ids(ids)
    if compact is not None:
        subkind = (
            _IDS_ARRAY_Q_I32LE if compact.kind == "array_q_i32le" else _IDS_LIST_I32LE
        )
        out.append(_VAL_INPUT_IDS)
        out.append(subkind)
        out.extend(_U32.pack(len(compact.data)))
        out.extend(compact.data)
        return
    if type(ids) is array and ids.typecode == "q" and ids.itemsize == 8:
        if sys.byteorder == "little":
            raw = memoryview(ids).cast("B")
        else:
            tmp = array("q", ids)
            tmp.byteswap()
            raw = tmp.tobytes()
        out.append(_VAL_INPUT_IDS)
        out.append(_IDS_ARRAY_Q_I64LE)
        out.extend(_U32.pack(len(raw)))
        out.extend(raw)
        return
    if type(ids) is list:
        try:
            arr_q = array("q", ids)
        except (TypeError, OverflowError) as exc:
            raise _W16DUnsupportedValue("input_ids out of int64 range") from exc
        if arr_q.itemsize == 8:
            if sys.byteorder != "little":
                arr_q.byteswap()
            raw_q = memoryview(arr_q).cast("B")
            out.append(_VAL_INPUT_IDS)
            out.append(_IDS_LIST_I64LE)
            out.extend(_U32.pack(len(raw_q)))
            out.extend(raw_q)
            return
    raise _W16DUnsupportedValue(f"unsupported input_ids type: {type(ids)!r}")


def _encode_sampling_params_field(
    out: bytearray, sp: Any, *, vocab_size: Optional[int] = None
) -> None:
    if sp is None:
        raise _W16DUnsupportedValue("W16D requires non-null sampling_params")
    trusted_cls = _resolve_trusted_sampling_params_cls()
    if trusted_cls is None or type(sp) is not trusted_cls:
        raise _W16DUnsupportedValue(f"unsupported sampling_params type: {type(sp)!r}")
    field_names, _, defaults = _get_struct_schema(trusted_cls)
    encoded_fields: List[Tuple[str, Any]] = []
    for name in field_names:
        val = getattr(sp, name)
        if not _validate_sampling_param_field(name, val, vocab_size=vocab_size):
            raise _W16DUnsupportedValue(f"unsupported sampling_params field: {name}")
        if name in defaults and _matches_immutable_default(val, defaults[name]):
            continue
        encoded_fields.append((name, val))
    if not _validate_sampling_params_invariants(sp, vocab_size=vocab_size):
        raise _W16DUnsupportedValue("sampling_params failed invariant validation")
    out.append(_VAL_SAMPLING_PARAMS)
    out.extend(_U16.pack(len(encoded_fields)))
    for name, val in encoded_fields:
        _encode_str_bytes(out, name)
        _encode_value(out, val, 1)


def _encode_time_stats_field(out: bytearray, ts: Any) -> None:
    if ts is None:
        out.append(_VAL_NONE)
        return
    api_cls, dpc_cls = _resolve_trusted_time_stats_classes()
    ts_type = type(ts)
    if api_cls is not None and ts_type is api_cls:
        stats_kind = _STATS_API_SERVER
    elif dpc_cls is not None and ts_type is dpc_cls:
        stats_kind = _STATS_DP_CONTROLLER
    else:
        raise _W16DUnsupportedValue(f"unsupported time_stats type: {ts_type!r}")
    try:
        state = ts.__getstate__()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise _W16DUnsupportedValue("time_stats.__getstate__ failed") from exc
    if not _validate_time_stats_state(state, stats_kind=stats_kind):
        raise _W16DUnsupportedValue("unsupported time_stats state")
    out.append(_VAL_TIME_STATS)
    out.append(stats_kind)
    _encode_value(out, state, 1)


def _validate_single_req_cross_fields(req: Any) -> bool:
    ids_len = len(req.input_ids)
    ttids = getattr(req, "token_type_ids", None)
    if ttids is not None and len(ttids) != ids_len:
        return False
    delims = getattr(req, "multi_item_delimiter_indices", None)
    if delims is not None and any(idx >= ids_len for idx in delims):
        return False
    pool_idx = getattr(req, "token_indices_to_pool", None)
    if pool_idx is not None and any(idx >= ids_len for idx in pool_idx):
        return False
    if getattr(req, "return_logprob", False):
        lp_start = getattr(req, "logprob_start_len", -1)
        if lp_start != -1 and lp_start > ids_len:
            return False
    if getattr(req, "return_routed_experts", False):
        re_start = getattr(req, "routed_experts_start_len", 0)
        if re_start > ids_len:
            return False
    return True


def _encode_single_tokenized_req(
    out: bytearray, req: Any, *, vocab_size: Optional[int] = None
) -> None:
    req_cls = _io_struct.TokenizedGenerateReqInput
    if type(req) is not req_cls or _is_health_check_req(req):
        raise _W16DUnsupportedValue("ineligible single request")
    field_names, _, defaults = _get_struct_schema(req_cls)
    encoded_fields: List[Tuple[str, Any]] = []
    for name in field_names:
        val = getattr(req, name)
        if not _validate_tokenized_req_field(name, val, vocab_size=vocab_size):
            raise _W16DUnsupportedValue(f"unsupported request field value: {name}")
        if (
            name not in ("rid", "input_ids", "sampling_params", "time_stats")
            and name in defaults
            and _matches_immutable_default(val, defaults[name])
        ):
            continue
        encoded_fields.append((name, val))
    if not _validate_single_req_cross_fields(req):
        raise _W16DUnsupportedValue("request index field length/bounds mismatch")
    out.extend(_U16.pack(len(encoded_fields)))
    for name, val in encoded_fields:
        _encode_str_bytes(out, name)
        if name == "input_ids":
            _encode_input_ids_field(out, val)
        elif name == "sampling_params":
            _encode_sampling_params_field(out, val, vocab_size=vocab_size)
        elif name == "time_stats":
            _encode_time_stats_field(out, val)
        else:
            _encode_value(out, val, 1)


def try_encode_w16_data_only_req(
    obj: Any, *, vocab_size: Optional[int] = None
) -> Optional[bytes]:
    """Encode an eligible generate/batch request into a W16D v1 data-only frame.

    Requires an exact positive integer ``vocab_size`` so every sampling/token-ID
    check fails closed rather than bypassing vocabulary verification.
    Returns ``None`` if ``vocab_size`` is unavailable or ``obj`` is not an
    eligible pure-data ``TokenizedGenerateReqInput`` /
    ``BatchTokenizedGenerateReqInput``, signaling callers to use the standard
    1-frame IPC path. Never mutates ``obj``.
    """
    if not _is_valid_vocab_size(vocab_size):
        return None
    if not is_w16_router_passthrough_req(obj):
        return None
    obj_type = type(obj)
    body = bytearray()
    try:
        if obj_type is _io_struct.TokenizedGenerateReqInput:
            _encode_single_tokenized_req(body, obj, vocab_size=vocab_size)
            kind = _W16D_KIND_SINGLE
            item_count = 1
        elif obj_type is _io_struct.BatchTokenizedGenerateReqInput:
            sub_batch = obj.batch
            if not sub_batch or len(sub_batch) > _W16D_MAX_BATCH_ITEMS:
                return None
            batch_names, _, batch_defaults = _get_struct_schema(obj_type)
            extra_fields: List[Tuple[str, Any]] = []
            for name in batch_names:
                if name == "batch":
                    continue
                val = getattr(obj, name)
                validator = _W16D_BATCH_EXTRA_VALIDATORS.get(name, _v_none_only)
                if not validator(val):
                    raise _W16DUnsupportedValue(f"unsupported batch field: {name}")
                if val is not None and len(val) != len(sub_batch):
                    raise _W16DUnsupportedValue(f"batch field length mismatch: {name}")
                if name in batch_defaults and _matches_immutable_default(
                    val, batch_defaults[name]
                ):
                    continue
                extra_fields.append((name, val))
            body.extend(_U16.pack(len(extra_fields)))
            for name, val in extra_fields:
                _encode_str_bytes(body, name)
                _encode_value(body, val, 1)
            for sub in sub_batch:
                _encode_single_tokenized_req(body, sub, vocab_size=vocab_size)
            kind = _W16D_KIND_BATCH
            item_count = len(sub_batch)
        else:
            return None
    except _W16DUnsupportedValue:
        return None

    if len(body) == 0 or len(body) > 0xFFFFFFFF:
        return None
    header = _W16D_HEADER_STRUCT.pack(
        W16D_MAGIC, kind, 0, 0, len(body), item_count
    )
    return header + bytes(body)


def is_w16d_payload(raw: Any) -> bool:
    """Return True iff raw begins with the 5-byte W16D v1 magic prefix (O(1), zero-copy)."""
    try:
        mv = _as_readonly_memoryview(raw)
    except TypeError:
        return False
    return len(mv) >= len(W16D_MAGIC) and mv[: len(W16D_MAGIC)] == W16D_MAGIC


def validate_w16d_header_o1(raw: Any) -> bool:
    """Validate a W16D v1 16-byte header in O(1) without copying or decoding the body."""
    try:
        mv = _as_readonly_memoryview(raw)
    except TypeError:
        return False
    total_len = len(mv)
    if total_len < W16D_HEADER_SIZE:
        return False
    magic, kind, flags, reserved, body_len, item_count = (
        _W16D_HEADER_STRUCT.unpack_from(mv, 0)
    )
    if magic != W16D_MAGIC or flags != 0 or reserved != 0:
        return False
    if body_len == 0 or body_len != total_len - W16D_HEADER_SIZE:
        return False
    if kind == _W16D_KIND_SINGLE:
        return item_count == 1
    if kind == _W16D_KIND_BATCH:
        return 1 <= item_count <= _W16D_MAX_BATCH_ITEMS
    return False


def _read_u8(mv: memoryview, off: int, end: int) -> Tuple[int, int]:
    if off + 1 > end:
        raise ValueError("Truncated W16D payload reading u8")
    return mv[off], off + 1


def _read_u16(mv: memoryview, off: int, end: int) -> Tuple[int, int]:
    if off + 2 > end:
        raise ValueError("Truncated W16D payload reading u16")
    return _U16.unpack_from(mv, off)[0], off + 2


def _read_u32(mv: memoryview, off: int, end: int) -> Tuple[int, int]:
    if off + 4 > end:
        raise ValueError("Truncated W16D payload reading u32")
    return _U32.unpack_from(mv, off)[0], off + 4


def _read_str(mv: memoryview, off: int, end: int) -> Tuple[str, int]:
    n, off = _read_u32(mv, off, end)
    if off + n > end:
        raise ValueError("Truncated W16D payload reading str")
    return mv[off : off + n].tobytes().decode("utf-8"), off + n


def _decode_input_ids_blob(mv: memoryview, off: int, end: int) -> Tuple[Any, int]:
    subkind, off = _read_u8(mv, off, end)
    nbytes, off = _read_u32(mv, off, end)
    if nbytes == 0 or off + nbytes > end:
        raise ValueError(f"Invalid W16D input_ids byte length: {nbytes}")
    blob = mv[off : off + nbytes]
    off += nbytes
    if subkind == _IDS_ARRAY_Q_I32LE:
        return reconstruct_w16_compact_input_ids("array_q_i32le", blob), off
    if subkind == _IDS_LIST_I32LE:
        return reconstruct_w16_compact_input_ids("list_i32le", blob), off
    if subkind == _IDS_ARRAY_Q_I64LE:
        if nbytes % 8 != 0:
            raise ValueError(f"Corrupt W16D array_q_i64le length: {nbytes}")
        arr = array("q")
        arr.frombytes(blob)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr, off
    if subkind == _IDS_LIST_I64LE:
        if nbytes % 8 != 0:
            raise ValueError(f"Corrupt W16D list_i64le length: {nbytes}")
        arr = array("q")
        arr.frombytes(blob)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tolist(), off
    raise ValueError(f"Unknown W16D input_ids subkind: {subkind}")


def _decode_value(
    mv: memoryview, off: int, end: int, depth: int
) -> Tuple[Any, int]:
    if depth > _W16D_MAX_DEPTH:
        raise ValueError("W16D payload exceeded maximum nesting depth")
    tag, off = _read_u8(mv, off, end)
    if tag == _VAL_NONE:
        return None, off
    if tag == _VAL_FALSE:
        return False, off
    if tag == _VAL_TRUE:
        return True, off
    if tag == _VAL_INT64:
        if off + 8 > end:
            raise ValueError("Truncated W16D payload reading int64")
        return _I64.unpack_from(mv, off)[0], off + 8
    if tag == _VAL_BIGINT:
        n, off = _read_u32(mv, off, end)
        if n == 0 or n > _W16D_MAX_BIGINT_BYTES or off + n > end:
            raise ValueError(f"Invalid W16D bigint length: {n}")
        return int.from_bytes(mv[off : off + n], "little", signed=True), off + n
    if tag == _VAL_FLOAT:
        if off + 8 > end:
            raise ValueError("Truncated W16D payload reading float")
        return _F64.unpack_from(mv, off)[0], off + 8
    if tag == _VAL_STR:
        return _read_str(mv, off, end)
    if tag == _VAL_BYTES:
        n, off = _read_u32(mv, off, end)
        if off + n > end:
            raise ValueError("Truncated W16D payload reading bytes")
        return mv[off : off + n].tobytes(), off + n
    if tag == _VAL_LIST:
        count, off = _read_u32(mv, off, end)
        if count > _W16D_MAX_CONTAINER_LEN or count > end - off:
            raise ValueError(f"Invalid W16D list length: {count}")
        res: List[Any] = []
        for _ in range(count):
            item, off = _decode_value(mv, off, end, depth + 1)
            res.append(item)
        return res, off
    if tag == _VAL_TUPLE:
        count, off = _read_u32(mv, off, end)
        if count > _W16D_MAX_CONTAINER_LEN or count > end - off:
            raise ValueError(f"Invalid W16D tuple length: {count}")
        res_t: List[Any] = []
        for _ in range(count):
            item, off = _decode_value(mv, off, end, depth + 1)
            res_t.append(item)
        return tuple(res_t), off
    if tag == _VAL_SET:
        count, off = _read_u32(mv, off, end)
        if count > _W16D_MAX_CONTAINER_LEN or count > end - off:
            raise ValueError(f"Invalid W16D set length: {count}")
        res_s = set()
        for _ in range(count):
            item, off = _decode_value(mv, off, end, depth + 1)
            if type(item) not in _W16_IMMUTABLE_DEFAULT_TYPES:
                raise ValueError(f"Non-scalar W16D set element: {type(item).__name__}")
            res_s.add(item)
        return res_s, off
    if tag == _VAL_DICT:
        count, off = _read_u32(mv, off, end)
        if count > _W16D_MAX_CONTAINER_LEN or count * 2 > end - off:
            raise ValueError(f"Invalid W16D dict length: {count}")
        res_d: Dict[Any, Any] = {}
        for _ in range(count):
            k, off = _decode_value(mv, off, end, depth + 1)
            if type(k) is not str and type(k) is not int:
                raise ValueError(f"Invalid W16D dict key type: {type(k).__name__}")
            v, off = _decode_value(mv, off, end, depth + 1)
            res_d[k] = v
        return res_d, off
    raise ValueError(f"Unsupported W16D value tag: 0x{tag:02x}")


def _decode_sampling_params_field(
    mv: memoryview, off: int, end: int, *, vocab_size: Optional[int] = None
) -> Tuple[Any, int]:
    tag, next_off = _read_u8(mv, off, end)
    if tag != _VAL_SAMPLING_PARAMS:
        raise ValueError(f"Unexpected tag for required W16D sampling_params: 0x{tag:02x}")
    trusted_cls = _resolve_trusted_sampling_params_cls()
    if trusted_cls is None:
        raise ValueError("SamplingParams class unavailable for W16D decode")
    field_names, allowed_names, _ = _get_struct_schema(trusted_cls)
    field_count, off = _read_u16(mv, next_off, end)
    if field_count > len(allowed_names):
        raise ValueError(f"Excess W16D sampling_params fields: {field_count}")
    kwargs: Dict[str, Any] = {}
    for _ in range(field_count):
        name, off = _read_str(mv, off, end)
        if name not in allowed_names or name in kwargs:
            raise ValueError(
                f"Invalid or duplicate SamplingParams field: {_bounded_field_label(name)}"
            )
        val, off = _decode_value(mv, off, end, 1)
        if not _validate_sampling_param_field(name, val, vocab_size=vocab_size):
            raise ValueError(
                f"Invalid W16D SamplingParams value for {_bounded_field_label(name)}"
            )
        kwargs[name] = val
    sp = trusted_cls(**kwargs)
    for name in field_names:
        if not _validate_sampling_param_field(
            name, getattr(sp, name), vocab_size=vocab_size
        ):
            raise ValueError(
                f"Post-init invalid W16D SamplingParams field: {_bounded_field_label(name)}"
            )
    if not _validate_sampling_params_invariants(sp, vocab_size=vocab_size):
        raise ValueError("W16D SamplingParams failed invariant validation")
    return sp, off


def _decode_time_stats_field(mv: memoryview, off: int, end: int) -> Tuple[Any, int]:
    tag, next_off = _read_u8(mv, off, end)
    if tag == _VAL_NONE:
        return None, next_off
    if tag != _VAL_TIME_STATS:
        raise ValueError(f"Unexpected tag for W16D time_stats: 0x{tag:02x}")
    stats_kind, off = _read_u8(mv, next_off, end)
    api_cls, dpc_cls = _resolve_trusted_time_stats_classes()
    if stats_kind == _STATS_API_SERVER:
        cls = api_cls
    elif stats_kind == _STATS_DP_CONTROLLER:
        cls = dpc_cls
    else:
        raise ValueError(f"Unknown W16D time_stats kind: {stats_kind}")
    if cls is None:
        raise ValueError("ReqTimeStats class unavailable for W16D decode")
    state, off = _decode_value(mv, off, end, 1)
    if not _validate_time_stats_state(state, stats_kind=stats_kind):
        raise ValueError("Invalid W16D time_stats state dict")
    try:
        # Fully initialize dataclass defaults before applying validated state.
        obj = cls()
        obj.__setstate__(dict(state))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Failed to reconstruct W16D time_stats") from exc
    if not _verify_reconstructed_time_stats(obj, stats_kind=stats_kind):
        raise ValueError("Reconstructed W16D time_stats failed safety verification")
    return obj, off


def _decode_single_tokenized_req(
    mv: memoryview, off: int, end: int, *, vocab_size: Optional[int] = None
) -> Tuple[Any, int]:
    req_cls = _io_struct.TokenizedGenerateReqInput
    field_names, allowed_names, _ = _get_struct_schema(req_cls)
    field_count, off = _read_u16(mv, off, end)
    if field_count > len(allowed_names):
        raise ValueError(f"Excess W16D request fields: {field_count}")
    kwargs: Dict[str, Any] = {}
    for _ in range(field_count):
        name, off = _read_str(mv, off, end)
        if name not in allowed_names or name in kwargs:
            raise ValueError(
                "Invalid or duplicate TokenizedGenerateReqInput field: "
                f"{_bounded_field_label(name)}"
            )
        if name == "input_ids":
            peek_tag, _ = _read_u8(mv, off, end)
            if peek_tag == _VAL_INPUT_IDS:
                val, off = _decode_input_ids_blob(mv, off + 1, end)
            elif peek_tag == _VAL_LIST:
                val, off = _decode_value(mv, off, end, 1)
                if not _v_input_ids(val):
                    raise ValueError("Invalid W16D input_ids list")
            else:
                raise ValueError(
                    f"Unexpected tag for required W16D input_ids: 0x{peek_tag:02x}"
                )
        elif name == "sampling_params":
            val, off = _decode_sampling_params_field(
                mv, off, end, vocab_size=vocab_size
            )
        elif name == "time_stats":
            val, off = _decode_time_stats_field(mv, off, end)
        else:
            val, off = _decode_value(mv, off, end, 1)
            if not _validate_tokenized_req_field(name, val, vocab_size=vocab_size):
                raise ValueError(
                    "Invalid W16D field value for "
                    f"{_bounded_field_label(name)} (type={type(val).__name__})"
                )
        kwargs[name] = val

    if "input_ids" not in kwargs:
        raise ValueError("Missing required W16D input_ids field")
    if "sampling_params" not in kwargs:
        raise ValueError("Missing required W16D sampling_params field")
    req = req_cls(**kwargs)
    if _is_health_check_req(req):
        raise ValueError("Health-check request is forbidden on W16D fast path")
    trusted_sp = _resolve_trusted_sampling_params_cls()
    if (
        req.sampling_params is None
        or trusted_sp is None
        or type(req.sampling_params) is not trusted_sp
    ):
        raise ValueError("Invalid reconstructed W16D sampling_params")
    for name in field_names:
        if not _validate_tokenized_req_field(
            name, getattr(req, name), vocab_size=vocab_size
        ):
            raise ValueError(
                f"Invalid reconstructed W16D field: {_bounded_field_label(name)}"
            )
    if not _validate_single_req_cross_fields(req):
        raise ValueError("W16D request index field length/bounds mismatch")
    return req, off


def decode_w16_data_only_payload(
    raw: Any, *, vocab_size: Optional[int] = None
) -> Union[TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput]:
    """Strictly decode a W16D v1 frame into TokenizedGenerateReqInput or BatchTokenizedGenerateReqInput.

    Requires an exact positive integer ``vocab_size`` (fail-closed if absent).
    Never invokes ``pickle.loads`` and can only ever construct the exact
    allowlisted generate request types; rejects any malformed, truncated,
    trailing-byte, unknown-field, invalid-field-type, missing-input-ids,
    invalid-sampling/time-stats, or health-check payload with ValueError.
    """
    if not _is_valid_vocab_size(vocab_size):
        raise ValueError(
            f"W16D decode requires positive integer vocab_size, got {vocab_size!r}"
        )
    mv = _as_readonly_memoryview(raw)
    total_len = len(mv)
    if total_len < W16D_HEADER_SIZE:
        raise ValueError(f"W16D frame too short: {total_len} bytes")
    magic, kind, flags, reserved, body_len, item_count = (
        _W16D_HEADER_STRUCT.unpack_from(mv, 0)
    )
    if magic != W16D_MAGIC or flags != 0 or reserved != 0:
        raise ValueError(
            f"Invalid W16D header (flags={flags}, reserved={reserved})"
        )
    if body_len == 0 or body_len != total_len - W16D_HEADER_SIZE:
        raise ValueError(
            f"W16D body length mismatch: header={body_len}, actual={total_len - W16D_HEADER_SIZE}"
        )

    off = W16D_HEADER_SIZE
    end = total_len
    if kind == _W16D_KIND_SINGLE:
        if item_count != 1:
            raise ValueError(f"W16D single frame must have item_count=1, got {item_count}")
        result, off = _decode_single_tokenized_req(
            mv, off, end, vocab_size=vocab_size
        )
    elif kind == _W16D_KIND_BATCH:
        if item_count < 1 or item_count > _W16D_MAX_BATCH_ITEMS:
            raise ValueError(f"Invalid W16D batch item_count: {item_count}")
        batch_cls = _io_struct.BatchTokenizedGenerateReqInput
        _, batch_allowed, _ = _get_struct_schema(batch_cls)
        extra_allowed = batch_allowed - {"batch"}
        extra_count, off = _read_u16(mv, off, end)
        if extra_count > len(extra_allowed):
            raise ValueError(f"Excess W16D batch extra fields: {extra_count}")
        extra_kwargs: Dict[str, Any] = {}
        for _ in range(extra_count):
            name, off = _read_str(mv, off, end)
            if name not in extra_allowed or name in extra_kwargs:
                raise ValueError(
                    f"Invalid or duplicate W16D batch field: {_bounded_field_label(name)}"
                )
            val, off = _decode_value(mv, off, end, 1)
            validator = _W16D_BATCH_EXTRA_VALIDATORS.get(name, _v_none_only)
            if not validator(val):
                raise ValueError(
                    f"Invalid W16D batch field value for {_bounded_field_label(name)}"
                )
            if val is not None and len(val) != item_count:
                raise ValueError(
                    f"W16D batch field length mismatch for {_bounded_field_label(name)}"
                )
            extra_kwargs[name] = val
        items: List[Any] = []
        for _ in range(item_count):
            item, off = _decode_single_tokenized_req(
                mv, off, end, vocab_size=vocab_size
            )
            items.append(item)
        result = batch_cls(batch=items, **extra_kwargs)
    else:
        raise ValueError(f"Unknown W16D frame kind: {kind}")

    if off != end:
        raise ValueError(
            f"Trailing bytes in W16D payload: decoded {off} of {end} bytes"
        )
    if not is_w16_router_passthrough_req(result):
        raise ValueError("Decoded W16D object failed passthrough allowlist check")
    return result


def serialize_w16_ipc_obj(obj: Any) -> bytes:
    """Serialize one IPC object matching io_struct.sock_send / async_sock_send wire format."""
    if _io_struct._USE_PICKLE_IPC:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return _io_struct.msgpack_encode(obj)


def deserialize_w16_ipc_payload(raw: Any) -> Any:
    """Deserialize one standard IPC frame matching io_struct.sock_recv / async_sock_recv."""
    if is_w16_reserved_tag_frame(raw):
        raise ValueError("Reserved bare W16P tag cannot be deserialized")
    payload = raw.bytes if hasattr(raw, "bytes") else raw
    if _io_struct._USE_PICKLE_IPC:
        return pickle.loads(payload)
    return _io_struct.msgpack_decode(payload)
