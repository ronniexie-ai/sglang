from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import tempfile
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import tqdm

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.managers.io_struct import GenerateReqInput, SetInternalStateReq
from sglang.srt.runtime_context import get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {}


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


# DeepSeek-V4.1 SM90 fast startup: what each role runs before readiness when
# --warmups is not given, keyed by --disaggregation-mode.
_STARTUP_WARMUPS: Dict[str, Tuple[str, ...]] = {
    "null": ("prefill_shapes", "serving_shapes"),
    "prefill": ("prefill_shapes", "serving_shapes"),
    "decode": ("serving_shapes",),
}

# The long serving_shapes prompt fills every chunk and exercises deep prefixes.
_LONG_PREFILL_TOKENS = 262144


def startup_warmup_names(
    *, explicit: Optional[str], disaggregation_mode: str
) -> List[str]:
    """--warmups when given (empty or "none" runs nothing), else the role's set."""
    if explicit is not None:
        return [name for name in explicit.split(",") if name and name != "none"]
    return list(_STARTUP_WARMUPS.get(disaggregation_mode, ()))


def warmup_launch_key(pid: int) -> str:
    """Names one launch: the pid plus its start time, so a later launch in the same
    container that reuses the pid never finds this launch's done marker."""
    return f"{pid}-{int(psutil.Process(pid).create_time() * 1000)}"


def one_chunk_lengths(
    lengths: List[int], *, disaggregation_mode: str, chunked_prefill_size: int
) -> List[int]:
    """PD prefill warmups are fake-bootstrap requests, which skip the radix insert;
    upstream loops and leaks pages when such a request spans several chunks (it
    lacks the prefix advance and the out-of-window SWA free in mem_cache/common.py),
    so on a prefill server every warmup prompt fits one chunk."""
    if disaggregation_mode != "prefill" or chunked_prefill_size <= 0:
        return lengths
    return sorted({min(n, chunked_prefill_size) for n in lengths})


_H200_DEVICE_NAME = "NVIDIA H200"


def _padded_head_precapture_env_enabled() -> bool:
    return os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_PRECAPTURE", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def _padded_tail_precapture_env_enabled() -> bool:
    buckets_raw = os.getenv("SGLANG_OPT_H200_PADDED_TAIL_BUCKETS", "").strip()
    if not buckets_raw or buckets_raw.lower() in ("0", "none", "off", "false"):
        return False
    precapture_raw = os.getenv(
        "SGLANG_OPT_H200_PADDED_TAIL_PRECAPTURE", "1"
    ).strip().lower()
    return precapture_raw in ("1", "true", "yes", "on", "y")


def _h200_tail_max_rows_256_env_enabled() -> bool:
    return bool(envs.SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256.get())


def _workers_support_h200_cp8_head520_warmup(
    worker_states: Optional[List[Dict[str, Any]]],
) -> bool:
    """Return True iff every worker confirms an active NVIDIA H200 CP8 PrefillGraphRunner.

    Supports both padded and exact-only H200 CP8 configs (never checks padded
    ``supported`` which is False when padded buckets are empty), while strictly
    excluding H20, H20-3e, non-CP8, inactive runners, or missing worker states.
    """
    if not worker_states:
        return False
    for st in worker_states:
        if not isinstance(st, dict):
            return False
        info = st.get("dsv4_prefill_graph_padded_tail")
        if not isinstance(info, dict):
            info = st.get("dsv4_prefill_graph_padded_head")
        if not isinstance(info, dict):
            return False
        if (
            info.get("device_name") != _H200_DEVICE_NAME
            or info.get("enable_prefill_cp") is not True
        ):
            return False
        cp_raw = info.get("cp_size")
        if isinstance(cp_raw, bool) or not isinstance(cp_raw, int) or cp_raw != 8:
            return False
        if "tail_max_rows" in info:
            tmr = info.get("tail_max_rows")
            if isinstance(tmr, bool) or not isinstance(tmr, int) or tmr < 256:
                return False
        if "head_max_rows" in info:
            hmr = info.get("head_max_rows")
            if isinstance(hmr, bool) or not isinstance(hmr, int) or hmr < 520:
                return False
    return True


def serving_shapes_prefill_lengths(
    lengths: List[int],
    *,
    disaggregation_mode: str,
    chunked_prefill_size: int,
    context_len: int,
    worker_states: Optional[List[Dict[str, Any]]] = None,
    prefill_graph_enabled: Optional[bool] = None,
) -> List[int]:
    """Clamp ``serving_shapes`` lengths and, when ``SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256=1``
    with ``prefill_graph`` on and worker-confirmed H200 CP8 runners (including
    exact-only configs), run the 4099-token prompt twice (post-dedup) so CP8
    ``head rows 520`` is captured during startup instead of staying armed at ``_seen == 1``."""
    out = one_chunk_lengths(
        lengths,
        disaggregation_mode=disaggregation_mode,
        chunked_prefill_size=chunked_prefill_size,
    )
    if disaggregation_mode == "decode":
        return out
    if not _h200_tail_max_rows_256_env_enabled():
        return out
    if prefill_graph_enabled is None:
        prefill_graph_enabled = dsv41_sm90_on("prefill_graph")
    if (
        prefill_graph_enabled
        and context_len >= 4100
        and out.count(4099) == 1
        and _workers_support_h200_cp8_head520_warmup(worker_states)
    ):
        idx_4099 = out.index(4099)
        out = out[: idx_4099 + 1] + [4099] + out[idx_4099 + 1 :]
    return out


def padded_head_precapture_lengths(
    *,
    disaggregation_mode: str,
    chunked_prefill_size: int,
    context_len: int,
    worker_states: Optional[List[Dict[str, Any]]] = None,
    prefill_graph_enabled: Optional[bool] = None,
) -> List[int]:
    """Ordered prompt token lengths to pre-capture H200 padded HEAD graph buckets.

    Strictly gated on worker-confirmed padded HEAD capability (from
    ``tokenizer_manager.get_internal_state()`` — never imports or initializes
    CUDA in the tokenizer process): requires non-decode mode, ``prefill_graph``
    enabled, ``SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_PRECAPTURE=1``, and
    every worker reporting ``supported=True``, ``device_name == "NVIDIA H200"``,
    ``enable_prefill_cp=True``, ``cp_size > 1``, and identical non-empty
    ``buckets``. Emits buckets in descending order (``warmup + 1`` passes each:
    exact-B out-of-capture MoeRowTransport warmup, then capture + validation).
    """
    if disaggregation_mode == "decode":
        return []
    if prefill_graph_enabled is None:
        prefill_graph_enabled = dsv41_sm90_on("prefill_graph")
    if not prefill_graph_enabled or not _padded_head_precapture_env_enabled():
        return []
    if not worker_states:
        return []

    infos = []
    for st in worker_states:
        if not isinstance(st, dict):
            return []
        info = st.get("dsv4_prefill_graph_padded_head")
        if not isinstance(info, dict):
            return []
        if (
            info.get("supported") is not True
            or info.get("device_name") != _H200_DEVICE_NAME
            or info.get("enable_prefill_cp") is not True
        ):
            return []
        cp_size = int(info.get("cp_size", 1) or 1)
        buckets = tuple(sorted(int(b) for b in (info.get("buckets") or ())))
        warmup = int(info.get("warmup", 1) or 1)
        if cp_size <= 1 or not buckets or warmup < 1:
            return []
        infos.append((cp_size, buckets, warmup))

    cp_size0, buckets0, warmup0 = infos[0]
    if any(
        cp != cp_size0 or bks != buckets0 or wm != warmup0
        for cp, bks, wm in infos[1:]
    ):
        return []

    passes = warmup0 + 1
    max_tokens = context_len - 32 if context_len > 32 else 0
    if chunked_prefill_size > 0:
        max_tokens = (
            min(max_tokens, chunked_prefill_size)
            if max_tokens > 0
            else chunked_prefill_size
        )
    out: List[int] = []
    for bucket in reversed(buckets0):
        num_tokens = cp_size0 * bucket
        if num_tokens <= 0 or (max_tokens > 0 and num_tokens > max_tokens):
            continue
        out.extend([num_tokens] * passes)
    return out


def summarize_padded_head_validation(
    worker_states: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Aggregate worker-confirmed padded HEAD bucket states across all workers.

    A bucket is reported as validated ONLY if every queried worker confirms it
    in ``validated_buckets``.
    """
    if not worker_states:
        return {
            "all_workers_reported": False,
            "configured_buckets": [],
            "validated_buckets": [],
            "disabled_buckets": [],
            "unvalidated_buckets": [],
            "per_worker_states": [],
        }
    per_worker_states: List[Dict[str, str]] = []
    validated_sets: List[set[int]] = []
    disabled_union: set[int] = set()
    configured_union: set[int] = set()
    all_reported = True
    for st in worker_states:
        info = st.get("dsv4_prefill_graph_padded_head") if isinstance(st, dict) else None
        if not isinstance(info, dict):
            all_reported = False
            per_worker_states.append({})
            validated_sets.append(set())
            continue
        configured_union.update(int(b) for b in (info.get("buckets") or ()))
        validated_sets.append({int(b) for b in (info.get("validated_buckets") or ())})
        disabled_union.update(int(b) for b in (info.get("disabled_buckets") or ()))
        per_worker_states.append(dict(info.get("bucket_states") or {}))
    validated_all = (
        sorted(set.intersection(*validated_sets))
        if (all_reported and validated_sets)
        else []
    )
    configured_sorted = sorted(configured_union)
    unvalidated = [b for b in configured_sorted if b not in validated_all]
    return {
        "all_workers_reported": all_reported,
        "configured_buckets": configured_sorted,
        "validated_buckets": validated_all,
        "disabled_buckets": sorted(disabled_union),
        "unvalidated_buckets": unvalidated,
        "per_worker_states": per_worker_states,
    }


async def _execute_padded_head_precapture(
    *,
    disaggregation_mode: str,
    tokenizer_manager: TokenizerManager,
    precapture_lengths: List[int],
    make,
    run_all,
) -> Optional[Dict[str, Any]]:
    """Run startup padded HEAD pre-capture with unconditional ``False`` reset.

    Wraps ``set_internal_state(True)`` inside ``try / finally`` so partial
    acknowledgements (e.g. ``[True, False]``) or exceptions ALWAYS reset all
    workers back to ``dsv4_prefill_graph_precapture_mode=False`` before exit.
    """
    pre_tic = time.perf_counter()
    dispatched = False
    try:
        updated = await tokenizer_manager.set_internal_state(
            SetInternalStateReq(
                server_args={"dsv4_prefill_graph_precapture_mode": 1}
            )
        )
        if updated and all(updated):
            for num_tokens in precapture_lengths:
                await run_all([make(num_tokens, 1)])
            dispatched = True
        else:
            logger.warning(
                "serving_shapes padded HEAD pre-capture skipped: workers "
                f"rejected dsv4_prefill_graph_precapture_mode=True ({updated})"
            )
    finally:
        await tokenizer_manager.set_internal_state(
            SetInternalStateReq(
                server_args={"dsv4_prefill_graph_precapture_mode": 0}
            )
        )
    if not dispatched:
        return None
    logger.info(
        f"serving_shapes padded HEAD pre-capture requests dispatched "
        f"({disaggregation_mode}): prompts {precapture_lengths}, "
        f"{time.perf_counter() - pre_tic:.1f} s"
    )
    final_states = await tokenizer_manager.get_internal_state()
    summary = summarize_padded_head_validation(final_states)
    log_fn = logger.warning if summary["unvalidated_buckets"] else logger.info
    log_fn(
        f"serving_shapes padded HEAD worker confirmation "
        f"({disaggregation_mode}): "
        f"validated_buckets={summary['validated_buckets']}, "
        f"disabled_buckets={summary['disabled_buckets']}, "
        f"unvalidated_buckets={summary['unvalidated_buckets']}, "
        f"per_worker_states={summary['per_worker_states']}"
    )
    return summary


_SWA_TAIL_WINDOW = 128


def padded_tail_precapture_plan(
    *,
    disaggregation_mode: str,
    chunked_prefill_size: int,
    context_len: int,
    worker_states: Optional[List[Dict[str, Any]]] = None,
    prefill_graph_enabled: Optional[bool] = None,
) -> List[Tuple[int, int]]:
    """Ordered ``(bucket_rows, prompt_tokens)`` dual-variant pre-capture plan for H200 padded TAIL.

    Strictly gated on worker-confirmed ``dsv4_prefill_graph_padded_tail`` capability
    (never imports or initializes CUDA in the tokenizer process). Emits buckets in
    descending order with ``warmup + 1`` single-request passes per variant, keeping
    ``max_in_flight == 1`` on PD prefill servers:
      1. ``HcCombined`` variant (``HEAD cp_rows < post_combine_norm_min``):
         ``comb_tokens = min(cp_size * bucket, SWA_WINDOW=128)`` for every bucket.
      2. ``HcNormed`` variant (``HEAD cp_rows >= post_combine_norm_min``):
         ``norm_tokens = cp_size * norm_threshold_rows`` (``4096`` on H200 CP8)
         for every bucket ``>= ceil(min(norm_tokens, SWA_WINDOW) / cp_size)``
         (``16..204`` on H200 CP8) whenever ``norm_tokens`` fits within a chunk.
    """
    if disaggregation_mode == "decode":
        return []
    if prefill_graph_enabled is None:
        prefill_graph_enabled = dsv41_sm90_on("prefill_graph")
    if not prefill_graph_enabled or not _padded_tail_precapture_env_enabled():
        return []
    if not worker_states:
        return []

    infos = []
    for st in worker_states:
        if not isinstance(st, dict):
            return []
        info = st.get("dsv4_prefill_graph_padded_tail")
        if not isinstance(info, dict):
            return []
        if (
            info.get("supported") is not True
            or info.get("device_name") != _H200_DEVICE_NAME
            or info.get("enable_prefill_cp") is not True
        ):
            return []
        cp_size = int(info.get("cp_size", 1) or 1)
        buckets = tuple(sorted(int(b) for b in (info.get("buckets") or ())))
        warmup = int(info.get("warmup", 1) or 1)
        raw_norm = info.get("norm_threshold_rows")
        norm_threshold_rows = (
            int(raw_norm) if (raw_norm is not None and int(raw_norm) > 0) else None
        )
        if cp_size <= 1 or not buckets or warmup < 1:
            return []
        infos.append((cp_size, buckets, warmup, norm_threshold_rows))

    cp_size0, buckets0, warmup0, norm_thresh0 = infos[0]
    if any(
        cp != cp_size0 or bks != buckets0 or wm != warmup0 or nt != norm_thresh0
        for cp, bks, wm, nt in infos[1:]
    ):
        return []

    passes = warmup0 + 1
    max_tokens = context_len - 32 if context_len > 32 else 0
    if chunked_prefill_size > 0:
        max_tokens = (
            min(max_tokens, chunked_prefill_size)
            if max_tokens > 0
            else chunked_prefill_size
        )
    norm_tokens = cp_size0 * norm_thresh0 if norm_thresh0 is not None else 0
    norm_fits = norm_tokens > 0 and (max_tokens <= 0 or norm_tokens <= max_tokens)
    min_normed_tail_rows = (
        (min(norm_tokens, _SWA_TAIL_WINDOW) + cp_size0 - 1) // cp_size0
        if norm_fits
        else None
    )

    plan: List[Tuple[int, int]] = []
    for bucket in reversed(buckets0):
        comb_tokens = min(cp_size0 * bucket, _SWA_TAIL_WINDOW)
        if max_tokens > 0:
            comb_tokens = min(comb_tokens, max_tokens)
        if comb_tokens > 0:
            plan.extend([(bucket, comb_tokens)] * passes)
        if (
            min_normed_tail_rows is not None
            and bucket >= min_normed_tail_rows
            and norm_tokens > comb_tokens
        ):
            plan.extend([(bucket, norm_tokens)] * passes)
    return plan


def summarize_padded_tail_validation(
    worker_states: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Aggregate worker-confirmed padded TAIL bucket & variant states across all workers."""
    if not worker_states:
        return {
            "all_workers_reported": False,
            "configured_buckets": [],
            "validated_buckets": [],
            "disabled_buckets": [],
            "unvalidated_buckets": [],
            "expected_variants": [],
            "validated_variants": [],
            "disabled_variants": [],
            "unvalidated_variants": [],
            "frozen_variants": [],
            "all_workers_frozen": False,
            "per_worker_states": [],
            "per_worker_variant_states": [],
        }
    per_worker_states: List[Dict[str, str]] = []
    per_worker_variant_states: List[Dict[str, str]] = []
    validated_sets: List[set[int]] = []
    validated_variant_sets: List[set[str]] = []
    frozen_variant_sets: List[set[str]] = []
    all_workers_frozen = True
    disabled_union: set[int] = set()
    disabled_variant_union: set[str] = set()
    configured_union: set[int] = set()
    expected_variant_union: set[str] = set()
    all_reported = True
    for st in worker_states:
        info = st.get("dsv4_prefill_graph_padded_tail") if isinstance(st, dict) else None
        if not isinstance(info, dict):
            all_reported = False
            all_workers_frozen = False
            per_worker_states.append({})
            per_worker_variant_states.append({})
            validated_sets.append(set())
            validated_variant_sets.append(set())
            frozen_variant_sets.append(set())
            continue
        configured_union.update(int(b) for b in (info.get("buckets") or ()))
        validated_sets.append({int(b) for b in (info.get("validated_buckets") or ())})
        disabled_union.update(int(b) for b in (info.get("disabled_buckets") or ()))
        per_worker_states.append(dict(info.get("bucket_states") or {}))
        vstates = dict(info.get("variant_states") or {})
        per_worker_variant_states.append(vstates)
        exp_map = info.get("expected_variants")
        if isinstance(exp_map, dict):
            for b_str, vlist in exp_map.items():
                for v in vlist or ():
                    expected_variant_union.add(f"{int(b_str)}:{v}")
        else:
            expected_variant_union.update(vstates.keys())
        validated_variant_sets.append(
            {str(v) for v in (info.get("validated_variants") or ())}
        )
        disabled_variant_union.update(
            str(v) for v in (info.get("disabled_variants") or ())
        )
        if info.get("frozen_ready") is not True:
            all_workers_frozen = False
        frozen_variant_sets.append(
            {str(v) for v in (info.get("frozen_variants") or ())}
        )
    validated_all = (
        sorted(set.intersection(*validated_sets))
        if (all_reported and validated_sets)
        else []
    )
    validated_variants_all = (
        sorted(set.intersection(*validated_variant_sets))
        if (all_reported and validated_variant_sets)
        else []
    )
    frozen_variants_all = (
        sorted(set.intersection(*frozen_variant_sets))
        if (all_reported and frozen_variant_sets)
        else []
    )
    configured_sorted = sorted(configured_union)
    unvalidated = [b for b in configured_sorted if b not in validated_all]
    expected_variants_sorted = sorted(expected_variant_union)
    unvalidated_variants = [
        v for v in expected_variants_sorted if v not in validated_variants_all
    ]
    return {
        "all_workers_reported": all_reported,
        "configured_buckets": configured_sorted,
        "validated_buckets": validated_all,
        "disabled_buckets": sorted(disabled_union),
        "unvalidated_buckets": unvalidated,
        "expected_variants": expected_variants_sorted,
        "validated_variants": validated_variants_all,
        "disabled_variants": sorted(disabled_variant_union),
        "unvalidated_variants": unvalidated_variants,
        "frozen_variants": frozen_variants_all,
        "all_workers_frozen": bool(all_reported and all_workers_frozen and frozen_variants_all),
        "per_worker_states": per_worker_states,
        "per_worker_variant_states": per_worker_variant_states,
    }


async def _execute_padded_tail_precapture(
    *,
    disaggregation_mode: str,
    tokenizer_manager: TokenizerManager,
    precapture_plan: List[Tuple[int, int]],
    make,
    run_all,
) -> Optional[Dict[str, Any]]:
    """Run startup padded TAIL pre-capture with unconditional ``0`` reset in ``finally``.

    Uses ``SetInternalStateReq(server_args={...})`` with strict ``int`` values
    (``1``/``0``/``bucket``) matching ``io_struct.SetInternalStateReq(kw_only=True)``
    and ``msgspec`` ``Dict[str, Union[int, float]]``.
    """
    pre_tic = time.perf_counter()
    dispatched = False
    try:
        updated = await tokenizer_manager.set_internal_state(
            SetInternalStateReq(
                server_args={"dsv4_prefill_graph_tail_precapture_mode": 1}
            )
        )
        if updated and all(updated):
            current_target = 0
            skip_bucket: Optional[int] = None
            for bucket, num_tokens in precapture_plan:
                if bucket != current_target:
                    t_upd = await tokenizer_manager.set_internal_state(
                        SetInternalStateReq(
                            server_args={
                                "dsv4_prefill_graph_tail_precapture_target": int(bucket)
                            }
                        )
                    )
                    if not (t_upd and all(t_upd)):
                        logger.warning(
                            "serving_shapes padded TAIL pre-capture skipping bucket "
                            f"{bucket}: workers rejected target update ({t_upd})"
                        )
                        skip_bucket = bucket
                        current_target = bucket
                        continue
                    skip_bucket = None
                    current_target = bucket
                if skip_bucket == bucket:
                    continue
                await run_all([make(num_tokens, 1)])
            dispatched = True
        else:
            logger.warning(
                "serving_shapes padded TAIL pre-capture skipped: workers "
                f"rejected dsv4_prefill_graph_tail_precapture_mode=1 ({updated})"
            )
    finally:
        await tokenizer_manager.set_internal_state(
            SetInternalStateReq(
                server_args={
                    "dsv4_prefill_graph_tail_precapture_mode": 0,
                    "dsv4_prefill_graph_tail_precapture_target": 0,
                }
            )
        )
    if not dispatched:
        return None
    logger.info(
        f"serving_shapes padded TAIL pre-capture requests dispatched "
        f"({disaggregation_mode}): {len(precapture_plan)} prompts, "
        f"{time.perf_counter() - pre_tic:.1f} s"
    )
    final_states = await tokenizer_manager.get_internal_state()
    summary = summarize_padded_tail_validation(final_states)
    log_fn = (
        logger.warning
        if (summary["unvalidated_buckets"] or summary["unvalidated_variants"])
        else logger.info
    )
    log_fn(
        f"serving_shapes padded TAIL worker confirmation "
        f"({disaggregation_mode}): "
        f"validated_buckets={summary['validated_buckets']}, "
        f"disabled_buckets={summary['disabled_buckets']}, "
        f"unvalidated_buckets={summary['unvalidated_buckets']}, "
        f"validated_variants={summary['validated_variants']}, "
        f"frozen_variants={summary['frozen_variants']}, "
        f"all_workers_frozen={summary['all_workers_frozen']}, "
        f"disabled_variants={summary['disabled_variants']}, "
        f"unvalidated_variants={summary['unvalidated_variants']}, "
        f"per_worker_states={summary['per_worker_states']}"
    )
    return summary


async def execute_warmups_once(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
    *,
    launch_key: Optional[str],
    explicit: bool = False,
) -> None:
    # Explicit warmups retain upstream's per-worker execution and fail-fast.
    # Only automatic warmups share a best-effort run across tokenizer workers.
    if explicit:
        await execute_warmups(disaggregation_mode, warmup_names, tokenizer_manager)
        await _flush_after_warmups(tokenizer_manager)
        return
    if launch_key is None:
        await _run_warmups_logging_failures(
            disaggregation_mode, warmup_names, tokenizer_manager
        )
        await _flush_after_warmups(tokenizer_manager)
        return
    lock_path = os.path.join(
        tempfile.gettempdir(), f"sglang-startup-warmup-{launch_key}.lock"
    )
    done_path = lock_path + ".done"
    with open(lock_path, "a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            while not os.path.exists(done_path):
                await asyncio.sleep(0.5)
            return
        try:
            if not os.path.exists(done_path):
                await _run_warmups_logging_failures(
                    disaggregation_mode, warmup_names, tokenizer_manager
                )
                await _flush_after_warmups(tokenizer_manager)
        finally:
            open(done_path, "w").close()
            fcntl.flock(lock_file, fcntl.LOCK_UN)


async def _flush_after_warmups(tokenizer_manager: TokenizerManager) -> None:
    """Flush once idle: drop the warmup prompts from the prefix cache and hand the
    blocks the long warmup prompts left in the caching allocator back to the device
    (H20 TP8 PD prefill: ~4 GiB less free device memory without it)."""
    try:
        result = await tokenizer_manager.flush_cache(timeout_s=60)
    except Exception:
        logger.exception("Startup warmup: flush_cache failed.")
        return
    if not result.success:
        logger.warning(f"Startup warmup: flush_cache did not run: {result.message}")


async def _run_warmups_logging_failures(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
) -> None:
    for name in warmup_names:
        try:
            await execute_warmups(disaggregation_mode, [name], tokenizer_manager)
        except Exception:
            logger.exception(
                f"Startup warmup {name!r} failed; serving without it (its kernels "
                "compile on first use)."
            )


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    warmups = _warmup_registry
    if dsv41_sm90_on("startup"):
        warmups = {**warmups, "serving_shapes": serving_shapes}
    for warmup_name in warmup_names:
        if warmup_name not in warmups:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await warmups[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes")
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)
    fast_startup = dsv41_sm90_on("startup")
    if fast_startup:
        sizes = one_chunk_lengths(
            sizes,
            disaggregation_mode=disaggregation_mode,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
        )

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        if not fast_startup:
            await tokenizer_manager.generate_request(
                generate_req_input, None
            ).__anext__()
            continue
        # Drain: on a PD prefill server the first yield can precede completion, and
        # overlapping fake-bootstrap requests must not be batched together.
        async for _ in tokenizer_manager.generate_request(generate_req_input, None):
            pass


async def serving_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Compile the shape-specialized kernels real traffic hits, before readiness.

    Mix: the /health shape (1 token), odd short prompts, the long prompt aligned and
    with a 14-token tail, then concurrent 1K-token waves at every power-of-two batch
    size up to --max-running-requests. PD prefill: the prompts cut to one chunk, one
    request at a time. PD decode: fake-bootstrap decode waves on every DP rank.
    """
    max_running = get_schedule().max_running_requests or 64
    rng = np.random.default_rng(0)
    room = 1 << 40
    in_flight = max_in_flight = 0

    def make(
        num_tokens: int, max_new_tokens: int, dp_rank: Optional[int] = None
    ) -> GenerateReqInput:
        nonlocal room
        req = GenerateReqInput(
            input_ids=rng.integers(2**16, size=num_tokens).tolist(),
            sampling_params={
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            routed_dp_rank=dp_rank,
        )
        if disaggregation_mode != "null":
            room += 1
            req.bootstrap_room = room
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        return req

    async def run_all(reqs: List[GenerateReqInput]) -> None:
        async def run(req: GenerateReqInput) -> None:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                async for _ in tokenizer_manager.generate_request(req, None):
                    pass
            finally:
                in_flight -= 1

        await asyncio.gather(*(run(req) for req in reqs))

    tic = time.perf_counter()
    if disaggregation_mode == "decode":
        dp_size = get_parallel().dp_size
        per_rank = max(1, max_running // dp_size)
        bs = 1
        while bs <= per_rank:
            await run_all(
                [make(64, 8, dp_rank=r) for r in range(dp_size) for _ in range(bs)]
            )
            bs *= 2
        logger.info(
            f"serving_shapes warmup (decode): waves up to {bs // 2}/rank x "
            f"{dp_size} ranks, {time.perf_counter() - tic:.1f} s"
        )
        return

    long_tokens = min(_LONG_PREFILL_TOKENS, tokenizer_manager.context_len - 32)
    worker_states_cache: Optional[List[Dict[str, Any]]] = None
    if (
        _padded_head_precapture_env_enabled()
        and dsv41_sm90_on("prefill_graph")
        and hasattr(tokenizer_manager, "get_internal_state")
        and hasattr(tokenizer_manager, "set_internal_state")
    ):
        worker_states_cache = await tokenizer_manager.get_internal_state()
        precapture_lengths = padded_head_precapture_lengths(
            disaggregation_mode=disaggregation_mode,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            context_len=tokenizer_manager.context_len,
            worker_states=worker_states_cache,
            prefill_graph_enabled=True,
        )
        if precapture_lengths:
            await _execute_padded_head_precapture(
                disaggregation_mode=disaggregation_mode,
                tokenizer_manager=tokenizer_manager,
                precapture_lengths=precapture_lengths,
                make=make,
                run_all=run_all,
            )
            worker_states_cache = None
    if (
        _padded_tail_precapture_env_enabled()
        and dsv41_sm90_on("prefill_graph")
        and hasattr(tokenizer_manager, "get_internal_state")
        and hasattr(tokenizer_manager, "set_internal_state")
    ):
        if worker_states_cache is None:
            worker_states_cache = await tokenizer_manager.get_internal_state()
        tail_plan = padded_tail_precapture_plan(
            disaggregation_mode=disaggregation_mode,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            context_len=tokenizer_manager.context_len,
            worker_states=worker_states_cache,
            prefill_graph_enabled=True,
        )
        if tail_plan:
            await _execute_padded_tail_precapture(
                disaggregation_mode=disaggregation_mode,
                tokenizer_manager=tokenizer_manager,
                precapture_plan=tail_plan,
                make=make,
                run_all=run_all,
            )
    # Triton specializes integer arguments and pointers on divisibility by 16, and real
    # prompts are not 16-aligned: also warm odd lengths and a 14-token final chunk.
    lengths = [1, 17, 4099, 16397]
    if long_tokens > 0:
        lengths += [long_tokens, long_tokens + 14]
    tail_max_rows_256 = _h200_tail_max_rows_256_env_enabled()
    prefill_graph_on = False
    if tail_max_rows_256:
        prefill_graph_on = dsv41_sm90_on("prefill_graph")
        if (
            prefill_graph_on
            and tokenizer_manager.context_len >= 4100
            and worker_states_cache is None
            and hasattr(tokenizer_manager, "get_internal_state")
        ):
            worker_states_cache = await tokenizer_manager.get_internal_state()
    lengths = serving_shapes_prefill_lengths(
        lengths,
        disaggregation_mode=disaggregation_mode,
        chunked_prefill_size=get_schedule().chunked_prefill_size,
        context_len=tokenizer_manager.context_len,
        worker_states=worker_states_cache,
        prefill_graph_enabled=prefill_graph_on if tail_max_rows_256 else False,
    )
    for num_tokens in lengths:
        await run_all([make(num_tokens, 1)])
    if disaggregation_mode == "null":
        bs = 1
        while bs <= max_running:
            await run_all([make(1024, 8) for _ in range(bs)])
            bs *= 2
    # A PD prefill server batches concurrent fake-bootstrap requests; keep one in flight.
    assert disaggregation_mode != "prefill" or max_in_flight == 1, max_in_flight
    logger.info(
        f"serving_shapes warmup ({disaggregation_mode}): prompts {lengths}, "
        f"max {max_in_flight} in flight, {time.perf_counter() - tic:.1f} s"
    )
