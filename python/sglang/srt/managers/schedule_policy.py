from __future__ import annotations

import logging

from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.managers.prefill_delayer import PrefillDelayerSinglePassExecutor
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    mamba_cache_chunk_size,
)
from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hip

_ROUTING_KEY_POLICY_DEBUG_LOG = get_bool_env_var("SGLANG_ROUTING_KEY_POLICY_DEBUG_LOG")
logger = logging.getLogger(__name__)

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Request scheduler policy"""

import math
import os
import random
import threading
import weakref
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.schedule_batch import (
    Req,
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.allocator.swa import (
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.unified_hybrid_swa import (
    UnifiedMambaSWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.unified_mamba import (
    UnifiedMambaTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
    zero_match_result,
)
from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.unified_cache.components import (
    CacheTransferPhase,
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

# Clip the estimation of max_new_tokens for the request whose max_new_tokens is very large.
# This can prevent the server from being too conservative.
# Note that this only clips the estimation in the scheduler but does not change the stop
# condition. The request can still generate tokens until it hits the unclipped max_new_tokens.
CLIP_MAX_NEW_TOKENS = int(
    os.environ.get("SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")
)


@lru_cache(maxsize=1)
def _use_exact_chunk_fill() -> bool:
    """Whether to charge the chunked-prefill compute budget in tokens (gfx95 only).

    Gated on gfx95 because that is where the win is: the aiter absorb bmm picks
    its EVEN_MN specialization from M % BLOCK_SIZE_M, so a short batch costs 2x
    on that kernel, against 1% for the hipBLASLt GEMMs that just run one extra
    partial tile.
    """
    return envs.SGLANG_EXACT_CHUNK_FILL.get() and is_gfx95_supported()


_W28_EXACT_COMPUTE_BUDGET_256_ENV = "SGLANG_W28_EXACT_COMPUTE_BUDGET_256"
_W28_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_W28_BOOL_FALSE = frozenset({"", "0", "false", "no", "off"})
_W28_BUDGET_CONSENSUS_LOCK = threading.Lock()
_W28_BUDGET_CONSENSUS_WEAK_CACHE: "weakref.WeakKeyDictionary[object, bool]" = (
    weakref.WeakKeyDictionary()
)
_W28_BUDGET_CONSENSUS_STRONG_CACHE: Dict[int, Tuple[object, bool]] = {}


def _w28_budget_cache_get(cpu_group: object) -> Optional[bool]:
    try:
        return _W28_BUDGET_CONSENSUS_WEAK_CACHE.get(cpu_group)
    except TypeError:
        entry = _W28_BUDGET_CONSENSUS_STRONG_CACHE.get(id(cpu_group))
        if entry is not None and entry[0] is cpu_group:
            return entry[1]
        return None


def _w28_budget_cache_set(cpu_group: object, agreed: bool) -> None:
    try:
        _W28_BUDGET_CONSENSUS_WEAK_CACHE[cpu_group] = agreed
    except TypeError:
        _W28_BUDGET_CONSENSUS_STRONG_CACHE[id(cpu_group)] = (cpu_group, agreed)


def _parse_w28_exact_compute_budget_256_env(
    raw: Optional[str],
) -> Tuple[bool, Optional[str]]:
    if raw is None:
        return False, None
    val = raw.strip().lower()
    if val in _W28_BOOL_FALSE:
        return False, None
    if val in _W28_BOOL_TRUE:
        return True, None
    return (
        False,
        f"Invalid {_W28_EXACT_COMPUTE_BUDGET_256_ENV}={raw!r}; "
        "expected one of 0/1/true/false/yes/no/on/off",
    )


def _w28_role_allows_exact_compute_budget_256() -> bool:
    """Restrict W28 exact compute budget to non-DP prefill/unified schedulers.

    Explicitly disables activation (with zero collectives) on D1 / DP8
    (``attn_dp_enabled``) and disaggregated decode servers
    (``disaggregation_mode == "decode"``), even if the env var is set.
    """
    ctx = get_context()
    if ctx.is_config_namespace_published("parallel"):
        if get_parallel().attn_dp_enabled:
            return False
    if ctx.is_config_namespace_published("disagg"):
        mode = getattr(get_disagg(), "disaggregation_mode", None)
        if mode == "decode" or getattr(mode, "value", None) == "decode":
            return False
    return True


def _get_w28_sched_cpu_group():
    """Return the CPU process group whose ranks schedule PrefillAdder in lockstep.

    Matches dp_attention.get_dp_tp_group(): returns None under attention DP
    (ws=1 on D1 DP8, so independent DP ranks never enter a cross-DP collective),
    else tp_group (ws=8 on 3P TP8/CP8).
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return None
    ctx = get_context()
    if not ctx.is_config_namespace_published("parallel"):
        return None
    parallel = get_parallel()
    if parallel.attn_dp_enabled:
        return None
    sched_group = parallel.tp_group
    if sched_group is None or getattr(sched_group, "world_size", 1) <= 1:
        return None
    cpu_group = getattr(sched_group, "cpu_group", None)
    if cpu_group is None:
        return None
    if int(torch.distributed.get_world_size(cpu_group)) <= 1:
        return None
    return cpu_group


def _resolve_w28_exact_compute_budget_256() -> bool:
    """Resolve SGLANG_W28_EXACT_COMPUTE_BUDGET_256 with 1-shot lockstep consensus.

    Strict pure-Python parsing (no warnings.filters mutation). Explicitly
    disabled with zero collectives on D1 / DP8 (``attn_dp_enabled``) and
    disaggregated decode servers. When multiple ranks share a scheduler (e.g.
    3P TP8/CP8), all ranks vote once per CPU group and raise ValueError
    uniformly on any parse error or cross-rank mismatch so admission decisions
    cannot diverge.
    """
    if not _w28_role_allows_exact_compute_budget_256():
        return False
    raw = os.environ.get(_W28_EXACT_COMPUTE_BUDGET_256_ENV)
    local_val, local_err = _parse_w28_exact_compute_budget_256_env(raw)
    cpu_group = _get_w28_sched_cpu_group()
    if cpu_group is None:
        if local_err is not None:
            raise ValueError(local_err)
        return local_val

    with _W28_BUDGET_CONSENSUS_LOCK:
        cached = _w28_budget_cache_get(cpu_group)
        if cached is not None:
            return cached
        ws = int(torch.distributed.get_world_size(cpu_group))
        gathered: List[Optional[Tuple[bool, Optional[str]]]] = [None] * ws
        torch.distributed.all_gather_object(
            gathered, (local_val, local_err), group=cpu_group
        )
        errs = [
            err
            for item in gathered
            if item is not None
            for _, err in (item,)
            if err is not None
        ]
        if errs:
            raise ValueError(
                f"{_W28_EXACT_COMPUTE_BUDGET_256_ENV} parse error across TP ranks: {errs[0]}"
            )
        vals = [bool(item[0]) for item in gathered if item is not None]
        if len(vals) != ws or len(set(vals)) != 1:
            raise ValueError(
                f"{_W28_EXACT_COMPUTE_BUDGET_256_ENV} mismatch across TP ranks: {vals}"
            )
        agreed = vals[0]
        _w28_budget_cache_set(cpu_group, agreed)
        if agreed and torch.distributed.get_rank(cpu_group) == 0:
            logger.info(
                "[W28-EXACT-BUDGET-256] Enabled raw-token compute budget with "
                "page-aligned chunk cuts across %d TP ranks.",
                ws,
            )
        return agreed


# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (against existing cache) less than this value,
# the scheduler runs the in-batch prefix caching check for this request.
# If we set it to -1, it means we disable in-batch prefix caching.
IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", "32")
)

# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (within the waiting queue) larger than this value,
# the scheduler deprioritizes this request
IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", "32")
)


IGNORE_EOS_RESERVE_TOKENS = 1
# AMD/HIP-only: the prefill tile-budget admission control is part of the AMD
# compact extend-attention work and is gated on HIP (see _check_prefill_tile_budget),
# so non-AMD vendors keep the exact legacy scheduler behavior.
_IS_HIP = is_hip()
PREFILL_TILE_BUDGET = envs.SGLANG_PREFILL_TILE_BUDGET.get()
PREFILL_TILE_BUDGET_MODE = envs.SGLANG_PREFILL_TILE_BUDGET_MODE.get().strip().lower()
if PREFILL_TILE_BUDGET_MODE not in {"legacy", "compact"}:
    logger.warning(
        "Unsupported SGLANG_PREFILL_TILE_BUDGET_MODE=%s. Falling back to compact.",
        PREFILL_TILE_BUDGET_MODE,
    )
    PREFILL_TILE_BUDGET_MODE = "compact"

# Arbitrary; bounds per-round prefix work on the waiting queue.
WAITING_QUEUE_PREFIX_MATCH_MAX = 128
# Bound the walk cost using scheduling passes, which agree across TP ranks.
WAITING_PREFIX_REFRESH_INTERVAL = 32


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def late_tail_safe_chunk_len(*, remaining: int, budget: int, window: int) -> int:
    """Largest continuation chunk, up to budget, that keeps a decoder SWA bounded
    replay prefill readable when CP prefill chunks leaving at least a window of
    the request's `remaining` fill tokens skip their late layers
    (DeepseekV4AttnBackend._late_layer_tail_unread). The first chunk leaving less
    must hold a whole window, so its late layers read nothing written before it.
    0 means wait for more budget."""
    if remaining < window or budget >= window or remaining - budget >= window:
        return budget
    return remaining - window


def estimate_prefill_extend_tile_metrics(
    extend_lens: List[int], block_m: int
) -> Dict[str, Union[int, float, List[int], None]]:
    """Estimate extend-attention query tiles per head for a prefill batch."""
    normalized_lens = [max(0, int(length)) for length in extend_lens]
    q_tiles = [
        _ceil_div(length, block_m) if length > 0 else 0 for length in normalized_lens
    ]
    legacy_tiles = len(q_tiles) * max(q_tiles) if q_tiles else 0
    compact_tiles = sum(q_tiles)
    saved_tiles = legacy_tiles - compact_tiles
    saved_ratio = saved_tiles / legacy_tiles if legacy_tiles else None
    return {
        "block_m": int(block_m),
        "request_count": len(normalized_lens),
        "extend_lens": normalized_lens,
        "q_tiles_per_request": q_tiles,
        "max_extend_len": max(normalized_lens) if normalized_lens else 0,
        "sum_extend_len": sum(normalized_lens),
        "legacy_q_tiles_per_head": legacy_tiles,
        "compact_q_tiles_per_head": compact_tiles,
        "saved_q_tiles_per_head": saved_tiles,
        "saved_q_tile_ratio": saved_ratio,
    }


class CacheAwarePolicy(Enum):
    """Scheduling policies that are aware of the tree cache."""

    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
    HRRN = "hrrn"  # highest response ratio next, token-based aging
    SHORTEST_PREFILL_FIRST = "shortest-prefill-first"


class CacheAgnosticPolicy(Enum):
    """Scheduling policies that are not aware of the tree cache."""

    FCFS = "fcfs"  # first come first serve
    LOF = "lof"  # longest output first
    RANDOM = "random"
    ROUTING_KEY = "routing-key"  # prioritize by routing key frequency in running batch


class SchedulePolicy:
    Policy = Union[CacheAwarePolicy, CacheAgnosticPolicy]

    def __init__(
        self,
        policy: str,
        tree_cache: BasePrefixCache,
        enable_hierarchical_cache: bool,
        enable_priority_scheduling: bool,
        schedule_low_priority_values_first: bool,
    ):
        self.policy = self._validate_and_adjust_policy(policy, tree_cache)
        self.tree_cache = tree_cache
        self.enable_hierarchical_cache = enable_hierarchical_cache
        self.enable_priority_scheduling = enable_priority_scheduling
        self.schedule_low_priority_values_first = schedule_low_priority_values_first
        self.priority_sign = 1 if schedule_low_priority_values_first else -1
        self._shortest_prefill_calls = 0
        self._waiting_prefix_refresh_calls = 0

        # It is used to find the matching prefix for in-batch prefix caching.
        self.waiting_queue_radix_tree = RadixCache.create_simulated()

    def calc_priority(
        self,
        waiting_queue: List[Req],
        running_batch: Optional[ScheduleBatch] = None,
        processed_tokens: int = 0,
    ) -> None:
        policy = self._determine_active_policy(waiting_queue)

        # Cache-agnostic policies sort without matching; match anyway so the load
        # snapshot sees num_matched_prefix_tokens. Decode never prefills.
        if (
            not isinstance(policy, CacheAwarePolicy)
            and self.tree_cache.supports_fast_match_prefix()
            and get_disagg().disaggregation_mode != "decode"
        ):
            for r in waiting_queue:
                match_kv_cache(r, self.tree_cache)

        if self.policy == CacheAgnosticPolicy.FCFS:
            if self.enable_priority_scheduling:
                SchedulePolicy._sort_by_priority_and_fcfs(
                    waiting_queue, self.priority_sign
                )
        elif isinstance(policy, CacheAwarePolicy):
            temporary_deprioritized = self._compute_prefix_matches(
                waiting_queue, policy
            )
            if policy == CacheAwarePolicy.LPM:
                SchedulePolicy._sort_by_longest_prefix(
                    waiting_queue, temporary_deprioritized
                )
            elif policy == CacheAwarePolicy.DFS_WEIGHT:
                SchedulePolicy._sort_by_dfs_weight(waiting_queue, self.tree_cache)
            elif policy == CacheAwarePolicy.HRRN:
                SchedulePolicy._sort_by_hrrn(
                    waiting_queue, temporary_deprioritized, processed_tokens
                )
            elif policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                SchedulePolicy._sort_by_shortest_prefill(
                    waiting_queue, temporary_deprioritized
                )
                self._shortest_prefill_calls += 1
                if waiting_queue and self._shortest_prefill_calls % 128 == 1:
                    logger.info(
                        "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d",
                        len(waiting_queue),
                        self._shortest_prefill_work(waiting_queue[0]),
                    )
            else:
                raise ValueError(f"Unknown CacheAware Policy: {policy=}")
        else:
            if policy == CacheAgnosticPolicy.FCFS:
                pass
            elif policy == CacheAgnosticPolicy.LOF:
                SchedulePolicy._sort_by_longest_output(
                    waiting_queue,
                    self.enable_priority_scheduling,
                    self.priority_sign,
                )
            elif policy == CacheAgnosticPolicy.RANDOM:
                SchedulePolicy._sort_randomly(waiting_queue)
            elif policy == CacheAgnosticPolicy.ROUTING_KEY:
                if running_batch is not None:
                    SchedulePolicy._sort_by_routing_key(waiting_queue, running_batch)
            else:
                raise ValueError(f"Unknown CacheAgnostic Policy: {policy=}")

        self._touch_waiting_prefixes(policy, waiting_queue)

    def _touch_waiting_prefixes(self, policy: Policy, waiting_queue: List[Req]) -> None:
        # Head last, so LRU evicts in reverse admission order; cache-aware policies
        # already touch while matching, and other eviction strategies ignore recency.
        if (
            isinstance(policy, CacheAwarePolicy)
            or not waiting_queue
            or not envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.get()
            or get_disagg().disaggregation_mode == "decode"
            or get_memory().radix_eviction_policy.lower() != "lru"
            or self.tree_cache.supports_fast_match_prefix()
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return
        refresh = (
            self._waiting_prefix_refresh_calls % WAITING_PREFIX_REFRESH_INTERVAL == 0
        )
        self._waiting_prefix_refresh_calls += 1
        if not refresh:
            return
        for r in reversed(waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]):
            touch_waiting_prefix(r, self.tree_cache)

    def _determine_active_policy(self, waiting_queue: List[Req]) -> Policy:
        if (
            self.policy
            in (
                CacheAwarePolicy.LPM,
                CacheAwarePolicy.HRRN,
            )
            and len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            # Turn off the expensive prefix matching and sorting when the #queue is large.
            return CacheAgnosticPolicy.FCFS
        return self.policy

    def waiting_queue_prefix_matched(self, waiting_queue: List[Req]) -> bool:
        policy = self._determine_active_policy(waiting_queue)
        return (
            isinstance(policy, CacheAwarePolicy)
            or self.tree_cache.supports_fast_match_prefix()
        )

    def _validate_and_adjust_policy(
        self, policy: str, tree_cache: BasePrefixCache
    ) -> Policy:
        """
        Validates the policy and adjusts it if necessary based on tree cache settings.
        """
        try:
            policy_enum = CacheAwarePolicy(policy)
            if getattr(tree_cache, "disable", True):
                if policy_enum == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                    raise ValueError(
                        "Experimental shortest-prefill-first requires prefix caching"
                    )
                # If tree_cache is disabled, using CacheAgnosticPolicy policy
                return CacheAgnosticPolicy.FCFS
            return policy_enum
        except ValueError:
            try:
                return CacheAgnosticPolicy(policy)
            except ValueError:
                raise ValueError(f"Unknown schedule_policy: {policy=}")

    def _compute_prefix_matches(
        self, waiting_queue: List[Req], policy: CacheAwarePolicy
    ) -> Set[int]:
        temporary_deprioritized: Set[int] = set()
        self.waiting_queue_radix_tree.reset()

        for r in waiting_queue:
            prefix_ids = r.origin_input_ids + r.output_ids
            extra_key = r.extra_key
            cache_salt = r.cache_salt
            match_result = match_kv_cache(r, self.tree_cache, prefix_ids)

            # NOTE(sang): This logic is for in-batch prefix caching;
            # If there are more than 1 request that have small matching prefix from
            # existing cache, but all those requests share the same prefix, we prefer
            # to schedule only one of them so that we can increase the cache hit rate.
            # We prefer to set IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD > 0 because too small
            # threshold means we cannot use in-batch prefix caching for short prefixes.
            # It is kind of common when the engine is long running (e.g., imagine the prefix "the").
            if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
                match_result = self.waiting_queue_radix_tree.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            token_ids=prefix_ids,
                            extra_key=extra_key,
                            cache_salt=cache_salt,
                        )
                    )
                )
                if envs.SGLANG_RADIX_FORCE_MISS.get():
                    match_result = zero_match_result(
                        self.waiting_queue_radix_tree, match_result, extra_key=extra_key
                    )
                if (
                    match_result.device_prefix_len
                    >= IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
                ):
                    temporary_deprioritized.add(r.rid)
                else:
                    # Insert with a dummy key
                    self.waiting_queue_radix_tree.insert(
                        InsertParams(
                            key=RadixKey(
                                token_ids=prefix_ids,
                                extra_key=extra_key,
                                cache_salt=cache_salt,
                            ),
                            value=torch.empty(len(prefix_ids), dtype=torch.bool),
                        )
                    )
        return temporary_deprioritized

    @staticmethod
    def _shortest_prefill_work(r: Req) -> int:
        return max(
            1,
            len(r.origin_input_ids) + len(r.output_ids) - r.num_matched_prefix_tokens,
        )

    @staticmethod
    def _sort_by_shortest_prefill(
        waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        # Prioritize short uncached prefills while deferring duplicate prefixes.
        waiting_queue.sort(
            key=lambda r: (
                r.rid in temporary_deprioritized,
                SchedulePolicy._shortest_prefill_work(r),
                r.time_stats.wait_queue_entry_time,
            )
        )

    def shortest_prefill_chunk_limit(
        self, chunked_req: Req, waiting_queue: List[Req], budget: int, page_size: int
    ) -> Optional[int]:
        """Cap the active prefill chunk to reserve tokens for shorter waiting requests."""
        if (
            self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            or budget < 2 * page_size
        ):
            return None
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        reserved = 0
        for req in waiting_queue:
            work = self._shortest_prefill_work(req)
            charge = _ceil_div(work, page_size) * page_size
            if work >= remaining or reserved + charge > budget - page_size:
                break
            reserved += charge
        if not reserved:
            return None
        # Page alignment keeps continuation boundaries allocator-compatible.
        return (budget - reserved) // page_size * page_size

    @staticmethod
    def _sort_by_longest_prefix(
        waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        """Sorts the waiting queue based on the longest prefix match."""
        waiting_queue.sort(
            key=lambda r: (
                -r.num_matched_prefix_tokens
                if r.rid not in temporary_deprioritized
                else float("inf")
            )
        )

    @staticmethod
    def _uncached_len(r: Req) -> int:
        """Number of tokens that must actually be prefilled for this req
        (all cache levels — device + host via hicache — counted as cached)."""
        return max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)

    @staticmethod
    def _sort_by_hrrn(
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        processed_tokens: int,
    ) -> None:
        """Highest Response Ratio Next, with token-based aging.

        Equivalence with classic HRRN when throughput is constant:
            ratio = 1 + wait_sec / est_prefill_time
                  = 1 + (processed_tokens - arrival_processed_tokens) / uncached

        Caller (Scheduler) contract:
          - Maintain a monotonically increasing counter of prefill tokens processed so far
            (accumulate batch.extend_num_tokens per forward). Pass it in as `processed_tokens`.
          - Snapshot `req.arrival_processed_tokens = counter` when the req enters waiting_queue
            (pop_bootstrapped for disagg prefill, _add_request_to_queue for unified).

        Call sites that omit `processed_tokens` (dllm, disagg decode)
        degrade to rid-lexicographic order; those queues carry no prefill work.
        """

        def _key(r: Req):
            rid = r.rid
            if rid in temporary_deprioritized:
                return (float("inf"), rid)
            uncached = SchedulePolicy._uncached_len(r)
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)

    @staticmethod
    def _sort_by_dfs_weight(
        waiting_queue: List[Req], tree_cache: BasePrefixCache
    ) -> None:
        """Sorts the waiting queue based on a depth-first search weighting."""
        order = tree_cache.dfs_weight_order([req.last_node for req in waiting_queue])
        waiting_queue[:] = [waiting_queue[index] for index in order]

    @staticmethod
    def _sort_by_longest_output(
        waiting_queue: List[Req],
        enable_priority_scheduling: bool,
        priority_sign: int,
    ) -> None:
        """Sorts the waiting queue based on the longest output (max_new_tokens). If using priority scheduling, sort by priority first."""
        if enable_priority_scheduling:
            waiting_queue.sort(
                key=lambda x: (
                    x.priority * priority_sign,
                    -x.sampling_params.max_new_tokens,
                )
            )
        else:
            waiting_queue.sort(key=lambda x: -x.sampling_params.max_new_tokens)

    @staticmethod
    def _sort_randomly(waiting_queue: List[Req]) -> None:
        """Shuffles the waiting queue randomly."""
        random.shuffle(waiting_queue)

    @staticmethod
    def _sort_by_priority_and_fcfs(
        waiting_queue: List[Req], priority_sign: int
    ) -> None:
        """Sorts the waiting queue based on the request priority then received titmestamp."""
        waiting_queue.sort(
            key=lambda x: (
                x.priority * priority_sign,
                x.time_stats.wait_queue_entry_time,
            )
        )

    @staticmethod
    def _sort_by_routing_key(
        waiting_queue: List[Req], running_batch: ScheduleBatch
    ) -> None:
        """Sorts waiting queue by routing key frequency in running batch."""
        routing_key_counts = Counter(
            r.routing_key for r in running_batch.reqs if r.routing_key
        )

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_before = [r.routing_key for r in waiting_queue]
            logger.info(
                f"routing_key_counts={dict(routing_key_counts)}, "
                f"waiting_keys_before={waiting_keys_before}"
            )

        if not routing_key_counts:
            return

        def sort_key(req: Req):
            key = req.routing_key
            if key and key in routing_key_counts:
                count = routing_key_counts[key]
                return (0, -count, key)
            else:
                return (1, 0, key or "")

        waiting_queue.sort(key=sort_key)

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_after = [r.routing_key for r in waiting_queue]
            logger.info(f"waiting_keys_after={waiting_keys_after}")


class AddReqResult(Enum):
    CONTINUE = auto()  # Continue to add requests
    NO_TOKEN = auto()  # No token left
    OTHER = auto()  # Other reasons to stop adding requests


@dataclass(frozen=True, slots=True)
class _PrefillAdmission:
    prefix_len: int
    extend_len: int
    max_new_tokens: int
    is_chunked: bool
    replay_len: int


def mamba_prefill_chunk_grid() -> int:
    """Grid a truncated prefill cut must land on, or 1 to leave the cut alone.

    DCP donates a mamba checkpoint only when the cached prefix is a whole
    number of kernel chunks from the extend start and also on the radix page.
    A cut off that grid costs the request every later donation. Without DCP,
    #40907 donates from a prefix-relative snapshot, so rounding the cut would
    only drop up to one grid of prefill budget. A PrefillAdder built before
    the server config is published, as in unit tests, also leaves the cut.
    """
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
        and get_exec().mamba.enable_mamba_extra_buffer
        and get_parallel().dcp_enabled
    ):
        return 1
    return mamba_cache_chunk_size()


class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        running_batch: ScheduleBatch,
        new_token_ratio: float,
        rem_input_tokens: int,
        rem_chunk_tokens: Optional[int],
        num_mixed_decode_tokens: int = 0,
        priority_scheduling_preemption_threshold: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: Optional[int] = None,
        prefill_max_requests: Optional[int] = None,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor] = None,
        dllm_config: Optional[DllmConfig] = None,
        waiting_queue_len: int = 0,
        prefill_tile_block_m: int = 64,
    ):
        self.page_size = page_size
        # DCP donates a checkpoint only on the kernel chunk grid. A cut off
        # that grid costs the request every later donation, so keep it there.
        # Without DCP the prefix-relative depth rule already donates, and
        # rounding would only shorten the chunk.
        self.mamba_chunk_grid = mamba_prefill_chunk_grid()
        self.prefill_tile_block_m = prefill_tile_block_m
        self.tree_cache = tree_cache
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.running_batch = running_batch
        self.new_token_ratio = new_token_ratio
        self.rem_input_tokens = rem_input_tokens - num_mixed_decode_tokens
        self._initial_chunk_tokens = rem_chunk_tokens
        self.rem_chunk_tokens = rem_chunk_tokens
        self.chunked_req_limit: Optional[int] = None
        self.dllm_config = dllm_config
        # Mamba checkpoints only land on page-aligned chunk ends.
        self.exact_chunk_fill = (
            _use_exact_chunk_fill()
            and dllm_config is None
            and not (
                tree_cache.supports_mamba() and tree_cache.supports_prefix_sharing()
            )
        )
        # Wave 28 Option 2B: charge raw compute tokens against compute budgets
        # (rem_chunk_tokens / rem_input_tokens) while keeping KV pool capacity
        # reservations strictly page-ceiled and chunk cuts page_size-aligned.
        _w28_exact_budget = _resolve_w28_exact_compute_budget_256()
        self.exact_compute_budget_256 = (
            _w28_exact_budget
            and not self.exact_chunk_fill
            and rem_chunk_tokens is not None
            and dllm_config is None
            and page_size > 1
            and not (
                tree_cache.supports_mamba() and tree_cache.supports_prefix_sharing()
            )
        )

        if self.dllm_config is not None:
            self._init_dllm_meta(dllm_config)

        if self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= num_mixed_decode_tokens
        self.memory_budget = token_to_kv_pool_allocator.create_prefill_budget(
            tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

        self.req_states = None
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self._has_active_chunked_req = False
        self.log_hit_tokens = 0
        self.reprocessed_log_hit_tokens = 0
        self.log_device_hit_tokens = 0
        self.log_host_hit_tokens = 0
        self.log_storage_hit_tokens = 0
        self.log_input_tokens = 0
        self.log_replay_tokens = 0
        self.reprocessed_log_input_tokens = 0

        if running_batch is not None:
            # Estimate the offset in the remaining token space
            self.memory_budget.total_offset += sum(
                [
                    self._get_running_request_total_token_offset(r)
                    for r in running_batch.reqs
                ]
            )

        # DeepSeek V4 HiSparse wraps an SWATokenToKVPoolAllocator internally and
        # exposes the full SWA allocator interface.
        self.is_hybrid_swa = isinstance(
            self.token_to_kv_pool_allocator,
            (SWATokenToKVPoolAllocator, DeepSeekV4HiSparseTokenToKVPoolAllocator),
        )
        self.is_hybrid_ssm_cache = self.tree_cache.supports_mamba()
        # A new state slot eats shared-gap bytes that `rem_total_tokens` counts
        # as free, so reserve per slot or admission over-commits. Gate on the
        # ALLOCATOR: the reservation holds with the radix cache disabled too.
        self._mamba_slot_cost = 0
        if isinstance(
            self.token_to_kv_pool_allocator,
            (
                UnifiedMambaTokenToKVPoolAllocator,
                UnifiedMambaSWATokenToKVPoolAllocator,
            ),
        ):
            self._mamba_slot_cost = (
                self.token_to_kv_pool_allocator.mamba_slot_full_token_cost()
            )

        # `mamba_gap_reserve` is charged to `rem_total_tokens`, which INCLUDES
        # `full_evictable_size()` — but `alloc_req_slots` can only recover
        # MAMBA-recoverable bytes for a mamba slot (shared gap + peer holes +
        # mamba-evictable radix), NOT full-evictable. Gate new mamba slots on
        # that mamba-recoverable budget separately or an over-admit hits the
        # fail-loud `RuntimeError`. `None` outside the unified Mamba pool.
        self.rem_mamba_slots = None
        if self._mamba_slot_cost:
            self.rem_mamba_slots = self.token_to_kv_pool_allocator.mamba_allocator.schedulable_available_size()
            if self.is_hybrid_ssm_cache:
                self.rem_mamba_slots += self.tree_cache.mamba_evictable_size()

        self.priority_scheduling_preemption_threshold = (
            priority_scheduling_preemption_threshold
        )
        self.max_running_requests = max_running_requests
        # Align sharded chunk boundaries to physical pages; 0 disables alignment.
        kv_shard_size = page_interleave_shard_size(self.token_to_kv_pool_allocator)
        self.kv_shard_granule = (
            self.token_to_kv_pool_allocator.page_size if kv_shard_size > 1 else 0
        )
        self.kv_shard_size = kv_shard_size
        # Each admission must fit the batch's prefix and chunk scratch regions.
        self.kv_shard_scratch_spec = (
            self.token_to_kv_pool_allocator.shard_spec if kv_shard_size > 1 else None
        )
        self.kv_shard_block_bound_pages = 0
        self.kv_shard_chunk_pages = 0
        # Reserve one extra page per shard class for allocation rounding.
        self.per_req_token_overhead = (
            kv_shard_size * self.kv_shard_granule
            if self.kv_shard_granule
            else self.page_size
        )
        self.prefill_max_requests = prefill_max_requests
        # Window of late_tail_safe_chunk_len; 0 when no prefill chunk skips its
        # late layers.
        self.late_tail_window = 0
        if (
            dsv41_sm90_on("cp")
            and get_exec().features.enable_decoder_swa_bounded_replay
            and get_parallel().attn_cp_size > 1
        ):
            from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW

            self.late_tail_window = SWA_WINDOW
        self.prefill_delayer_single_pass = prefill_delayer_single_pass
        self.max_prefill_bs = max_prefill_bs
        # Snapshot of scheduler waiting_queue length at the start of this
        # prefill pass. Used by PrefillDelayer's queue-based trigger.
        self.waiting_queue_len = waiting_queue_len

    def _admitted_extend_lens(self) -> List[int]:
        return [int(getattr(req, "extend_input_len", 0)) for req in self.can_run_list]

    def _tile_admission_metric_key(self) -> str:
        return f"{PREFILL_TILE_BUDGET_MODE}_q_tiles_per_head"

    def _candidate_tile_metrics(self, candidate_extend_len: int) -> Dict[str, object]:
        return estimate_prefill_extend_tile_metrics(
            [*self._admitted_extend_lens(), int(candidate_extend_len)],
            block_m=self.prefill_tile_block_m,
        )

    def _check_prefill_tile_budget(
        self, candidate_extend_len: int
    ) -> Optional[AddReqResult]:
        # AMD-only: leave non-AMD scheduler admission unchanged even if the env
        # budget is set.
        if not _IS_HIP or PREFILL_TILE_BUDGET <= 0:
            return None

        if not self.can_run_list:
            return None

        metrics = self._candidate_tile_metrics(candidate_extend_len)
        candidate_metric = int(metrics.get(self._tile_admission_metric_key()) or 0)
        if candidate_metric <= PREFILL_TILE_BUDGET:
            return None

        return AddReqResult.OTHER

    def _init_dllm_meta(self, dllm_config: DllmConfig):
        self.dllm_block_size = dllm_config.block_size
        max_running_reqs = dllm_config.max_running_requests

        self.rem_dllm_tokens = (
            self.rem_input_tokens
            if dllm_config.requires_separate_context_encoding
            else max_running_reqs * self.dllm_block_size
        )

    def _get_running_request_total_token_offset(self, req: Req) -> int:
        # Fixed-length requests cannot benefit from the early-EOS estimate.
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return (
            min(
                (req.sampling_params.max_new_tokens - len(req.output_ids)),
                CLIP_MAX_NEW_TOKENS,
            )
            * ratio
        )

    @property
    def rem_total_tokens(self):
        return self.memory_budget.remaining_total

    @property
    def cur_rem_tokens(self):
        return self.memory_budget.remaining_current

    def _swa_new_tokens(self, req: Req) -> int:
        """Tokens a request may still decode, for SWA headroom sizing. Mirrors
        the remaining-then-clip order of add_one_req's max_new: clip-then-subtract
        would zero out a request that has already generated >= CLIP tokens but
        still has a long decode ahead, under-reserving its window."""
        return min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )

    def _net_decode_after_page_slack(
        self, raw_extend_len: int, rem_decode_tokens: int
    ) -> int:
        """Decode tokens spilling beyond the final allocated page's unused slack.

        A final sub-page continuation of `raw_extend_len` tokens already allocates
        `ceil_paged_tokens(raw_extend_len)` physical tokens, leaving
        `page_slack = ceil_paged_tokens(raw_extend_len) - raw_extend_len` unused
        slots inside that final page. Subtracting `page_slack` avoids double-charging
        decode tokens that fit inside the final page while keeping full physical
        `+ page_size` padding intact.
        """
        if rem_decode_tokens <= 0 or raw_extend_len <= 0:
            return max(rem_decode_tokens, 0)
        page_slack = self.ceil_paged_tokens(raw_extend_len) - raw_extend_len
        return max(rem_decode_tokens - page_slack, 0)

    def _swa_eviction_mode(self, req: Req) -> Tuple[str, Optional[int]]:
        """Describe how mid-request SWA slots are reclaimed between chunks.

        - ``("checkpoint", window)``: prefix sharing is enabled and the request
          checkpoints into the tree before the next pass's admission, so pinned
          SWA is capped at ``ceil_paged(window)`` before admission.
        - ``("extend_alloc", window)``: prefix sharing is disabled
          (``not tree_cache.supports_prefix_sharing()``); disabled checkpoints
          release nothing (``unified_radix_cache.py:1295-1299``) and
          ``maybe_evict_swa`` only frees out-of-window slots inside
          ``alloc_for_extend`` AFTER an extend batch is admitted
          (``scheduler.py:4236,4359-4364,4409``, ``allocation.py:430``,
          ``schedule_batch.py:4149-4166``).
        - ``("none", None)``: no mid-request SWA reclamation occurs (no sliding
          window, ``skip_radix_cache_insert=True`` with prefix sharing enabled,
          or root-to-leaf ``PureSWARadixCache`` with prefix sharing enabled).
        """
        window = getattr(self.tree_cache, "swa_retain_window", None)
        if window is None:
            window = getattr(self.tree_cache, "sliding_window_size", None)
        if window is None or window <= 0:
            return "none", None
        window_int = int(window)
        if not bool(self.tree_cache.supports_prefix_sharing()) or bool(
            getattr(self.tree_cache, "disable", False)
        ):
            return "extend_alloc", window_int
        if getattr(req, "skip_radix_cache_insert", False):
            return "none", None
        if (
            getattr(self.memory_budget, "all_swa", False)
            and hasattr(self.tree_cache, "evictable_size_")
            and not hasattr(self.tree_cache, "tree_core")
        ):
            return "none", None
        return "checkpoint", window_int

    def _swa_overlap_config(self) -> Tuple[bool, int]:
        """Return ``(enable_overlap, overlap_chunk_lag)`` for the upcoming
        extend batch, matching ``Scheduler.enable_overlap``
        (``scheduler.py:505-507,4387-4394``) and ``ScheduleBatch.maybe_evict_swa``
        (``schedule_batch.py:4154-4165``).

        Never lets an empty cold-start ``running_batch`` (whose default
        ``enable_overlap`` is ``False``, ``scheduler.py:1335``,
        ``schedule_batch.py:2504``) override the scheduler's published overlap
        configuration.
        """
        ctx = get_context()
        if ctx.is_config_namespace_published("schedule"):
            sched = get_schedule()
            mlx_env = getattr(envs, "SGLANG_USE_MLX", None)
            use_mlx_flag = bool(mlx_env.get()) if mlx_env is not None else False
            enable_overlap = (
                not bool(getattr(sched, "disable_overlap_schedule", True))
                and not use_mlx_flag
            )
            if not enable_overlap:
                return False, 0
            sched_chunk = int(getattr(sched, "chunked_prefill_size", 0) or 0)
            return True, (sched_chunk if sched_chunk > 0 else 0)
        overlap = getattr(self.running_batch, "enable_overlap", None)
        if not isinstance(overlap, bool) or not overlap:
            return False, 0
        lag = (
            int(self._initial_chunk_tokens)
            if (self._initial_chunk_tokens is not None and self._initial_chunk_tokens > 0)
            else 0
        )
        return True, lag

    @staticmethod
    def _req_initial_swa_evicted(req: Req) -> int:
        kv = getattr(req, "kv", None)
        if kv is None or not getattr(kv, "holds_kv", False):
            return 0
        getter = getattr(kv, "get_evicted_seqlen", None)
        if getter is None:
            return 0
        return max(0, int(getter(ComponentType.SWA)))

    @staticmethod
    def _advance_extend_swa_evicted(
        evicted_swa: int,
        pre_len: int,
        ext_idx: int,
        *,
        window: int,
        page_size: int,
        enable_overlap: bool,
        overlap_lag: int,
    ) -> int:
        """Advance ``swa_evicted_seqlen`` by one admitted extend pass, matching
        ``ScheduleBatch.maybe_evict_swa`` + ``free_swa_out_of_window_slots``."""
        if enable_overlap:
            if ext_idx < 2:
                return evicted_swa
            if overlap_lag > 0:
                pre_len = pre_len - overlap_lag
        if pre_len - window < evicted_swa + 1:
            return evicted_swa
        new_evicted = max(evicted_swa, pre_len - window)
        if page_size > 1:
            new_evicted = (new_evicted // page_size) * page_size
        return max(evicted_swa, new_evicted)

    def _align_nonfinal_step(
        self,
        *,
        prefix_len: int,
        raw_len: int,
        rem: int,
    ) -> int:
        """Align a strictly non-final continuation length ``< rem`` to mamba
        grid, page-aligned end (unless exact_chunk_fill), and late_tail_window."""
        if raw_len <= 0 or rem <= 1:
            return 0
        c = min(raw_len, rem - 1)
        if c <= 0:
            return 0
        if self.late_tail_window:
            c = late_tail_safe_chunk_len(
                remaining=rem,
                budget=c,
                window=self.late_tail_window,
            )
            if c <= 0:
                return 0
        c = self.floor_chunked_tokens(c, rem)
        if self.dllm_config is None and self.page_size > 1 and not self.exact_chunk_fill:
            end = (prefix_len + c) // self.page_size * self.page_size
            c = end - prefix_len
            if self.late_tail_window and c > 0:
                safe_len = late_tail_safe_chunk_len(
                    remaining=rem,
                    budget=c,
                    window=self.late_tail_window,
                )
                if safe_len < c:
                    end = (
                        (prefix_len + safe_len)
                        // self.page_size
                        * self.page_size
                    )
                    c = end - prefix_len
        return c if 0 < c < rem else 0

    def _is_nonring_swa_continuation_finishable(
        self,
        req: Req,
        *,
        prefix_len: int,
        extend_len: int,
        full_len: int,
        advance_first_pass: bool = True,
        _failed_memo: Optional[Dict[Tuple[int, int], int]] = None,
        _work_budget: Optional[List[int]] = None,
    ) -> bool:
        """Check whether admitting Pass 0 ``[prefix_len, prefix_len + extend_len)``
        on a non-ring SWA pool can finish all remaining continuations on an
        otherwise-idle pool of total size ``size_swa`` under actual SWA release
        timing, while preserving full physical ``+ page_size`` padding.

        Runs the O(1)/O(log N) greedy forward pass first; if greedy stalls,
        falls back to exact memoized backtracking over smaller aligned
        non-final steps (mirroring live recovery in ``add_chunked_req``).
        """
        size_swa = getattr(self.memory_budget.allocator, "size_swa", None)
        if size_swa is None or size_swa <= 0:
            return True
        size_swa_int = int(size_swa)
        start_prefix = prefix_len + extend_len
        start_rem = full_len - start_prefix
        if start_rem <= 0:
            return True
        page_size = self.page_size
        all_swa = bool(getattr(self.memory_budget, "all_swa", False))
        eviction_mode, window = self._swa_eviction_mode(req)
        pinned_cap = (
            self.ceil_paged_tokens(window)
            if (eviction_mode == "checkpoint" and window is not None)
            else None
        )
        evicted_0 = self._req_initial_swa_evicted(req)
        if eviction_mode == "none":
            # Monotonic pinning: final chunk needs at least ceil_paged(full_len) - evicted_0 + page_size.
            if self.ceil_paged_tokens(full_len) - evicted_0 + page_size > size_swa_int:
                return False
        enable_overlap, overlap_lag = (
            self._swa_overlap_config()
            if eviction_mode == "extend_alloc"
            else (False, 0)
        )
        # Match ScheduleBatch.prepare_for_extend(): alloc_for_extend() /
        # maybe_evict_swa() reads req.extend_batch_idx BEFORE line 2976
        # increments req.extend_batch_idx += 1 (schedule_batch.py:2958,2976,4156).
        start_ext_idx = int(getattr(req, "extend_batch_idx", 0) or 0)
        if advance_first_pass:
            start_evicted = (
                self._advance_extend_swa_evicted(
                    evicted_0,
                    prefix_len,
                    start_ext_idx,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
                if (eviction_mode == "extend_alloc" and window is not None)
                else evicted_0
            )
            start_ext_idx += 1
        else:
            start_evicted = evicted_0
        chunk_cap = self._initial_chunk_tokens
        rem_decode = self._swa_new_tokens(req)
        max_avail = (
            min(int(chunk_cap), max(0, size_swa_int - page_size))
            if chunk_cap is not None
            else max(0, size_swa_int - page_size)
        )
        tail_guard = max_avail + (self.late_tail_window or 0)
        jump_guard = max(tail_guard * 2, tail_guard + page_size)
        memo: Dict[Tuple[int, int], int] = (
            _failed_memo if _failed_memo is not None else {}
        )
        track_ext_key = eviction_mode == "extend_alloc" and enable_overlap

        def _ext_key(ei: int) -> int:
            return (ei if ei < 2 else 2) if track_ext_key else 0

        def _pinned_swa_for(p: int, ev: int) -> int:
            cp = self.ceil_paged_tokens(p)
            if eviction_mode == "checkpoint" and pinned_cap is not None:
                return min(cp, pinned_cap)
            if eviction_mode == "extend_alloc":
                return max(cp - ev, 0)
            return max(cp - evicted_0, 0)

        def _nonring_eval(p: int, ev: int) -> Tuple[bool, int, int, int, int]:
            """Return (can_finish, max_nonfinal_step, avail, step_demand, pinned_swa)."""
            r = full_len - p
            if r <= 0:
                return True, 0, 0, 0, 0
            pswa = _pinned_swa_for(p, ev)
            idle_free_swa = size_swa_int - pswa
            if idle_free_swa <= 0:
                return False, 0, 0, 0, pswa
            avail_swa = idle_free_swa - page_size
            phys_paged_cap = avail_swa
            if all_swa:
                phys_cap = idle_free_swa - self.per_req_token_overhead
                phys_paged_cap = (
                    phys_cap // page_size * page_size if phys_cap > 0 else 0
                )
                avail_swa = min(avail_swa, phys_paged_cap)
            if avail_swa <= 0:
                return False, 0, 0, 0, pswa
            avail = (
                min(int(chunk_cap), avail_swa)
                if chunk_cap is not None
                else avail_swa
            )
            if avail <= 0:
                return False, 0, 0, 0, pswa
            if self.late_tail_window:
                avail = late_tail_safe_chunk_len(
                    remaining=r,
                    budget=avail,
                    window=self.late_tail_window,
                )
                if avail <= 0:
                    return False, 0, 0, 0, pswa
            if r <= avail:
                paged_fin = self.ceil_paged_tokens(r)
                net_decode = self._net_decode_after_page_slack(r, rem_decode)
                fin_demand = self.memory_budget.swa_tokens(
                    paged_fin, net_decode, chunk_limit=None
                )
                if all_swa:
                    fin_demand = max(
                        fin_demand, paged_fin + self.per_req_token_overhead
                    )
                if fin_demand <= idle_free_swa:
                    return True, 0, avail, fin_demand, pswa
                # Final chunk overflowed SWA decode/padding headroom: mirror
                # add_chunked_req's non-final shrink (< rem, decode=0).
                avail = min(avail, r - 1)
                if self.late_tail_window:
                    avail = late_tail_safe_chunk_len(
                        remaining=r,
                        budget=avail,
                        window=self.late_tail_window,
                    )
                if avail <= 0:
                    return False, 0, 0, 0, pswa
            step_len = self._align_nonfinal_step(
                prefix_len=p, raw_len=avail, rem=r
            )
            if step_len <= 0:
                return False, 0, avail, 0, pswa
            paged_step = self.ceil_paged_tokens(step_len)
            step_demand = self.memory_budget.swa_tokens(
                paged_step, 0, chunk_limit=None
            )
            if all_swa:
                step_demand = max(
                    step_demand, paged_step + self.per_req_token_overhead
                )
            if step_demand > idle_free_swa:
                max_fit_raw = ((idle_free_swa - page_size) // page_size) * page_size
                if all_swa:
                    max_fit_raw = min(max_fit_raw, phys_paged_cap)
                step_len = self._align_nonfinal_step(
                    prefix_len=p, raw_len=min(step_len - 1, max_fit_raw), rem=r
                )
                if step_len <= 0:
                    return False, 0, avail, 0, pswa
                paged_step = self.ceil_paged_tokens(step_len)
                step_demand = self.memory_budget.swa_tokens(
                    paged_step, 0, chunk_limit=None
                )
                if all_swa:
                    step_demand = max(
                        step_demand, paged_step + self.per_req_token_overhead
                    )
                if step_demand > idle_free_swa:
                    return False, 0, avail, 0, pswa
            return False, step_len, avail, step_demand, pswa

        # Fast path: iterative greedy forward pass with O(1) cycle / uniform-prefix
        # fast-forward (leaving >= 2 * tail_guard runway for tail backtracking).
        cur_prefix = start_prefix
        evicted_swa = start_evicted
        ext_idx = start_ext_idx
        rem = start_rem
        tail_anchor: Optional[Tuple[int, int, int]] = None
        seen_states: Dict[Tuple[int, int], Tuple[int, int]] = {}
        greedy_ok = True
        while rem > 0:
            if memo.get((cur_prefix, _ext_key(ext_idx)), -1) >= evicted_swa:
                greedy_ok = False
                break
            pinned_swa = _pinned_swa_for(cur_prefix, evicted_swa)
            if rem > jump_guard:
                if (
                    eviction_mode == "checkpoint"
                    and pinned_cap is not None
                    and pinned_swa == pinned_cap
                ):
                    state_key = (
                        pinned_swa,
                        cur_prefix % page_size if page_size > 1 else 0,
                    )
                    prev = seen_states.get(state_key)
                    if prev is not None:
                        cycle_prefix = cur_prefix - prev[0]
                        if cycle_prefix > 0 and (
                            page_size <= 1 or cycle_prefix % page_size == 0
                        ):
                            cycles = (rem - jump_guard - 1) // cycle_prefix
                            if cycles > 0:
                                cur_prefix += cycles * cycle_prefix
                                rem -= cycles * cycle_prefix
                                tail_anchor = (cur_prefix, evicted_swa, ext_idx)
                                seen_states.clear()
                                continue
                    else:
                        seen_states[state_key] = (cur_prefix, 0)
                elif (
                    eviction_mode == "extend_alloc"
                    and window is not None
                    and (not enable_overlap or ext_idx >= 2)
                    and cur_prefix - overlap_lag - window >= 0
                ):
                    state_key = (
                        pinned_swa,
                        cur_prefix % page_size if page_size > 1 else 0,
                    )
                    prev = seen_states.get(state_key)
                    if prev is not None:
                        cycle_prefix = cur_prefix - prev[0]
                        cycle_evicted = evicted_swa - prev[1]
                        if (
                            cycle_prefix > 0
                            and cycle_evicted == cycle_prefix
                            and (page_size <= 1 or cycle_prefix % page_size == 0)
                        ):
                            cycles = (rem - jump_guard - 1) // cycle_prefix
                            if cycles > 0:
                                cur_prefix += cycles * cycle_prefix
                                evicted_swa += cycles * cycle_evicted
                                rem -= cycles * cycle_prefix
                                ext_idx += cycles
                                tail_anchor = (cur_prefix, evicted_swa, ext_idx)
                                seen_states.clear()
                                continue
                    else:
                        seen_states[state_key] = (cur_prefix, evicted_swa)

            can_finish, step_len, avail, step_demand, pinned_swa = _nonring_eval(
                cur_prefix, evicted_swa
            )
            if can_finish:
                return True
            if step_len <= 0:
                greedy_ok = False
                break
            # O(1) uniform-prefix jump for monotonic ("none") mode when full chunk fits.
            if (
                eviction_mode == "none"
                and rem > jump_guard
                and chunk_cap is not None
                and avail == int(chunk_cap)
                and (
                    page_size <= 1
                    or (cur_prefix % page_size == 0 and step_len % page_size == 0)
                )
            ):
                paged_step = self.ceil_paged_tokens(step_len)
                overhead_lim = (
                    max(page_size, self.per_req_token_overhead)
                    if all_swa
                    else page_size
                )
                max_pinned = min(
                    size_swa_int - overhead_lim - int(chunk_cap),
                    size_swa_int - step_demand,
                )
                if max_pinned > pinned_swa:
                    k_cap = (max_pinned - pinned_swa) // paged_step
                    k_rem = (rem - jump_guard - 1) // step_len
                    extra_steps = min(k_cap, k_rem)
                    if extra_steps > 0:
                        cur_prefix += extra_steps * step_len
                        rem -= extra_steps * step_len
                        tail_anchor = (cur_prefix, evicted_swa, ext_idx)
            if eviction_mode == "extend_alloc" and window is not None:
                evicted_swa = self._advance_extend_swa_evicted(
                    evicted_swa,
                    cur_prefix,
                    ext_idx,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
            ext_idx += 1
            cur_prefix += step_len
            rem -= step_len
        if greedy_ok:
            return True

        # Greedy path stalled: run exact memoized backtracking over smaller
        # aligned non-final steps (mirroring live recovery in add_chunked_req).
        mamba_align = self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else 1
        step_delta = self.page_size if not self.exact_chunk_fill else 1
        if mamba_align > 1:
            step_delta = math.lcm(step_delta, mamba_align)

        def _next_smaller(p: int, r: int, cur_s: int) -> int:
            raw = (
                self._next_exact_fill_cand(
                    cur_s, prefix_len=p, rem_total=r, extra_align=mamba_align
                )
                if (self.exact_chunk_fill and page_size > 1)
                else cur_s - step_delta
            )
            nxt = self._align_nonfinal_step(prefix_len=p, raw_len=raw, rem=r)
            return nxt if 0 < nxt < cur_s else 0

        def _dfs_recover(root_p: int, root_ev: int, root_ei: int) -> bool:
            root_ek = _ext_key(root_ei)
            if memo.get((root_p, root_ek), -1) >= root_ev:
                return False
            can_fin, max_s, _, _, _ = _nonring_eval(root_p, root_ev)
            if can_fin:
                return True
            if max_s <= 0:
                memo[(root_p, root_ek)] = max(
                    memo.get((root_p, root_ek), -1), root_ev
                )
                return False
            next_ev0 = (
                self._advance_extend_swa_evicted(
                    root_ev,
                    root_p,
                    root_ei,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
                if (eviction_mode == "extend_alloc" and window is not None)
                else root_ev
            )
            # Stack frame: [p, ev, ei, ek, next_cand_step, next_ev, complete_flag]
            stack: List[List[int]] = [
                [root_p, root_ev, root_ei, root_ek, max_s, next_ev0, 1]
            ]
            budget_box = _work_budget if _work_budget is not None else [4_096]
            while stack:
                frame = stack[-1]
                fp, fev, fei, fek, s_cand, fnext_ev, fcomplete = frame
                if s_cand <= 0:
                    stack.pop()
                    if fcomplete:
                        prev_m = memo.get((fp, fek), -1)
                        if fev > prev_m:
                            memo[(fp, fek)] = fev
                    continue
                if budget_box[0] <= 0:
                    # Exhausted safety work budget without proving infeasibility:
                    # never poison memo with unverified frames.
                    return False
                budget_box[0] -= 1
                frame[4] = _next_smaller(fp, full_len - fp, s_cand)
                cp = fp + s_cand
                if cp >= full_len:
                    return True
                cei = fei + 1
                cek = _ext_key(cei)
                if memo.get((cp, cek), -1) >= fnext_ev:
                    continue
                c_fin, c_max_s, _, _, _ = _nonring_eval(cp, fnext_ev)
                if c_fin:
                    return True
                if c_max_s <= 0:
                    prev_cm = memo.get((cp, cek), -1)
                    if fnext_ev > prev_cm:
                        memo[(cp, cek)] = fnext_ev
                    continue
                c_next_ev = (
                    self._advance_extend_swa_evicted(
                        fnext_ev,
                        cp,
                        cei,
                        window=window,
                        page_size=page_size,
                        enable_overlap=enable_overlap,
                        overlap_lag=overlap_lag,
                    )
                    if (eviction_mode == "extend_alloc" and window is not None)
                    else fnext_ev
                )
                stack.append([cp, fnext_ev, cei, cek, c_max_s, c_next_ev, 1])
            return False

        if tail_anchor is not None:
            if _dfs_recover(tail_anchor[0], tail_anchor[1], tail_anchor[2]):
                return True
            if full_len - start_prefix > jump_guard * 2:
                return False
        return _dfs_recover(start_prefix, start_evicted, start_ext_idx)

    def _is_shared_swa_continuation_finishable(
        self,
        req: Req,
        *,
        prefix_len: int,
        extend_len: int,
        full_len: int,
        advance_first_pass: bool = True,
        _failed_memo: Optional[Dict[Tuple[int, int], int]] = None,
        _work_budget: Optional[List[int]] = None,
    ) -> bool:
        """Check whether admitting Pass 0 ``[prefix_len, prefix_len + extend_len)``
        on a ``SharedSWAPrefillBudget`` can finish all remaining continuations
        on an empty shared pool under actual SWA release timing.

        Runs the O(log N) greedy forward pass first; if greedy stalls, falls
        back to exact memoized backtracking over smaller aligned non-final
        steps (mirroring live recovery in ``add_chunked_req``).
        """
        can_reserve = getattr(self.memory_budget.allocator, "can_reserve", None)
        if can_reserve is None:
            return True
        if not bool(
            can_reserve(
                0,
                0,
                full_evictable_tokens=0,
                swa_evictable_tokens=0,
                empty_pool=True,
                require_token_slack=False,
            )
        ):
            # Allocators that disallow empty_pool checks (e.g. unified Mamba+SWA)
            # are skipped safely rather than falsely rejecting admission.
            return True
        start_prefix = prefix_len + extend_len
        start_rem = full_len - start_prefix
        if start_rem <= 0:
            return True
        page_size = self.page_size
        # Necessary O(1) lower bound: at the final pass of any cut sequence,
        # ceil_paged(cur_prefix) + ceil_paged(rem) >= ceil_paged(full_len)
        # (subadditivity of ceil) and final SWA allocates >= 1 page + padding.
        if not bool(
            can_reserve(
                self.ceil_paged_tokens(full_len) + page_size,
                self.memory_budget.swa_tokens(page_size, 0, chunk_limit=None),
                full_evictable_tokens=0,
                swa_evictable_tokens=0,
                empty_pool=True,
                require_token_slack=False,
            )
        ):
            return False
        eviction_mode, window = self._swa_eviction_mode(req)
        pinned_cap = (
            self.ceil_paged_tokens(window)
            if (eviction_mode == "checkpoint" and window is not None)
            else None
        )
        evicted_0 = self._req_initial_swa_evicted(req)
        enable_overlap, overlap_lag = (
            self._swa_overlap_config()
            if eviction_mode == "extend_alloc"
            else (False, 0)
        )
        # Match ScheduleBatch.prepare_for_extend(): alloc_for_extend() /
        # maybe_evict_swa() reads req.extend_batch_idx BEFORE line 2976
        # increments req.extend_batch_idx += 1 (schedule_batch.py:2958,2976,4156).
        start_ext_idx = int(getattr(req, "extend_batch_idx", 0) or 0)
        if advance_first_pass:
            start_evicted = (
                self._advance_extend_swa_evicted(
                    evicted_0,
                    prefix_len,
                    start_ext_idx,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
                if (eviction_mode == "extend_alloc" and window is not None)
                else evicted_0
            )
            start_ext_idx += 1
        else:
            start_evicted = evicted_0
        chunk_cap = self._initial_chunk_tokens
        rem_decode = self._swa_new_tokens(req)
        late_tail = self.late_tail_window or 0
        memo: Dict[Tuple[int, int], int] = (
            _failed_memo if _failed_memo is not None else {}
        )
        track_ext_key = eviction_mode == "extend_alloc" and enable_overlap

        def _ext_key(ei: int) -> int:
            return (ei if ei < 2 else 2) if track_ext_key else 0

        def _shared_fits(pf: int, ps: int, full_add: int, swa_add: int) -> bool:
            return bool(
                can_reserve(
                    pf + full_add,
                    ps + swa_add,
                    full_evictable_tokens=0,
                    swa_evictable_tokens=0,
                    empty_pool=True,
                    require_token_slack=False,
                )
            )

        def _joint_cap(pf: int, ps: int, max_tokens: int) -> int:
            lo, hi = 0, max(0, max_tokens) // page_size
            while lo < hi:
                mid = (lo + hi + 1) // 2
                tokens = mid * page_size
                if _shared_fits(
                    pf,
                    ps,
                    tokens + page_size,
                    self.memory_budget.swa_tokens(tokens, 0, chunk_limit=None),
                ):
                    lo = mid
                else:
                    hi = mid - 1
            return lo * page_size

        def _pinned_swa_for(ceiled_pf: int, ev: int) -> int:
            if eviction_mode == "checkpoint" and pinned_cap is not None:
                return min(ceiled_pf, pinned_cap)
            if eviction_mode == "extend_alloc":
                return max(ceiled_pf - ev, 0)
            return max(ceiled_pf - evicted_0, 0)

        def _shared_eval(
            p: int, ev: int
        ) -> Tuple[bool, int, bool, int, int, int, int, int]:
            """Return (can_finish, max_nonfinal_step, shrunk, step_full, step_swa,
            base_limit, pinned_full, pinned_swa)."""
            r = full_len - p
            if r <= 0:
                return True, 0, False, 0, 0, 0, 0, 0
            pf = self.ceil_paged_tokens(p)
            ps = _pinned_swa_for(pf, ev)
            base_limit = int(chunk_cap) if chunk_cap is not None else r
            if base_limit <= 0:
                return False, 0, False, 0, 0, 0, pf, ps
            shrunk = False
            step_full = 0
            step_swa = 0
            if r <= base_limit:
                # Commit always debits ceil_paged_tokens(rem) + net_decode
                # (including exact_chunk_fill=True), so match paged debit here.
                paged_fin = self.ceil_paged_tokens(r)
                net_decode = self._net_decode_after_page_slack(r, rem_decode)
                fin_full = paged_fin + net_decode + page_size
                fin_swa = self.memory_budget.swa_tokens(
                    paged_fin, net_decode, chunk_limit=None
                )
                if _shared_fits(pf, ps, fin_full, fin_swa):
                    return True, 0, False, fin_full, fin_swa, base_limit, pf, ps
                cap = _joint_cap(pf, ps, max(0, r - 1))
                if cap <= 0:
                    return False, 0, True, 0, 0, base_limit, pf, ps
                avail = min(base_limit, cap)
                shrunk = True
            else:
                if not self.exact_chunk_fill:
                    aligned_end = (p + base_limit) // page_size * page_size
                    aligned_len = aligned_end - p
                    if aligned_len <= 0:
                        return False, 0, False, 0, 0, base_limit, pf, ps
                    fit_chunk_limit = self.ceil_paged_tokens(aligned_len)
                else:
                    fit_chunk_limit = self.ceil_paged_tokens(base_limit)
                step_full = fit_chunk_limit + page_size
                step_swa = self.memory_budget.swa_tokens(
                    fit_chunk_limit, 0, chunk_limit=None
                )
                if _shared_fits(pf, ps, step_full, step_swa):
                    avail = min(base_limit, fit_chunk_limit)
                else:
                    cap = _joint_cap(pf, ps, base_limit)
                    if cap <= 0:
                        return False, 0, True, 0, 0, base_limit, pf, ps
                    avail = min(base_limit, cap)
                    shrunk = True

            step_len = self._align_nonfinal_step(
                prefix_len=p, raw_len=min(r - 1, avail), rem=r
            )
            if step_len <= 0:
                return False, 0, shrunk, step_full, step_swa, base_limit, pf, ps
            # Verify exact paged step debit fits shared pool (guards unaligned
            # exact_chunk_fill / unaligned prefix rounding up by 1 page).
            paged_step = self.ceil_paged_tokens(step_len)
            s_full = paged_step + page_size
            s_swa = self.memory_budget.swa_tokens(paged_step, 0, chunk_limit=None)
            if not _shared_fits(pf, ps, s_full, s_swa):
                cap2 = _joint_cap(pf, ps, max(0, step_len - 1))
                if cap2 <= 0:
                    return False, 0, True, 0, 0, base_limit, pf, ps
                step_len = self._align_nonfinal_step(
                    prefix_len=p, raw_len=cap2, rem=r
                )
                if step_len <= 0:
                    return False, 0, True, 0, 0, base_limit, pf, ps
                paged_step = self.ceil_paged_tokens(step_len)
                s_full = paged_step + page_size
                s_swa = self.memory_budget.swa_tokens(
                    paged_step, 0, chunk_limit=None
                )
                if not _shared_fits(pf, ps, s_full, s_swa):
                    return False, 0, True, 0, 0, base_limit, pf, ps
                shrunk = True
            return False, step_len, shrunk, s_full, s_swa, base_limit, pf, ps

        cur_prefix = start_prefix
        evicted_swa = start_evicted
        ext_idx = start_ext_idx
        rem = start_rem
        tail_anchor: Optional[Tuple[int, int, int]] = None
        last_jump_guard = 0
        greedy_ok = True
        while rem > 0:
            if memo.get((cur_prefix, _ext_key(ext_idx)), -1) >= evicted_swa:
                greedy_ok = False
                break
            (
                can_finish,
                step_len,
                shrunk,
                step_full,
                step_swa,
                base_limit,
                pinned_full,
                pinned_swa,
            ) = _shared_eval(cur_prefix, evicted_swa)
            if can_finish:
                return True
            if step_len <= 0:
                greedy_ok = False
                break

            # Match ScheduleBatch.prepare_for_extend(): maybe_evict_swa() reads
            # pre-increment ext_idx BEFORE req.extend_batch_idx += 1.
            next_evicted = (
                self._advance_extend_swa_evicted(
                    evicted_swa,
                    cur_prefix,
                    ext_idx,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
                if (eviction_mode == "extend_alloc" and window is not None)
                else evicted_swa
            )
            next_ext_idx = ext_idx + 1
            next_prefix = cur_prefix + step_len
            next_rem = rem - step_len

            # O(log N) uniform-prefix fast-forward across identical full steps
            # leaving >= 2 * tail_guard runway before final-chunk / late-tail.
            tail_guard = base_limit + late_tail
            jump_guard = max(tail_guard * 2, tail_guard + page_size)
            last_jump_guard = max(last_jump_guard, jump_guard)
            if (
                not shrunk
                and next_rem > jump_guard
                and (
                    page_size <= 1
                    or (cur_prefix % page_size == 0 and step_len % page_size == 0)
                )
            ):
                next_pf = self.ceil_paged_tokens(next_prefix)
                next_ps = _pinned_swa_for(next_pf, next_evicted)
                d_pf = next_pf - pinned_full
                d_ps = next_ps - pinned_swa
                d_ev = next_evicted - evicted_swa
                steady = (
                    (
                        eviction_mode == "checkpoint"
                        and pinned_cap is not None
                        and pinned_swa == pinned_cap
                        and next_ps == pinned_cap
                    )
                    or (
                        eviction_mode == "extend_alloc"
                        and (not enable_overlap or ext_idx >= 2)
                        and d_ps == 0
                        and d_ev == step_len
                    )
                    or (eviction_mode == "none" and d_ps == d_pf)
                )
                if steady and d_pf > 0 and d_ps >= 0:
                    max_k = (next_rem - jump_guard - 1) // step_len
                    if max_k > 0:
                        if _shared_fits(
                            next_pf + (max_k - 1) * d_pf,
                            next_ps + (max_k - 1) * d_ps,
                            step_full,
                            step_swa,
                        ):
                            jump_k = max_k
                        else:
                            lo_k, hi_k = 0, max_k - 1
                            while lo_k < hi_k:
                                mid_k = (lo_k + hi_k + 1) // 2
                                if _shared_fits(
                                    next_pf + (mid_k - 1) * d_pf,
                                    next_ps + (mid_k - 1) * d_ps,
                                    step_full,
                                    step_swa,
                                ):
                                    lo_k = mid_k
                                else:
                                    hi_k = mid_k - 1
                            jump_k = lo_k
                        if jump_k > 0:
                            next_prefix += jump_k * step_len
                            next_rem -= jump_k * step_len
                            next_evicted += jump_k * d_ev
                            next_ext_idx += jump_k
                            tail_anchor = (next_prefix, next_evicted, next_ext_idx)

            cur_prefix = next_prefix
            rem = next_rem
            evicted_swa = next_evicted
            ext_idx = next_ext_idx
        if greedy_ok:
            return True

        # Greedy path stalled: run exact memoized backtracking over smaller
        # aligned non-final steps (mirroring live recovery in add_chunked_req).
        mamba_align = self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else 1
        step_delta = self.page_size if not self.exact_chunk_fill else 1
        if mamba_align > 1:
            step_delta = math.lcm(step_delta, mamba_align)

        def _next_smaller(p: int, r: int, cur_s: int) -> int:
            raw = (
                self._next_exact_fill_cand(
                    cur_s, prefix_len=p, rem_total=r, extra_align=mamba_align
                )
                if (self.exact_chunk_fill and page_size > 1)
                else cur_s - step_delta
            )
            nxt = self._align_nonfinal_step(prefix_len=p, raw_len=raw, rem=r)
            return nxt if 0 < nxt < cur_s else 0

        def _dfs_recover(root_p: int, root_ev: int, root_ei: int) -> bool:
            root_ek = _ext_key(root_ei)
            if memo.get((root_p, root_ek), -1) >= root_ev:
                return False
            can_fin, max_s, _, _, _, _, _, _ = _shared_eval(root_p, root_ev)
            if can_fin:
                return True
            if max_s <= 0:
                memo[(root_p, root_ek)] = max(
                    memo.get((root_p, root_ek), -1), root_ev
                )
                return False
            next_ev0 = (
                self._advance_extend_swa_evicted(
                    root_ev,
                    root_p,
                    root_ei,
                    window=window,
                    page_size=page_size,
                    enable_overlap=enable_overlap,
                    overlap_lag=overlap_lag,
                )
                if (eviction_mode == "extend_alloc" and window is not None)
                else root_ev
            )
            stack: List[List[int]] = [
                [root_p, root_ev, root_ei, root_ek, max_s, next_ev0, 1]
            ]
            budget_box = _work_budget if _work_budget is not None else [4_096]
            while stack:
                frame = stack[-1]
                fp, fev, fei, fek, s_cand, fnext_ev, fcomplete = frame
                if s_cand <= 0:
                    stack.pop()
                    if fcomplete:
                        prev_m = memo.get((fp, fek), -1)
                        if fev > prev_m:
                            memo[(fp, fek)] = fev
                    continue
                if budget_box[0] <= 0:
                    return False
                budget_box[0] -= 1
                frame[4] = _next_smaller(fp, full_len - fp, s_cand)
                cp = fp + s_cand
                if cp >= full_len:
                    return True
                cei = fei + 1
                cek = _ext_key(cei)
                if memo.get((cp, cek), -1) >= fnext_ev:
                    continue
                c_fin, c_max_s, _, _, _, _, _, _ = _shared_eval(cp, fnext_ev)
                if c_fin:
                    return True
                if c_max_s <= 0:
                    prev_cm = memo.get((cp, cek), -1)
                    if fnext_ev > prev_cm:
                        memo[(cp, cek)] = fnext_ev
                    continue
                c_next_ev = (
                    self._advance_extend_swa_evicted(
                        fnext_ev,
                        cp,
                        cei,
                        window=window,
                        page_size=page_size,
                        enable_overlap=enable_overlap,
                        overlap_lag=overlap_lag,
                    )
                    if (eviction_mode == "extend_alloc" and window is not None)
                    else fnext_ev
                )
                stack.append([cp, fnext_ev, cei, cek, c_max_s, c_next_ev, 1])
            return False

        if tail_anchor is not None:
            if _dfs_recover(tail_anchor[0], tail_anchor[1], tail_anchor[2]):
                return True
            if last_jump_guard > 0 and full_len - start_prefix > last_jump_guard * 2:
                return False
        return _dfs_recover(start_prefix, start_evicted, start_ext_idx)

    def _next_exact_fill_cand(
        self,
        cand: int,
        *,
        prefix_len: int,
        rem_total: int,
        extra_align: int = 1,
    ) -> int:
        """Next strictly smaller candidate below ``cand`` under exact_chunk_fill
        with page_size > 1, jumping directly across page-cost and late-tail
        boundaries instead of stepping 1 token at a time."""
        if cand <= 1:
            return 0
        ps = self.page_size
        best = 0
        b1 = ((cand - 1) // ps) * ps
        b2 = (((prefix_len + cand - 1) // ps) * ps) - prefix_len
        b3 = (rem_total - self.late_tail_window) if self.late_tail_window else 0
        for b in (b1, b2, b3):
            if b <= 0:
                continue
            if extra_align > 1:
                b = b // extra_align * extra_align
            if best < b < cand:
                best = b
        return best

    def _adjust_swa_first_chunk(
        self,
        req: Req,
        *,
        prefix_len: int,
        extend_len: int,
        full_len: int,
        truncation_align_size: Optional[int] = None,
    ) -> int:
        """Prevent admitting an unfinishable first chunk on non-ring / shared SWA.

        If `extend_len` pins enough SWA window that continuations cannot finish
        even on an idle pool under actual SWA release timing, shrink Chunk 0 to
        the largest aligned cut that finishes cleanly, or return `0` if no
        first chunk can finish so the caller defers with `NO_TOKEN`.
        """
        if (
            self.dllm_config is not None
            or not hasattr(self.memory_budget, "swa_tokens")
            or getattr(self.memory_budget, "req_ring", False)
        ):
            return extend_len
        is_shared = bool(self.memory_budget.load_back_needs_full_tokens)
        check_fn = (
            self._is_shared_swa_continuation_finishable
            if is_shared
            else self._is_nonring_swa_continuation_finishable
        )
        failed_memo: Dict[Tuple[int, int], int] = {}
        work_budget = [4_096]
        if check_fn(
            req,
            prefix_len=prefix_len,
            extend_len=extend_len,
            full_len=full_len,
            _failed_memo=failed_memo,
            _work_budget=work_budget,
        ):
            return extend_len
        step = self.page_size if not self.exact_chunk_fill else 1
        extra_align = 1
        if truncation_align_size is not None and truncation_align_size > 1:
            extra_align = math.lcm(extra_align, truncation_align_size)
        if self.mamba_chunk_grid > 1:
            extra_align = math.lcm(extra_align, self.mamba_chunk_grid)
        if extra_align > 1:
            step = math.lcm(step, extra_align)

        def _align_cand(raw_cand: int) -> int:
            if raw_cand <= 0:
                return 0
            c = raw_cand
            if not self.exact_chunk_fill:
                end = (prefix_len + c) // self.page_size * self.page_size
                c = end - prefix_len
                if c <= 0:
                    return 0
                if extra_align > 1:
                    c = c // extra_align * extra_align
                    if self.page_size > 1 and (prefix_len + c) % self.page_size != 0:
                        end = (prefix_len + c) // self.page_size * self.page_size
                        c = (end - prefix_len) // extra_align * extra_align
            elif extra_align > 1:
                c = c // extra_align * extra_align
            return c

        max_cand = (
            self._next_exact_fill_cand(
                extend_len,
                prefix_len=prefix_len,
                rem_total=full_len - prefix_len,
                extra_align=extra_align,
            )
            if (self.exact_chunk_fill and self.page_size > 1)
            else _align_cand(extend_len - step)
        )
        if max_cand <= 0:
            return 0

        # Sound O(1)/O(log N) upper-bound pruning: discard only cuts that cannot
        # satisfy even Pass 1's minimum 1-step allocation, then scan EVERY
        # remaining aligned cut descending (zero arbitrary candidate cutoff!).
        eviction_mode, window = self._swa_eviction_mode(req)
        evicted_0 = self._req_initial_swa_evicted(req)
        if eviction_mode == "extend_alloc" and window is not None:
            enable_overlap, overlap_lag = self._swa_overlap_config()
            evicted_1 = self._advance_extend_swa_evicted(
                evicted_0,
                prefix_len,
                int(getattr(req, "extend_batch_idx", 0) or 0),
                window=window,
                page_size=self.page_size,
                enable_overlap=enable_overlap,
                overlap_lag=overlap_lag,
            )
        else:
            evicted_1 = evicted_0

        if not is_shared:
            if eviction_mode != "checkpoint":
                size_swa = getattr(self.memory_budget.allocator, "size_swa", None)
                if size_swa is not None and size_swa > 0:
                    pass1_upper = (
                        int(size_swa) - self.page_size - 1 + evicted_1 - prefix_len
                    )
                    if pass1_upper <= 0:
                        return 0
                    if max_cand > pass1_upper:
                        max_cand = _align_cand(pass1_upper)
                        if max_cand <= 0:
                            return 0
        else:
            can_reserve = getattr(self.memory_budget.allocator, "can_reserve", None)
            if can_reserve is not None and bool(
                can_reserve(
                    0,
                    0,
                    full_evictable_tokens=0,
                    swa_evictable_tokens=0,
                    empty_pool=True,
                    require_token_slack=False,
                )
            ):
                min_step = self.page_size
                min_full = min_step + self.page_size
                min_swa = self.memory_budget.swa_tokens(
                    min_step, 0, chunk_limit=None
                )
                if not bool(
                    can_reserve(
                        self.ceil_paged_tokens(full_len) + self.page_size,
                        min_swa,
                        full_evictable_tokens=0,
                        swa_evictable_tokens=0,
                        empty_pool=True,
                        require_token_slack=False,
                    )
                ):
                    return 0
                pinned_cap = (
                    self.ceil_paged_tokens(window)
                    if (eviction_mode == "checkpoint" and window is not None)
                    else None
                )

                def _pass1_min_fits(c_val: int) -> bool:
                    pf1 = self.ceil_paged_tokens(prefix_len + c_val)
                    ps1 = (
                        min(pf1, pinned_cap)
                        if (eviction_mode == "checkpoint" and pinned_cap is not None)
                        else max(pf1 - evicted_1, 0)
                    )
                    return bool(
                        can_reserve(
                            pf1 + min_full,
                            ps1 + min_swa,
                            full_evictable_tokens=0,
                            swa_evictable_tokens=0,
                            empty_pool=True,
                            require_token_slack=False,
                        )
                    )

                if not _pass1_min_fits(max_cand):
                    lo_c, hi_c = 0, max_cand
                    while lo_c < hi_c:
                        mid_c = (lo_c + hi_c + 1) // 2
                        if _pass1_min_fits(mid_c):
                            lo_c = mid_c
                        else:
                            hi_c = mid_c - 1
                    max_cand = _align_cand(lo_c)
                    if max_cand <= 0:
                        return 0

        cand = max_cand
        while cand > 0:
            if check_fn(
                req,
                prefix_len=prefix_len,
                extend_len=cand,
                full_len=full_len,
                _failed_memo=failed_memo,
                _work_budget=work_budget,
            ):
                return cand
            if self.exact_chunk_fill and self.page_size > 1:
                next_cand = self._next_exact_fill_cand(
                    cand,
                    prefix_len=prefix_len,
                    rem_total=full_len - prefix_len,
                    extra_align=extra_align,
                )
            else:
                next_cand = _align_cand(cand - step)
            if next_cand >= cand:
                break
            cand = next_cand
        return 0

    def _can_allocate_chunked_first_pass(
        self,
        req: Req,
        *,
        sel_paged: int,
        sel_full_immediate: int,
    ) -> bool:
        """Verify live pool capacity for committing a chunked Pass 0
        (``max_new_tokens == 0``) of ``sel_paged`` tokens without overdraw."""
        if self.memory_budget.load_back_needs_full_tokens:
            can_reserve = getattr(self.memory_budget.allocator, "can_reserve", None)
            if can_reserve is None:
                return True
            sel_swa = self.memory_budget.swa_tokens(
                sel_paged, 0, chunk_limit=None
            )
            return bool(
                can_reserve(
                    sel_full_immediate + self.memory_budget.total_offset,
                    sel_swa + self.memory_budget.swa_offset,
                    full_evictable_tokens=self.tree_cache.full_evictable_size(),
                    swa_evictable_tokens=self.tree_cache.swa_evictable_size(),
                    empty_pool=False,
                    require_token_slack=False,
                )
            )
        if sel_full_immediate > min(
            self.memory_budget.remaining_current,
            self.memory_budget.remaining_total,
        ):
            return False
        if hasattr(self.memory_budget, "swa_tokens"):
            sel_swa = self.memory_budget.swa_tokens(
                sel_paged, 0, chunk_limit=None
            )
            if sel_swa > self.memory_budget.remaining_swa:
                return False
        return True

    def _bound_ignore_eos_swa_permanent_shortfall(
        self,
        req: Req,
        *,
        cand_extend_input_len: int,
        budget_extend_len: int,
        paged_input: int,
        rem_decode: int,
        budget_chunk_limit: Optional[int],
        mamba_gap: int,
        slot_reserve: int,
    ) -> Optional[int]:
        """For permanent SWA / SharedSWA shortfalls in ``add_one_req_ignore_eos``,
        return the live-budget-bounded Pass-0 chunk cap so ``_adjust_swa_first_chunk``
        can search feasible first cuts. Returns ``None`` on transient pressure
        (preserving deferral) or when no live chunk can fit."""
        if (
            self.dllm_config is not None
            or self.rem_chunk_tokens is None
            or self.rem_chunk_tokens <= 0
            or req.prefix_len != 0
            or cand_extend_input_len <= 1
            or not hasattr(self.memory_budget, "swa_tokens")
            or getattr(self.memory_budget, "req_ring", False)
        ):
            return None

        max_raw_chunk = min(int(self.rem_chunk_tokens), cand_extend_input_len - 1)
        if not self.exact_chunk_fill and self.page_size > 1:
            max_raw_chunk = max_raw_chunk // self.page_size * self.page_size
        if max_raw_chunk <= 0:
            return None

        # Match can_allocate_prefill's exact paged budget_extend_len whenever
        # already chunked OR when the prompt exceeds the sliding window (so
        # chunking genuinely evicts SWA pages and zero raw-vs-paged gap can
        # stall an idle pool). For whole-in-window prompts, preserve raw check
        # parity with SharedSWAPrefillBudget.check_prefill:414 (R4 P2).
        window = getattr(self.tree_cache, "sliding_window_size", None)
        can_evict_by_chunking = (
            window is not None and window > 0 and budget_extend_len > window
        )
        empty_extend = (
            budget_extend_len
            if (budget_chunk_limit is not None or can_evict_by_chunking)
            else cand_extend_input_len
        )

        if self.memory_budget.load_back_needs_full_tokens:
            can_reserve = getattr(self.memory_budget.allocator, "can_reserve", None)
            if can_reserve is None or not bool(
                can_reserve(
                    0,
                    0,
                    full_evictable_tokens=0,
                    swa_evictable_tokens=0,
                    empty_pool=True,
                    require_token_slack=False,
                )
            ):
                return None
            # Only permanent shortfalls (failing even on an empty pool) may shrink;
            # transient pressure returns None to preserve deferral.
            full_empty = empty_extend + rem_decode + self.page_size
            swa_empty = self.memory_budget.swa_tokens(
                empty_extend, rem_decode, chunk_limit=budget_chunk_limit
            )
            if bool(
                can_reserve(
                    full_empty,
                    swa_empty,
                    full_evictable_tokens=0,
                    swa_evictable_tokens=0,
                    empty_pool=True,
                    require_token_slack=False,
                )
            ):
                return None
            step_unit = 1 if self.exact_chunk_fill else self.page_size

            def _live_chunk_fits(tokens: int) -> bool:
                sel_paged = self.ceil_paged_tokens(tokens)
                sel_full = (
                    sel_paged
                    + self.per_req_token_overhead
                    + mamba_gap
                    + self._request_slot_reserve_for_req(
                        req, extend_input_len=tokens
                    )
                )
                return self._can_allocate_chunked_first_pass(
                    req, sel_paged=sel_paged, sel_full_immediate=sel_full
                )

            if _live_chunk_fits(max_raw_chunk):
                return max_raw_chunk
            lo_u, hi_u = 0, max_raw_chunk // step_unit
            while lo_u < hi_u:
                mid_u = (lo_u + hi_u + 1) // 2
                if _live_chunk_fits(mid_u * step_unit):
                    lo_u = mid_u
                else:
                    hi_u = mid_u - 1
            return lo_u * step_unit if lo_u > 0 else None

        # Separate-pool or all-SWA SWAPrefillBudget.
        all_swa = bool(getattr(self.memory_budget, "all_swa", False))
        if not all_swa and paged_input > min(
            self.memory_budget.remaining_current,
            self.memory_budget.remaining_total,
        ):
            # Full-KV pool cannot be reclaimed mid-request by chunking SWA.
            return None
        size_swa = getattr(self.memory_budget.allocator, "size_swa", None)
        if size_swa is None or size_swa <= 0:
            return None
        swa_empty = self.memory_budget.swa_tokens(
            empty_extend, rem_decode, chunk_limit=budget_chunk_limit
        )
        is_permanent = swa_empty > int(size_swa) or (
            all_swa
            and (
                empty_extend
                + self.per_req_token_overhead
                + mamba_gap
                + slot_reserve
                > int(size_swa)
            )
        )
        if not is_permanent:
            return None

        live_swa_budget = int(self.memory_budget.remaining_swa) - self.page_size
        if live_swa_budget <= 0:
            return None
        # Pass-0 commit always debits ceil_paged_tokens(trunc_len), so cap to a
        # full page multiple of live capacity even when exact_chunk_fill is True.
        live_swa_budget = live_swa_budget // self.page_size * self.page_size
        if all_swa:
            slot_res_upper = self._request_slot_reserve_for_req(
                req, extend_input_len=max_raw_chunk
            )
            live_phys = (
                min(
                    int(self.memory_budget.remaining_current),
                    int(self.memory_budget.remaining_total),
                )
                - self.per_req_token_overhead
                - mamba_gap
                - slot_res_upper
            )
            live_phys = (
                live_phys // self.page_size * self.page_size if live_phys > 0 else 0
            )
            live_swa_budget = min(live_swa_budget, live_phys)
        live_cap = min(max_raw_chunk, live_swa_budget)
        if not self.exact_chunk_fill and self.page_size > 1:
            live_cap = live_cap // self.page_size * self.page_size
        return live_cap if live_cap > 0 else None

    def _check_prefill_budget(
        self,
        req: Req,
        *,
        extend_input_len: int,
        total_tokens: int,
        swa_host_hit_length: int,
        chunk_limit: Optional[int],
    ) -> tuple[bool, Optional[int]]:
        input_tokens = len(req.full_untruncated_fill_ids)
        if self.memory_budget.load_back_needs_full_tokens:
            window = getattr(self.tree_cache, "sliding_window_size", None)
            if window is not None and window > 0 and extend_input_len > window:
                input_tokens = max(input_tokens, req.prefix_len + extend_input_len)
        return self.memory_budget.check_prefill(
            extend_input_len=extend_input_len,
            total_tokens=total_tokens,
            max_new_tokens=self._swa_new_tokens(req),
            input_tokens=input_tokens,
            swa_host_hit_length=swa_host_hit_length,
            chunk_limit=chunk_limit,
            auxiliary_swa_host_hit_length=req.auxiliary_swa_host_hit_length,
        )

    def _mamba_gap_budget_for_req(
        self, req: Req, *, include_host_hit: bool = False
    ) -> int:
        """Reserve full-token equivalents for shared-pool Mamba state slots.

        Admission includes the host checkpoint before load-back binds the
        request slot. Continuing chunks only need the request-state budget;
        their host-hit metadata may still describe an already consumed hit.
        Tracking buffers and radix CoW headroom are not included here.
        """
        if not self._mamba_slot_cost:
            return 0
        slots = int(not req.kv.holds_mamba)
        if include_host_hit:
            slots += req.mamba_host_hit_length
        return slots * self._mamba_slot_cost

    def _request_slot_reserve_for_req(
        self, req: Req, *, extend_input_len: Optional[int] = None
    ) -> int:
        if extend_input_len is None:
            extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        return self.token_to_kv_pool_allocator.request_slot_reserve(
            has_req_pool_slot=req.kv.req_pool_idx is not None,
            prefill_tokens=req.prefix_len + extend_input_len,
        )

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    def floor_chunked_tokens(self, trunc_len: int, remaining: int) -> int:
        """Round a *truncated* chunk down to the mamba kernel chunk grid.

        The chunk that finishes a request may stop anywhere, so only shorten
        when `trunc_len` really is a cut. Leave the cut alone when rounding
        would empty it: making no progress is worse than losing a donation.
        """
        if self.mamba_chunk_grid <= 1 or trunc_len >= remaining:
            return trunc_len
        return trunc_len // self.mamba_chunk_grid * self.mamba_chunk_grid or trunc_len

    def budget_state(self):
        no_token = not self.memory_budget.has_capacity()
        # Gate new mamba slots separately: rem_total_tokens' full_evictable can't
        # cover a mamba slot, which needs mamba-recoverable bytes (see __init__).
        if not no_token and self.rem_mamba_slots is not None:
            no_token = self.rem_mamba_slots <= 0
        if no_token:
            return AddReqResult.NO_TOKEN

        if self.rem_input_tokens <= 0:
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER
        else:
            if self.rem_chunk_tokens is not None and self.rem_chunk_tokens <= 0:
                return AddReqResult.OTHER

        return AddReqResult.CONTINUE

    def _update_prefill_budget(
        self,
        prefix_len: int,
        extend_input_len: int,
        max_new_tokens: int,
        retracted_stain: bool,
        mamba_gap_reserve: int = 0,
        request_slot_reserve: int = 0,
        is_chunked_continuation: bool = False,
        replay_len: int = 0,
    ):
        """Charge one admitted request against the prefill budgets.

        The compute budgets (`rem_chunk_tokens`, `rem_input_tokens`,
        `rem_dllm_tokens`) take the rows the step runs: the extend, plus
        `replay_len` cached tokens that encoder replay recomputes. The KV
        budgets take only the page-ceiled extend. Exact-chunk-fill bills the
        compute budgets the raw extend instead, all alike, so none runs out
        first with rounding slack unspent.
        """
        # TODO(lsyin): check this workaround logic, which only ensures the prefill will not out of memory, and may be too conservative
        raw_extend_input_len = extend_input_len
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        compute_charge = (
            raw_extend_input_len
            if (self.exact_chunk_fill or self.exact_compute_budget_256)
            else extend_input_len
        ) + replay_len

        self.memory_budget.reserve(
            extend_input_len,
            max_new_tokens,
            # reserve() already charges one page; add the remaining shard pages.
            extra_tokens=(
                mamba_gap_reserve
                + request_slot_reserve
                + self.per_req_token_overhead
                - self.page_size
            ),
            # extend_input_len is already the exact committed page-ceiled pass
            # allocation; never let a smaller rem_chunk_tokens clamp physical
            # SWA/KV page reservations below what this pass actually allocates.
            chunk_limit=None,
            is_chunked_continuation=is_chunked_continuation,
        )
        # Debit every reserved state slot, including the load-back checkpoint.
        if mamba_gap_reserve and self.rem_mamba_slots is not None:
            self.rem_mamba_slots -= mamba_gap_reserve // self._mamba_slot_cost
        self.rem_input_tokens -= compute_charge

        if self.dllm_config is not None:
            self.rem_dllm_tokens -= compute_charge
        elif self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= compute_charge

        # reprocessed_log_* is a subset of log_*; metrics_reporter subtracts it
        # when computing the first-attempt prefix cache hit rate.
        self.log_hit_tokens += prefix_len
        self.log_input_tokens += raw_extend_input_len
        self.log_replay_tokens += replay_len
        if retracted_stain:
            self.reprocessed_log_hit_tokens += prefix_len
            self.reprocessed_log_input_tokens += raw_extend_input_len

    def _replay_len(self, req: Req, prefix_len: int) -> int:
        if (
            get_exec().features.enable_encoder_swa_bounded_replay
            and encoder_swa_replay.resets_swa_window(req)
        ):
            return encoder_swa_replay.replay_len(prefix_len)
        return 0

    def _account_prefill_cache_admission(self, req: Req, prefix_len: int) -> None:
        if req.retracted_stain:
            # Retraction attribution is intentionally omitted for now; discard
            # its lifecycle state so a later abort cannot report it as a drop.
            self.tree_cache.discard_storage_prefetch_accounting(
                req.cache_request_handle
            )
            self.tree_cache.finish_storage_prefetch_admission(
                req.cache_request_handle, fulfilled_tokens=0, reason=None
            )
            return

        if prefix_len > 0:
            device_hit, host_hit, storage_hit = split_cached_prefix_by_tier(
                prefix_len=prefix_len,
                host_hit_len=req.materialized_host_hit_len(),
                storage_hit_len=req.storage_hit_length,
                storage_hit_start=req.storage_hit_start,
                host_hit_is_storage=req.host_hit_is_storage,
            )
            self.log_device_hit_tokens += device_hit
            self.log_host_hit_tokens += host_hit
            self.log_storage_hit_tokens += storage_hit

        fulfilled_storage_hit = req.fulfilled_storage_hit_len(prefix_len)
        reason = None
        if fulfilled_storage_hit < req.storage_hit_length:
            reason = (
                "device_capacity"
                if req.needs_host_load_back()
                and req.host_loaded_length < req.host_hit_length
                else "cache_admission_shortfall"
            )
        self.tree_cache.finish_storage_prefetch_admission(
            req.cache_request_handle,
            fulfilled_tokens=fulfilled_storage_hit,
            reason=reason,
        )

    def _get_dllm_remain_tokens(self, req: Optional[Req] = None) -> int:
        _rem_tokens = min(self.rem_dllm_tokens, int(self.rem_total_tokens))
        if not (
            self.dllm_config.requires_separate_context_encoding
            and req is not None
            and req.is_dllm_prefill()
        ):
            _rem_tokens = min(_rem_tokens, self.dllm_block_size)
        if _rem_tokens <= 0:
            _rem_tokens = self.rem_dllm_tokens

        if self.dllm_config.requires_separate_context_encoding:
            _rem_tokens = min(_rem_tokens, int(self.cur_rem_tokens) - self.page_size)
            if self.is_hybrid_swa:
                _rem_tokens = min(
                    _rem_tokens, int(self.memory_budget.remaining_swa) - self.page_size
                )
        return _rem_tokens

    def _get_dllm_extend_len(self, req: Req, prefix_len: int) -> int:
        if self.dllm_config.requires_separate_context_encoding:
            remaining = (
                req.dllm_block_offset - prefix_len
                if req.is_dllm_prefill()
                else len(req.full_untruncated_fill_ids) - prefix_len
            )
            limit = self.rem_dllm_tokens
            if not req.is_dllm_prefill():
                limit = min(limit, self.dllm_block_size)
            trunc_len = min(limit, remaining)
        else:
            trunc_len = (
                min(self.rem_dllm_tokens, self.dllm_block_size)
                // self.page_size
                * self.page_size
            )

        return trunc_len

    def _add_dllm_req(self, req: Req):
        prefix_len = req.prefix_len
        trunc_len = self._get_dllm_extend_len(req, prefix_len)
        req.extend_end = prefix_len + trunc_len

        self.can_run_list.append(req)

        self._update_prefill_budget(
            prefix_len,
            trunc_len,
            0,
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
            replay_len=self._replay_len(req, prefix_len),
        )
        self._account_prefill_cache_admission(req, prefix_len)

    def _kv_shard_reserve_scratch(self, prefix_len: int, extend_len: int) -> bool:
        """Reserve scratch or return False to defer; no-op when sharding is off.

        Prefixes use N * sum_i ceil(prefix_pages_i / N) pages; extends use
        sum_i ceil(extend_i / ps). A request must fit an empty batch or raise.
        """
        if self.kv_shard_scratch_spec is None:
            return True
        ps = self.kv_shard_granule
        shard_size = self.kv_shard_size
        block = self.kv_shard_block_bound_pages + -(-(prefix_len // ps) // shard_size)
        chunk = self.kv_shard_chunk_pages + -(-extend_len // ps)
        if (
            shard_size * block * ps > self.kv_shard_scratch_spec.max_prefix_tokens
            or chunk * ps > self.kv_shard_scratch_spec.chunk_tokens
        ):
            if self.kv_shard_block_bound_pages == 0 and self.kv_shard_chunk_pages == 0:
                # Deferring a request that cannot fit an empty batch would livelock.
                raise RuntimeError(
                    "request cannot fit the sharded assembly scratch even in "
                    f"an empty batch (prefix_len={prefix_len}, extend_len="
                    f"{extend_len}, max_prefix_tokens="
                    f"{self.kv_shard_scratch_spec.max_prefix_tokens}, "
                    f"chunk_tokens={self.kv_shard_scratch_spec.chunk_tokens}); "
                    "KV sharding requires chunked prefill sized within the "
                    "assembly scratch"
                )
            return False
        self.kv_shard_block_bound_pages = block
        self.kv_shard_chunk_pages = chunk
        return True

    def add_dllm_staging_req(self, req: Req):
        assert self.dllm_config is not None
        _rem_tokens = self._get_dllm_remain_tokens(req)

        if _rem_tokens <= 0:
            return AddReqResult.NO_TOKEN

        # Truncate input length to available tokens and update request metadata
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if (
            self.dllm_config.requires_separate_context_encoding
            and req.is_dllm_prefill()
        ):
            cand_extend_input_len = min(
                cand_extend_input_len,
                req.dllm_block_offset - req.prefix_len,
            )
        if (
            req.dllm_incomplete_ids
            or (
                self.dllm_config.requires_separate_context_encoding
                and not req.is_dllm_prefill()
            )
        ) and cand_extend_input_len > _rem_tokens:
            return AddReqResult.NO_TOKEN
        truncated = cand_extend_input_len > _rem_tokens
        new_len = min(cand_extend_input_len, _rem_tokens)
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)

        # Update budget: reserve remaining decode tokens only if not truncated
        max_new_tokens = self._swa_new_tokens(req) if not truncated else 0
        self._update_prefill_budget(
            0,
            req.extend_len,
            max_new_tokens,
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
        )

        # Return based on remaining token availability
        return (
            AddReqResult.NO_TOKEN
            if self._get_dllm_remain_tokens(req) <= 0
            else AddReqResult.CONTINUE
        )

    def _has_occupied_chunked_slot(self, has_chunked_req: bool = False) -> bool:
        """True if either an active continuing chunked request or a newly
        admitted partial request in this pass already owns the single chunked slot."""
        return bool(
            has_chunked_req
            or self._has_active_chunked_req
            or (self.new_chunked_req is not None)
        )

    def _align_continuation_nonfinal(
        self,
        req: Req,
        *,
        raw_len: int,
        cand_extend_input_len: int,
    ) -> int:
        """Align a strictly non-final continuation length to mamba grid,
        page-aligned end (unless exact_chunk_fill), and late_tail_window."""
        if raw_len <= 0:
            return 0
        c = min(raw_len, cand_extend_input_len - 1)
        if c <= 0:
            return 0
        if self.late_tail_window:
            c = late_tail_safe_chunk_len(
                remaining=cand_extend_input_len,
                budget=c,
                window=self.late_tail_window,
            )
            if c <= 0:
                return 0
        c = self.floor_chunked_tokens(c, cand_extend_input_len)
        if self.dllm_config is None and self.page_size > 1 and not self.exact_chunk_fill:
            end = (req.prefix_len + c) // self.page_size * self.page_size
            c = end - req.prefix_len
            if self.late_tail_window and c > 0:
                safe_len = late_tail_safe_chunk_len(
                    remaining=cand_extend_input_len,
                    budget=c,
                    window=self.late_tail_window,
                )
                if safe_len < c:
                    end = (
                        (req.prefix_len + safe_len)
                        // self.page_size
                        * self.page_size
                    )
                    c = end - req.prefix_len
        return c if 0 < c < cand_extend_input_len else 0

    def _continuation_step_fits_live(
        self,
        req: Req,
        *,
        new_len: int,
        truncated: bool,
        rem_decode: int,
        mamba_gap_reserve: int,
    ) -> tuple[bool, int, int]:
        """Verify live pool capacity for committing a continuation chunk of
        ``new_len`` tokens without overdraw across single-pool, SWA, and SharedSWA."""
        request_slot_reserve = self._request_slot_reserve_for_req(
            req, extend_input_len=new_len
        )
        paged_new_len = self.ceil_paged_tokens(new_len)
        cont_net_decode = (
            0
            if truncated
            else self._net_decode_after_page_slack(new_len, rem_decode)
        )
        immediate_paged_demand = (
            paged_new_len
            + self.per_req_token_overhead
            + mamba_gap_reserve
            + request_slot_reserve
        )
        if self.dllm_config is None:
            if self.memory_budget.load_back_needs_full_tokens:
                can_reserve = getattr(
                    self.memory_budget.allocator, "can_reserve", None
                )
                if can_reserve is not None:
                    cont_swa = self.memory_budget.swa_tokens(
                        paged_new_len,
                        cont_net_decode,
                        chunk_limit=None,
                    )
                    if not bool(
                        can_reserve(
                            immediate_paged_demand
                            + cont_net_decode
                            + self.memory_budget.total_offset,
                            cont_swa + self.memory_budget.swa_offset,
                            full_evictable_tokens=self.tree_cache.full_evictable_size(),
                            swa_evictable_tokens=self.tree_cache.swa_evictable_size(),
                            empty_pool=False,
                            require_token_slack=False,
                        )
                    ):
                        return False, request_slot_reserve, cont_net_decode
            else:
                if immediate_paged_demand > int(self.cur_rem_tokens):
                    return False, request_slot_reserve, cont_net_decode
                if hasattr(self.memory_budget, "swa_tokens") and not getattr(
                    self.memory_budget, "req_ring", False
                ):
                    cont_swa_demand = self.memory_budget.swa_tokens(
                        paged_new_len,
                        cont_net_decode,
                        chunk_limit=None,
                    )
                    if cont_swa_demand > int(self.memory_budget.remaining_swa):
                        return False, request_slot_reserve, cont_net_decode
        if request_slot_reserve and not self.memory_budget.can_allocate_prefill(
            paged_input=(
                paged_new_len
                + self.per_req_token_overhead
                + request_slot_reserve
            ),
            extend_input_len=paged_new_len,
            max_new_tokens=cont_net_decode,
            chunk_limit=None,
        ):
            return False, request_slot_reserve, cont_net_decode
        return True, request_slot_reserve, cont_net_decode

    def _select_swa_continuation_recovery_len(
        self,
        req: Req,
        *,
        max_raw: int,
        cand_extend_input_len: int,
        rem_decode: int,
        mamba_gap_reserve: int,
    ) -> int:
        """Find the largest aligned non-final continuation length ``<= max_raw``
        that BOTH fits live budget and can finish remaining passes on an idle
        pool (recovering when temporary peer pressure shifted chunk phases)."""
        if (
            self.dllm_config is not None
            or not hasattr(self.memory_budget, "swa_tokens")
            or getattr(self.memory_budget, "req_ring", False)
            or cand_extend_input_len <= 1
            or max_raw <= 0
        ):
            return 0
        full_len = len(req.full_untruncated_fill_ids)
        is_shared = bool(self.memory_budget.load_back_needs_full_tokens)
        check_fn = (
            self._is_shared_swa_continuation_finishable
            if is_shared
            else self._is_nonring_swa_continuation_finishable
        )
        cand_hi = self._align_continuation_nonfinal(
            req,
            raw_len=min(max_raw, cand_extend_input_len - 1),
            cand_extend_input_len=cand_extend_input_len,
        )
        if cand_hi <= 0:
            return 0

        step = self.page_size if not self.exact_chunk_fill else 1
        if self.mamba_chunk_grid > 1:
            step = math.lcm(step, self.mamba_chunk_grid)

        def _fits_live(c_val: int) -> bool:
            ok, _, _ = self._continuation_step_fits_live(
                req,
                new_len=c_val,
                truncated=True,
                rem_decode=rem_decode,
                mamba_gap_reserve=mamba_gap_reserve,
            )
            return ok

        if not _fits_live(cand_hi):
            lo_s, hi_s = 0, cand_hi // step
            best_live = 0
            while lo_s < hi_s:
                mid_s = (lo_s + hi_s + 1) // 2
                c_mid = self._align_continuation_nonfinal(
                    req,
                    raw_len=mid_s * step,
                    cand_extend_input_len=cand_extend_input_len,
                )
                if c_mid > 0 and _fits_live(c_mid):
                    lo_s = mid_s
                    best_live = c_mid
                else:
                    hi_s = mid_s - 1
            if best_live <= 0:
                c_min = self._align_continuation_nonfinal(
                    req,
                    raw_len=min(cand_hi, step),
                    cand_extend_input_len=cand_extend_input_len,
                )
                if c_min > 0 and _fits_live(c_min):
                    best_live = c_min
            if best_live <= 0:
                return 0
            cand_hi = best_live

        failed_memo: Dict[Tuple[int, int], int] = {}
        work_budget = [4_096]
        if check_fn(
            req,
            prefix_len=req.prefix_len,
            extend_len=cand_hi,
            full_len=full_len,
            _failed_memo=failed_memo,
            _work_budget=work_budget,
        ):
            return cand_hi

        # Reuse the same sound Pass-1 upper-bound pruning as _adjust_swa_first_chunk
        # before scanning descending aligned cuts.
        prefix_len = req.prefix_len
        eviction_mode, window = self._swa_eviction_mode(req)
        evicted_0 = self._req_initial_swa_evicted(req)
        if eviction_mode == "extend_alloc" and window is not None:
            enable_overlap, overlap_lag = self._swa_overlap_config()
            evicted_1 = self._advance_extend_swa_evicted(
                evicted_0,
                prefix_len,
                int(getattr(req, "extend_batch_idx", 0) or 0),
                window=window,
                page_size=self.page_size,
                enable_overlap=enable_overlap,
                overlap_lag=overlap_lag,
            )
        else:
            evicted_1 = evicted_0

        mamba_align = self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else 1
        cand = self._align_continuation_nonfinal(
            req,
            raw_len=(
                self._next_exact_fill_cand(
                    cand_hi,
                    prefix_len=prefix_len,
                    rem_total=cand_extend_input_len,
                    extra_align=mamba_align,
                )
                if (self.exact_chunk_fill and self.page_size > 1)
                else cand_hi - step
            ),
            cand_extend_input_len=cand_extend_input_len,
        )
        if cand <= 0:
            return 0

        if not is_shared:
            if eviction_mode != "checkpoint":
                size_swa = getattr(self.memory_budget.allocator, "size_swa", None)
                if size_swa is not None and size_swa > 0:
                    pass1_upper = (
                        int(size_swa) - self.page_size - 1 + evicted_1 - prefix_len
                    )
                    if pass1_upper <= 0:
                        return 0
                    if cand > pass1_upper:
                        cand = self._align_continuation_nonfinal(
                            req,
                            raw_len=pass1_upper,
                            cand_extend_input_len=cand_extend_input_len,
                        )
                        if cand <= 0:
                            return 0
        else:
            can_reserve = getattr(self.memory_budget.allocator, "can_reserve", None)
            if can_reserve is not None and bool(
                can_reserve(
                    0,
                    0,
                    full_evictable_tokens=0,
                    swa_evictable_tokens=0,
                    empty_pool=True,
                    require_token_slack=False,
                )
            ):
                min_step = self.page_size
                min_full = min_step + self.page_size
                min_swa = self.memory_budget.swa_tokens(
                    min_step, 0, chunk_limit=None
                )
                if not bool(
                    can_reserve(
                        self.ceil_paged_tokens(full_len) + self.page_size,
                        min_swa,
                        full_evictable_tokens=0,
                        swa_evictable_tokens=0,
                        empty_pool=True,
                        require_token_slack=False,
                    )
                ):
                    return 0
                pinned_cap = (
                    self.ceil_paged_tokens(window)
                    if (eviction_mode == "checkpoint" and window is not None)
                    else None
                )

                def _pass1_min_fits(c_val: int) -> bool:
                    pf1 = self.ceil_paged_tokens(prefix_len + c_val)
                    ps1 = (
                        min(pf1, pinned_cap)
                        if (eviction_mode == "checkpoint" and pinned_cap is not None)
                        else max(pf1 - evicted_1, 0)
                    )
                    return bool(
                        can_reserve(
                            pf1 + min_full,
                            ps1 + min_swa,
                            full_evictable_tokens=0,
                            swa_evictable_tokens=0,
                            empty_pool=True,
                            require_token_slack=False,
                        )
                    )

                if not _pass1_min_fits(cand):
                    lo_c, hi_c = 0, cand
                    while lo_c < hi_c:
                        mid_c = (lo_c + hi_c + 1) // 2
                        if _pass1_min_fits(mid_c):
                            lo_c = mid_c
                        else:
                            hi_c = mid_c - 1
                    cand = self._align_continuation_nonfinal(
                        req,
                        raw_len=lo_c,
                        cand_extend_input_len=cand_extend_input_len,
                    )
                    if cand <= 0:
                        return 0

        while cand > 0:
            if _fits_live(cand) and check_fn(
                req,
                prefix_len=prefix_len,
                extend_len=cand,
                full_len=full_len,
                _failed_memo=failed_memo,
                _work_budget=work_budget,
            ):
                return cand
            next_raw = (
                self._next_exact_fill_cand(
                    cand,
                    prefix_len=prefix_len,
                    rem_total=cand_extend_input_len,
                    extra_align=mamba_align,
                )
                if (self.exact_chunk_fill and self.page_size > 1)
                else cand - step
            )
            next_cand = self._align_continuation_nonfinal(
                req,
                raw_len=next_raw,
                cand_extend_input_len=cand_extend_input_len,
            )
            if next_cand >= cand:
                break
            cand = next_cand
        return 0

    def add_chunked_req(self, req: Req):
        def _park_chunked_req() -> Req:
            if self.rem_chunk_tokens is not None:
                self.rem_chunk_tokens = 0
            self._has_active_chunked_req = True
            return req

        mamba_gap_reserve = self._mamba_gap_budget_for_req(req)
        if self.dllm_config is not None:
            _rem_tokens = self._get_dllm_remain_tokens(req)
        else:
            _rem_tokens = self.memory_budget.available_chunk_tokens(
                self.rem_chunk_tokens
            )
            if _rem_tokens is None or _rem_tokens <= 0:
                return _park_chunked_req()
            if not self.memory_budget.load_back_needs_full_tokens:
                # Single/separate-pool continuations must fit within actual immediate
                # physical KV capacity (free + evictable, ignoring future decode
                # reservations in remaining_total so progress is preserved when only
                # remaining_total <= 0).
                phys_cap = (
                    int(self.cur_rem_tokens)
                    - self.per_req_token_overhead
                    - mamba_gap_reserve
                )
                phys_paged_cap = (
                    phys_cap // self.page_size * self.page_size if phys_cap > 0 else 0
                )
                if phys_paged_cap <= 0:
                    return _park_chunked_req()
                _rem_tokens = min(_rem_tokens, phys_paged_cap)
            if self.kv_shard_granule:
                # Align the absolute boundary to keep pages within one scratch region.
                # If no budget remains, use a full chunk to make progress.
                prefix_len = req.prefix_len
                floored = (
                    prefix_len + _rem_tokens
                ) // self.kv_shard_granule * self.kv_shard_granule - prefix_len
                _rem_tokens = floored if floored > 0 else self.rem_chunk_tokens

        if self.chunked_req_limit is not None:
            assert self.chunked_req_limit > 0
            _rem_tokens = min(_rem_tokens, self.chunked_req_limit)

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        rem_decode = self._swa_new_tokens(req)
        if self.dllm_config is None:
            # Always fit against the exact page-ceiled KV/SWA debit committed by
            # _update_prefill_budget (including exact_chunk_fill=True on SharedSWA).
            if cand_extend_input_len <= _rem_tokens:
                fit_extend = self.ceil_paged_tokens(cand_extend_input_len)
                fit_chunk_limit = self.ceil_paged_tokens(_rem_tokens)
                fit_max_new = self._net_decode_after_page_slack(
                    cand_extend_input_len, rem_decode
                )
            else:
                if not self.exact_chunk_fill:
                    aligned_end = (
                        (req.prefix_len + _rem_tokens)
                        // self.page_size
                        * self.page_size
                    )
                    aligned_len = aligned_end - req.prefix_len
                    if aligned_len <= 0:
                        return _park_chunked_req()
                    fit_chunk_limit = self.ceil_paged_tokens(aligned_len)
                else:
                    fit_chunk_limit = self.ceil_paged_tokens(_rem_tokens)
                # Guaranteed truncated continuation: commit debits 0 decode tokens,
                # so ensure fit_chunk treats this as non-final even if unaligned
                # prefix_len makes ceil_paged_tokens(cand) == fit_chunk_limit.
                fit_extend = max(
                    self.ceil_paged_tokens(cand_extend_input_len),
                    fit_chunk_limit + self.page_size,
                )
                fit_max_new = 0
            fit_res = self.memory_budget.fit_chunk(
                extend_input_len=fit_extend,
                max_new_tokens=fit_max_new,
                chunk_limit=fit_chunk_limit,
            )
            _rem_tokens = None if fit_res is None else min(_rem_tokens, fit_res)
        else:
            _rem_tokens = self.memory_budget.fit_chunk(
                extend_input_len=cand_extend_input_len,
                max_new_tokens=rem_decode,
                chunk_limit=_rem_tokens,
            )
        if _rem_tokens is None or _rem_tokens <= 0:
            return _park_chunked_req()
        if self.late_tail_window:
            _rem_tokens = late_tail_safe_chunk_len(
                remaining=cand_extend_input_len,
                budget=_rem_tokens,
                window=self.late_tail_window,
            )
            if _rem_tokens <= 0:
                # Parked, admitting no one else into the budget it waits for.
                return _park_chunked_req()
        truncated = cand_extend_input_len > _rem_tokens
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        if (
            truncated
            and self.dllm_config is None
            and self.page_size > 1
            and not self.exact_chunk_fill
        ):
            # Keep every nonfinal continuation end page-aligned after all caps
            # (mixed decode, late_tail_window, memory fit, mamba grid).
            end = (req.prefix_len + new_len) // self.page_size * self.page_size
            new_len = end - req.prefix_len
            if self.late_tail_window and new_len > 0:
                safe_len = late_tail_safe_chunk_len(
                    remaining=cand_extend_input_len,
                    budget=new_len,
                    window=self.late_tail_window,
                )
                if safe_len < new_len:
                    end = (
                        (req.prefix_len + safe_len)
                        // self.page_size
                        * self.page_size
                    )
                    new_len = end - req.prefix_len
        if new_len <= 0:
            return _park_chunked_req()
        truncated = new_len < cand_extend_input_len
        fits_live, request_slot_reserve, cont_net_decode = (
            self._continuation_step_fits_live(
                req,
                new_len=new_len,
                truncated=truncated,
                rem_decode=rem_decode,
                mamba_gap_reserve=mamba_gap_reserve,
            )
        )
        if not fits_live:
            alt_len = self._select_swa_continuation_recovery_len(
                req,
                max_raw=min(_rem_tokens, cand_extend_input_len - 1),
                cand_extend_input_len=cand_extend_input_len,
                rem_decode=rem_decode,
                mamba_gap_reserve=mamba_gap_reserve,
            )
            if alt_len <= 0:
                return _park_chunked_req()
            new_len = alt_len
            truncated = True
            fits_live, request_slot_reserve, cont_net_decode = (
                self._continuation_step_fits_live(
                    req,
                    new_len=new_len,
                    truncated=True,
                    rem_decode=rem_decode,
                    mamba_gap_reserve=mamba_gap_reserve,
                )
            )
            if not fits_live:
                return _park_chunked_req()
        elif (
            truncated
            and self.dllm_config is None
            and hasattr(self.memory_budget, "swa_tokens")
            and not getattr(self.memory_budget, "req_ring", False)
        ):
            # If temporary peer pressure shifted intermediate chunk phases so
            # greedy `new_len` would stall on future idle passes, step down to
            # the largest live-fitting aligned non-final cut that finishes.
            check_fn = (
                self._is_shared_swa_continuation_finishable
                if self.memory_budget.load_back_needs_full_tokens
                else self._is_nonring_swa_continuation_finishable
            )
            if not check_fn(
                req,
                prefix_len=req.prefix_len,
                extend_len=new_len,
                full_len=len(req.full_untruncated_fill_ids),
            ):
                alt_len = self._select_swa_continuation_recovery_len(
                    req,
                    max_raw=new_len - 1,
                    cand_extend_input_len=cand_extend_input_len,
                    rem_decode=rem_decode,
                    mamba_gap_reserve=mamba_gap_reserve,
                )
                if alt_len <= 0:
                    # Preserve the inductive finishability invariant: if live
                    # memory pressure shrunk `new_len` below the unconstrained
                    # compute target OR the current state is finishable once the
                    # pool returns to idle, park until peer pressure clears
                    # rather than committing a cut that traps future passes.
                    compute_cap = self._initial_chunk_tokens
                    if compute_cap is None or cand_extend_input_len <= compute_cap:
                        unconstrained_len = cand_extend_input_len
                    else:
                        unconstrained_len = self._align_continuation_nonfinal(
                            req,
                            raw_len=compute_cap,
                            cand_extend_input_len=cand_extend_input_len,
                        )
                    shrunk_by_live_memory = (
                        unconstrained_len > 0 and new_len < unconstrained_len
                    )
                    if shrunk_by_live_memory or check_fn(
                        req,
                        prefix_len=req.prefix_len,
                        extend_len=0,
                        full_len=len(req.full_untruncated_fill_ids),
                        advance_first_pass=False,
                    ):
                        return _park_chunked_req()
                else:
                    new_len = alt_len
                    fits_live, request_slot_reserve, cont_net_decode = (
                        self._continuation_step_fits_live(
                            req,
                            new_len=new_len,
                            truncated=True,
                            rem_decode=rem_decode,
                            mamba_gap_reserve=mamba_gap_reserve,
                        )
                    )
                    if not fits_live:
                        return _park_chunked_req()
        # The continuing chunk must fit. Keep reservation outside assert for -O.
        reserved = self._kv_shard_reserve_scratch(
            prefix_len=req.prefix_len, extend_len=new_len
        )
        if not reserved:
            raise RuntimeError("chunked request exceeds the sharded assembly scratch")
        # Vote prefillable=True ONLY after continuation feasibility & live
        # budget checks succeed (parked passes must NOT feed a spurious attempt
        # to prefill_delayer_single_pass; finalize() handles parked passes).
        if self.prefill_delayer_single_pass is not None:
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)
        self._update_prefill_budget(
            0,
            req.extend_len,
            cont_net_decode,
            req.retracted_stain,
            mamba_gap_reserve=mamba_gap_reserve,
            request_slot_reserve=request_slot_reserve,
            is_chunked_continuation=True,
        )

        # Return if chunked prefill not finished
        if truncated:
            self._has_active_chunked_req = True
            return req
        return None

    @contextmanager
    def _lock_node(self, last_node: TreeNode, *, lock_host: bool = False):
        host_lock_params = (
            self.tree_cache.inc_host_lock_ref(last_node).to_dec_params()
            if lock_host
            else None
        )
        try:
            lock = self.tree_cache.lock(last_node)
            try:
                yield None
            finally:
                self.tree_cache.unlock(lock)
        finally:
            if host_lock_params is not None:
                self.tree_cache.dec_host_lock_ref(last_node, host_lock_params)

    def add_one_req_ignore_eos(
        self, req: Req, *, has_chunked_req: bool = False
    ):
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        paged_extend_input_len = self.ceil_paged_tokens(cand_extend_input_len)
        mamba_gap = self._mamba_gap_budget_for_req(req)
        slot_reserve = self._request_slot_reserve_for_req(req)
        paged_input = paged_extend_input_len + self.per_req_token_overhead
        # Shared Mamba pool: fold the new mamba state's shared-gap cost into the
        # budget gate so admission can't over-commit (0 for baseline / non-Mamba).
        paged_input += mamba_gap
        paged_input += slot_reserve
        rem_decode = self._swa_new_tokens(req)
        # Always check the exact physical page-ceiled extension that
        # _update_prefill_budget() debits under BOTH env=0 and env=1 (R4 P2).
        budget_extend_len = paged_extend_input_len
        if (
            self.rem_chunk_tokens is None
            or cand_extend_input_len <= self.rem_chunk_tokens
        ):
            # Fits whole in compute budget: check exact physical page-ceiled SWA.
            budget_chunk_limit = None
        elif not self.exact_chunk_fill and self.page_size > 1:
            aligned_limit = (
                self.rem_chunk_tokens // self.page_size * self.page_size
            )
            budget_chunk_limit = (
                aligned_limit if aligned_limit > 0 else self.page_size
            )
        else:
            budget_chunk_limit = (
                self.ceil_paged_tokens(self.rem_chunk_tokens)
                if self.rem_chunk_tokens > 0
                else self.page_size
            )
        fits = self.memory_budget.can_allocate_prefill(
            paged_input=paged_input,
            extend_input_len=budget_extend_len,
            max_new_tokens=rem_decode,
            chunk_limit=budget_chunk_limit,
        )
        effective_chunk_limit = self.rem_chunk_tokens
        if not fits:
            bounded_chunk = self._bound_ignore_eos_swa_permanent_shortfall(
                req,
                cand_extend_input_len=cand_extend_input_len,
                budget_extend_len=budget_extend_len,
                paged_input=paged_input,
                rem_decode=rem_decode,
                budget_chunk_limit=budget_chunk_limit,
                mamba_gap=mamba_gap,
                slot_reserve=slot_reserve,
            )
            if bounded_chunk is None:
                return AddReqResult.NO_TOKEN
            effective_chunk_limit = bounded_chunk

        will_be_chunked = (
            self.dllm_config is None
            and effective_chunk_limit is not None
            and cand_extend_input_len > effective_chunk_limit
        )
        if will_be_chunked and (
            effective_chunk_limit <= 0
            or self._has_occupied_chunked_slot(has_chunked_req)
        ):
            # Only one unfinished chunked request can be tracked per batch;
            # reject before mutating req_states, voting, or touching budget.
            return AddReqResult.OTHER

        def add_req_state(r, insert_sort=False):
            new_token_ratio = (
                1.0 if r.sampling_params.ignore_eos else self.new_token_ratio
            )
            tokens_left = r.sampling_params.max_new_tokens * new_token_ratio - len(
                r.output_ids
            )
            tokens_occupied = len(r.origin_input_ids) + len(r.output_ids)

            if tokens_left <= 0:
                return

            if not insert_sort:
                self.req_states.append((tokens_left, tokens_occupied))
            else:
                i = 0
                for i in range(len(self.req_states)):
                    if tokens_left <= self.req_states[i][0]:
                        break
                self.req_states.insert(i, (tokens_left, tokens_occupied))

        if not (self.is_hybrid_swa or hasattr(self.memory_budget, "swa_tokens")):
            if self.req_states is None:
                self.req_states = []
                add_req_state(req)
                if self.running_batch is not None:
                    for r in self.running_batch.reqs:
                        add_req_state(r)
                for r in self.can_run_list:
                    add_req_state(r)
                self.req_states.sort(key=lambda x: x[0])
            else:
                add_req_state(req, insert_sort=True)

            # Skip this logic for swa. The SWA has different memory management, and
            # this mechanism is underestimating the memory usage.
            cur_rem_tokens = self.cur_rem_tokens - paged_input
            tokens_freed = 0
            for i, (tokens_left, tokens_occupied) in enumerate(self.req_states):
                # tokens_left gives a reservative calculation as the last token is not stored
                bs = len(self.req_states) - i
                min_free_tokens = cur_rem_tokens + tokens_freed - tokens_left * bs
                # reserve tokens for corner cases
                if min_free_tokens <= IGNORE_EOS_RESERVE_TOKENS * bs:
                    return AddReqResult.NO_TOKEN
                tokens_freed += tokens_occupied

        chunked_selection: Optional[tuple[int, int]] = None
        if (
            self.dllm_config is None
            and effective_chunk_limit is not None
            and cand_extend_input_len > effective_chunk_limit
        ):
            if effective_chunk_limit <= 0:
                return AddReqResult.OTHER

            # Chunked prefill: validate feasible first cut and live budget
            # BEFORE reporting local_prefillable=True to prefill_delayer.
            chunk_budget = effective_chunk_limit
            if not self.exact_chunk_fill and self.page_size > 1:
                chunk_budget = chunk_budget // self.page_size * self.page_size
                if chunk_budget <= 0:
                    return AddReqResult.OTHER
            trunc_len = self.floor_chunked_tokens(
                chunk_budget, cand_extend_input_len
            )
            trunc_len = self._adjust_swa_first_chunk(
                req,
                prefix_len=req.prefix_len,
                extend_len=trunc_len,
                full_len=len(req.full_untruncated_fill_ids),
            )
            if trunc_len <= 0:
                return AddReqResult.NO_TOKEN
            sel_paged = self.ceil_paged_tokens(trunc_len)
            sel_slot_reserve = self._request_slot_reserve_for_req(
                req, extend_input_len=trunc_len
            )
            sel_full_immediate = (
                sel_paged
                + self.per_req_token_overhead
                + mamba_gap
                + sel_slot_reserve
            )
            if not self._can_allocate_chunked_first_pass(
                req,
                sel_paged=sel_paged,
                sel_full_immediate=sel_full_immediate,
            ):
                return AddReqResult.NO_TOKEN
            if (tile_stop := self._check_prefill_tile_budget(trunc_len)) is not None:
                return tile_stop
            chunked_selection = (trunc_len, sel_slot_reserve)

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER
            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop
        elif chunked_selection is None:
            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop

        if (self.prefill_delayer_single_pass is not None) and (
            not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )
        ):
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            self._add_dllm_req(req)
        elif chunked_selection is None:
            # Non-chunked prefill — the whole sequence is committed this iter.
            if not self._kv_shard_reserve_scratch(
                prefix_len=req.prefix_len,
                extend_len=cand_extend_input_len,
            ):
                return AddReqResult.OTHER
            req.extend_end = len(req.full_untruncated_fill_ids)
            self.can_run_list.append(req)
            self._update_prefill_budget(
                0,
                req.extend_len,
                rem_decode,
                req.retracted_stain,
                mamba_gap_reserve=mamba_gap,
                request_slot_reserve=slot_reserve,
            )
        else:
            trunc_len, sel_slot_reserve = chunked_selection

            # Reserve after the tile gate so rejected requests consume no scratch.
            if not self._kv_shard_reserve_scratch(prefix_len=0, extend_len=trunc_len):
                return AddReqResult.OTHER

            assert req.prefix_len == 0
            req.extend_end = req.prefix_len + trunc_len
            self.can_run_list.append(req)
            self.new_chunked_req = req
            self._update_prefill_budget(
                0,
                trunc_len,
                0,
                req.retracted_stain,
                mamba_gap_reserve=mamba_gap,
                request_slot_reserve=sel_slot_reserve,
            )

        return self.budget_state()

    def _defer_staged_for_capacity_if_idle(self, req: Req, *, pool: str) -> None:
        # Running work and admitted prefills (including continuing chunks) can
        # release capacity. Only idle budget failures should force recomputation.
        if self.can_run_list or (
            self.running_batch is not None and self.running_batch.reqs
        ):
            return
        if self.tree_cache.buffer_pipeline is not None:
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, pool)

    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]
    ):
        if (x := self.prefill_max_requests) is not None and len(self.can_run_list) >= x:
            return AddReqResult.OTHER

        if req.sampling_params.ignore_eos and getattr(self.tree_cache, "disable", True):
            return self.add_one_req_ignore_eos(req, has_chunked_req=has_chunked_req)

        # Reserve page_size for page-alignment overhead: the paged allocator may
        # consume one extra page per request (see alloc_extend), which
        # _update_prefill_budget also deducts.
        max_new = min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        full_extend_tokens = (
            self.ceil_paged_tokens(cand_extend_input_len)
            if (
                self.exact_compute_budget_256
                or self.exact_chunk_fill
                or self.memory_budget.load_back_needs_full_tokens
            )
            else cand_extend_input_len
        )
        total_tokens = full_extend_tokens + max_new + self.per_req_token_overhead
        # Reserve request and load-back state slots before init_load_back binds
        # the request slot. Reuse this reservation when committing admission.
        mamba_gap_reserve = self._mamba_gap_budget_for_req(req, include_host_hit=True)
        total_tokens += mamba_gap_reserve
        if self.rem_mamba_slots is not None:
            required_mamba_slots = mamba_gap_reserve // self._mamba_slot_cost
            if required_mamba_slots > self.rem_mamba_slots:
                if (
                    isinstance(self.tree_cache, UnifiedRadixCache)
                    and self.tree_cache.buffer_pipeline is not None
                ):
                    self.tree_cache.buffer_pipeline.defer_staged_admission(req, "mamba")
                return AddReqResult.NO_TOKEN
        request_slot_reserve = self._request_slot_reserve_for_req(req)
        total_tokens += request_slot_reserve

        # The temporary pin excludes this prefix from the evictable budget.
        # Selection itself neither allocates slots nor materializes host hits.
        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                host_hit_length=req.host_hit_length,
                swa_host_hit_length=req.swa_host_hit_length,
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
            if isinstance(admission, AddReqResult):
                if admission is AddReqResult.NO_TOKEN:
                    self._defer_staged_for_capacity_if_idle(req, pool="prefill_budget")
                return admission

            # A rejected candidate must not report prefillable or queue H2D.
            if (self.prefill_delayer_single_pass is not None) and (
                not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=self.running_batch.batch_size(),
                    max_prefill_bs=self.max_prefill_bs,
                    max_running_requests=self.max_running_requests,
                    waiting_queue_len=self.waiting_queue_len,
                )
            ):
                return AddReqResult.OTHER

            if req.needs_host_load_back():
                load_max_new = min(max_new, admission.max_new_tokens)
                # Reclaim can write back device victims and evict host leaves.
                # Pin the selected host/aux match until load-back owns its locks.
                with (
                    self._lock_node(req.best_match_node, lock_host=True)
                    if isinstance(self.tree_cache, UnifiedRadixCache)
                    else nullcontext()
                ):
                    full_load_tokens = req.host_hit_length
                    if (
                        self.memory_budget.load_back_needs_full_tokens
                        and isinstance(self.tree_cache, UnifiedRadixCache)
                        and self.tree_cache.buffer_pipeline is None
                        and not (
                            self.tree_cache.linker is not None
                            and self.tree_cache.linker.has_hit(req.rid)
                        )
                    ):
                        # Host hits can include resident FULL behind host-only aux.
                        # Reuse the FULL transfer spec to count only new slots.
                        full_transfer = (
                            self.tree_cache.tree_core.build_hicache_transfers(
                                ComponentType.FULL,
                                req.best_match_node,
                                CacheTransferPhase.LOAD_BACK,
                            )[0]
                        )
                        full_load_tokens = len(full_transfer.host_indices)
                    load_back_extend = (
                        self.ceil_paged_tokens(admission.extend_len)
                        if (
                            self.exact_compute_budget_256
                            or self.exact_chunk_fill
                            or self.memory_budget.load_back_needs_full_tokens
                        )
                        else admission.extend_len
                    )
                    if not self.memory_budget.prepare_load_back(
                        full_tokens=(
                            full_load_tokens
                            + load_back_extend
                            + load_max_new
                            + self.page_size
                            + mamba_gap_reserve
                        ),
                        extend_input_len=load_back_extend,
                        max_new_tokens=load_max_new,
                        swa_host_hit_length=req.swa_host_hit_length,
                        chunk_limit=(
                            None
                            if (
                                self.exact_compute_budget_256
                                or self.exact_chunk_fill
                                or self.memory_budget.load_back_needs_full_tokens
                            )
                            else self.rem_chunk_tokens
                        ),
                    ):
                        self._defer_staged_for_capacity_if_idle(
                            req, pool="load_back_budget"
                        )
                        return AddReqResult.NO_TOKEN
                    promised_host_hit = req.host_hit_length
                    loaded = self.tree_cache.init_load_back(
                        InitLoadBackParams(
                            best_match_node=req.best_match_node,
                            host_hit_length=req.host_hit_length,
                            req=req,
                        )
                    )
                if loaded is None:
                    return AddReqResult.OTHER
                req.host_loaded_length, req.last_node = loaded
                if 0 < req.host_loaded_length < promised_host_hit:
                    raise RuntimeError(
                        "HiCache load-back must commit all promised FULL tokens or none: "
                        f"req={req.rid} promised={promised_host_hit} "
                        f"loaded={req.host_loaded_length}"
                    )
                if req.host_loaded_length > promised_host_hit:
                    # A load can expose resident FULL behind host-only aux state; its
                    # H2D is queued, so keep the approved budget and shrink the work.
                    prefix_len = req.prefix_len + req.host_loaded_length
                    extend_len = admission.extend_len
                    if self.dllm_config is None:
                        extend_len = min(
                            extend_len, len(req.full_untruncated_fill_ids) - prefix_len
                        )
                    is_chunked = admission.is_chunked and (
                        prefix_len + extend_len < len(req.full_untruncated_fill_ids)
                    )
                    max_new_tokens = admission.max_new_tokens
                    if admission.is_chunked and not is_chunked:
                        max_new_tokens = self._swa_new_tokens(req)
                    admission = _PrefillAdmission(
                        prefix_len,
                        extend_len,
                        max_new_tokens,
                        is_chunked,
                        self._replay_len(req, prefix_len),
                    )
                elif req.host_loaded_length < promised_host_hit:
                    # No FULL was loaded; recomputation may no longer fit.
                    admission = self._select_prefill_admission(
                        req,
                        total_tokens=total_tokens,
                        host_hit_length=0,
                        swa_host_hit_length=0,
                        truncation_align_size=truncation_align_size,
                        has_chunked_req=has_chunked_req,
                    )
                    if isinstance(admission, AddReqResult):
                        return admission
                req.prefix_len += req.host_loaded_length
                if self.tree_cache.load_back_is_cache_owned():
                    req.kv.cache_protected_len = req.prefix_len

            # Sharded pools cannot load host KV; reserve scratch after all other gates.
            if not self._kv_shard_reserve_scratch(
                prefix_len=admission.prefix_len, extend_len=admission.extend_len
            ):
                return AddReqResult.OTHER

            self._commit_prefill_admission(req, admission, mamba_gap_reserve)

        # This verdict controls the next candidate, not the committed request.
        return self.budget_state()

    def _select_prefill_admission(
        self,
        req: Req,
        *,
        total_tokens: int,
        host_hit_length: int,
        swa_host_hit_length: int,
        truncation_align_size: Optional[int],
        has_chunked_req: bool = False,
    ) -> _PrefillAdmission | AddReqResult:
        """Select a prefill shape without allocating or publishing cached KV."""
        prefix_len = req.prefix_len + host_hit_length
        extend_len = len(req.full_untruncated_fill_ids) - prefix_len
        input_tokens = self.ceil_paged_tokens(extend_len)
        # Whether the request fits whole. Against the raw length under
        # exact-chunk-fill or exact-compute-budget-256, so a request whose
        # ceiled length would spill is not needlessly split into a second chunk.
        chunk_fit_tokens = (
            extend_len
            if (self.exact_chunk_fill or self.exact_compute_budget_256)
            else input_tokens
        )
        replay_len = self._replay_len(req, prefix_len)
        chunk_limit = self.rem_chunk_tokens
        if chunk_limit is not None and replay_len:
            # The replay rows share the chunk with the extend.
            chunk_limit -= replay_len
            if chunk_limit <= 0:
                return AddReqResult.OTHER
        budget_extend_len = (
            input_tokens
            if (
                self.exact_compute_budget_256
                or self.exact_chunk_fill
                or self.memory_budget.load_back_needs_full_tokens
            )
            else extend_len
        )
        budget_chunk_limit = chunk_limit
        if (
            self.exact_compute_budget_256
            or self.exact_chunk_fill
            or self.memory_budget.load_back_needs_full_tokens
        ) and chunk_limit is not None:
            if chunk_limit <= 0:
                return AddReqResult.OTHER
            budget_extend_len = input_tokens
            if chunk_fit_tokens <= chunk_limit or self.exact_chunk_fill:
                # Request fits whole in compute budget (or exact_chunk_fill takes
                # raw chunk_limit and debits ceil_paged_tokens(chunk_limit)):
                # pass page-ceiled KV/SWA limit so raw sub-page remainder never
                # under-checks physical SWA pages.
                budget_chunk_limit = self.ceil_paged_tokens(chunk_limit)
            else:
                # Request must be chunked to a page-aligned cut <= floor(chunk_limit).
                aligned_limit = chunk_limit // self.page_size * self.page_size
                budget_chunk_limit = (
                    aligned_limit if aligned_limit > 0 else self.page_size
                )
        can_admit, mem_chunk_limit = self._check_prefill_budget(
            req,
            extend_input_len=budget_extend_len,
            total_tokens=total_tokens,
            swa_host_hit_length=swa_host_hit_length,
            chunk_limit=budget_chunk_limit,
        )
        if not can_admit:
            return AddReqResult.NO_TOKEN
        if (
            (
                self.exact_compute_budget_256
                or self.exact_chunk_fill
                or self.memory_budget.load_back_needs_full_tokens
            )
            and chunk_limit is not None
            and mem_chunk_limit is not None
        ):
            chunk_tokens_limit = min(chunk_limit, mem_chunk_limit)
        else:
            chunk_tokens_limit = mem_chunk_limit

        # Without chunking, allow the first request even above the input cap.
        if (
            self.rem_chunk_tokens is None
            and self.can_run_list
            and input_tokens >= self.rem_input_tokens
        ):
            return AddReqResult.OTHER

        is_chunked = False
        max_new_tokens = self._swa_new_tokens(req)
        tile_tokens = input_tokens
        if self.dllm_config is not None:
            assert truncation_align_size is None, (
                "truncation_align_size is not supported for dllm prefill"
            )
            extend_len = self._get_dllm_extend_len(req, prefix_len)
            if extend_len <= 0:
                return AddReqResult.OTHER
            max_new_tokens = 0
        elif chunk_tokens_limit is not None and chunk_fit_tokens > chunk_tokens_limit:
            if self._has_occupied_chunked_slot(has_chunked_req):
                # Only one unfinished chunked request can be tracked.
                return AddReqResult.OTHER
            if self.exact_chunk_fill:
                # Take the remainder verbatim so the batch hits exactly
                # chunked_prefill_size. `chunk_fit_tokens > chunk_tokens_limit`
                # here, so this never runs past the end of the prompt. Uses the
                # limit rather than rem_chunk_tokens so an SWA-capped chunk stays
                # capped.
                extend_len = chunk_tokens_limit
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
            else:
                extend_len = chunk_tokens_limit // self.page_size * self.page_size
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
                end = (prefix_len + extend_len) // self.page_size * self.page_size
                extend_len = end - prefix_len
            if extend_len <= 0:
                return AddReqResult.OTHER
            extend_len = self._adjust_swa_first_chunk(
                req,
                prefix_len=prefix_len,
                extend_len=extend_len,
                full_len=len(req.full_untruncated_fill_ids),
                truncation_align_size=truncation_align_size,
            )
            if extend_len <= 0:
                return AddReqResult.NO_TOKEN
            is_chunked = True
            max_new_tokens = 0
            tile_tokens = extend_len

        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:
            return verdict

        return _PrefillAdmission(
            prefix_len, extend_len, max_new_tokens, is_chunked, replay_len
        )

    def _commit_prefill_admission(
        self, req: Req, admission: _PrefillAdmission, mamba_gap_reserve: int
    ) -> None:
        assert req.prefix_len == admission.prefix_len
        req.extend_end = admission.prefix_len + admission.extend_len
        req.lock = self.tree_cache.lock(req.last_node)
        self.can_run_list.append(req)
        if admission.is_chunked:
            self.new_chunked_req = req
        self._update_prefill_budget(
            admission.prefix_len,
            admission.extend_len,
            admission.max_new_tokens,
            req.retracted_stain,
            mamba_gap_reserve=mamba_gap_reserve,
            request_slot_reserve=self._request_slot_reserve_for_req(
                req, extend_input_len=admission.extend_len
            ),
            replay_len=admission.replay_len,
        )
        self._account_prefill_cache_admission(req, admission.prefix_len)

    def preempt_to_schedule(self, req: Req) -> bool:
        """
        Preempt running requests to serve the new request if the priority threshold is met and token count sum is verified.
        Returns True if preemption was committed, and the new request can be scheduled.
        """
        # Iterate running requests to find preemptible requests
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1

        # NOTE: A request finishes in two phases:
        #   1) update_finish_state + release_kv_cache  (in process_batch_result)
        #   2) filter out of batch                (in get_next_batch_to_run / update_running_batch)
        # Preemption runs between these two phases (inside get_new_batch_prefill),
        # so running_batch may still contain requests whose KV cache is already freed.
        # We must skip them here to avoid a double-free on release_req.
        valid_running_reqs = (
            r
            for r in self.running_batch.reqs
            if r not in self.preempt_list and not r.finished()
        )

        sorted_valid_running_reqs = sorted(
            valid_running_reqs,
            key=lambda x: (
                x.priority * (-priority_sign),
                -x.time_stats.wait_queue_entry_time,
            ),
        )

        preemptible_reqs = []
        min_tokens_to_remove = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            + self._request_slot_reserve_for_req(req)
            - self.rem_total_tokens
        )
        for running_req in sorted_valid_running_reqs:
            # Priority difference needs to meet the threshold to be preemptible.
            priority_diff = (req.priority - running_req.priority) * (-priority_sign)

            if priority_diff > self.priority_scheduling_preemption_threshold:
                preemptible_reqs.append(running_req)
                min_tokens_to_remove -= self._get_running_request_total_token_offset(
                    running_req
                )
                if min_tokens_to_remove <= 0:
                    break
            else:
                break

        # Check max token count limit can be met
        if len(preemptible_reqs) == 0 or min_tokens_to_remove > 0:
            return False

        # Preempt running requests. Release allocated resources for immediate usage.
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                self.memory_budget.total_offset -= (
                    self._get_running_request_total_token_offset(running_req)
                )
                release_counter += 1
                self.running_batch.release_req(
                    i, len(self.running_batch.reqs) - release_counter
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
