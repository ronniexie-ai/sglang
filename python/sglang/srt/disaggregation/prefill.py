"""
Life cycle of a request in the prefill server

1. Bootstrap Queue
    a. Initialize a sender for each request
    b. Use the queue to store requests whose bootstrap (handshake and preallocation) has not finished
    c. Poll senders to check bootstrap state
    d. Once bootstrap is complete, move request to Waiting Queue

2. Waiting Queue
    a. Use PrefillAdder to pop requests
    b. Run forward
    c. Add the request to Inflight Queue

3. Inflight Queue
    a. Poll (non-blocking) the sender of the request
    b. Once the transfer has finished, return the request
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
import warnings
from array import array
from collections import deque
from contextlib import nullcontext
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
    state_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.prelaunch_index_snapshot import (
    REQUIRED_PREFILL_TP_SIZE,
    DummyCPPagesCache,
    EarlySendPinnedLeasePool,
    PinnedHostByteBudget,
    PrelaunchBatchRingPool,
    PrelaunchBatchSnapshot,
    ReqIndexSnapshot,
    install_req_to_token_write_tracker,
    install_swa_epoch_tracker,
    resolve_and_verify_prelaunch_snapshot_gate,
    uninstall_req_to_token_write_tracker,
    uninstall_swa_epoch_tracker,
)
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.w30_midforward_pbr import (
    MidforwardPbrSlot,
    W30MidforwardPbrConfig,
    arm_midforward_pbr,
    resolve_w30_midforward_pbr_config,
    streams_alias_or_invalid,
)
from sglang.srt.disaggregation.utils import (
    FAKE_BOOTSTRAP_HOST,
    DisaggregationMode,
    KVClassType,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    get_dsa_tail_state_indices,
    get_kv_class,
    get_kv_transfer_buf_infos,
    get_pd_kv_layout,
    get_qsa_pending_state_indices,
    is_aborted,
    is_mla_backend,
    is_unadmitted_reject,
    kv_layout_signature,
    poll_and_all_reduce_attn_cp_tp_group,
    poll_and_all_reduce_prefill_pp,
    prepare_abort,
    setup_state_kv_args,
)
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    NextBatchPlan,
    Req,
    ScheduleBatch,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    kv_to_page_indices,
    kv_to_page_num,
    release_kv_cache,
    suffix_page_indices,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import GenerationBatchResult, Scheduler
    from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001

_is_npu = is_npu()


def should_force_retry(req: Req) -> bool:
    """Test hook to force a request into optimistic prefill retry."""
    retry_prob = envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
    # Force only before/during the first attempt (count is 1 while it runs).
    if retry_prob <= 0 or req.prefill_attempt_count > 1 or req.is_retracted:
        return False

    digest = hashlib.sha256(str(req.rid).encode()).digest()
    return int.from_bytes(digest[:8], "big") < retry_prob * 2**64


def _uses_write_through_cache(cache: object) -> bool:
    return (
        isinstance(cache, UnifiedRadixCache)
        and cache.cache_controller is not None
        and cache.cache_controller.write_policy == "write_through"
    )


def _transfer_start_layer(*, pool, hf_text_config) -> int:
    # Hybrid pools count all layers in start_layer, but peer KV lists contain only
    # full-attention layers, so translate to a full-attention-relative offset.
    if not isinstance(pool, HybridLinearKVPool):
        return pool.start_layer
    return sum(
        1 for lid in hf_text_config.full_attention_layer_ids if lid < pool.start_layer
    )


def max_bootstrap_input_len(*, capacity: int, page_size: int, shard_size: int) -> int:
    """Bootstrap prompt limit; sharded admission never fits a longer prompt."""
    if shard_size == 1:
        return capacity
    # Strictest path, add_one_req_ignore_eos: page-rounded prompt, one page per
    # shard, 1 new token and 1 spare token must stay below capacity.
    return (capacity - shard_size * page_size - 3) // page_size * page_size


def maybe_release_metadata_buffer(
    req: Req, allocator: ReqToMetadataIdxAllocator
) -> None:
    """
    Release the metadata buffer index allocated for a request in prefill disaggregation mode.

    This function safely releases the metadata buffer index if it was allocated.

    Args:
        req: The request object that may have a metadata_buffer_index allocated
        allocator: The ReqToMetadataIdxAllocator instance to free the index
    """
    if req.metadata_buffer_index >= 0:
        allocator.free(req.metadata_buffer_index)
        req.metadata_buffer_index = -1


class PrefillBootstrapQueue:
    """
    Store the requests in bootstrapping
    """

    def __init__(
        self,
        token_to_kv_pool: KVCache,
        draft_token_to_kv_pool: Optional[KVCache],
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        gpu_id: int,
        bootstrap_port: int,
        max_total_num_tokens: int,
        scheduler: Scheduler,
        scheduler_stage_metrics: SchedulerStageMetricsRecorder,
        transfer_backend: TransferBackend,
    ):
        parallel = get_parallel()
        self.token_to_kv_pool = token_to_kv_pool
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.is_mla_backend = is_mla_backend(token_to_kv_pool)
        self.metadata_buffers = metadata_buffers
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.tp_rank = parallel.tp_rank
        self.pp_rank = parallel.pp_rank
        self.pp_size = parallel.pp_size
        self.gpu_id = gpu_id
        self.bootstrap_port = bootstrap_port
        self.queue: List[Req] = []
        self.scheduler = scheduler
        self.scheduler_stage_metrics = scheduler_stage_metrics
        # Each rank owns a subset of logical KV pages, so capacity widens by N.
        self.max_total_num_tokens = (
            self.scheduler.tp_worker.model_runner.effective_logical_max_total_num_tokens
            * self.scheduler.kv_shard_widening
        )
        self.max_input_len = max_bootstrap_input_len(
            capacity=self.max_total_num_tokens,
            page_size=self.scheduler.token_to_kv_pool_allocator.page_size,
            shard_size=self.scheduler.kv_shard_widening,
        )
        self.transfer_backend = transfer_backend
        self.pp_poll_sync_work_list: List = []
        if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            if self.is_mla_backend:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER is designed for non-MLA models "
                    "(e.g. GQA, MHA). MLA models should not set this flag."
                )
            page_size = self.scheduler.token_to_kv_pool_allocator.page_size
            # Same source as send_kv_chunk's staging grid below, so validation
            # and the grid cannot disagree after a post-publish override.
            chunked_prefill_size = get_schedule().chunked_prefill_size
            cps = chunked_prefill_size or 8192
            # Staging slices each send into a fixed page-aligned grid, so an
            # unbounded (-1) or non-page-aligned chunk size has no valid grid.
            if cps <= 0 or cps % page_size != 0:
                raise RuntimeError(
                    f"SGLANG_DISAGG_STAGING_BUFFER requires a positive "
                    f"chunked_prefill_size that is a multiple of page_size "
                    f"({page_size}); got {chunked_prefill_size}."
                )
            if self.pp_size > 1 and self.transfer_backend != TransferBackend.MOONCAKE:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER with pp_size > 1 is only "
                    "supported by Mooncake."
                )
        self.kv_manager = self._init_kv_manager()
        self.kv_checksum_signature = 0
        if get_disagg().disaggregation_enable_kv_checksum:
            kv_args = self.kv_manager.kv_args
            self.kv_checksum_signature = kv_layout_signature(kv_args)
            self.scheduler.kv_checksum_computer = KvChecksumComputer(
                device=torch.device(f"cuda:{get_device().gpu_id}"),
                kv_data_ptrs=kv_args.kv_data_ptrs,
                kv_item_lens=kv_args.kv_item_lens,
                state_data_ptrs=kv_args.state_data_ptrs,
                state_item_lens=kv_args.state_item_lens,
            )
        else:
            self.scheduler.kv_checksum_computer = None

    def _init_kv_manager(self) -> CommonKVManager:
        kv_args_class = get_kv_class(self.transfer_backend, KVClassType.KVARGS)
        kv_args = kv_args_class()
        kv_args.engine_rank = self.tp_rank
        kv_args.pp_rank = self.pp_rank
        kv_args.system_dp_rank = get_parallel().dp_rank
        kv_args.rust_http_port = (
            self.scheduler.rust_server.http_port
            if self.scheduler.rust_server is not None
            else None
        )
        kv_args.kv_cache_dtype_str = (
            self.scheduler.tp_worker.model_runner.kv_cache_dtype_str
        )
        kv_args.kv_layout = get_pd_kv_layout(self.token_to_kv_pool)
        layer_shard_enabled = getattr(
            self.token_to_kv_pool, "layer_shard_enabled", False
        )
        layer_shard_rank = getattr(self.token_to_kv_pool, "layer_shard_rank", None)
        layer_shard_size = getattr(self.token_to_kv_pool, "layer_shard_size", 1)
        transfer_draft_cache = (
            not layer_shard_enabled or layer_shard_rank == layer_shard_size - 1
        )
        kv_args.prefill_start_layer = (
            getattr(
                self.token_to_kv_pool,
                "layer_shard_start",
                self.token_to_kv_pool.start_layer,
            )
            if layer_shard_enabled
            else _transfer_start_layer(
                pool=self.token_to_kv_pool,
                hf_text_config=self.scheduler.model_config.hf_text_config,
            )
        )
        kv_data_ptrs, kv_data_lens, kv_item_lens = get_kv_transfer_buf_infos(
            self.token_to_kv_pool
        )
        kv_args.prefill_end_layer = (
            kv_args.prefill_start_layer + len(kv_data_ptrs)
            if layer_shard_enabled
            else getattr(self.token_to_kv_pool, "end_layer", None)
        )

        draft_kv_pool = (
            self.draft_token_to_kv_pool
            if transfer_draft_cache
            and (not _is_npu or get_parallel().pp_group.is_last_rank)
            else None
        )
        num_draft_entries = 0
        if draft_kv_pool is not None:
            # Draft KV shares target virtual ids. Unified target KV is transferred
            # with physical ids, so it needs a separate draft index vector.
            draft_kv_data_ptrs, draft_kv_data_lens, draft_kv_item_lens = (
                draft_kv_pool.get_contiguous_buf_infos()
            )
            kv_data_ptrs += draft_kv_data_ptrs
            kv_data_lens += draft_kv_data_lens
            kv_item_lens += draft_kv_item_lens
            num_draft_entries = len(draft_kv_data_ptrs)

        dcp_remote_decode_layout = []
        if self.transfer_backend == TransferBackend.ASCEND:
            for pool in (self.token_to_kv_pool, draft_kv_pool):
                get_layout = getattr(pool, "get_dcp_remote_decode_layout", None)
                if get_layout is not None:
                    dcp_remote_decode_layout.extend(get_layout())

        kv_args.kv_data_ptrs = kv_data_ptrs
        kv_args.kv_data_lens = kv_data_lens
        kv_args.kv_item_lens = kv_item_lens
        kv_args.num_draft_entries = num_draft_entries
        kv_args.kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=self.token_to_kv_pool,
            draft_token_to_kv_pool=draft_kv_pool,
            num_draft_entries=num_draft_entries,
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
        )
        if not self.is_mla_backend:
            kv_args.kv_head_num = self.token_to_kv_pool.head_num
            kv_args.total_kv_head_num = (
                self.scheduler.model_config.get_total_num_kv_heads()
            )
        kv_args.page_size = self.token_to_kv_pool.page_size

        kv_args.aux_data_ptrs, kv_args.aux_data_lens, kv_args.aux_item_lens = (
            self.metadata_buffers.get_buf_infos()
        )
        kv_args.ib_device = get_disagg().disaggregation_ib_device
        kv_args.gpu_id = get_device().gpu_id

        req_to_token_pool = getattr(self.scheduler, "req_to_token_pool", None)
        setup_state_kv_args(
            kv_args,
            self.token_to_kv_pool,
            self.draft_token_to_kv_pool if transfer_draft_cache else None,
            self.scheduler.model_config.num_hidden_layers,
            req_to_token_pool=req_to_token_pool,
        )

        kv_manager_class = get_kv_class(self.transfer_backend, KVClassType.MANAGER)
        kv_manager_kwargs = (
            {"dcp_remote_decode_layout": dcp_remote_decode_layout}
            if self.transfer_backend == TransferBackend.ASCEND
            else {}
        )
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.PREFILL,
            self.scheduler.server_args,
            self.is_mla_backend,
            **kv_manager_kwargs,
        )
        # Pass KV pool tensor refs to the manager for GPU gather (staging mode)
        if (
            envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            and hasattr(kv_manager, "set_kv_buffer_tensors")
            and not self.is_mla_backend
        ):
            kv_pool = self.token_to_kv_pool
            if hasattr(kv_pool, "full_kv_pool"):
                kv_pool = kv_pool.full_kv_pool
            staging_slots = build_staging_slot_metadata(
                kv_layer_ids=kv_args.kv_layer_ids,
                num_draft_entries=num_draft_entries,
                kv_pool=kv_pool,
                draft_kv_pool=draft_kv_pool,
            )
            if staging_slots is not None:
                k_buffers, v_buffers, slot_layer_ids = staging_slots
                kv_manager.set_kv_buffer_tensors(
                    k_buffers,
                    v_buffers,
                    kv_pool.page_size,
                    slot_layer_ids=slot_layer_ids,
                )
        return kv_manager

    def create_sender(self, req: Req, num_kv_heads: int) -> bool:
        """Create a KV sender for the request without enqueuing it.
        Returns False if the request exceeds KV capacity."""
        if self._check_if_req_exceed_kv_capacity(req):
            return False

        backend = (
            TransferBackend.FAKE
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST
            else self.transfer_backend
        )
        kv_sender_class = get_kv_class(backend, KVClassType.SENDER)

        req.disagg_kv_sender = kv_sender_class(
            mgr=self.kv_manager,
            bootstrap_addr=f"{req.bootstrap_host}:{self.bootstrap_port}",
            bootstrap_room=req.bootstrap_room,
            req_has_disagg_prefill_dp_rank=req.disagg_prefill_dp_rank is not None,
        )
        self._process_req(req)
        req.pending_bootstrap = True
        return True

    def ensure_metadata_buffer(self, req: Req) -> bool:
        if req.metadata_buffer_index >= 0:
            return True

        if self.req_to_metadata_buffer_idx_allocator.available_size() == 0:
            return False
        req.metadata_buffer_index = self.req_to_metadata_buffer_idx_allocator.alloc()
        assert req.metadata_buffer_index is not None
        return True

    def finalize_bootstrap(self, req: Req) -> bool:
        """Initialize the sender after bootstrap completes.
        Returns False if no metadata buffer is available (non-terminal)."""
        assert req.pending_bootstrap, "finalize_bootstrap is not idempotent"
        if not self.ensure_metadata_buffer(req):
            return False

        req.time_stats.set_bootstrap_done_time()
        decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
        req.start_send_idx = decode_prefix_len
        # Base of the staging chunk grid (suffix-relative send coordinates).
        req.disagg_decode_prefix_len = decode_prefix_len
        num_pages = self._num_pages_to_send(req, decode_prefix_len)
        req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)
        req.pending_bootstrap = False
        return True

    def _num_pages_to_send(self, req: Req, decode_prefix_len: int) -> int:
        return kv_to_page_num(
            len(req.origin_input_ids) - decode_prefix_len,
            self.scheduler.token_to_kv_pool_allocator.page_size,
        )

    def add(self, req: Req, num_kv_heads: int) -> None:
        # Rejected at intake: `set_finish_with_abort` left the verdict in
        # `to_finish`, which `finished()` does not read, and swapped the prompt
        # for a one-token stub. Bootstrapping it costs a handshake, a metadata
        # buffer and a forward pass before anything unwinds it.
        if is_unadmitted_reject(req):
            self.scheduler.retire_unadmitted_request(req)
            return
        if not self.create_sender(req, num_kv_heads):
            return
        self.queue.append(req)

    def extend(self, reqs: List[Req], num_kv_heads: int) -> None:
        for req in reqs:
            self.add(req, num_kv_heads)

    def _check_if_req_exceed_kv_capacity(self, req: Req) -> bool:
        if len(req.origin_input_ids) > self.max_input_len:
            message = f"Request {req.rid} exceeds the maximum number of tokens: {len(req.origin_input_ids)} > {self.max_input_len}"
            logger.error(message)
            req.time_stats.trace_ctx.abort(abort_info={"reason": message})
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.scheduler.output_streamer.stream_output([req], req.return_logprob)
            self.fail_before_handoff(req, message)
            return True
        return False

    def fail_before_handoff(self, req: Req, failure_reason: str) -> None:
        """Tell decode about a request retired before it got a KV sender;
        otherwise decode waits for KV until its own waiting timeout."""
        if req.bootstrap_room is None or req.bootstrap_host == FAKE_BOOTSTRAP_HOST:
            return
        self.kv_manager.fail_room_before_handoff(
            bootstrap_room=req.bootstrap_room, failure_reason=failure_reason
        )

    def _process_req(self, req: Req) -> None:
        """
        Set max_new_tokens = 1, so PrefillAdder memory estimation is accurate
        """
        req.sampling_params.max_new_tokens = 1

    def can_prefill_before_bootstrap(self, req: Req) -> bool:
        """Check eligibility; pause and metadata admission stay in the shared queue."""
        return (
            req.prefill_attempt_count < get_disagg().optimistic_prefill_attempts
            or get_disagg().disaggregation_decode_allocation_policy
            == "prefill_complete"
        ) and not (
            _uses_write_through_cache(self.scheduler.tree_cache)
            and req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen > req.kv.cache_protected_len
        )

    def _apply_pop_bootstrapped_polls(self, polls: List[KVPoll]) -> List[Req]:
        bootstrapped_reqs: List[Req] = []
        indices_to_remove = set()

        for i, (req, poll) in enumerate(zip(self.queue, polls)):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
                indices_to_remove.add(i)
            elif poll == KVPoll.Bootstrapping:
                if not req.is_retracted and self.can_prefill_before_bootstrap(req):
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                    bootstrapped_reqs.append(req)
                    indices_to_remove.add(i)
                    req.time_stats.set_wait_queue_entry_time()
                    req.arrival_processed_tokens = (
                        self.scheduler.processed_tokens_counter
                    )
            elif poll == KVPoll.WaitingForInput:
                if should_force_retry(req):  # skip checking for testing
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                elif not self.finalize_bootstrap(req):
                    continue
                bootstrapped_reqs.append(req)
                indices_to_remove.add(i)
                req.time_stats.set_wait_queue_entry_time()
                req.arrival_processed_tokens = self.scheduler.processed_tokens_counter
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in pop_bootstrapped"
                )

        self.queue = [
            entry for i, entry in enumerate(self.queue) if i not in indices_to_remove
        ]

        return bootstrapped_reqs

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def pop_bootstrapped(self) -> List[Req]:
        """Pop the reqs which have finished bootstrapping."""
        if len(self.queue) == 0:
            return []

        if self.pp_size > 1:
            polls = poll_and_all_reduce_prefill_pp(
                [req.disagg_kv_sender for req in self.queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
                self.scheduler.pp_group,
                self.pp_rank,
                self.pp_size,
                self.pp_poll_sync_work_list,
            )
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in self.queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
            )

        return self._apply_pop_bootstrapped_polls(polls)

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def pop_bootstrapped_with_waiting_polls(
        self, waiting_reqs: List[Req]
    ) -> Tuple[List[Req], List[KVPoll]]:
        """Poll bootstrap_queue and existing waiting_reqs in one CP/TP Gloo all_reduce.

        Intended to run after pre-admission housekeeping on preparation ticks so
        existing waiters are observed fresh without a second collective. Never
        caches pop results as a waiting-queue recheck.
        """
        num_boot = len(self.queue)
        num_wait = len(waiting_reqs)
        if num_boot == 0 and num_wait == 0:
            return [], []

        if self.pp_size > 1:
            bootstrapped_reqs = self.pop_bootstrapped() if num_boot > 0 else []
            wait_polls = (
                poll_and_all_reduce_attn_cp_tp_group(
                    [req.disagg_kv_sender for req in waiting_reqs],
                    self.scheduler.attn_cp_cpu_group,
                    self.scheduler.attn_tp_cpu_group,
                )
                if num_wait > 0
                else []
            )
            return bootstrapped_reqs, wait_polls

        senders = [req.disagg_kv_sender for req in self.queue]
        if num_wait > 0:
            senders.extend(req.disagg_kv_sender for req in waiting_reqs)

        combined_polls = poll_and_all_reduce_attn_cp_tp_group(
            senders,
            self.scheduler.attn_cp_cpu_group,
            self.scheduler.attn_tp_cpu_group,
        )
        boot_polls = combined_polls[:num_boot]
        wait_polls = combined_polls[num_boot:]
        bootstrapped_reqs = (
            self._apply_pop_bootstrapped_polls(boot_polls) if num_boot > 0 else []
        )
        return bootstrapped_reqs, wait_polls

    def release_memory_occupation(self):
        self.queue.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()


class SchedulerDisaggregationPrefillMixin:
    """
    Mixin for Scheduler to handle disaggregation prefill
    """

    def _init_w30_midforward_pbr_flush(
        self: Scheduler,
        *,
        all_reduce_min_fn: Optional[Any] = None,
        world_size_fn: Optional[Any] = None,
    ) -> None:
        """Resolve W30 #78 mid-forward PBR flush gate once at Prefill startup."""
        cfg = resolve_w30_midforward_pbr_config(
            self,
            all_reduce_min_fn=all_reduce_min_fn,
            world_size_fn=world_size_fn,
        )
        self._w30_midforward_pbr_config: W30MidforwardPbrConfig = cfg
        if getattr(
            getattr(self, "metrics_reporter", None), "is_stats_logging_rank", False
        ):
            logger.info(
                "[W30-P-MIDFORWARD-PBR-FLUSH] enabled=%s layer=%d min_tokens=%d profile=%s",
                cfg.enabled,
                cfg.layer,
                cfg.min_tokens,
                cfg.profile,
            )

    def _teardown_w30_midforward_pbr_flush(self: Scheduler) -> None:
        """Disable W30 #78 mid-forward PBR flush cleanly on PD role teardown."""
        self._w30_midforward_pbr_config = W30MidforwardPbrConfig(enabled=False)

    def _run_batch_with_optional_midforward_pbr(
        self: Scheduler,
        batch: ScheduleBatch,
    ) -> Tuple[Any, bool, bool]:
        """Run `batch`, optionally flushing oldest `result_queue[0]` at eager HEAD Layer K.

        Returns `(batch_result, midforward_pbr_fired, midforward_war_applied)`.
        When disabled or ineligible, executes stock `self.run_batch(batch)` with
        zero ContextVar arming or slot allocation.
        """
        cfg: Optional[W30MidforwardPbrConfig] = getattr(
            self, "_w30_midforward_pbr_config", None
        )
        if (
            cfg is None
            or not cfg.enabled
            or getattr(self, "disaggregation_mode", None) != DisaggregationMode.PREFILL
            or not getattr(self, "is_generation", False)
            or not getattr(self, "enable_overlap", False)
            or getattr(self, "enable_continuous_input_polling", False)
            or getattr(self, "enable_staging", False)
            or getattr(self, "enable_unified_memory", False)
            or getattr(self, "enable_fpm", False)
            or getattr(self, "dllm_config", None) is not None
            or getattr(self, "last_batch", None) is None
            or len(self.result_queue) != 1
        ):
            return self.run_batch(batch), False, False

        sched_stream = getattr(self, "schedule_stream", None)
        fwd_stream = getattr(self, "forward_stream", None)
        if streams_alias_or_invalid(sched_stream, fwd_stream):
            return self.run_batch(batch), False, False

        oldest_result = self.result_queue[0][1]
        if getattr(oldest_result, "delay_sample_func", None) is not None:
            return self.run_batch(batch), False, False

        fwd_mode = getattr(batch, "forward_mode", None)
        if (
            fwd_mode is None
            or not fwd_mode.is_extend_without_speculative()
            or fwd_mode.is_split_prefill()
            or (callable(getattr(batch, "is_dllm", None)) and batch.is_dllm())
        ):
            return self.run_batch(batch), False, False

        raw_tokens = getattr(batch, "extend_num_tokens", None)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or raw_tokens < 0
        ):
            return self.run_batch(batch), False, False
        batch_tokens = raw_tokens
        if batch_tokens < cfg.min_tokens:
            return self.run_batch(batch), False, False

        expected_head = self.result_queue[0]
        expected_cfg = cfg
        slot_box: List[MidforwardPbrSlot] = []

        def _flush_oldest_pbr(layer_k: int, num_tokens: int) -> None:
            del layer_k, num_tokens
            active_slot = slot_box[0]
            if (
                active_slot.expired
                or getattr(self, "_w30_midforward_pbr_config", None) is not expected_cfg
                or getattr(self, "disaggregation_mode", None)
                != DisaggregationMode.PREFILL
                or not self.result_queue
                or self.result_queue[0] is not expected_head
            ):
                return
            device_mod = getattr(self, "device_module", None)
            if (
                device_mod is not None
                and sched_stream is not None
                and hasattr(device_mod, "stream")
            ):
                stream_ctx = device_mod.stream(sched_stream)
            else:
                stream_ctx = nullcontext()
            with stream_ctx:
                # Apply fine-grained WAR barrier on schedule_stream if published
                # (mirrors stock prefill.py); coarse whole-forward barrier stays
                # deferred past PBR and inflight-queue processing.
                if (
                    getattr(self, "_war_barrier_enabled", True)
                    and not self._war_barrier_is_coarse()
                ):
                    self._apply_war_barrier()
                    active_slot.war_barrier_applied = True
                oldest_batch, oldest_batch_result = self.result_queue.popleft()
                active_slot.pbr_executed = True
                self.process_batch_result(oldest_batch, oldest_batch_result)

        slot = MidforwardPbrSlot(
            layer=cfg.layer,
            min_tokens=cfg.min_tokens,
            callback=_flush_oldest_pbr,
            batch_tokens=batch_tokens,
            profile=cfg.profile,
        )
        slot_box.append(slot)

        t_run_start_ns = time.monotonic_ns() if cfg.profile else 0
        with arm_midforward_pbr(slot):
            batch_result = self.run_batch(batch)
        if cfg.profile and slot.pbr_executed:
            t_run_end_ns = time.monotonic_ns()
            if getattr(
                getattr(self, "metrics_reporter", None),
                "is_stats_logging_rank",
                False,
            ):
                logger.info(
                    "[W30-P-MIDFORWARD-PBR-PROFILE] layer_k=%d num_tokens=%d "
                    "t_enter_cb_ms=%.2f t_pbr_ms=%.2f t_after_run_batch_ms=%.2f "
                    "war_applied=%s",
                    slot.fired_layer,
                    slot.fired_num_tokens,
                    (slot.t_enter_cb_ns - t_run_start_ns) / 1e6,
                    (slot.t_exit_cb_ns - slot.t_enter_cb_ns) / 1e6,
                    (t_run_end_ns - slot.t_exit_cb_ns) / 1e6,
                    slot.war_barrier_applied,
                )
        return batch_result, slot.pbr_executed, slot.war_barrier_applied

    def _init_w25_fake_bootstrap_fastpath(
        self: Scheduler,
        *,
        all_reduce_sum_fn: Optional[Any] = None,
        world_size_fn: Optional[Any] = None,
    ) -> None:
        """Resolve W25 FakeKVSender fastpath gate once at Prefill startup with
        a single pre-validated TP SUM consensus (0 post-SUM local vetoes,
        0 hot-path env reads, fail-closed on any warning/error/topology skew)."""
        self._w25_fake_bootstrap_fastpath_enabled: bool = False

        # Evaluate ALL env parsing, failure-prob safety, role, PP, and topology
        # gates strictly BEFORE entering the SUM all_reduce so -W error or
        # rank-local mismatches can never split TP or strand peers in Gloo.
        parse_error: Optional[Exception] = None
        local_flag = False
        failure_prob_ok = True
        failure_prob_error: Optional[Exception] = None
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            try:
                local_flag = bool(envs.SGLANG_W25_FAKE_BOOTSTRAP_FASTPATH.get())
            except Exception as exc:
                parse_error = exc
            if parse_error is None:
                w_before = len(caught_warnings)
                try:
                    failure_prob = float(envs.SGLANG_TEST_DISAGG_FAILURE_PROB.get())
                    if len(caught_warnings) > w_before or not math.isfinite(
                        failure_prob
                    ):
                        failure_prob_ok = False
                        failure_prob_error = ValueError(
                            "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Invalid "
                            "SGLANG_TEST_DISAGG_FAILURE_PROB value."
                        )
                    elif failure_prob > 0.0:
                        failure_prob_ok = False
                except Exception as exc:
                    failure_prob_ok = False
                    failure_prob_error = ValueError(
                        "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Invalid "
                        f"SGLANG_TEST_DISAGG_FAILURE_PROB value: {exc}"
                    )

        parallel = get_parallel()
        pp_size = getattr(parallel, "pp_size", 1)
        is_prefill = (
            getattr(self, "disaggregation_mode", None) == DisaggregationMode.PREFILL
        )
        expected_tp_size = getattr(self, "tp_size", None)
        if expected_tp_size is None:
            expected_tp_size = getattr(parallel, "tp_size", 1)
        expected_cp_size = getattr(parallel, "attn_cp_size", 1)
        expected_attn_tp_size = getattr(parallel, "attn_tp_size", None)
        tp_cpu_group = getattr(self, "tp_cpu_group", None)

        use_injected = all_reduce_sum_fn is not None and world_size_fn is not None
        dist_ready = use_injected or (
            tp_cpu_group is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )

        ws: Optional[int] = None
        if tp_cpu_group is not None and dist_ready:
            ws = (
                int(world_size_fn(tp_cpu_group))
                if use_injected
                else int(torch.distributed.get_world_size(tp_cpu_group))
            )

        topo_ok = True
        topo_reason = ""
        try:
            if ws is not None and ws > 1:
                cp_size_int = int(expected_cp_size)
                if expected_tp_size is None or int(expected_tp_size) != ws:
                    topo_ok = False
                    topo_reason = (
                        f"tp_cpu_group world_size={ws} != "
                        f"expected_tp_size={expected_tp_size}"
                    )
                elif cp_size_int < 1 or ws % cp_size_int != 0:
                    topo_ok = False
                    topo_reason = (
                        f"invalid attn_cp_size={cp_size_int} for world_size={ws}"
                    )
                elif expected_attn_tp_size is not None and (
                    int(expected_attn_tp_size) < 1
                    or cp_size_int * int(expected_attn_tp_size) != ws
                ):
                    topo_ok = False
                    topo_reason = (
                        f"attn_cp_size({cp_size_int})*"
                        f"attn_tp_size({expected_attn_tp_size}) != "
                        f"tp_cpu_group world_size={ws}"
                    )
                else:
                    resolved_attn_tp_size = (
                        int(expected_attn_tp_size)
                        if expected_attn_tp_size is not None
                        else ws // cp_size_int
                    )
                    tp_group = getattr(self, "tp_group", None)
                    tp_group_ranks = getattr(tp_group, "ranks", None)
                    tp_rank_set: Optional[set] = None
                    if tp_group_ranks is not None:
                        tp_rank_set = set(tp_group_ranks)
                        tp_global_rank = getattr(tp_group, "rank", None)
                        if len(tp_rank_set) != ws or len(tp_group_ranks) != ws:
                            topo_ok = False
                            topo_reason = (
                                f"tp_group.ranks unique={len(tp_rank_set)} "
                                f"len={len(tp_group_ranks)} != world_size={ws}"
                            )
                        elif (
                            tp_global_rank is not None
                            and tp_global_rank not in tp_rank_set
                        ):
                            topo_ok = False
                            topo_reason = (
                                f"tp_group.rank={tp_global_rank} "
                                "not in tp_group.ranks"
                            )
                    tp_group_ws = getattr(tp_group, "world_size", None)
                    if topo_ok and tp_group_ws is not None and int(tp_group_ws) != ws:
                        topo_ok = False
                        topo_reason = (
                            f"tp_group.world_size={tp_group_ws} != world_size={ws}"
                        )
                    local_tp_rank = getattr(self, "tp_rank", None)
                    if topo_ok and local_tp_rank is not None and not (
                        0 <= int(local_tp_rank) < ws
                    ):
                        topo_ok = False
                        topo_reason = (
                            f"tp_rank={local_tp_rank} out of range [0, {ws})"
                        )
                    if topo_ok:
                        for sg_name, sg_expected in (
                            ("attn_cp_group", cp_size_int),
                            ("attn_tp_group", resolved_attn_tp_size),
                        ):
                            sg = getattr(self, sg_name, None)
                            sg_ranks = getattr(sg, "ranks", None)
                            if sg_ranks is not None:
                                sg_rank_set = set(sg_ranks)
                                if (
                                    len(sg_rank_set) != sg_expected
                                    or len(sg_ranks) != sg_expected
                                ):
                                    topo_ok = False
                                    topo_reason = (
                                        f"{sg_name}.ranks unique={len(sg_rank_set)} "
                                        f"len={len(sg_ranks)} != expected={sg_expected}"
                                    )
                                    break
                                if (
                                    tp_rank_set is not None
                                    and not sg_rank_set.issubset(tp_rank_set)
                                ):
                                    topo_ok = False
                                    topo_reason = (
                                        f"{sg_name}.ranks not subset of tp_group.ranks"
                                    )
                                    break
                                sg_global_rank = getattr(sg, "rank", None)
                                if (
                                    sg_global_rank is not None
                                    and sg_global_rank not in sg_rank_set
                                ):
                                    topo_ok = False
                                    topo_reason = (
                                        f"{sg_name}.rank={sg_global_rank} "
                                        f"not in {sg_name}.ranks"
                                    )
                                    break
                            sg_ws = getattr(sg, "world_size", None)
                            if sg_ws is not None and int(sg_ws) != sg_expected:
                                topo_ok = False
                                topo_reason = (
                                    f"{sg_name}.world_size={sg_ws} != "
                                    f"expected={sg_expected}"
                                )
                                break
            else:
                if expected_tp_size is not None and int(expected_tp_size) > 1:
                    topo_ok = False
                    topo_reason = (
                        f"missing/singleton tp_cpu_group (ws={ws}) for "
                        f"expected_tp_size={expected_tp_size}"
                    )
        except Exception as exc:
            topo_ok = False
            topo_reason = f"topology validation error: {exc}"

        local_eligible = bool(
            parse_error is None
            and failure_prob_error is None
            and local_flag
            and is_prefill
            and pp_size == 1
            and failure_prob_ok
            and topo_ok
        )

        # Single canonical SUM vote across tp_cpu_group (0 post-SUM local vetoes).
        if ws is not None and ws > 1:
            vote = [
                int(local_eligible),
                int(parse_error is not None),
                int(local_flag),
                int(failure_prob_error is not None),
            ]
            if use_injected:
                reduced = [int(x) for x in all_reduce_sum_fn(vote, tp_cpu_group)]
            else:
                tensor = torch.tensor(vote, dtype=torch.int32, device="cpu")
                torch.distributed.all_reduce(
                    tensor,
                    op=torch.distributed.ReduceOp.SUM,
                    group=tp_cpu_group,
                )
                reduced = tensor.tolist()
            (
                total_enabled,
                total_parse_errors,
                total_local_flags,
                total_fp_errors,
            ) = (int(reduced[0]), int(reduced[1]), int(reduced[2]), int(reduced[3]))
            if total_parse_errors > 0:
                if parse_error is not None:
                    raise parse_error
                raise ValueError(
                    "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Peer rank failed env "
                    "validation for SGLANG_W25_FAKE_BOOTSTRAP_FASTPATH."
                )
            if total_local_flags > 0 and total_fp_errors > 0:
                if failure_prob_error is not None:
                    raise failure_prob_error
                raise ValueError(
                    "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Peer rank failed env "
                    "validation for SGLANG_TEST_DISAGG_FAILURE_PROB."
                )
            if total_enabled == ws:
                self._w25_fake_bootstrap_fastpath_enabled = True
            else:
                if total_enabled > 0 or local_flag:
                    logger.warning(
                        "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Disabling fail-closed "
                        "via TP SUM consensus (%d/%d ranks eligible; local_topo=%s).",
                        total_enabled,
                        ws,
                        topo_reason or "ok",
                    )
                return
        else:
            if parse_error is not None:
                raise parse_error
            if local_flag and failure_prob_error is not None:
                raise failure_prob_error
            if not topo_ok and local_flag:
                logger.warning(
                    "[W25-P-FAKE-BOOTSTRAP-FASTPATH] Disabling fail-closed: %s.",
                    topo_reason,
                )
            self._w25_fake_bootstrap_fastpath_enabled = local_eligible

        if self._w25_fake_bootstrap_fastpath_enabled and getattr(
            getattr(self, "metrics_reporter", None), "is_stats_logging_rank", False
        ):
            logger.info(
                "[W25-P-FAKE-BOOTSTRAP-FASTPATH] enabled=True "
                "(FAKE_BOOTSTRAP_HOST=%s, FakeKVSender-only, PP=1, TP consensus OK)",
                FAKE_BOOTSTRAP_HOST,
            )

    def _teardown_w25_fake_bootstrap_fastpath(self: Scheduler) -> None:
        """Disable W25 fastpath on PD role teardown."""
        self._w25_fake_bootstrap_fastpath_enabled = False

    def _is_w25_fake_bootstrap_fastpath_active(self: Scheduler) -> bool:
        return bool(
            getattr(self, "_w25_fake_bootstrap_fastpath_enabled", False)
            and getattr(self, "disaggregation_mode", None) == DisaggregationMode.PREFILL
            and get_parallel().pp_size == 1
        )

    def _is_w25_fake_bootstrap_req(self: Scheduler, req: Req) -> bool:
        if not self._is_w25_fake_bootstrap_fastpath_active():
            return False
        if getattr(req, "bootstrap_host", None) != FAKE_BOOTSTRAP_HOST:
            return False
        sender = getattr(req, "disagg_kv_sender", None)
        return isinstance(sender, FakeKVSender)

    def _init_w17_prelaunch_index_snapshot(self: Scheduler) -> None:
        """Validate, run single canonical TP=8 SUM consensus, freeze topology mode,
        and install trackers/wrappers ONLY when ON (preserves any unretired
        quarantined pinned pools/budget across failed-sync reinit)."""
        self._w17_prelaunch_snapshot_enabled: bool = False
        self._w17_topology_mode: str = "OFF"
        self._w17_active_prelaunch_snapshot: Optional[PrelaunchBatchSnapshot] = None
        self._w17_pinned_budget: Optional[PinnedHostByteBudget] = None
        self._w17_prelaunch_ring_pool: Optional[PrelaunchBatchRingPool] = None
        self._w17_early_send_pool: Optional[EarlySendPinnedLeasePool] = None
        self._w17_dummy_pages_cache: Optional[DummyCPPagesCache] = None
        self._w17_req_write_tracker = None
        self._w17_swa_epoch_tracker = None
        self._w17_outstanding_snapshots: set = set()
        self._w17_prelaunch_capture_and_run_forward = None
        # Do NOT reset _w17_retained_pinned_budget or _w17_retained_quarantine_pools:
        # unretired quarantined pinned buffers & their byte credit MUST persist
        # across failed-sync teardown and reinitialization (P1-4).

        parallel = get_parallel()
        expected_tp_size = getattr(self, "tp_size", None)
        if expected_tp_size is None:
            expected_tp_size = getattr(parallel, "tp_size", None)
        tp_group = getattr(self, "tp_group", None)
        attn_cp_group = getattr(self, "attn_cp_group", None)
        attn_tp_group = getattr(self, "attn_tp_group", None)
        enabled = resolve_and_verify_prelaunch_snapshot_gate(
            tp_cpu_group=getattr(self, "tp_cpu_group", None),
            expected_tp_size=expected_tp_size,
            expected_cp_size=getattr(parallel, "attn_cp_size", None),
            expected_attn_tp_size=getattr(parallel, "attn_tp_size", None),
            required_world_size=REQUIRED_PREFILL_TP_SIZE,
            tp_group_ranks=getattr(tp_group, "ranks", None),
            subgroup_ranks=(
                getattr(attn_cp_group, "ranks", None),
                getattr(attn_tp_group, "ranks", None),
            ),
        )
        if not enabled:
            return

        if (
            getattr(self, "enable_unified_memory", False)
            or getattr(self, "enable_staging", False)
            or getattr(parallel, "pp_size", 1) != 1
        ):
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: unsupported "
                "configuration (unified_memory=%s, staging=%s, pp_size=%s).",
                getattr(self, "enable_unified_memory", False),
                getattr(self, "enable_staging", False),
                getattr(parallel, "pp_size", 1),
            )
            return

        kv_mgr = getattr(
            getattr(self, "disagg_prefill_bootstrap_queue", None),
            "kv_manager",
            None,
        )
        if kv_mgr is None:
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: missing kv_manager."
            )
            return
        if getattr(kv_mgr, "kv_shard_size", 1) != 1:
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: kv_shard_size=%s != 1.",
                getattr(kv_mgr, "kv_shard_size", None),
            )
            return

        is_dummy = bool(getattr(kv_mgr, "is_dummy_cp_rank", False))
        raw_all_cp = bool(getattr(kv_mgr, "enable_all_cp_ranks_for_transfer", False))
        effective_all_cp = raw_all_cp and not getattr(
            parallel, "enable_dsa_cache_layer_split", False
        )
        if effective_all_cp or (is_dummy and raw_all_cp):
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: unsupported CP "
                "transfer topology (is_dummy=%s, all_cp=%s, layer_split=%s).",
                is_dummy,
                raw_all_cp,
                getattr(parallel, "enable_dsa_cache_layer_split", False),
            )
            return

        if is_dummy:
            self._w17_prelaunch_snapshot_enabled = True
            self._w17_topology_mode = "DUMMY_CP_SKIP"
            self._w17_dummy_pages_cache = DummyCPPagesCache()
            return

        req_tracker = install_req_to_token_write_tracker(
            getattr(self, "req_to_token_pool", None)
        )
        if req_tracker is None:
            logger.warning(
                "[W17-P-PRELAUNCH-SNAPSHOT] Disabling fail-closed: req_to_token_pool "
                "does not support provenance tracker."
            )
            return

        swa_tracker = install_swa_epoch_tracker(
            getattr(self, "token_to_kv_pool_allocator", None),
            model_window_size=getattr(self, "sliding_window_size", None),
        )
        if swa_tracker is not None:
            self.req_to_token_pool._w17_swa_tracker = swa_tracker

        # P1-4: Attempt quiescent retirement of any retained quarantine pools
        # from an earlier failed-sync teardown, then reuse the persistent
        # scheduler-scoped PinnedHostByteBudget so any unretired quarantined
        # bytes stay charged against the unified 8 MiB ceiling.
        self._retire_w17_retained_quarantines(self._w17_quiescence_sync_fn())
        budget = getattr(self, "_w17_retained_pinned_budget", None)
        if budget is None:
            budget = PinnedHostByteBudget()
            self._w17_retained_pinned_budget = budget
        self._w17_pinned_budget = budget
        self._w17_prelaunch_ring_pool = PrelaunchBatchRingPool(budget=budget)
        self._w17_early_send_pool = EarlySendPinnedLeasePool(budget=budget)
        self._w17_req_write_tracker = req_tracker
        self._w17_swa_epoch_tracker = swa_tracker
        self._w17_prelaunch_snapshot_enabled = True
        self._w17_topology_mode = "ACTIVE_SENDER"

        # Bind run_batch capture wrapper and process_batch_result cleanup
        # wrapper ONLY on enabled ACTIVE_SENDER Prefill instances (P1-2 / P1-4).
        self._w17_prelaunch_capture_and_run_forward = (
            self._w17_capture_and_run_batch_forward
        )
        if hasattr(self, "process_batch_result") and not hasattr(
            self, "_w17_orig_process_batch_result"
        ):
            self._w17_pbr_was_instance_attr = "process_batch_result" in self.__dict__
            orig_pbr = self.process_batch_result

            def _guarded_process_batch_result(batch, result):
                try:
                    return orig_pbr(batch, result)
                finally:
                    leftover = getattr(result, "prelaunch_index_snapshot", None)
                    if leftover is not None:
                        result.prelaunch_index_snapshot = None
                        leftover.release()

            self._w17_orig_process_batch_result = orig_pbr
            self.process_batch_result = _guarded_process_batch_result

        if getattr(
            getattr(self, "metrics_reporter", None), "is_stats_logging_rank", False
        ):
            logger.info(
                "[W17-P-PRELAUNCH-SNAPSHOT] enabled=True mode=%s swa_owner_bound=%s "
                "(single canonical TP SUM consensus OK, max_pinned_bytes=%d, 0 hot-path env/Gloo)",
                self._w17_topology_mode,
                swa_tracker is not None,
                budget.max_bytes,
            )

    def _w17_capture_and_run_batch_forward(
        self: Scheduler,
        batch: ScheduleBatch,
        pp_proxy_tensors: Optional[Any] = None,
    ):
        """Capture pre-launch snapshot strictly AFTER early-send & BEFORE forward."""
        prelaunch_snapshot = (
            self._maybe_capture_prelaunch_index_snapshot(batch)
            if getattr(self, "is_generation", False)
            else None
        )
        try:
            ret = self._run_batch_forward(batch, pp_proxy_tensors=pp_proxy_tensors)
        except BaseException:
            if prelaunch_snapshot is not None:
                prelaunch_snapshot.release()
            raise
        if prelaunch_snapshot is not None:
            if hasattr(ret, "prelaunch_index_snapshot"):
                ret.prelaunch_index_snapshot = prelaunch_snapshot
            else:
                prelaunch_snapshot.release()
        return ret

    def _w17_quiescence_sync_fn(self: Scheduler):
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
            return cuda_mod.synchronize
        return None

    def _retire_w17_retained_quarantines(
        self: Scheduler, sync_fn: Optional[Any], *, reclaim_orphaned: bool = False
    ) -> None:
        """Retire any retained quarantined pools from prior failed-sync teardowns
        once device synchronization succeeds (P1-4 / P1-3)."""
        retained = getattr(self, "_w17_retained_quarantine_pools", None)
        if not retained:
            return
        still_retained = []
        for pool in list(retained):
            pool.destroy_on_quiescence(sync_fn, reclaim_orphaned=reclaim_orphaned)
            if pool.has_retained_allocations:
                still_retained.append(pool)
        self._w17_retained_quarantine_pools = still_retained
        if not still_retained:
            retained_budget = getattr(self, "_w17_retained_pinned_budget", None)
            active_budget = getattr(self, "_w17_pinned_budget", None)
            if (
                retained_budget is not None
                and retained_budget is not active_budget
                and retained_budget.total_bytes == 0
            ):
                self._w17_retained_pinned_budget = None

    def _retain_w17_pool_if_unretired(self: Scheduler, pool: Optional[Any]) -> None:
        """Keep strong references to any pool still holding unretired pinned
        memory so its buffers and budget credit survive teardown/reinit (P1-4)."""
        if pool is None or not getattr(pool, "has_retained_allocations", False):
            return
        retained = getattr(self, "_w17_retained_quarantine_pools", None)
        if retained is None:
            retained = []
            self._w17_retained_quarantine_pools = retained
        if not any(existing is pool for existing in retained):
            retained.append(pool)
        pool_budget = getattr(pool, "budget", None)
        if pool_budget is not None:
            cur_budget = getattr(self, "_w17_retained_pinned_budget", None)
            if cur_budget is None or cur_budget.total_bytes == 0:
                self._w17_retained_pinned_budget = pool_budget

    def _drain_w17_prelaunch_index_snapshots(
        self: Scheduler,
        *,
        quiescent: bool = False,
        destroy_pools: bool = False,
        reclaim_orphaned: bool = False,
    ) -> None:
        """Deterministically drain result_queue, active, and outstanding snapshot
        owners without ever recycling unconfirmed DMA (P1-4 / F4 / P1-6)."""
        active = getattr(self, "_w17_active_prelaunch_snapshot", None)
        self._w17_active_prelaunch_snapshot = None
        if active is not None:
            active.release()

        rq = getattr(self, "result_queue", None)
        if rq:
            for item in list(rq):
                if isinstance(item, tuple) and len(item) >= 2:
                    res = item[1]
                    snap = getattr(res, "prelaunch_index_snapshot", None)
                    if snap is not None:
                        res.prelaunch_index_snapshot = None
                        snap.release()

        outstanding = getattr(self, "_w17_outstanding_snapshots", None)
        if outstanding:
            for snap in list(outstanding):
                snap.release()

        if quiescent:
            sync_fn = self._w17_quiescence_sync_fn()
            ring_pool = getattr(self, "_w17_prelaunch_ring_pool", None)
            early_pool = getattr(self, "_w17_early_send_pool", None)
            if destroy_pools:
                if ring_pool is not None:
                    ring_pool.destroy_on_quiescence(
                        sync_fn, reclaim_orphaned=reclaim_orphaned
                    )
                if early_pool is not None:
                    early_pool.destroy_on_quiescence(
                        sync_fn, reclaim_orphaned=reclaim_orphaned
                    )
            else:
                if ring_pool is not None:
                    ring_pool.retire_quarantined_on_quiescence(sync_fn)
                if early_pool is not None:
                    early_pool.retire_quarantined_on_quiescence(sync_fn)
            self._retire_w17_retained_quarantines(
                sync_fn, reclaim_orphaned=reclaim_orphaned
            )

    def _teardown_w17_prelaunch_index_snapshot(self: Scheduler) -> None:
        """Cleanly unwind trackers, wrappers, and pinned pools on role switch
        while retaining any unretired quarantined buffers & budget across roles."""
        ring_pool = getattr(self, "_w17_prelaunch_ring_pool", None)
        early_pool = getattr(self, "_w17_early_send_pool", None)
        active_budget = getattr(self, "_w17_pinned_budget", None)
        self._drain_w17_prelaunch_index_snapshots(
            quiescent=True, destroy_pools=True, reclaim_orphaned=True
        )
        # Retain any pool whose quarantined/in-flight pinned memory could not be
        # retired (e.g. failed torch.cuda.synchronize) so it is NEVER GC'd or
        # dropped from the unified 8 MiB budget across P->D->P role switches.
        self._retain_w17_pool_if_unretired(ring_pool)
        self._retain_w17_pool_if_unretired(early_pool)
        if (
            active_budget is not None
            and active_budget.total_bytes > 0
            and getattr(self, "_w17_retained_pinned_budget", None) is None
        ):
            self._w17_retained_pinned_budget = active_budget
        self._w17_prelaunch_ring_pool = None
        self._w17_early_send_pool = None
        self._w17_pinned_budget = None
        retained = getattr(self, "_w17_retained_quarantine_pools", None)
        retained_budget = getattr(self, "_w17_retained_pinned_budget", None)
        if not retained and (
            retained_budget is None or retained_budget.total_bytes == 0
        ):
            self._w17_retained_pinned_budget = None
        if hasattr(self, "_w17_orig_process_batch_result"):
            if getattr(self, "_w17_pbr_was_instance_attr", False):
                self.process_batch_result = self._w17_orig_process_batch_result
            else:
                self.__dict__.pop("process_batch_result", None)
            delattr(self, "_w17_orig_process_batch_result")
        if hasattr(self, "_w17_pbr_was_instance_attr"):
            delattr(self, "_w17_pbr_was_instance_attr")
        uninstall_req_to_token_write_tracker(getattr(self, "req_to_token_pool", None))
        uninstall_swa_epoch_tracker(getattr(self, "_w17_swa_epoch_tracker", None))
        self._w17_req_write_tracker = None
        self._w17_swa_epoch_tracker = None
        self._w17_prelaunch_capture_and_run_forward = None
        self._w17_prelaunch_snapshot_enabled = False
        self._w17_topology_mode = "OFF"

    def _maybe_capture_prelaunch_index_snapshot(
        self: Scheduler, batch: ScheduleBatch
    ) -> Optional[PrelaunchBatchSnapshot]:
        """Enqueue pre-launch index translation + async D2H on schedule_stream
        strictly BEFORE ``forward_stream.wait_stream(schedule_stream)`` and
        Batch N forward execution. All fallible discovery runs BEFORE ring slot
        acquisition (P1-4)."""
        if getattr(self, "_w17_topology_mode", "OFF") != "ACTIVE_SENDER":
            return None
        if getattr(self, "kv_checksum_computer", None) is not None:
            return None
        if (
            not batch.forward_mode.is_extend()
            or batch.forward_mode.is_prebuilt()
            or batch.forward_mode.is_split_prefill()
            or not batch.reqs
        ):
            return None

        req_tracker = getattr(self, "_w17_req_write_tracker", None)
        ring_pool = getattr(self, "_w17_prelaunch_ring_pool", None)
        if req_tracker is None or ring_pool is None:
            return None

        req_to_token_pool = self.req_to_token_pool
        allocator = self.token_to_kv_pool_allocator
        req_to_token = getattr(req_to_token_pool, "req_to_token", None)
        if req_to_token is None:
            return None
        page_size = allocator.page_size
        if page_size <= 0:
            return None

        # P1-4: perform ALL fallible capability discovery BEFORE slot acquisition!
        kv_mgr = getattr(
            getattr(self, "disagg_prefill_bootstrap_queue", None),
            "kv_manager",
            None,
        )
        if kv_mgr is None:
            return None
        state_types = getattr(getattr(kv_mgr, "kv_args", None), "state_types", ()) or ()
        want_swa = (
            StateType.SWA in state_types or StateType.BLOCK_SCALE_SWA in state_types
        )
        swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
        has_paged_swa = False
        swa_window_size = None
        if want_swa and swa_tracker is not None:
            kvcache = allocator.get_kvcache()
            swa_window_size = getattr(self, "sliding_window_size", None)
            has_paged_swa = (
                kvcache is not None
                and getattr(kvcache, "request_window", None) is None
                and swa_window_size is not None
                and hasattr(allocator, "translate_swa_indices_for_transfer")
            )
        tree_cache = getattr(self, "tree_cache", None)
        supports_prefix_sharing = bool(
            tree_cache is not None
            and callable(getattr(tree_cache, "supports_prefix_sharing", None))
            and tree_cache.supports_prefix_sharing()
        )

        # Acquire bounded static pinned slot ONLY after capability discovery succeeds.
        # P1-2: Caller-owned ``slot_holder`` captures the slot before acquire()
        # returns so even a return-event interruption releases the raw slot with
        # 0 stranded slots or leaked budget bytes.
        slot_holder: list = []
        slot = None
        batch_snapshot: Optional[PrelaunchBatchSnapshot] = None
        issued_any_copy = False
        try:
            slot = ring_pool.acquire(torch.int32, out_holder=slot_holder)
            if slot is None:
                return None
            entries: Dict[int, ReqIndexSnapshot] = {}
            outstanding = self._w17_outstanding_snapshots
            batch_snapshot = PrelaunchBatchSnapshot(
                ring_pool,
                slot,
                entries,
                on_dispose=outstanding.discard,
            )
            outstanding.add(batch_snapshot)
            offset = 0
            cap = slot.tensor.numel()
            for req in batch.reqs:
                if is_aborted(req) or not req.kv.holds_kv or req.kv.req_pool_idx is None:
                    continue
                sender = getattr(req, "disagg_kv_sender", None)
                if sender is None or not getattr(
                    sender, "supports_host_tensor_indices", False
                ):
                    continue
                if getattr(sender, "conclude_state", None) in (
                    KVPoll.Success,
                    KVPoll.Failed,
                ):
                    continue
                if sender.get_max_transfer_tokens() is not None:
                    continue

                transfer_input_len = len(req.origin_input_ids)
                if req.extend_end is None:
                    continue
                seq_len = min(int(req.extend_end), transfer_input_len)
                is_last_chunk = (
                    batch.chunked_req is not req and seq_len >= transfer_input_len
                )
                kv_end_idx = (
                    seq_len if is_last_chunk else (seq_len - seq_len % page_size)
                )
                if (
                    req.inflight_middle_chunks > 0
                    and not req.pending_bootstrap
                    and 0 < req.tmp_end_idx <= kv_end_idx
                ):
                    kv_start_idx = max(
                        int(req.start_send_idx),
                        (int(req.tmp_end_idx) // page_size) * page_size,
                    )
                else:
                    kv_start_idx = int(req.start_send_idx)

                req_pool_idx = int(req.kv.req_pool_idx)
                row_state = req_tracker.snapshot_clean_row_state(
                    req_to_token_pool, req_pool_idx
                )
                if row_state is None:
                    # P0-3: active req_to_token writer in progress -> skip req.
                    continue
                req_gen, global_epoch, row_seq = row_state
                swa_remap_epoch = 0
                swa_direct_clear_epoch = 0
                swa_disjoint_free_epoch = 0

                has_kv = False
                kv_offset = offset
                kv_num_pages = 0
                if kv_end_idx >= kv_start_idx:
                    need_kv = (
                        (kv_end_idx - kv_start_idx + page_size - 1) // page_size
                        if kv_end_idx > kv_start_idx
                        else 0
                    )
                    if offset + need_kv <= cap:
                        if need_kv > 0:
                            raw_kv = req_to_token[req_pool_idx, kv_start_idx:kv_end_idx]
                            pages_dev = (raw_kv[::page_size] // page_size).to(
                                torch.int32
                            )
                            issued_any_copy = True
                            slot.tensor[offset : offset + need_kv].copy_(
                                pages_dev, non_blocking=True
                            )
                            offset += need_kv
                        # P0-3 seqlock post-capture check: reject if any writer
                        # overlapped or completed during KV capture.
                        if req_tracker.is_prefix_clean(
                            req_to_token_pool,
                            req_pool_idx=req_pool_idx,
                            req_gen=req_gen,
                            global_epoch=global_epoch,
                            row_seq=row_seq,
                            end_idx=kv_end_idx,
                        ):
                            has_kv = True
                            kv_num_pages = need_kv

                has_swa = False
                swa_offset = offset
                swa_num_pages = 0
                swa_window_start = 0
                swa_private_suffix = False
                if is_last_chunk and has_paged_swa:
                    swa_window_start = max(
                        int(req.disagg_decode_prefix_len),
                        seq_len - int(swa_window_size),
                    )
                    swa_window_start = (swa_window_start // page_size) * page_size
                    # P2-3: private suffix ownership is guaranteed ONLY when
                    # the SWA window lies strictly within the uninserted suffix
                    # [req.prefix_len, seq_len) under radix prefix sharing.
                    swa_private_suffix = (
                        supports_prefix_sharing
                        and swa_window_start >= int(req.prefix_len)
                    )
                    swa_pre = swa_tracker.snapshot_clean_epochs(
                        private_suffix_guaranteed=swa_private_suffix
                    )
                    need_swa = (
                        (seq_len - swa_window_start + page_size - 1) // page_size
                        if seq_len > swa_window_start
                        else 0
                    )
                    if swa_pre is not None and offset + need_swa <= cap:
                        (
                            swa_remap_epoch,
                            swa_direct_clear_epoch,
                            swa_disjoint_free_epoch,
                        ) = swa_pre
                        if need_swa > 0:
                            win_full = req_to_token[
                                req_pool_idx, swa_window_start:seq_len
                            ]
                            win_swa = allocator.translate_swa_indices_for_transfer(
                                win_full
                            )
                            swa_pages_dev = (win_swa[::page_size] // page_size).to(
                                torch.int32
                            )
                            issued_any_copy = True
                            slot.tensor[offset : offset + need_swa].copy_(
                                swa_pages_dev, non_blocking=True
                            )
                            offset += need_swa
                        # P0-3 seqlock post-capture check: accept SWA ONLY if
                        # neither SWA mapping nor req_to_token mutated during capture.
                        if swa_tracker.is_clean(
                            remap_epoch=swa_remap_epoch,
                            direct_clear_epoch=swa_direct_clear_epoch,
                            disjoint_free_epoch=swa_disjoint_free_epoch,
                            private_suffix_guaranteed=swa_private_suffix,
                        ) and req_tracker.is_prefix_clean(
                            req_to_token_pool,
                            req_pool_idx=req_pool_idx,
                            req_gen=req_gen,
                            global_epoch=global_epoch,
                            row_seq=row_seq,
                            end_idx=seq_len,
                        ):
                            has_swa = True
                            swa_num_pages = need_swa

                if has_kv or has_swa:
                    entries[id(req)] = ReqIndexSnapshot(
                        rid=req.rid,
                        req_pool_idx=req_pool_idx,
                        req_gen=req_gen,
                        global_write_epoch=global_epoch,
                        row_write_seq=row_seq,
                        swa_remap_epoch=swa_remap_epoch,
                        swa_direct_clear_epoch=swa_direct_clear_epoch,
                        swa_disjoint_free_epoch=swa_disjoint_free_epoch,
                        page_size=page_size,
                        has_kv=has_kv,
                        kv_start_idx=kv_start_idx,
                        kv_end_idx=kv_end_idx,
                        kv_offset=kv_offset,
                        kv_num_pages=kv_num_pages,
                        has_swa=has_swa,
                        seq_len=seq_len,
                        swa_window_start=swa_window_start,
                        swa_private_suffix=swa_private_suffix,
                        swa_offset=swa_offset,
                        swa_num_pages=swa_num_pages,
                    )

            if not entries:
                batch_snapshot.release()
                return None
            if issued_any_copy:
                batch_snapshot.record(torch.cuda.current_stream())
            else:
                batch_snapshot._dma_done = True
            return batch_snapshot
        except BaseException:
            if batch_snapshot is not None:
                if issued_any_copy:
                    batch_snapshot.quarantine()
                else:
                    batch_snapshot.release()
            else:
                acquired_slot = (
                    slot
                    if slot is not None
                    else (slot_holder[0] if slot_holder else None)
                )
                if acquired_slot is not None:
                    ring_pool.release(acquired_slot)
            raise

    def maybe_prefetch_staging_for_batch(self: Scheduler, batch: ScheduleBatch) -> None:
        """Pre-send STAGING_REQ so decode allocates staging during GPU forward."""
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        prefetch = getattr(kv_mgr, "_prefetch_staging_reqs", None)
        if prefetch is None:
            return
        for req in batch.reqs:
            room = getattr(req, "bootstrap_room", None)
            if room is not None and room in kv_mgr.transfer_infos:
                prefetch(room)

    def checkpoint_disagg_prefill(self: Scheduler, req: Req) -> None:
        cache = self.tree_cache
        if req.pending_bootstrap and _uses_write_through_cache(cache):
            cache.advance_unpublished_req(req)
            req.prefix_len = req.extend_end
            return

        checkpoint_kv_cache(req, cache)
        if self.enable_overlap and getattr(req, "inflight_middle_chunks", 0) > 0:
            self._disagg_inflight_tree_write_iter = max(
                getattr(self, "_disagg_inflight_tree_write_iter", 0),
                getattr(self, "forward_ct", 0),
            )

    def release_aborted_prefill_waiting_req(self: Scheduler, req: Req) -> None:
        self.clear_pending_chunk_send(req)
        sender = getattr(req, "disagg_kv_sender", None)
        if sender is not None and hasattr(sender, "abort"):
            sender.abort()
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        req.pending_bootstrap = False

    _w16_last_tick_deferred_reval: bool = False

    def _apply_waiting_bootstrap_polls(
        self: Scheduler,
        candidates: List[Req],
        polls: List[KVPoll],
    ) -> None:
        failed = set()
        for req, poll in zip(candidates, polls):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
                failed.add(req)
            elif (
                poll == KVPoll.WaitingForInput
                and req.pending_bootstrap
                and not should_force_retry(req)
            ):
                # Optimistic requests reserved a metadata buffer when popped, so
                # finalize cannot fail here; if it ever does, the request stays
                # pending and the post-forward check resolves it.
                self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
        if failed:
            self.waiting_queue = [
                req for req in self.waiting_queue if req not in failed
            ]

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def resolve_waiting_queue_bootstrap(
        self: Scheduler,
        skip_reqs: Optional[set] = None,
    ) -> None:
        """Resolve bootstrap status for waiting prefill requests before admission.

        Covers the window between leaving the bootstrap queue and being admitted
        into a running batch: aborts requests whose decode peer died, and
        finalizes optimistic requests whose bootstrap completed so they skip
        the post-forward bootstrap check.
        """
        skip_same_tick = (
            bool(skip_reqs) and envs.SGLANG_OPT_SKIP_SAME_TICK_BOOTSTRAP_REPOLL.get()
        )
        candidates = [
            req
            for req in self.waiting_queue
            if not is_aborted(req)
            and (
                not skip_same_tick
                or req not in skip_reqs
                or req.pending_bootstrap
            )
        ]
        if not candidates:
            return
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in candidates],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        self._apply_waiting_bootstrap_polls(candidates, polls)

    def _merge_deferred_waiting_reqs(
        self: Scheduler,
        bootstrapped_reqs: List[Req],
        deferred_ids: set,
    ) -> None:
        """Restore newly-popped deferred-revalidation reqs into waiting_queue in exact relative order."""
        surviving_ids = {id(req) for req in self.waiting_queue}
        before_anchor: Dict[int, List[Req]] = {}
        pending_group: List[Req] = []
        for req in bootstrapped_reqs:
            req_id = id(req)
            if req_id in deferred_ids:
                pending_group.append(req)
            elif req_id in surviving_ids and pending_group:
                before_anchor[req_id] = pending_group
                pending_group = []
        merged: List[Req] = []
        for req in self.waiting_queue:
            pre = before_anchor.get(id(req))
            if pre:
                merged.extend(pre)
            merged.append(req)
        if pending_group:
            merged.extend(pending_group)
        self.waiting_queue = merged

    def has_bootstrapped_waiting_req(self: Scheduler) -> bool:
        return any(
            not req.pending_bootstrap and not is_aborted(req)
            for req in self.waiting_queue
        )

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_disagg_prefill_batch_to_run(
        self: Scheduler,
        running_batch: ScheduleBatch,
        last_batch: Optional[ScheduleBatch],
        should_retry_storage_prefetch: bool = True,
        just_bootstrapped_reqs: Optional[List[Req]] = None,
        coalesce_bootstrap: bool = False,
    ) -> NextBatchPlan:
        self._w16_last_tick_deferred_reval = False
        self.process_pending_chunked_abort()
        self._process_hicache_events(
            should_retry_storage_prefetch=should_retry_storage_prefetch
        )

        # HACK (byronhsu): reset the batch_is_full flag because we never enter update_running_batch which resets it
        # Otherwise, it hangs under high concurrency
        running_batch.batch_is_full = False

        bootstrapped_for_restore: List[Req] = []
        deferred_ids: set = set()
        if (
            coalesce_bootstrap
            and self._w16_ingest_phase1
            and self.disagg_prefill_bootstrap_queue.pp_size == 1
        ):
            wait_candidates = [
                req for req in self.waiting_queue if not is_aborted(req)
            ]
            bootstrapped_reqs, wait_polls = (
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped_with_waiting_polls(
                    wait_candidates
                )
            )
            if wait_candidates:
                self._apply_waiting_bootstrap_polls(wait_candidates, wait_polls)
            skip_same_tick = (
                bool(bootstrapped_reqs)
                and envs.SGLANG_OPT_SKIP_SAME_TICK_BOOTSTRAP_REPOLL.get()
            )
            eligible_boot: List[Req] = []
            for req in bootstrapped_reqs:
                if not req.pending_bootstrap and skip_same_tick:
                    eligible_boot.append(req)
                else:
                    deferred_ids.add(id(req))
            if eligible_boot:
                self.waiting_queue.extend(eligible_boot)
            if deferred_ids:
                bootstrapped_for_restore = bootstrapped_reqs
                self._w16_last_tick_deferred_reval = True
        else:
            if coalesce_bootstrap:
                just_bootstrapped_reqs = (
                    self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                )
                self.waiting_queue.extend(just_bootstrapped_reqs)
            skip_reqs = (
                {req for req in just_bootstrapped_reqs if not req.pending_bootstrap}
                if just_bootstrapped_reqs
                and envs.SGLANG_OPT_SKIP_SAME_TICK_BOOTSTRAP_REPOLL.get()
                else None
            )
            self.resolve_waiting_queue_bootstrap(skip_reqs=skip_reqs)

        try:
            # Skip repeated chunk processing while polling a pending batch.
            if last_batch is None or not last_batch.prefill_chunk_processed:
                self.process_prefill_chunk(
                    last_batch=last_batch, running_batch=running_batch
                )
                if last_batch is not None:
                    last_batch.prefill_chunk_processed = True

            prefill_plan = self.get_new_batch_prefill(running_batch)
        finally:
            if deferred_ids:
                self._merge_deferred_waiting_reqs(
                    bootstrapped_for_restore, deferred_ids
                )

        batch = prefill_plan.batch_to_run
        running_batch = prefill_plan.running_batch
        batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)

        if batch:
            set_schedule_time_batch(batch)

        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    @torch.no_grad()
    def event_loop_normal_disagg_prefill(self: Scheduler) -> None:
        """A normal scheduler loop for prefill worker in disaggregation mode."""
        try:
            self._event_loop_normal_disagg_prefill_inner()
        finally:
            if getattr(self, "_w17_prelaunch_snapshot_enabled", False):
                self._drain_w17_prelaunch_index_snapshots(quiescent=False)

    def _event_loop_normal_disagg_prefill_inner(self: Scheduler) -> None:
        while True:
            if self.gracefully_exit:
                break
            self.disagg_prefill_bootstrap_queue.kv_manager.note_scheduler_tick()

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            coalesce_bootstrap = (
                self._w16_ingest_phase1
                and self.disagg_prefill_bootstrap_queue.pp_size == 1
            )
            if coalesce_bootstrap:
                bootstrapped_reqs = []
            else:
                bootstrapped_reqs = (
                    self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                )
                self.waiting_queue.extend(bootstrapped_reqs)

            # Get the next batch to run
            plan = self.get_next_disagg_prefill_batch_to_run(
                running_batch=self.running_batch,
                last_batch=self.last_batch,
                just_bootstrapped_reqs=bootstrapped_reqs,
                coalesce_bootstrap=coalesce_bootstrap,
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = self.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=self.chunked_req
            )
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                if self.enable_staging:
                    self.maybe_prefetch_staging_for_batch(batch)
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                self._sched_idled = True
                self.on_idle()

            self.process_disagg_prefill_inflight_queue()

            # Update last_batch
            self.last_batch = batch

    def _is_continuous_input_polling_enabled(self: Scheduler) -> bool:
        """Check support once on entry to the prefill overlap loop."""
        if not envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.get():
            return False
        parallel = get_parallel()
        enabled = (
            parallel.attn_dp_size == 1
            and parallel.attn_cp_size == 1
            and self.spec_algorithm.is_none()
            and self.is_generation
            and self.dllm_config is None
        )
        if not enabled:
            logger.warning(
                "Continuous prefill input polling requires attention DP=CP=1 and "
                "non-speculative autoregressive generation; using the regular overlap loop."
            )
        return enabled

    def _war_barrier_is_coarse(self: Scheduler) -> bool:
        # Same condition as Scheduler._apply_war_barrier's whole-forward fallback.
        if not self._war_barrier_enabled:
            return False
        ev = self.model_worker.last_shared_read_runner.shared_read_done_event
        return ev is None or envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()

    def _yield_gil_if_needed(self: Scheduler) -> None:
        if self.tp_size == 1:
            # No collective parks this thread at TP=1. A bounded sleep lets
            # bootstrap, transfer and cache workers reacquire the GIL.
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)

    @torch.no_grad()
    def event_loop_overlap_disagg_prefill(self: Scheduler) -> None:
        """Run intake while pending copies finish, keeping at most two forwards.

        A deferred pause stops preparation until the current result wait finishes.
        Shutdown stops new launches; a wait finishes through the blocking handler.
        After a failed preparation, only new input or bootstrap arrivals retry
        during the wait; other readiness is checked after a result finishes.
        """
        self.enable_continuous_input_polling = (
            self._is_continuous_input_polling_enabled()
        )
        self.result_queue = deque()
        batch_result_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        # True when intake repeats while the oldest batch result is unfinished.
        waiting_for_batch_result = False
        # Avoid retrying failed batch preparation after every copy poll.
        skip_batch_creation = False
        # Keep the newer forward's sampling context across unfinished-result passes.
        batch = None
        batch_result = None
        war_barrier_pending = False

        try:
            self._event_loop_overlap_disagg_prefill_inner(
                batch_result_completion_status=batch_result_completion_status,
                waiting_for_batch_result=waiting_for_batch_result,
                skip_batch_creation=skip_batch_creation,
                batch=batch,
                batch_result=batch_result,
                war_barrier_pending=war_barrier_pending,
            )
        finally:
            # F4 / P1-4: drain any result_queue snapshots on ShutdownReq / exit.
            if getattr(self, "_w17_prelaunch_snapshot_enabled", False):
                self._drain_w17_prelaunch_index_snapshots(quiescent=False)

    def _event_loop_overlap_disagg_prefill_inner(
        self: Scheduler,
        *,
        batch_result_completion_status: torch.Tensor,
        waiting_for_batch_result: bool,
        skip_batch_creation: bool,
        batch,
        batch_result,
        war_barrier_pending: bool,
    ) -> None:
        while True:
            if self.gracefully_exit:
                break
            midforward_pbr_fired = False
            self.disagg_prefill_bootstrap_queue.kv_manager.note_scheduler_tick()

            # Stop dispatching at pause requests while waiting for a batch result.
            received_inputs = self.ingest_requests(
                stop_at_pause=waiting_for_batch_result
            )
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                self._yield_gil_if_needed()
                continue
            can_prepare_slot = (
                len(self.result_queue) < 2
                and not self.gracefully_exit
                and not self._deferred_input_requests
            )
            # Resume batch creation on completion, new inputs, or an idle step.
            if not waiting_for_batch_result or received_inputs:
                skip_batch_creation = False
            coalesce_bootstrap = (
                self._w16_ingest_phase1
                and self.disagg_prefill_bootstrap_queue.pp_size == 1
                and can_prepare_slot
                and not skip_batch_creation
            )
            if coalesce_bootstrap:
                bootstrapped_reqs = []
            else:
                bootstrapped_reqs = (
                    self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                )
                self.waiting_queue.extend(bootstrapped_reqs)
                if bootstrapped_reqs:
                    skip_batch_creation = False

            # Keep at most two batches in flight.
            if can_prepare_slot and not skip_batch_creation:
                # Get the next batch to run
                plan = self.get_next_disagg_prefill_batch_to_run(
                    running_batch=self.running_batch,
                    last_batch=self.last_batch,
                    # Storage retry deadlines count scheduling steps, not copy polls.
                    should_retry_storage_prefetch=not waiting_for_batch_result,
                    just_bootstrapped_reqs=bootstrapped_reqs,
                    coalesce_bootstrap=coalesce_bootstrap,
                )
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                batch = self.ngram_embedding_manager.prepare_for_forward(
                    batch, chunked_req=self.chunked_req
                )
                self.cur_batch_for_debug = batch
                # Skip batch creation next round to avoid repeated preparation failures,
                # unless newly popped reqs are awaiting next-tick revalidation.
                skip_batch_creation = (
                    batch is None and not self._w16_last_tick_deferred_reval
                )

                # Launch the current batch
                if batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(batch)
                    batch_result, midforward_pbr_fired, midforward_war_applied = (
                        self._run_batch_with_optional_midforward_pbr(batch)
                    )
                    if not midforward_war_applied:
                        if self._war_barrier_is_coarse():
                            # Defer a whole-forward barrier past result processing: it and
                            # the inflight queue mutate no request in this forward (a
                            # continuing chunked one is only read).
                            war_barrier_pending = True
                        else:
                            self._apply_war_barrier()
                    self.result_queue.append((batch.copy(), batch_result))
                else:
                    batch_result = None

            if self.last_batch:
                if not midforward_pbr_fired:
                    if self.enable_continuous_input_polling:
                        # Resume intake until the oldest result is ready on all TP ranks.
                        oldest_batch_result = self.result_queue[0][1]
                        if (
                            not self.gracefully_exit
                            and not self.is_disagg_prefill_batch_result_ready(
                                oldest_batch_result, batch_result_completion_status
                            )
                        ):
                            waiting_for_batch_result = True
                            if war_barrier_pending:
                                self._apply_war_barrier()
                                war_barrier_pending = False
                            self._yield_gil_if_needed()
                            continue
                    # Process the oldest batch result.
                    oldest_batch, oldest_batch_result = self.result_queue.popleft()
                    self.process_batch_result(oldest_batch, oldest_batch_result)
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            self.process_disagg_prefill_inflight_queue()

            if war_barrier_pending:
                self._apply_war_barrier()
                war_barrier_pending = False

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch and scheduler status
            self._sched_idled = batch is None
            self.last_batch = batch
            waiting_for_batch_result = False

    def is_disagg_prefill_batch_result_ready(
        self: Scheduler,
        batch_result: GenerationBatchResult,
        batch_result_completion_status: torch.Tensor,
    ) -> bool:
        # 0: sampling/copy has not been submitted, so polling cannot make progress.
        state = 0
        if (
            batch_result.copy_done is not None
            and batch_result.delay_sample_func is None
        ):
            # 1: copy unfinished; 2: copy finished locally.
            state = 2 if batch_result.copy_done.query() else 1
        if self.tp_size > 1:
            batch_result_completion_status.fill_(state)
            torch.distributed.all_reduce(
                batch_result_completion_status,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_cpu_group,
            )
            state = batch_result_completion_status.item()
        if state == 0:
            # Every rank must submit delayed sampling before entering this wait.
            raise RuntimeError("Prefill result copy must be submitted before polling")
        return state == 2

    def process_batch_result_disagg_prefill(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        """
        Transfer kv for prefill completed requests and add it into disagg_prefill_inflight_queue
        Adapted from process_batch_result_prefill
        """
        prelaunch_snapshot = getattr(result, "prelaunch_index_snapshot", None)
        if prelaunch_snapshot is None:
            self._process_batch_result_disagg_prefill_body(batch, result, None)
            return
        result.prelaunch_index_snapshot = None
        try:
            self._process_batch_result_disagg_prefill_body(
                batch, result, prelaunch_snapshot
            )
        finally:
            self._w17_active_prelaunch_snapshot = None
            prelaunch_snapshot.release()

    def _process_batch_result_disagg_prefill_body(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        prelaunch_snapshot: Optional[PrelaunchBatchSnapshot],
    ) -> None:
        (
            logits_output,
            next_token_ids,
            extend_input_len_per_req,
            extend_logprob_start_len_per_req,
            copy_done,
        ) = (
            result.logits_output,
            result.next_token_ids,
            result.extend_input_len_per_req,
            result.extend_logprob_start_len_per_req,
            result.copy_done,
        )

        # P2-1: if pre-launch snapshot DMA is ALREADY complete (non-blocking
        # query() == True), activate it before mid-flight bootstrap early-send
        # so finalized optimistic requests reuse the pre-launch prefix with
        # zero late KV division/D2H. Never reads unready host memory.
        if (
            prelaunch_snapshot is not None
            and prelaunch_snapshot.try_mark_dma_ready_nonblocking()
        ):
            self._w17_active_prelaunch_snapshot = prelaunch_snapshot

        if copy_done is not None:
            self._poll_inflight_bootstrap_for_early_send(batch, copy_done)
            copy_done.synchronize()
        if prelaunch_snapshot is not None:
            prelaunch_snapshot.mark_forward_done()
            self._w17_active_prelaunch_snapshot = prelaunch_snapshot
        batch_iter = getattr(batch, "forward_iter", None)
        if batch_iter is not None:
            self._disagg_completed_forward_iter = max(
                getattr(self, "_disagg_completed_forward_iter", 0),
                batch_iter,
            )
        auxiliary_output_starts = (
            self.batch_result_processor.snapshot_auxiliary_output_starts(batch, result)
        )
        auxiliary_output = result.auxiliary_host_output
        if result.routed_experts_output is not None:
            result.routed_experts_output.finalize()
            result.routed_experts_output = None
        if result.indexer_topk_output is not None:
            result.indexer_topk_output.finalize()
            result.indexer_topk_output = None

        logprob_pt = 0
        aborted_reqs: List[Req] = []
        assert batch.spec_info is result.next_draft_input
        draft_input = result.next_draft_input
        draft_hidden_states_cpu = None
        draft_dsa_topk_indices_cpu = None
        if self.spec_algorithm.is_eagle() and draft_input is not None:
            draft_hidden_states_cpu = draft_input.hidden_states.to(
                "cpu", non_blocking=False
            )
            if batch.spec_info.dsa_topk_indices is not None:
                draft_dsa_topk_indices_cpu = batch.spec_info.dsa_topk_indices.to(
                    "cpu", non_blocking=False
                )
        # Transfer kv for prefill completed requests and add it into disagg_prefill_inflight_queue
        next_token_ids = result.next_token_ids.tolist()
        self.batch_result_processor.move_logprobs_to_cpu(
            batch=batch,
            logits_output=logits_output,
        )
        if logits_output is not None and logits_output.sampling_mask_output is not None:
            self.batch_result_processor.materialize_sampling_mask_output(
                batch.reqs, logits_output
            )

        def advance_logprob_pt(i: int, req: Req) -> None:
            nonlocal logprob_pt
            if not req.return_logprob or extend_input_len_per_req is None:
                return
            extend_logprob_start_len = extend_logprob_start_len_per_req[i]
            extend_input_len = extend_input_len_per_req[i]
            if extend_logprob_start_len < extend_input_len:
                logprob_pt += extend_input_len - extend_logprob_start_len

        for i, (req, next_token_id) in enumerate(
            zip(batch.reqs, next_token_ids, strict=True)
        ):
            if req.inflight_middle_chunks <= 0:
                req.time_stats.set_prefill_finished_time()

                # Its KV never landed: abort instead of sending it to decode.
                if req.discard_output_reason is not None:
                    req.to_finish = req.discard_output_reason
                if is_aborted(req):
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    continue

                # Test hook: exercise the release/requeue retry path.
                if req.pending_bootstrap and should_force_retry(req):
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    continue

                sampling_mask_finish_reason = None
                if req.return_sampling_mask:
                    assert logits_output is not None
                    statuses = logits_output.next_token_sampling_mask_status
                    status = None if statuses is None else statuses[i]
                    sampling_mask_finish_reason = (
                        self.batch_result_processor.get_sampling_mask_finish_reason(
                            status=status
                        )
                    )
                if sampling_mask_finish_reason is not None:
                    req.to_finish = sampling_mask_finish_reason
                    req.time_stats.trace_ctx.abort(
                        abort_info={"reason": sampling_mask_finish_reason.message}
                    )
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    continue

                req.output_ids.append(next_token_id)
                if req.grammar is not None:
                    try:
                        req.grammar.accept_token(next_token_id)
                    except ValueError as e:
                        error_message = f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                        prepare_abort(
                            req,
                            error_message,
                            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    req.grammar.finished = req.finished()
                    if is_aborted(req):
                        if self._retire_aborted_prefill_result(req):
                            req.time_stats.set_completion_time()
                            aborted_reqs.append(req)
                        advance_logprob_pt(i, req)
                        continue

                self.checkpoint_disagg_prefill(req)
                self.disagg_prefill_inflight_queue.append(req)
                if self.spec_algorithm.is_eagle() and draft_input is not None:
                    req.output_topk_p = draft_input.topk_p[i]
                    req.output_topk_index = draft_input.topk_index[i]
                    req.hidden_states_tensor = draft_hidden_states_cpu[i].clone()
                    if draft_dsa_topk_indices_cpu is not None:
                        req.output_dsa_topk_indices = draft_dsa_topk_indices_cpu[
                            i
                        ].clone()
                    else:
                        req.output_dsa_topk_indices = None
                else:
                    req.hidden_states_tensor = None
                    req.output_dsa_topk_indices = None
                if req.return_logprob:
                    assert extend_logprob_start_len_per_req is not None
                    assert extend_input_len_per_req is not None
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    num_input_logprobs = extend_input_len - extend_logprob_start_len
                    self.batch_result_processor.logprob_result_processor.add_logprob_return_values(
                        i,
                        req,
                        logprob_pt,
                        next_token_ids,
                        num_input_logprobs,
                        logits_output,
                    )
                    logprob_pt += num_input_logprobs
                if req.return_sampling_mask:
                    self.batch_result_processor.add_sampling_mask_return_values(
                        i, req, logits_output
                    )
                if (
                    get_disagg().disaggregation_decode_allocation_policy
                    == "prefill_complete"
                ):
                    req.disagg_kv_sender.mark_prefill_complete()
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
                req.time_stats.set_prefill_transfer_queue_entry_time()

            else:
                # being chunked reqs' prefill is not finished
                req.inflight_middle_chunks -= 1

                # Still chunking iff its next chunk was launched: either it is
                # still self.chunked_req, or its final chunk (extend_end
                # reaching the end of the input) is in flight. A yielded req
                # is neither, so do its deferred release here.
                still_chunking = self.chunked_req is req or (
                    req.extend_end is not None
                    and req.extend_end >= len(req.origin_input_ids)
                )
                # Abort is terminal. Do not requeue an aborted optimistic
                # request merely because bootstrap is still pending.
                if is_aborted(req):
                    if not still_chunking and self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                if req.pending_bootstrap and not still_chunking:
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                if req.return_logprob:
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    if extend_logprob_start_len < extend_input_len:
                        num_input_logprobs = extend_input_len - extend_logprob_start_len
                        self.batch_result_processor.logprob_result_processor.add_input_logprob_return_values(
                            i,
                            req,
                            logits_output,
                            logprob_pt,
                            num_input_logprobs,
                            last_prefill_chunk=False,
                        )
                        logprob_pt += num_input_logprobs

                # In non-overlap-mode, KV is sent in process_prefill_chunk
                # Only send when req's sender is initialized
                if self.enable_overlap and not req.pending_bootstrap:
                    assert req.metadata_buffer_index >= 0, (
                        f"Req {req.rid} does not have metadata buffer allocated"
                    )
                    self.send_kv_chunk(req, last_chunk=False, end_idx=req.tmp_end_idx)
                req.time_stats.set_last_chunked_prefill_finish_time()

        if auxiliary_output is not None:
            self.batch_result_processor.consume_auxiliary_output(
                batch,
                auxiliary_output,
                auxiliary_output_starts,
            )

        if aborted_reqs:
            self.output_streamer.stream_output(
                aborted_reqs,
                any(req.return_logprob for req in aborted_reqs),
            )

        can_run_cuda_graph = result.can_run_cuda_graph
        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )
        self.maybe_send_health_check_signal()

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def process_disagg_prefill_inflight_queue(
        self: Scheduler, rids_to_check: Optional[List[str]] = None
    ) -> List[Req]:
        """
        Poll the requests in the middle of transfer. If done, return the request.
        rids_to_check: For PP, on rank > 0, check the rids from the previous rank has consensus with the current rank.
        """
        if len(self.disagg_prefill_inflight_queue) == 0:
            return []

        done_reqs = []

        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in self.disagg_prefill_inflight_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )

        undone_reqs: List[Req] = []
        allocator = self.token_to_kv_pool_allocator
        use_free_group = (
            envs.SGLANG_OPT_H200_P_RADIX_CHECKPOINT_FAST.get()
            and getattr(allocator, "free_group", False) is None
        )
        if use_free_group:
            allocator.free_group_begin()
        primary_exc: Optional[BaseException] = None
        try:
            # Check .poll() for the reqs in disagg_prefill_inflight_queue. If Success, respond to the client and remove it from the queue
            for req, poll in zip(self.disagg_prefill_inflight_queue, polls):
                if rids_to_check is not None:
                    if req.rid not in rids_to_check:
                        undone_reqs.append(req)
                        continue

                    # In PP mode, the previous rank may have reached a terminal
                    # state (Success/Failed) while this rank's local poll is still
                    # in a transient state due to clock skew or propagation delay.
                    # Treat non-terminal states as undone instead of crashing.
                    if poll not in (
                        KVPoll.Success,
                        KVPoll.Failed,
                    ):
                        logger.warning_once(
                            f"PP rank {get_parallel().pp_rank}: unexpected poll state {poll} for rid {req.rid} "
                            f"from consensus; treating as undone",
                        )
                        undone_reqs.append(req)
                        continue

                if req.pending_bootstrap:
                    # Parked: prefill finished before bootstrap completed.
                    if self.handle_pending_bootstrap(req, poll):
                        self.send_kv_chunk(req, last_chunk=True)
                        undone_reqs.append(req)
                    elif (
                        poll == KVPoll.Bootstrapping
                        and get_disagg().disaggregation_decode_allocation_policy
                        != "prefill_complete"
                        and self.req_to_token_pool.available_size() == 0
                        and (
                            self.waiting_queue
                            or (
                                self.disagg_prefill_bootstrap_queue.queue
                                and self.req_to_metadata_buffer_idx_allocator.available_size()
                                == 0
                            )
                        )
                    ):
                        # Decode may have admitted different requests. Yield one
                        # slot so they can prefill, including peers still waiting
                        # for a metadata buffer in the bootstrap queue.
                        self.optimistic_release_and_requeue(req)
                    elif poll != KVPoll.Failed:
                        undone_reqs.append(req)
                    continue

                if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                    # todo: set Transferring correctly in backend
                    undone_reqs.append(req)
                elif poll == KVPoll.Success:  # transfer done
                    if req.return_routed_experts:
                        self.batch_result_processor._maybe_collect_routed_experts(req)
                    if not isinstance(req.finished_reason, FINISH_ABORT):
                        if (
                            req.bootstrap_host == FAKE_BOOTSTRAP_HOST
                            or req.bootstrap_room is None
                        ):
                            if req.finished_reason is None:
                                if len(req.output_ids) > 0 and hasattr(
                                    req, "update_finish_state"
                                ):
                                    req.update_finish_state(
                                        new_accepted_len=len(req.output_ids)
                                    )
                                if req.finished_reason is None:
                                    req.finished_reason = FINISH_LENGTH(
                                        length=len(req.output_ids)
                                    )
                                    if getattr(req, "finished_len", None) is None:
                                        req.finished_len = len(req.output_ids)
                        else:
                            req.finished_reason = FINISH_LENGTH(length=0)
                    # unlock the tree
                    swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
                    if swa_tracker is not None:
                        swa_tracker.run_in_disjoint_free_scope(
                            release_kv_cache, req, self.tree_cache, checkpoint=True
                        )
                    else:
                        release_kv_cache(req, self.tree_cache, checkpoint=True)
                    self.tree_cache.finish(
                        req.cache_request_handle, CacheRequestOutcome.SUCCESS
                    )
                    # FIXME: clean up req's data in transfer engine
                    req.disagg_kv_sender.clear()
                    done_reqs.append(req)
                    req.time_stats.set_prefill_kv_transfer_finish_time()
                elif poll == KVPoll.Failed:
                    self.handle_inflight_transfer_failure(req)
                    done_reqs.append(req)
                else:
                    raise RuntimeError(
                        f"Unexpected poll state {poll} for req {req.rid} in inflight queue"
                    )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if use_free_group:
                try:
                    allocator.free_group_end()
                except BaseException:
                    if primary_exc is None:
                        raise
                    logger.exception(
                        "Failed to flush allocator free_group during exception unwind "
                        "in process_disagg_prefill_inflight_queue"
                    )

        for req in done_reqs:
            req.time_stats.set_completion_time()

        for req in done_reqs:
            if isinstance(req.finished_reason, FINISH_ABORT):
                continue
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST:
                continue
            kv_mgr = getattr(req.disagg_kv_sender, "kv_mgr", None)
            if kv_mgr and getattr(kv_mgr, "is_dummy_cp_rank", False):
                continue
            metrics = req.time_stats.compute_and_observe_kv_transfer_metrics(
                req.disagg_kv_sender.get_transfer_metric()
            )
            if metrics:
                # Update last-value for REST API
                if "latency_ms" in metrics:
                    self.metrics_reporter.kv_transfer_latency_ms = metrics["latency_ms"]
                if "speed_gb_s" in metrics:
                    self.metrics_reporter.kv_transfer_speed_gb_s = metrics["speed_gb_s"]

        # Stream requests which have finished transfer
        self.output_streamer.stream_output(
            done_reqs,
            any(req.return_logprob for req in done_reqs),
            None,
        )
        for req in done_reqs:
            req: Req

            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )

        self.disagg_prefill_inflight_queue = undone_reqs

        return done_reqs

    def handle_inflight_transfer_failure(
        self: Scheduler, req: Req
    ) -> Optional[Exception]:
        """Conclude an inflight request whose KV transfer failed."""
        error_message = (
            f"Prefill transfer failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        exc: Optional[Exception] = None
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            exc = e
            error_message += f" with exception {e}"
        # Mute error message for propagated exceptions to avoid duplicate logging
        if getattr(exc, "is_from_another_rank", False):
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if req.finished_reason is None:
            req.finished_reason = FINISH_LENGTH(length=0)
        # unlock the tree
        swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
        if swa_tracker is not None:
            swa_tracker.run_in_disjoint_free_scope(
                release_kv_cache, req, self.tree_cache, checkpoint=True
            )
        else:
            release_kv_cache(req, self.tree_cache, checkpoint=True)
        self._release_aborted_request(req)
        if not isinstance(req.finished_reason, FINISH_ABORT):
            prepare_abort(
                req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()
        return exc

    def clear_pending_chunk_send(self: Scheduler, req: Req) -> None:
        """Drop `req` from the sent-but-unconcluded chunk set.

        Every path that retires a request without a `last_chunk=True` send must
        call this: a stale entry holds the unified-memory compaction gate closed
        for the process lifetime.
        """
        self.disagg_prefill_pending_chunk_rids.discard(req.rid)

    def _retire_aborted_prefill_result(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        self.clear_pending_chunk_send(req)
        owns_resources = (
            req.kv.holds_kv or req.kv.holds_mamba or req.metadata_buffer_index >= 0
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            return False

        sender = req.disagg_kv_sender
        if sender is not None:
            try:
                sender.abort()
            except Exception:
                # Transport notification is best effort; local ownership must
                # still be released or the next idle invariant check will fail.
                logger.exception("Failed to notify KV sender of abort for %s", req.rid)

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        if req.kv.holds_kv or req.kv.holds_mamba:
            swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
            if swa_tracker is not None:
                swa_tracker.run_in_disjoint_free_scope(
                    release_kv_cache, req, self.tree_cache, checkpoint=False
                )
            else:
                release_kv_cache(req, self.tree_cache, checkpoint=False)
        return True

    def handle_bootstrap_failure(self: Scheduler, req: Req) -> None:
        self.clear_pending_chunk_send(req)
        error_message = (
            f"Prefill bootstrap failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        is_propagated = False
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            error_message += f" with exception {e}"
            is_propagated = getattr(e, "is_from_another_rank", False)
        # Mute error message for propagated exceptions to avoid duplicate logging
        if is_propagated:
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if req.kv.holds_kv or req.kv.holds_mamba:
            swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
            if swa_tracker is not None:
                swa_tracker.run_in_disjoint_free_scope(
                    release_kv_cache, req, self.tree_cache, checkpoint=False
                )
            else:
                release_kv_cache(req, self.tree_cache, checkpoint=False)
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False
        prepare_abort(req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
        self.output_streamer.stream_output([req], req.return_logprob)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_bootstrap_failed_reqs()
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)

    def handle_pending_bootstrap(self: Scheduler, req: Req, poll: KVPoll) -> bool:
        """Return True when bootstrap is finalized and KV transfer can proceed."""
        if poll == KVPoll.Failed:
            self.handle_bootstrap_failure(req)
            return False
        elif poll == KVPoll.Bootstrapping:
            return False
        elif poll == KVPoll.WaitingForInput:
            if should_force_retry(req):  # test hook
                return False
            # Metadata buffer was allocated in pop_bootstrapped before
            # the request entered the waiting queue, so finalize should not fail.
            assert self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
            self.checkpoint_disagg_prefill(req)
            return True
        else:
            raise RuntimeError(
                f"Unexpected poll state {poll} for req {req.rid} in handle_pending_bootstrap"
            )

    def check_bootstrap(self: Scheduler, req: Req) -> bool:
        """Check bootstrap status for an optimistic prefilled request.
        Returns True if bootstrap is finished."""
        if not req.pending_bootstrap:
            return True
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        return self.handle_pending_bootstrap(req, polls[0])

    def process_prefill_chunk(
        self: Scheduler,
        last_batch: Optional[ScheduleBatch],
        running_batch: ScheduleBatch,
    ) -> None:
        reqs_to_exclude = set()
        if (req := self.chunked_req) is not None:
            reqs_to_exclude.add(req)
            self.checkpoint_disagg_prefill(req)

            if not self.check_bootstrap(req):
                if is_aborted(req):
                    # bootstrap failed
                    self.chunked_req = None
                elif (
                    get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.has_bootstrapped_waiting_req()
                ):
                    # optimistic request yields to waiting requests
                    self.chunked_req = None
                    # Retract may drain every result, leaving no handler to requeue.
                    if not self.enable_overlap or req.inflight_middle_chunks == 0:
                        self.optimistic_release_and_requeue(req)
                # else: still bootstrapping, keep computing without sending
            elif self.enable_overlap:
                # Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled to ensure results are resolved
                req.tmp_end_idx = min(
                    req.extend_end,
                    len(req.origin_input_ids),
                )
            else:
                self.send_kv_chunk(req)

            if self.chunked_req is not None:
                running_batch.batch_is_full = False

        if last_batch and last_batch.forward_mode.is_extend():
            if last_batch.chunked_req:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

    def _is_cached_prefix_gpu_ready_local(
        self: Scheduler, req: Optional[Req] = None
    ) -> bool:
        """Whether device-resident radix pages on this rank are proven GPU-complete.

        Safe only when no overlap middle-chunk checkpoint has published pages
        from an unsynchronized forward, no HiCache H2D load_back is active on
        this rank, and (if a request is supplied) the request has no host hit.
        """
        if req is not None and getattr(req, "host_hit_length", 0) != 0:
            return False
        if getattr(self, "_disagg_inflight_tree_write_iter", 0) > getattr(
            self, "_disagg_completed_forward_iter", 0
        ):
            return False
        tree_cache = getattr(self, "tree_cache", None)
        if tree_cache is not None and getattr(tree_cache, "ongoing_load_back", None):
            return False
        return True

    def _poll_inflight_bootstrap_for_early_send(
        self: Scheduler,
        batch: ScheduleBatch,
        copy_done,
    ) -> None:
        """Poll optimistic-prefill bootstrap while GPU forward runs and early-send
        cached prefixes immediately once decode finishes pre-allocation.

        Maintains strict lockstep across attn_tp_cpu_group and attn_cp_cpu_group:
        never branches on rank-local state (copy_done or ongoing_load_back) prior
        to the MIN all-reduce, never checkpoints uncompleted suffix pages, and
        defers KVPoll.Failed teardown until after copy_done.synchronize().
        """
        if not envs.SGLANG_OPT_DISAGG_EARLY_SEND_INFLIGHT_BOOTSTRAP.get():
            return
        if not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
            return
        if (
            copy_done is None
            or not self.enable_overlap
            or self.enable_staging
            or get_parallel().pp_size > 1
        ):
            return

        page_size = self.token_to_kv_pool_allocator.page_size
        active = [
            req
            for req in batch.reqs
            if req.pending_bootstrap
            and req.inflight_middle_chunks <= 0
            and not is_aborted(req)
            and not is_health_check_req(req)
            and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
            and req.disagg_kv_sender is not None
            and not should_force_retry(req)
            and getattr(req, "host_hit_length", 0) == 0
            and req.prefix_len > req.start_send_idx
            and req.prefix_len % page_size == 0
        ]
        if not active:
            return

        max_iters = 40
        poll_interval_s = 0.001
        tp_group = getattr(self, "attn_tp_cpu_group", None)
        cp_group = getattr(self, "attn_cp_cpu_group", None)
        tp_sync = tp_group is not None and torch.distributed.get_world_size(tp_group) > 1
        cp_sync = cp_group is not None and torch.distributed.get_world_size(cp_group) > 1

        for step in range(max_iters):
            local_copy_not_done = 0 if copy_done.query() else 1
            local_prefix_ready = 1 if self._is_cached_prefix_gpu_ready_local() else 0
            vals = [local_copy_not_done, local_prefix_ready] + [
                int(req.disagg_kv_sender.poll()) for req in active
            ]
            if tp_sync or cp_sync:
                tensor = torch.tensor(vals, dtype=torch.int32, device="cpu")
                if tp_sync:
                    torch.distributed.all_reduce(
                        tensor,
                        op=torch.distributed.ReduceOp.MIN,
                        group=tp_group,
                    )
                if cp_sync:
                    torch.distributed.all_reduce(
                        tensor,
                        op=torch.distributed.ReduceOp.MIN,
                        group=cp_group,
                    )
                reduced = tensor.tolist()
            else:
                reduced = vals

            any_copy_done = reduced[0] == 0
            all_prefix_ready = reduced[1] == 1
            if not all_prefix_ready:
                return

            next_active: List[Req] = []
            for req, poll in zip(active, reduced[2:]):
                if poll == KVPoll.WaitingForInput:
                    # Metadata buffer was reserved when popped optimistically;
                    # do NOT checkpoint suffix pages before copy_done.synchronize().
                    if self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req):
                        self.maybe_send_cached_prefix_chunk(
                            req, skip_forward_wait=True
                        )
                elif poll == KVPoll.Bootstrapping:
                    next_active.append(req)
                # KVPoll.Failed: leave pending_bootstrap=True and defer cleanup
                # until after copy_done.synchronize() so in-flight GPU writes finish.

            active = next_active
            if not active or any_copy_done:
                return
            if step + 1 < max_iters:
                time.sleep(poll_interval_s)

    def maybe_send_cached_prefix_chunk(
        self: Scheduler, req: Req, *, skip_forward_wait: bool = False
    ) -> None:
        if not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
            return
        if (
            getattr(self, "_w25_fake_bootstrap_fastpath_enabled", False)
            and self._is_w25_fake_bootstrap_req(req)
        ):
            return

        # Staging sends into positional grid slots, so the early-send boundary
        # must stay stable across the request's batches: snapshot the at-rest
        # prefix on the first batch. Non-staging reads the live prefix.
        if self.enable_staging and req.early_send_prefix_end is None:
            req.early_send_prefix_end = max(0, req.prefix_len - req.host_hit_length)

        if req.pending_bootstrap:
            return

        # Device-resident prefix only; page-aligned so start_send_idx stays exact.
        cached_end = (
            req.early_send_prefix_end
            if self.enable_staging
            else req.prefix_len - req.host_hit_length
        )
        if cached_end <= req.start_send_idx:
            return
        if cached_end % self.token_to_kv_pool_allocator.page_size != 0:
            # DCP radix hits can end on a logical cache-page boundary that is
            # not a complete physical DCP page. The regular final send covers
            # the full range; only skip this optional early-send optimization.
            return
        # Early-send issues the KV read before this step's forward is enqueued,
        # but under overlap scheduling the PRIOR step's prefill forward may still
        # be writing these prefix pages on forward_stream. Record a completion
        # event now so the transfer worker can wait on those writes before the
        # RDMA read, instead of racing them — unless proven GPU-complete.
        if self.enable_overlap and not skip_forward_wait:
            if not (
                getattr(self, "_w17_topology_mode", "OFF") == "DUMMY_CP_SKIP"
                and getattr(req.disagg_kv_sender, "conclude_state", None)
                not in (KVPoll.Success, KVPoll.Failed)
            ) and not (
                envs.SGLANG_OPT_DISAGG_EARLY_SEND_SKIP_COMMITTED_WAIT.get()
                and self._is_cached_prefix_gpu_ready_local(req)
            ):
                ev = torch.cuda.Event()
                ev.record(self.forward_stream)
                req.disagg_kv_sender._early_send_wait_event = ev
        self.send_kv_chunk(req, last_chunk=False, end_idx=cached_end)

    def send_kv_chunk(
        self,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if last_chunk and computer is not None:
            if is_health_check_req(req):
                digest = signature = 0
            else:
                if end_idx is None:
                    end_idx = min(req.extend_end, len(req.origin_input_ids))
                # Only the pages this prefill sends; decode digests the same
                # range of its row, past the prefix it promised at bootstrap.
                start_idx = req.disagg_decode_prefix_len
                page_indices_gpu = page_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                state_indices = state_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                digest = computer.compute(page_indices_gpu, state_indices)
                signature = self.disagg_prefill_bootstrap_queue.kv_checksum_signature
            self.disagg_metadata_buffers.set_kv_checksum(req, digest, signature)
        self._send_kv_chunk(req, last_chunk=last_chunk, end_idx=end_idx)

    def _send_kv_chunk(
        self: Scheduler,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        """
        Send a prefilled chunk to the decode server
        """
        page_size = self.token_to_kv_pool_allocator.page_size
        start_idx = req.start_send_idx
        transfer_input_len = len(req.origin_input_ids)
        end_idx = (
            end_idx if end_idx is not None else min(req.extend_end, transfer_input_len)
        )

        if not last_chunk:
            # if not the last chunk and the last page is partial, delay the last partial page to the next send
            end_idx = end_idx - end_idx % page_size
            if self.enable_staging:
                # Staging identifies chunks positionally against a uniform
                # prefetched grid, so non-last sends must end on a grid
                # boundary; the remainder rides with the next send.
                grid_tokens = staging_grid_tokens(
                    get_schedule().chunked_prefill_size, page_size
                )
                base = req.disagg_decode_prefix_len
                end_idx = base + ((end_idx - base) // grid_tokens) * grid_tokens

        if end_idx < start_idx:
            logger.debug(
                "send_kv_chunk skip: rid=%s start_send_idx=%s end_idx=%s",
                req.rid,
                start_idx,
                end_idx,
            )
            return

        w17_mode = getattr(self, "_w17_topology_mode", "OFF")
        sender = req.disagg_kv_sender
        if (
            getattr(self, "_w25_fake_bootstrap_fastpath_enabled", False)
            and self._is_w25_fake_bootstrap_req(req)
            and getattr(sender, "conclude_state", None) != KVPoll.Failed
        ):
            num_pages = (
                (end_idx - start_idx + page_size - 1) // page_size
                if end_idx > start_idx
                else 0
            )
            if sender.should_send_kv_chunk(num_pages, last_chunk):
                sender.has_sent = True
            req.start_send_idx = end_idx
            if last_chunk:
                self.disagg_prefill_pending_chunk_rids.discard(req.rid)
            else:
                self.disagg_prefill_pending_chunk_rids.add(req.rid)
            return
        w17_active_sender = False
        active_snapshot = None
        req_tracker = None
        swa_tracker = None
        snap_entry = None
        snap_kv_clean = False
        if w17_mode != "OFF":
            if (
                w17_mode == "DUMMY_CP_SKIP"
                and getattr(sender, "conclude_state", None)
                not in (KVPoll.Success, KVPoll.Failed)
                and hasattr(sender, "_prepare_send_indices")
            ):
                if last_chunk:
                    self.disagg_metadata_buffers.set_buf(req)
                transfer_chunk_tokens = sender.get_max_transfer_tokens()
                if transfer_chunk_tokens is not None:
                    segments = compute_grid_segments(
                        start_idx,
                        end_idx,
                        req.disagg_decode_prefix_len,
                        transfer_chunk_tokens,
                    )
                else:
                    segments = [(start_idx, end_idx)]
                dummy_cache = getattr(self, "_w17_dummy_pages_cache", None)
                if dummy_cache is None:
                    dummy_cache = DummyCPPagesCache()
                    self._w17_dummy_pages_cache = dummy_cache
                for seg_start, seg_end in segments:
                    is_final_segment = seg_end == end_idx
                    segment_is_last = last_chunk and is_final_segment
                    num_pages = (
                        (seg_end - seg_start + page_size - 1) // page_size
                        if seg_end > seg_start
                        else 0
                    )
                    if not sender.should_send_kv_chunk(num_pages, segment_is_last):
                        continue
                    sender.send(
                        dummy_cache.view(num_pages),
                        None,
                        num_kv_tokens=seg_end - seg_start,
                    )
                req.start_send_idx = end_idx
                if last_chunk:
                    self.disagg_prefill_pending_chunk_rids.discard(req.rid)
                else:
                    self.disagg_prefill_pending_chunk_rids.add(req.rid)
                return

            if w17_mode == "ACTIVE_SENDER":
                w17_active_sender = True
                active_snapshot = getattr(self, "_w17_active_prelaunch_snapshot", None)
                req_tracker = getattr(self, "_w17_req_write_tracker", None)
                swa_tracker = getattr(self, "_w17_swa_epoch_tracker", None)
                snap_entry = (
                    active_snapshot.get_entry(req)
                    if active_snapshot is not None
                    else None
                )
                if (
                    snap_entry is not None
                    and req_tracker is not None
                    and req.kv.req_pool_idx == snap_entry.req_pool_idx
                ):
                    clean_end = max(
                        end_idx,
                        min(req.extend_end, transfer_input_len)
                        if last_chunk
                        else end_idx,
                    )
                    snap_kv_clean = req_tracker.is_prefix_clean(
                        self.req_to_token_pool,
                        req_pool_idx=snap_entry.req_pool_idx,
                        req_gen=snap_entry.req_gen,
                        global_epoch=snap_entry.global_write_epoch,
                        row_seq=snap_entry.row_write_seq,
                        end_idx=clean_end,
                    )

        state_indices: Optional[List] = None
        swa_used_snapshot = False
        swa_uses_request_window = False
        swa_live_window_start = 0
        swa_seq_len = 0
        swa_stamped_epochs: Optional[tuple[int, int, int]] = None
        swa_stamped_private_suffix = False
        swa_stamped_req_state: Optional[tuple[int, int, int]] = None
        swa_state_slots: List[int] = []
        _compute_live_swa_payload = None
        _read_stamped_live_swa = None
        if last_chunk:
            self.disagg_metadata_buffers.set_buf(req)

            # Most state payloads read token-pool rows and should match the KV
            # range actually materialized on prefill. C128 state is request
            # scoped, so its transfer index must use the logical input length
            # that decode used to register the destination row.
            seq_len = min(req.extend_end, transfer_input_len)
            swa_seq_len = seq_len
            c128_seq_len = transfer_input_len
            swa_payload_cached = None
            swa_payload_ready = False

            def _compute_live_swa_payload(window_start: int):
                window_kv_indices_full = self.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, window_start:seq_len
                ]
                window_kv_indices_swa = (
                    self.token_to_kv_pool_allocator.translate_swa_indices_for_transfer(
                        window_kv_indices_full
                    )
                )
                return kv_to_page_indices(window_kv_indices_swa, page_size)

            def _read_stamped_live_swa(window_start: int):
                """Bounded seqlock live SWA read that stamps both SWA epochs and
                req_to_token row provenance (even on live fallback!) so any
                concurrent remap or row write before publication is caught."""
                nonlocal swa_stamped_epochs, swa_stamped_private_suffix, swa_stamped_req_state
                if not w17_active_sender or swa_tracker is None or req_tracker is None:
                    swa_stamped_epochs = None
                    swa_stamped_private_suffix = False
                    swa_stamped_req_state = None
                    return _compute_live_swa_payload(window_start)
                result = None
                for _attempt in range(8):
                    pre_swa = swa_tracker.snapshot_clean_epochs(
                        private_suffix_guaranteed=False
                    )
                    pre_req = req_tracker.snapshot_clean_row_state(
                        self.req_to_token_pool, req.kv.req_pool_idx
                    )
                    result = _compute_live_swa_payload(window_start)
                    if (
                        pre_swa is not None
                        and pre_req is not None
                        and swa_tracker.is_clean(
                            remap_epoch=pre_swa[0],
                            direct_clear_epoch=pre_swa[1],
                            disjoint_free_epoch=pre_swa[2],
                            private_suffix_guaranteed=False,
                        )
                        and req_tracker.is_prefix_clean(
                            self.req_to_token_pool,
                            req_pool_idx=req.kv.req_pool_idx,
                            req_gen=pre_req[0],
                            global_epoch=pre_req[1],
                            row_seq=pre_req[2],
                            end_idx=seq_len,
                        )
                    ):
                        swa_stamped_epochs = pre_swa
                        swa_stamped_private_suffix = False
                        swa_stamped_req_state = pre_req
                        return result
                swa_stamped_epochs = None
                swa_stamped_private_suffix = False
                swa_stamped_req_state = None
                return result

            def _mamba_payload():
                return [
                    self.req_to_token_pool.translate_mamba_indices(
                        self.req_to_token_pool.req_index_to_mamba_index_mapping[
                            req.kv.req_pool_idx
                        ]
                    )
                    .cpu()
                    .numpy()
                ]

            def _swa_payload():
                nonlocal swa_payload_cached, swa_payload_ready, swa_used_snapshot, swa_uses_request_window, swa_live_window_start
                nonlocal swa_stamped_epochs, swa_stamped_private_suffix, swa_stamped_req_state
                if w17_active_sender and swa_payload_ready:
                    return (
                        swa_payload_cached.copy()
                        if hasattr(swa_payload_cached, "copy")
                        else swa_payload_cached
                    )
                kvcache = self.token_to_kv_pool_allocator.get_kvcache()
                request_window = kvcache.request_window
                # Under encoder replay the scheduler is not hybrid SWA and keeps no
                # window size; the pool holds it.
                window_size = (
                    self.sliding_window_size
                    if request_window is None
                    else kvcache.sliding_window
                )
                window_start = max(req.disagg_decode_prefix_len, seq_len - window_size)
                window_start = (window_start // page_size) * page_size
                if request_window is not None:
                    swa_uses_request_window = True
                    return request_window.page_indices(
                        int(req.kv.req_pool_idx), window_start, seq_len
                    )
                if (
                    snap_entry is not None
                    and snap_entry.has_swa
                    and snap_kv_clean
                    and swa_tracker is not None
                    and seq_len == snap_entry.seq_len
                    and window_start >= snap_entry.swa_window_start
                    and window_start <= seq_len
                    and (window_start - snap_entry.swa_window_start) % page_size == 0
                ):
                    if swa_tracker.is_clean(
                        remap_epoch=snap_entry.swa_remap_epoch,
                        direct_clear_epoch=snap_entry.swa_direct_clear_epoch,
                        disjoint_free_epoch=snap_entry.swa_disjoint_free_epoch,
                        private_suffix_guaranteed=snap_entry.swa_private_suffix,
                    ):
                        result = active_snapshot.extract_swa_pages_copy(
                            snap_entry, window_start=window_start
                        )
                        # Zero-overhead seqlock post-read re-check closes any
                        # validation-gap mutation between is_clean() and extract.
                        post_swa_ok = swa_tracker.is_clean(
                            remap_epoch=snap_entry.swa_remap_epoch,
                            direct_clear_epoch=snap_entry.swa_direct_clear_epoch,
                            disjoint_free_epoch=snap_entry.swa_disjoint_free_epoch,
                            private_suffix_guaranteed=snap_entry.swa_private_suffix,
                        ) and (
                            req_tracker is not None
                            and req_tracker.is_prefix_clean(
                                self.req_to_token_pool,
                                req_pool_idx=snap_entry.req_pool_idx,
                                req_gen=snap_entry.req_gen,
                                global_epoch=snap_entry.global_write_epoch,
                                row_seq=snap_entry.row_write_seq,
                                end_idx=clean_end,
                            )
                        )
                        if post_swa_ok:
                            swa_map = getattr(kvcache, "full_to_swa_index_mapping", None)
                            if (
                                swa_map is not None
                                and getattr(swa_map, "dtype", None) == torch.int64
                                and hasattr(result, "astype")
                            ):
                                result = result.astype(np.int64, copy=False)
                            swa_payload_cached = result
                            swa_payload_ready = True
                            swa_used_snapshot = True
                            swa_live_window_start = window_start
                            swa_stamped_epochs = (
                                snap_entry.swa_remap_epoch,
                                snap_entry.swa_direct_clear_epoch,
                                snap_entry.swa_disjoint_free_epoch,
                            )
                            swa_stamped_private_suffix = snap_entry.swa_private_suffix
                            swa_stamped_req_state = (
                                snap_entry.req_gen,
                                snap_entry.global_write_epoch,
                                snap_entry.row_write_seq,
                            )
                            return result
                result = _read_stamped_live_swa(window_start)
                if w17_active_sender:
                    swa_payload_cached = result
                    swa_payload_ready = True
                    swa_used_snapshot = False
                    swa_live_window_start = window_start
                return result

            def _full_kv_pages_payload():
                kv_indices_full = self.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, :seq_len
                ]
                return kv_to_page_indices(kv_indices_full, page_size)

            def _minimax_payload():
                return minimax_index_transfer_pages(
                    self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :seq_len],
                    page_size=page_size,
                    prefix_len=req.disagg_decode_prefix_len,
                )

            def _dsa_pages_payload():
                # Decode already holds the indexer rows of the prefix it cached
                # (decode_prefix_len, page-aligned), and its rows for a prefix
                # still being restored point at no page yet: send only the
                # suffix, positionally matching decode's _dsa_pages_payload.
                return suffix_page_indices(
                    self.req_to_token_pool.req_to_token,
                    req.kv.req_pool_idx,
                    req.disagg_decode_prefix_len,
                    seq_len,
                    page_size,
                )

            def _dsa_tail_payload():
                return get_dsa_tail_state_indices(
                    self.token_to_kv_pool_allocator.get_kvcache(),
                    req.kv.req_pool_idx,
                    seq_len,
                )

            def _qsa_pending_payload():
                # Raw index-K/RoPE state is one full compression-group ring per
                # request, addressed by the request-pool slot rather than KV pages.
                return get_qsa_pending_state_indices(req)

            def _swa_ring_payload():
                # Unified_kv SWA ring rows (req_pool_idx*ring_stride + pos%ring_stride)
                # for the last `window` positions, in ascending position order so
                # decode (its own req_pool_idx) matches positionally.
                _pool = self.token_to_kv_pool_allocator.get_kvcache()
                ring_stride = _pool.unified_swa_ring_size
                window_size = _pool.unified_swa_window
                window_start = max(0, seq_len - window_size)
                positions = np.arange(window_start, seq_len, dtype=np.int64)
                state_slot = int(req.kv.req_pool_idx)
                ring_rows = state_slot * ring_stride + (positions % ring_stride)
                return ring_rows.astype(np.int32)

            def _request_state_payload():
                kvcache = self.token_to_kv_pool_allocator.get_kvcache()
                return kvcache.request_state_transfer_indices(
                    int(req.kv.req_pool_idx), c128_seq_len
                )

            def _request_row_payload():
                return np.array([req.kv.req_pool_idx], dtype=np.int32)

            state_types = (
                self.disagg_prefill_bootstrap_queue.kv_manager.kv_args.state_types
            )
            payloads = {
                StateType.MAMBA: _mamba_payload,
                StateType.QSA_PENDING: _qsa_pending_payload,
                StateType.QSA_COMPRESSED: _full_kv_pages_payload,
                StateType.SWA: _swa_payload,
                StateType.DSA: _dsa_pages_payload,
                StateType.DSA_TAIL: _dsa_tail_payload,
                StateType.MINIMAX_INDEX_K: _minimax_payload,
                StateType.MINIMAX_DENSE_KV: _full_kv_pages_payload,
                StateType.SWA_RING: _swa_ring_payload,
                StateType.DSV4_REQUEST_STATE: _request_state_payload,
                StateType.REQUEST_ROW: _request_row_payload,
                StateType.BLOCK_SCALE: _full_kv_pages_payload,
                StateType.BLOCK_SCALE_SWA: _swa_payload,
            }
            if _is_npu and isinstance(
                self.token_to_kv_pool_allocator.get_kvcache(),
                DeepSeekV4TokenToKVPool,
            ):
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                    dsv4_state_payloads,
                )

                payloads.update(
                    dsv4_state_payloads(
                        self.req_to_token_pool,
                        req.kv.req_pool_idx,
                        seq_len,
                        page_size,
                        prefix_len=req.disagg_decode_prefix_len,
                    )
                )
            state_indices = [
                payloads[st]() if st in payloads else None for st in state_types
            ]
            swa_state_slots = [
                i
                for i, st in enumerate(state_types)
                if st in (StateType.SWA, StateType.BLOCK_SCALE_SWA)
            ]

        def _refresh_live_swa_slots() -> None:
            nonlocal swa_used_snapshot
            if (
                state_indices is None
                or not swa_state_slots
                or _read_stamped_live_swa is None
            ):
                return
            live_swa = _read_stamped_live_swa(swa_live_window_start)
            for idx_slot in swa_state_slots:
                state_indices[idx_slot] = (
                    live_swa.copy() if hasattr(live_swa, "copy") else live_swa
                )
            swa_used_snapshot = False

        def _joint_validate_before_send(
            *,
            segment_is_last: bool,
            check_kv_snap: bool,
            kv_req_state: Optional[tuple[int, int, int]] = None,
            kv_end_idx: int = 0,
        ) -> bool:
            """Bounded seqlock joint pre-publication validator for KV + SWA (P0-3).

            Covers snapshot KV, live-KV fallback copies (pinned/sync/array),
            snapshot SWA, and live-fallback SWA. Finishes with a SINGLE-LINE
            joint comparison across both ``req_tracker`` and ``swa_tracker``
            atomic state tuples so neither ``row-tail`` nor ``map-tail`` can
            slip between checks. Fails closed (raises ``RuntimeError`` on live
            path, returns ``False`` on snapshot path) if retries are exhausted
            without observing a clean joint state.
            """
            need_swa = (
                w17_active_sender
                and segment_is_last
                and not swa_uses_request_window
                and state_indices is not None
                and bool(swa_state_slots)
                and _read_stamped_live_swa is not None
                and swa_tracker is not None
                and req_tracker is not None
            )
            eff_kv_state: Optional[tuple[int, int, int]] = kv_req_state
            eff_kv_end = kv_end_idx
            eff_r_idx = int(req.kv.req_pool_idx)
            if check_kv_snap:
                if snap_entry is None or req_tracker is None:
                    return False
                eff_kv_state = (
                    snap_entry.req_gen,
                    snap_entry.global_write_epoch,
                    snap_entry.row_write_seq,
                )
                eff_kv_end = clean_end
                eff_r_idx = int(snap_entry.req_pool_idx)
            req_generation = getattr(self.req_to_token_pool, "req_generation", None)
            for _attempt in range(8):
                if eff_kv_state is not None:
                    if req_tracker is None or not req_tracker.is_prefix_clean(
                        self.req_to_token_pool,
                        req_pool_idx=eff_r_idx,
                        req_gen=eff_kv_state[0],
                        global_epoch=eff_kv_state[1],
                        row_seq=eff_kv_state[2],
                        end_idx=eff_kv_end,
                    ):
                        return False
                if not need_swa:
                    return True
                swa_ok = (
                    swa_stamped_epochs is not None
                    and swa_stamped_req_state is not None
                    and swa_tracker.is_clean(
                        remap_epoch=swa_stamped_epochs[0],
                        direct_clear_epoch=swa_stamped_epochs[1],
                        disjoint_free_epoch=swa_stamped_epochs[2],
                        private_suffix_guaranteed=swa_stamped_private_suffix,
                    )
                    and req_tracker.is_prefix_clean(
                        self.req_to_token_pool,
                        req_pool_idx=req.kv.req_pool_idx,
                        req_gen=swa_stamped_req_state[0],
                        global_epoch=swa_stamped_req_state[1],
                        row_seq=swa_stamped_req_state[2],
                        end_idx=swa_seq_len,
                    )
                )
                if not swa_ok:
                    _refresh_live_swa_slots()
                    continue
                if eff_kv_state is not None:
                    verified_r_state = req_tracker.verified_prefix_clean_row_state(
                        self.req_to_token_pool,
                        req_pool_idx=eff_r_idx,
                        req_gen=eff_kv_state[0],
                        global_epoch=eff_kv_state[1],
                        row_seq=eff_kv_state[2],
                        end_idx=eff_kv_end,
                    )
                    if verified_r_state is None:
                        return False
                else:
                    verified_r_state = None
                if not swa_tracker.is_clean(
                    remap_epoch=swa_stamped_epochs[0],
                    direct_clear_epoch=swa_stamped_epochs[1],
                    disjoint_free_epoch=swa_stamped_epochs[2],
                    private_suffix_guaranteed=swa_stamped_private_suffix,
                ):
                    _refresh_live_swa_slots()
                    continue
                if eff_kv_state is not None and req_generation is not None and verified_r_state is not None:
                    # Single-line atomic joint post-check against ONLY stamped/verified
                    # targets: evaluates int(req_generation[r]) FIRST so any writer
                    # firing inside __int__ is ALWAYS caught by the subsequent pure-C
                    # _global_state / _row_state / swa_tracker._state reads!
                    exp_g = (eff_kv_state[1], False)
                    if swa_stamped_private_suffix:
                        exp_swa = (swa_stamped_epochs[0], swa_stamped_epochs[1], False, False)
                        if (int(req_generation[eff_r_idx]), req_tracker._global_state, req_tracker._row_state[eff_r_idx], (swa_tracker._state[0], swa_tracker._state[1], swa_tracker._state[3], swa_tracker._state[4])) != (eff_kv_state[0], exp_g, verified_r_state, exp_swa):
                            continue
                    else:
                        exp_swa = (swa_stamped_epochs[0], swa_stamped_epochs[1], swa_stamped_epochs[2], False, False, False)
                        if (int(req_generation[eff_r_idx]), req_tracker._global_state, req_tracker._row_state[eff_r_idx], swa_tracker._state) != (eff_kv_state[0], exp_g, verified_r_state, exp_swa):
                            continue
                return True
            if check_kv_snap:
                return False
            raise RuntimeError(
                "[W17-P-PRELAUNCH-SNAPSHOT] Fail-closed: concurrent req_to_token/SWA "
                "mutation prevented stable KV/SWA publication after bounded seqlock retries."
            )

        transfer_chunk_tokens = req.disagg_kv_sender.get_max_transfer_tokens()
        if self.enable_staging:
            # One sender.send per grid slot; the sender's cumulative page
            # counter marks only the final sub-send of the final chunk as
            # is_last, routing aux/state correctly.
            transfer_chunk_tokens = staging_grid_tokens(
                get_schedule().chunked_prefill_size, page_size
            )
        if transfer_chunk_tokens is not None:
            # Prefill cache hits can leave more KV to transfer than the DCP pack buffer holds.
            segments = compute_grid_segments(
                start_idx,
                end_idx,
                req.disagg_decode_prefix_len,
                transfer_chunk_tokens,
            )
        else:
            segments = [(start_idx, end_idx)]

        for seg_start, seg_end in segments:
            is_final_segment = seg_end == end_idx
            segment_is_last = last_chunk and is_final_segment
            if (
                snap_entry is not None
                and snap_entry.has_kv
                and snap_kv_clean
                and seg_start >= snap_entry.kv_start_idx
                and (seg_start - snap_entry.kv_start_idx) % page_size == 0
                and seg_end <= snap_entry.kv_end_idx
            ):
                page_indices = active_snapshot.extract_kv_pages_copy(
                    snap_entry, seg_start, seg_end
                )
                if _joint_validate_before_send(
                    segment_is_last=segment_is_last, check_kv_snap=True
                ):
                    req_to_token = getattr(
                        self.req_to_token_pool, "req_to_token", None
                    )
                    if (
                        req_to_token is not None
                        and getattr(req_to_token, "dtype", None) == torch.int64
                        and hasattr(page_indices, "astype")
                    ):
                        page_indices = page_indices.astype(np.int64, copy=False)
                    if not sender.should_send_kv_chunk(
                        len(page_indices), segment_is_last
                    ):
                        continue
                    # Unified final joint KV + SWA seqlock check right before publication (P0-3).
                    if _joint_validate_before_send(
                        segment_is_last=segment_is_last, check_kv_snap=True
                    ):
                        send_state_indices = state_indices if segment_is_last else None
                        sender.send(
                            page_indices,
                            send_state_indices,
                            num_kv_tokens=seg_end - seg_start,
                        )
                        continue

            if w17_active_sender:
                # Bounded live-KV + SWA joint seqlock loop covering pinned, sync,
                # and array live-fallback paths so a concurrent row write during
                # KV extraction/copy NEVER publishes a torn (old KV, new SWA) pair.
                sent_live = False
                for _live_attempt in range(8):
                    live_kv_req_state = (
                        req_tracker.snapshot_clean_row_state(
                            self.req_to_token_pool, req.kv.req_pool_idx
                        )
                        if req_tracker is not None
                        else None
                    )
                    if req_tracker is not None and live_kv_req_state is None:
                        continue
                    raw_kv_indices = self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, seg_start:seg_end
                    ]
                    kv_indices = (
                        self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                            raw_kv_indices
                        )
                    )
                    if getattr(sender, "supports_host_tensor_indices", False) and not (
                        sender.kv_mgr.enable_all_cp_ranks_for_transfer
                        and not get_parallel().enable_dsa_cache_layer_split
                    ):
                        page_indices_dev = kv_indices[::page_size] // page_size
                        num_pages = page_indices_dev.numel()
                        if not sender.should_send_kv_chunk(num_pages, segment_is_last):
                            sent_live = True
                            break
                        if num_pages == 0:
                            if not _joint_validate_before_send(
                                segment_is_last=segment_is_last,
                                check_kv_snap=False,
                                kv_req_state=live_kv_req_state,
                                kv_end_idx=seg_end,
                            ):
                                continue
                            send_state_indices = state_indices if segment_is_last else None
                            empty_dtype = (
                                np.int64
                                if page_indices_dev.dtype == torch.int64
                                else np.int32
                            )
                            sender.send(
                                np.empty((0,), dtype=empty_dtype),
                                send_state_indices,
                                num_kv_tokens=seg_end - seg_start,
                            )
                            sent_live = True
                            break
                        early_pool = getattr(self, "_w17_early_send_pool", None)
                        lease_holder: list = []
                        acquired = None
                        indices_event = None
                        dma_started = False
                        event_recorded = False
                        try:
                            acquired = (
                                early_pool.acquire(
                                    num_pages,
                                    page_indices_dev.dtype,
                                    out_holder=lease_holder,
                                )
                                if early_pool is not None
                                else None
                            )
                            if acquired is None:
                                # P1-6: hard pinned byte budget exhausted -> fail-closed
                                # to non-pinned synchronous CPU extraction (0 extra Mlocked).
                                page_indices = kv_to_page_indices(kv_indices, page_size)
                                if not _joint_validate_before_send(
                                    segment_is_last=segment_is_last,
                                    check_kv_snap=False,
                                    kv_req_state=live_kv_req_state,
                                    kv_end_idx=seg_end,
                                ):
                                    continue
                                send_state_indices = (
                                    state_indices if segment_is_last else None
                                )
                                sender.send(
                                    page_indices,
                                    send_state_indices,
                                    num_kv_tokens=seg_end - seg_start,
                                )
                                sent_live = True
                                break
                            page_indices, indices_event = acquired
                            dma_started = True
                            page_indices.copy_(page_indices_dev, non_blocking=True)
                            indices_event.event.record(torch.cuda.current_stream())
                            event_recorded = True
                            if not _joint_validate_before_send(
                                segment_is_last=segment_is_last,
                                check_kv_snap=False,
                                kv_req_state=live_kv_req_state,
                                kv_end_idx=seg_end,
                            ):
                                continue
                            send_state_indices = (
                                state_indices if segment_is_last else None
                            )
                            sender.send(
                                page_indices,
                                send_state_indices,
                                num_kv_tokens=seg_end - seg_start,
                                indices_event=indices_event,
                            )
                            sent_live = True
                            break
                        except BaseException:
                            ev_cleanup = (
                                indices_event
                                if indices_event is not None
                                else (lease_holder[0] if lease_holder else None)
                            )
                            if ev_cleanup is not None and not ev_cleanup.is_published:
                                if not dma_started:
                                    ev_cleanup.release_unstarted()
                                elif not event_recorded:
                                    ev_cleanup.quarantine()
                                else:
                                    ev_cleanup.release_if_unpublished()
                            raise
                        finally:
                            # P0-1: irrevocable publication boundary — release ONLY
                            # if FastQueue.put() never published this lease.
                            ev_final = (
                                indices_event
                                if indices_event is not None
                                else (lease_holder[0] if lease_holder else None)
                            )
                            if ev_final is not None:
                                if not dma_started:
                                    ev_final.release_unstarted()
                                else:
                                    ev_final.release_if_unpublished()
                    else:
                        page_indices = kv_to_page_indices(kv_indices, page_size)
                        if not sender.should_send_kv_chunk(
                            len(page_indices), segment_is_last
                        ):
                            sent_live = True
                            break
                        if not _joint_validate_before_send(
                            segment_is_last=segment_is_last,
                            check_kv_snap=False,
                            kv_req_state=live_kv_req_state,
                            kv_end_idx=seg_end,
                        ):
                            continue
                        send_state_indices = state_indices if segment_is_last else None
                        sender.send(
                            page_indices,
                            send_state_indices,
                            num_kv_tokens=seg_end - seg_start,
                        )
                        sent_live = True
                        break
                if not sent_live:
                    raise RuntimeError(
                        "[W17-P-PRELAUNCH-SNAPSHOT] Fail-closed: concurrent "
                        "req_to_token/SWA mutation prevented stable live-KV "
                        "publication after bounded seqlock retries."
                    )
                continue

            raw_kv_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, seg_start:seg_end
            ]
            # Unified memory: req_to_token holds VIRTUAL ids; the transfer needs
            # physical ones. Per segment, since each is its own gather.
            kv_indices = (
                self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )
            indices_event = None
            if getattr(sender, "supports_host_tensor_indices", False) and not (
                sender.kv_mgr.enable_all_cp_ranks_for_transfer
                and not get_parallel().enable_dsa_cache_layer_split
            ):
                # The schedule stream may wait on the in-flight forward; move the
                # D2H wait to the transfer worker so scheduling can continue.
                page_indices_dev = kv_indices[::page_size] // page_size
                page_indices = torch.empty(
                    page_indices_dev.shape,
                    dtype=page_indices_dev.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                page_indices.copy_(page_indices_dev, non_blocking=True)
                indices_event = torch.cuda.Event()
                indices_event.record(torch.cuda.current_stream())
            else:
                page_indices = kv_to_page_indices(kv_indices, page_size)
            if not sender.should_send_kv_chunk(len(page_indices), segment_is_last):
                continue
            send_state_indices = state_indices if segment_is_last else None
            if indices_event is not None:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                    indices_event=indices_event,
                )
            else:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                )
        req.start_send_idx = end_idx
        # A last chunk needs no entry: every `last_chunk=True` call site has
        # already put the request on `disagg_prefill_inflight_queue`.
        if last_chunk:
            self.disagg_prefill_pending_chunk_rids.discard(req.rid)
        else:
            self.disagg_prefill_pending_chunk_rids.add(req.rid)

    def optimistic_release_and_requeue(self: Scheduler, req: Req) -> None:
        """Release KV cache and requeue an optimistic prefill request."""
        max_attempts = get_disagg().optimistic_prefill_attempts
        uses_write_through_cache = _uses_write_through_cache(self.tree_cache)
        if not uses_write_through_cache:
            checkpoint_kv_cache(req, self.tree_cache)
        # The cached prefix is evictable once the KV is released. Its length
        # (capped at what a retry can match) seeds the retry's storage baseline,
        # so an evicted prefix is looked up in L3 once before it is recomputed.
        yielded_prefix_len = (
            0
            if req.skip_radix_cache_insert
            else min(
                req.kv.cache_protected_len,
                req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
            )
        )
        # The request is requeued, not aborted: keep its multimodal inputs (the
        # re-prefill embeds its image tokens again) and its streaming session.
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        # The checkpoint above already handed the prefill KV to the tree; the
        # request is not finished, so the release only frees the rest.
        release_kv_cache(req, self.tree_cache, checkpoint=False)
        req.reset_for_retract()
        req.output_ids = array("q")
        req.start_send_idx = 0
        self.clear_pending_chunk_send(req)  # re-sends from scratch
        req.tmp_end_idx = -1
        req.disagg_decode_prefix_len = 0
        req.early_send_prefix_end = None
        req.hidden_states_tensor = None
        req.output_dsa_topk_indices = None
        req.pending_bootstrap = True
        req.time_stats.reset_prefill_retry_time()
        req.advance_cache_request_handle()
        # A fresh lookup budget for the new attempt, as after a retraction.
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = yielded_prefix_len or None
        if (
            req.prefill_attempt_count >= max_attempts
            and get_disagg().disaggregation_decode_allocation_policy
            != "prefill_complete"
        ):
            logger.info(
                f"Req {req.rid} exhausted optimistic prefill attempts "
                "falling back to bootstrap queue"
            )
            # Reset it so the next real bootstrap done can be recorded.
            req.time_stats.bootstrap_done_time = 0.0
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            self.disagg_prefill_bootstrap_queue.queue.append(req)
        else:
            req.prefill_attempt_count += 1
            logger.info(
                f"Req {req.rid} optimistic prefill yielded "
                f"({req.prefill_attempt_count}/{max_attempts} attempts used)"
            )
            if self.metrics_reporter.enable_metrics:
                self.metrics_collector.increment_prefill_retries(1)
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
            self.waiting_queue.insert(0, req)
