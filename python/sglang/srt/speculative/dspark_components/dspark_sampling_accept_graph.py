"""CUDA graphs of the temperature-sampling verify accept of static DSpark decode steps
(SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH).

The static verify graph folds only the greedy accept (DsparkVerifyEpilogue). On an
all-sampled step the rest ran eagerly after the replay: the draft and target softmax,
the rejection kernel, the bonus gather, the accept-site TP broadcast, the engram
history commit, the future relay and the target-hidden KV commit. This module captures
that region once per verify-graph batch size and replays it right after the verify
graph.

The region reads the verify graph's static inputs and outputs (``static_io``) and the
draft sampler's static buffers, which hold this step's values after both replays, so a
replay stages nothing. Its accept outputs land in the epilogue's static accept buffers,
like the greedy fold. Per key the first step runs eagerly (it compiles kernels and warms
allocations), the second captures, later steps replay. The uniform draws come from
torch's default generator, whose graph-safe offsets make a replay draw what the eager
accept draws at the same generator state; with block-wise rejection they come from the
worker's one RejectionNoise, whose device step counter a replay advances like an eager
call. The DSPARK_ACCEPT_SAMPLE broadcast stays in
the region (pynccl inside the graph), so TP ranks agree as in the eager path. With the
deferred context-KV commit, the verify graph already joined this step's projection, so
the region stages the stores from it.

The caller routes only all-sampled steps without top-k / top-p, logit adjustments,
grammar or a simulated sampled bonus; everything else keeps the eager accept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import RejectionNoise
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    AcceptOuts,
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    accept_draft_tokens,
    build_accept_outs,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

logger = logging.getLogger(__name__)


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """The SamplingBatchInfo fields the sampling accept reads, for an all-sampled
    batch without top-k / top-p."""

    temperatures: torch.Tensor
    is_all_greedy: bool = False
    is_any_greedy: bool = False
    need_top_k_sampling: bool = False
    need_top_p_sampling: bool = False


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
    fused_argmax: bool,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
) -> Optional[torch.Tensor]:
    """The eager sampling accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    params = draft_sampler.params
    draft_tokens = io.candidates[:, 1:]
    draft_block = DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        ),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=draft_sampler.greedy_draft,
    )
    correct_len, bonus, cap_trim_lens = accept_draft_tokens(
        candidates=io.candidates,
        target_logits=io.logits,
        draft_block=draft_block,
        # params.temperatures is the batch's, clamped at 1e-5 (resolve_draft_params).
        sampling_info=GraphSamplingInfo(temperatures=params.temperatures[:bs]),
        draft_input=None,
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        fused_argmax=fused_argmax,
        block_verification=block_verification,
        rejection_noise=rejection_noise,
    )
    commit_lens = build_accept_outs(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_correct_len=epilogue.simulated_correct_len,
        target_logits=io.logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
    ).commit_lens
    if not gated:
        return None
    return torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-batch-size CUDA graphs of the sampling accept region of static verify."""

    # One key per verify-graph batch size is expected; more means addresses move,
    # and the further keys run eagerly. Arbitrary bound.
    MAX_GRAPHS = 32

    def __init__(
        self,
        *,
        epilogue: DsparkVerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        fused_argmax: bool,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._fused_argmax = fused_argmax
        self._block_verification = block_verification
        self._rejection_noise = rejection_noise
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        self._graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._warmed_up: set[Hashable] = set()
        self._pool = None
        self._capture_stream = None
        self.disabled = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False

    def run(
        self,
        *,
        bs: int,
        target_logits: Optional[torch.Tensor],
        target_hidden: Optional[torch.Tensor] = None,
        replayed_bs: Optional[int] = None,
        static_seq_lens_ptr: Optional[int] = None,
        static_out_cache_loc_ptr: Optional[int] = None,
    ) -> Optional[AcceptOuts]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every TP rank holds identically."""
        if self.disabled:
            return None
        epilogue = self._epilogue
        # Never allow empty/out-of-range bs or a missing logits/hidden tensor to
        # wildcard-match a prior capture's StaticVerifyIO and read stale buffers.
        if bs <= 0 or bs > epilogue.max_bs:
            return None
        if target_logits is None or target_hidden is None:
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        # Under DP attention, a rank with raw_bs < padded_bs replays the padded
        # verify graph, so match a recorded StaticVerifyIO whose output buffer
        # pointers match this replay. When replayed_bs is provided, prefer the
        # exact replayed bucket and never allow graph_bs > replayed_bs (which
        # would read unwritten hidden / uninitialized step_logits rows if a
        # larger bucket aliased the same CUDA graph mempool base pointer).
        if replayed_bs is not None and (
            replayed_bs < bs or replayed_bs > epilogue.max_bs
        ):
            return None
        logits_ptr = target_logits.data_ptr()
        hidden_ptr = target_hidden.data_ptr()
        stride = epilogue.stride
        variants_map = getattr(epilogue, "static_io_variants", None)

        # Static graph input proof: during replay, DecodeCudaGraphRunner.replay_prepare
        # copies this step's seq_lens and out_cache_loc into runner.buffers via
        # buffer_registry.fill_from(...), the exact static slices captured in
        # StaticVerifyIO. Verifying exact buffer pointers, shapes, dtypes, and devices
        # guarantees logits, hidden, seq_lens, and out_cache_loc belong to the same
        # captured replay bucket.
        def _match_bucket(bucket_bs: int):
            if bucket_bs < bs or bucket_bs > epilogue.max_bs:
                return None
            if draft_sampler.params.temperatures.shape[0] < bucket_bs:
                return None
            if (
                not draft_sampler.greedy_draft
                and draft_sampler.step_logits.shape[0] < bucket_bs
            ):
                return None
            candidates = []
            if variants_map:
                candidates.extend(variants_map.get(bucket_bs, ()))
            latest = epilogue.static_io.get(bucket_bs)
            if latest is not None and latest not in candidates:
                candidates.append(latest)
            expected_tokens = bucket_bs * stride
            min_live_tokens = bs * stride
            for candidate_io in candidates:
                if (
                    candidate_io.logits.data_ptr() != logits_ptr
                    or candidate_io.hidden.data_ptr() != hidden_ptr
                ):
                    continue
                if (
                    candidate_io.logits.dtype != target_logits.dtype
                    or candidate_io.logits.device != target_logits.device
                    or candidate_io.hidden.dtype != target_hidden.dtype
                    or candidate_io.hidden.device != target_hidden.device
                ):
                    continue
                if (
                    candidate_io.candidates.shape != (bucket_bs, stride)
                    or candidate_io.logits.shape[0] != expected_tokens
                    or target_logits.shape[0] < min_live_tokens
                    or target_logits.shape[1:] != candidate_io.logits.shape[1:]
                    or candidate_io.hidden.shape[0] != expected_tokens
                    or target_hidden.shape[0] < min_live_tokens
                    or target_hidden.shape[1:] != candidate_io.hidden.shape[1:]
                    or candidate_io.seq_lens.shape[0] != bucket_bs
                    or candidate_io.req_pool_indices.shape[0] != bucket_bs
                    or candidate_io.out_cache_loc.shape[0] != expected_tokens
                    or candidate_io.positions.shape[0] != expected_tokens
                ):
                    continue
                if (
                    static_seq_lens_ptr is not None
                    and candidate_io.seq_lens.data_ptr() != static_seq_lens_ptr
                ):
                    continue
                if (
                    static_out_cache_loc_ptr is not None
                    and candidate_io.out_cache_loc.data_ptr()
                    != static_out_cache_loc_ptr
                ):
                    continue
                return candidate_io
            return None

        graph_bs: Optional[int] = None
        io = None
        if replayed_bs is not None:
            exact_io = _match_bucket(replayed_bs)
            if exact_io is not None:
                graph_bs = replayed_bs
                io = exact_io
        if io is None:
            for b in sorted(epilogue.static_io):
                if b < bs:
                    continue
                if replayed_bs is not None and b > replayed_bs:
                    break
                candidate_io = _match_bucket(b)
                if candidate_io is not None:
                    graph_bs = b
                    io = candidate_io
                    break
        if graph_bs is None or io is None:
            return None
        # Ensure padded tail rows [bs, graph_bs) always carry verify_lens==0
        # so engram_commit_history and inject_target_hidden never touch padded slots.
        if (
            epilogue._static_step_state is None
            or epilogue._static_step_state[0] != bs
        ):
            epilogue.begin_static_step(bs, armed=False)
        key = (
            graph_bs,
            io.logits.data_ptr(),
            io.hidden.data_ptr(),
            io.seq_lens.data_ptr(),
            io.out_cache_loc.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                fused_argmax=self._fused_argmax,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
            ),
            gate=self._gate,
            kv_projected=True,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def _run(self, key: Hashable, region: Callable[[], object]) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) < self.MAX_GRAPHS:
                    self._warmed_up.add(key)
                region()
                return
            graph = self._capture(key, region)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _capture(
        self, key: Hashable, region: Callable[[], object]
    ) -> Optional[torch.cuda.CUDAGraph]:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        use_group_capture = self._tp_sync.enabled(
            SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
        )
        try:
            if use_group_capture:
                # graph_capture() enables pynccl, which the in-graph accept broadcast needs.
                with (
                    graph_capture() as ctx,
                    torch.cuda.graph(
                        graph,
                        pool=self._pool,
                        stream=ctx.stream,
                        capture_error_mode="thread_local",
                    ),
                ):
                    region()
            else:
                # No TP collective runs inside this region (e.g. DP8 attn_tp=1);
                # avoid graph_capture() because CustomAllreduce.capture() calls
                # register_graph_buffers() across all TP ranks and would deadlock
                # heterogeneous DP ranks.
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(
                        device=self._gate.device
                    )
                curr_stream = torch.cuda.current_stream(device=self._gate.device)
                self._capture_stream.wait_stream(curr_stream)
                with torch.cuda.graph(
                    graph,
                    pool=self._pool,
                    stream=self._capture_stream,
                    capture_error_mode="thread_local",
                ):
                    region()
                curr_stream.wait_stream(self._capture_stream)
        except Exception:
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; sampling steps "
                "take the eager accept from now on.",
                key,
                exc_info=True,
            )
            self.disabled = True
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph
