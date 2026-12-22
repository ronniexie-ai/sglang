# SPDX-License-Identifier: Apache-2.0
"""C25 opt-in, bounded pure-copy target DCP Q gather on one 8xH20 node."""
import logging
from datetime import timedelta

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    all_gather_inner,
    create_state,
)
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)
_MAX_ROWS = 128
_state = None
_owner_group = None
_initialized = False
_engaged_logged = False


def initialize_dcp_q_multimem(model):
    """Target-only startup hook. Never allocate/rendezvous inside capture."""
    global _state, _owner_group, _initialized
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("C25 state must be initialized before graph capture")
    if not _initialized:
        parallel, overlap = get_parallel(), get_exec().overlap
        # Restrict topology so all WORLD ranks take this startup collective.
        # Concurrent forward streams must never share the signal pad/buffer.
        if (
            parallel.nnodes != 1
            or parallel.pp_size != 1
            or parallel.tp_size != 8
            or not parallel.dcp_enabled
            or parallel.dcp_replicate_q_proj
            or overlap.enable_two_batch_overlap
            or overlap.enable_single_batch_overlap
            or dist.get_world_size() != 8
        ):
            logger.info("C25 DCP Q multimem unsupported deployment; NCCL retained")
            _initialized = True
            return
        owner = parallel.dcp_group
        if owner.world_size != 8 or list(owner.ranks) != list(range(8)):
            logger.info("C25 DCP rank mapping unsupported; NCCL retained")
            _initialized = True
            return
        supported = (
            torch.cuda.get_device_capability() == (9, 0)
            and "H20" in torch.cuda.get_device_name()
        )
        supported_ranks = [None] * 8
        dist.all_gather_object(supported_ranks, supported, group=owner.cpu_group)
        if not all(supported_ranks):
            logger.info("C25 requires eight H20 ranks; NCCL retained")
            _initialized = True
            return
        # A distinct ProcessGroup, allocation and signal pad from vocab/TP.
        # Errors fail startup; never catch a rank-local collective failure and
        # let only some ranks silently choose a different transport.
        group = dist.new_group(
            ranks=list(owner.ranks), backend="nccl", timeout=timedelta(seconds=90),
            group_desc="C25_dcp_q_target",
        )
        state = create_state(
            group, owner.rank_in_group, 1, 8 * 8 * _MAX_ROWS * 576,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        supported_ranks = [None] * 8
        dist.all_gather_object(
            supported_ranks, state.symm_mem_hdl.multicast_ptr != 0,
            group=owner.cpu_group,
        )
        if not all(supported_ranks):
            del state
            dist.destroy_process_group(group)
            logger.info("C25 multicast unavailable; NCCL retained on every rank")
            _initialized = True
            return
        _state, _owner_group, _initialized = state, owner, True
        logger.info(
            "C25 DCP Q multimem prepared rank=%d max_rows=%d bytes=%d entry_sync=1 private_output=1",
            owner.rank_in_group, _MAX_ROWS, state.comm_buff.numel() * 2,
        )
    if _state is not None:
        for module in model.modules():
            if hasattr(module, "is_dcp_mla_decode_phase"):
                module._c25_dcp_q_multimem = True


def maybe_gather_dcp_q(combined, group):
    """None means unchanged NCCL fallback. No lazy initialization here."""
    global _engaged_logged
    state = _state
    if (
        state is None
        or group is not _owner_group
        or combined.dtype != torch.bfloat16
        or combined.device != state.device
        or combined.dim() != 3
        or combined.shape[0] != 8
        or not 0 < combined.shape[1] <= _MAX_ROWS
        or combined.shape[2] != 576
        or not combined.is_contiguous()
        or combined.data_ptr() % 16 != 0
    ):
        return None
    rows = combined.shape[1]
    if not _engaged_logged:
        logger.info(
            "C25 DCP Q multimem engaged rank=%d rows=%d capturing=%s",
            state.rank_in_group, rows, torch.cuda.is_current_stream_capturing(),
        )
        _engaged_logged = True
    # Single-row flatten uses the true message width for each rank's offset.
    # clone consumes shared data on the same stream before the next entry
    # barrier; returned Q lives independently just like NCCL's output tensor.
    gathered = all_gather_inner(
        state, combined.view(1, -1), 8 * combined.numel(),
        skip_entry_sync=False, safe=True,
    )
    return gathered.view(64, rows, 576)
