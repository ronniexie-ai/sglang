# SPDX-License-Identifier: Apache-2.0
"""Experimental replicated-indexer query-row sharding; ordinary DCP V2 EXTEND.

Preserves projections, quantization, full replicated index-K storage and all
32 index heads. Only score/topk query rows are partitioned. No model change.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def partition_rows(tokens, world, rank):
    rows = (tokens + world - 1) // world
    start = min(rank * rows, tokens)
    return rows, start, min((rank + 1) * rows, tokens)


def _global_fail(group, failed, message, device):
    flag = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.device_group)
    if flag.item():
        raise RuntimeError(message)


def validate_replicated(group, tensors):
    """Debug only, full byte comparison; all ranks fail together before gather."""
    for label, tensor in tensors:
        # ndim is encoded into a fixed-width vector before shape-dependent work.
        dims = torch.full((10,), -1, dtype=torch.int64, device=tensor.device)
        dtype_codes = {torch.float8_e4m3fn: 1, torch.float32: 2, torch.int32: 3,
                       torch.bfloat16: 4, torch.float16: 5, torch.int64: 6, torch.uint8: 7}
        _global_fail(group, tensor.ndim > 8 or tensor.dtype not in dtype_codes,
                     f'Indexer row shard: unsupported {label} format', tensor.device)
        dims[0] = tensor.ndim
        dims[1:1 + tensor.ndim] = torch.tensor(tensor.shape, device=tensor.device)
        dims[-1] = dtype_codes[tensor.dtype]
        ref_dims = dims.clone()
        group.broadcast(ref_dims, src=0)
        _global_fail(group, not torch.equal(dims, ref_dims),
                     f'Indexer row shard: {label} shape mismatch', tensor.device)
        value = tensor.contiguous().view(torch.uint8)
        reference = value.clone()
        group.broadcast(reference, src=0)
        _global_fail(group, not torch.equal(value, reference),
                     f'Indexer row shard: {label} differs across ranks', tensor.device)
        del reference, value


def score_topk_range(indexer, *, start, end, max_rows, q_fp8, weights, kv_fp8,
                     ks, ke, lengths, token_to_batch_idx, metadata, score_fn,
                     destination, observer=None):
    """Same row slices and transform as the existing ragged chunk loop.

    destination row zero corresponds to global row start. There are no
    collectives in this loop: ranks may have different chunk/zero-row counts.
    """
    origin = start
    offsets = metadata.attn_metadata.topk_indices_offset
    while start < end:
        stop = min(start + max_rows, end)
        with indexer._with_real_sm_count():
            q, w, _ = indexer._pad_heads_for_deep_gemm(q_fp8[start:stop], weights[start:stop])
            logits = score_fn(q, kv_fp8, w, ks[start:stop], ke[start:stop], clean_logits=False)
        local_lengths = lengths[start:stop]
        indexer._mask_init_and_local_tokens(logits, local_lengths, ks[start:stop])
        if offsets is not None:
            q_lengths, batch_idx, topk_offsets = None, None, offsets[start:stop]
        else:
            q_lengths = torch.ones(stop - start, dtype=torch.int32, device=q_fp8.device)
            batch_idx, topk_offsets = token_to_batch_idx[start:stop], None
        selected = metadata.topk_transform(
            logits, indexer.index_topk, ks=ks[start:stop],
            cu_seqlens_q=q_lengths, ke_offset=local_lengths,
            batch_idx_list=batch_idx, topk_indices_offset_override=topk_offsets)
        destination[start - origin:stop - origin].copy_(selected)
        if observer is not None:
            observer(logits, selected, start, stop)
        # Never keep the preceding fp32 matrix live during the next allocation.
        del logits, selected, q, w
        start = stop
    return destination


class IndexerRowShardWorkspace:
    def __init__(self, *, tokens, topk, group, device):
        self.group = group
        self.tokens = tokens
        self.rows, self.start, self.end = partition_rows(tokens, group.world_size, group.rank_in_group)
        self.local = torch.empty((self.rows, topk), dtype=torch.int32, device=device)
        self.gathered = torch.empty((self.rows * group.world_size, topk), dtype=torch.int32, device=device)

    def forward(self, indexer, *, topk_result, **score_args):
        self.local.fill_(-1)
        score_topk_range(indexer, start=self.start, end=self.end,
                         destination=self.local[:self.end - self.start], **score_args)
        self.group.all_gather_into_tensor(self.gathered, self.local)
        topk_result[:self.tokens].copy_(self.gathered[:self.tokens])
        return topk_result


def compare_topk(group, actual, reference):
    """Report order differences but require identical selected sets per row.

    Same score reduction, new row batch shape: ties/order can differ. A changed
    selected set requires investigation rather than silently loosening a gate.
    """
    order_rows = (actual != reference).any(dim=1).sum()
    set_rows = (actual.sort(dim=1).values != reference.sort(dim=1).values).any(dim=1).sum()
    counts = torch.stack([order_rows, set_rows]).to(torch.int64)
    dist.all_reduce(counts, op=dist.ReduceOp.MAX, group=group.device_group)
    result = dict(order_mismatch_rows=int(counts[0].item()), set_mismatch_rows=int(counts[1].item()))
    if result['set_mismatch_rows']:
        raise RuntimeError(f'Indexer row shard selected-set mismatch: {result}')
    return result


def maybe_row_shard_topk(indexer, *, forward_batch, layer_id, q_fp8, weights, kv_fp8,
                         ks, ke, lengths, token_to_batch_idx, metadata,
                         topk_result, max_rows, score_fn):
    if getattr(indexer, '_row_shard_reference_active', False):
        return None
    if os.environ.get('SGLANG_EXPERIMENTAL_DCP_INDEXER_ROW_SHARD', '0') != '1':
        return None
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
    from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
    workspace_owner = get_attn_backend()
    # A new full-indexer call replaces prior provenance; shared attention layers
    # make no call here, so they retain the same reference until the next full.
    workspace_owner._indexer_row_shard_reference = None
    parallel = get_parallel()
    group = parallel.dcp_group
    tokens = ks.shape[0]
    plan = getattr(getattr(forward_batch, 'attn_dcp_metadata', None), 'pool_replica_plan', None)
    minimum = int(os.environ.get('SGLANG_DCP_INDEXER_ROW_SHARD_MIN_TOKENS', '8192'))
    # Conservative first deployment. CP/DP/index-K sharding are not supported.
    if torch.cuda.is_current_stream_capturing():
        return None
    validate = os.environ.get('SGLANG_DCP_INDEXER_ROW_SHARD_VALIDATE', '0') == '1'
    eligible = not (forward_batch.forward_mode != ForwardMode.EXTEND or plan is None
            or group.world_size != 8 or tuple(group.ranks) != tuple(parallel.attn_tp_group.ranks)
            or tokens < minimum or tokens <= 0 or q_fp8.shape[1:] != (32, 128)
            or q_fp8.dtype != torch.float8_e4m3fn or get_kv_shard_pool(get_token_to_kv_pool()) is not None
            or metadata.topk_transform_method != TopkTransformMethod.RAGGED
            or metadata.attn_metadata.topk_indices_offset is None
            or indexer.dsa_enable_prefill_cp
            or torch.cuda.get_device_capability(q_fp8.device)[0] != 9)
    if validate:
        flags = torch.tensor([int(eligible), -int(eligible)], dtype=torch.int32, device=q_fp8.device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group.device_group)
        if flags[0].item() != -flags[1].item():
            raise RuntimeError('Indexer row shard: rank-inconsistent eligibility')
    if not eligible:
        return None
    if validate:
        validate_replicated(group, [('Q', q_fp8), ('weights', weights),
            ('K', kv_fp8[0]), ('K scales', kv_fp8[1]), ('ks', ks), ('ke', ke),
            ('lengths', lengths), ('topk offsets', metadata.attn_metadata.topk_indices_offset)])
    key = (tokens, indexer.index_topk, q_fp8.device.index, tuple(group.ranks))
    # Shared across layers: per-indexer storage would retain ~144 MiB x 21.
    if getattr(workspace_owner, '_row_shard_key', None) != key:
        workspace_owner._row_shard_workspace = IndexerRowShardWorkspace(
            tokens=tokens, topk=indexer.index_topk, group=group, device=q_fp8.device)
        workspace_owner._row_shard_key = key
    args = dict(max_rows=max_rows, q_fp8=q_fp8, weights=weights, kv_fp8=kv_fp8,
                ks=ks, ke=ke, lengths=lengths, token_to_batch_idx=token_to_batch_idx,
                metadata=metadata, score_fn=score_fn)
    if validate:
        from sglang.srt.layers.attention.dsa.indexer_row_shard_validation import validate_and_run
        result, reference, comparison = validate_and_run(
            indexer, forward_batch=forward_batch, layer_id=layer_id,
            workspace=workspace_owner._row_shard_workspace, topk_result=topk_result,
            score_args=args)
        # Keep through GLM's following shared-indexer attention layers. Q8 must
        # bind by this tensor + actual batch, not require equal layer IDs.
        workspace_owner._indexer_row_shard_reference = dict(
            candidate_topk=result, reference_topk=reference,
            producer_layer_id=layer_id, forward_batch=forward_batch,
            mathematical_oracle=comparison)
    else:
        result = workspace_owner._row_shard_workspace.forward(indexer, topk_result=topk_result, **args)
    if not getattr(indexer, '_row_shard_logged', False):
        logger.info('Experimental indexer row shard engaged: rank=%s tokens=%s validate=%s',
                    group.rank_in_group, tokens, validate)
        indexer._row_shard_logged = True
    return result
