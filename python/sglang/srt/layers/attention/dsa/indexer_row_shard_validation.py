# SPDX-License-Identifier: Apache-2.0
"""Expensive three-pass service gate; never include in timed results."""
import logging

import torch
import torch.distributed as dist

from .indexer_topk_oracle import TopkOracle, BAD_KEYS

logger = logging.getLogger(__name__)


def _check(oracle, group, stage):
    keys = list(oracle.stats)
    counts = torch.tensor([oracle.stats[k] for k in keys], dtype=torch.int64, device=oracle.starts.device)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group.device_group)
    stats = dict(zip(keys, counts.cpu().tolist()))
    logger.info('Indexer row shard exact oracle %s: %s', stage, stats)
    if any(stats[k] for k in BAD_KEYS):
        raise RuntimeError(f'Indexer row shard exact oracle failed {stage}: {stats}')
    return stats


class _ObservedMetadata:
    def __init__(self, original, observer):
        self.original, self.observer, self.offset = original, observer, 0
    def __getattr__(self, name):
        return getattr(self.original, name)
    def topk_transform(self, logits, topk, **kwargs):
        result = self.original.topk_transform(logits, topk, **kwargs)
        self.observer(logits, result, self.offset, self.offset + len(result))
        self.offset += len(result)
        return result


def validate_and_run(indexer, *, forward_batch, layer_id, workspace, topk_result, score_args):
    """Return candidate + ORIGINAL per-rank topk for downstream attention audit.

    Original method is re-entered with a metadata observer and a narrow bypass
    flag, retaining its real full/chunk dispatch, K read and topk transform.
    No projection, quantization or index-K write is repeated or altered.
    """
    args = score_args
    group, tokens, topk = workspace.group, workspace.tokens, indexer.index_topk
    device = topk_result.device
    metadata = args['metadata']
    def oracle():
        return TopkOracle(starts=args['ks'], lengths=args['lengths'],
            offsets=metadata.attn_metadata.topk_indices_offset, topk=topk,
            num_init_tokens=indexer.num_init_tokens, num_local_tokens=indexer.num_local_tokens)
    def run_original(observer):
        indexer._row_shard_reference_active = True
        try:
            return indexer._get_topk_ragged(
                False, forward_batch, layer_id, args['q_fp8'], args['weights'].unsqueeze(-1),
                _ObservedMetadata(metadata, observer))
        finally:
            indexer._row_shard_reference_active = False
    reference_values = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    reference_kth = torch.empty(tokens, dtype=torch.float32, device=device)
    reference_oracle = oracle()
    def observe_reference(logits, selected, start, stop):
        values, kth = reference_oracle.inspect(logits, selected, start, stop)
        reference_values[start:stop].copy_(values); reference_kth[start:stop].copy_(kth)
    reference = run_original(observe_reference)
    reference_stats = _check(reference_oracle, group, 'original_full_math')
    local_values = torch.full((workspace.rows, topk), -torch.inf, device=device)
    local_kth = torch.full((workspace.rows,), -torch.inf, device=device)
    candidate_oracle = oracle()
    def observe_candidate(logits, selected, start, stop):
        values, kth = candidate_oracle.inspect(logits, selected, start, stop,
            comparisons=[(reference[start:stop], reference_values[start:stop], reference_kth[start:stop])])
        a, b = start-workspace.start, stop-workspace.start
        local_values[a:b].copy_(values); local_kth[a:b].copy_(kth)
    result = workspace.forward(indexer, topk_result=topk_result, observer=observe_candidate, **args)
    candidate_stats = _check(candidate_oracle, group, 'shard_math_and_original_selected_scores')
    all_values = torch.empty((workspace.rows*group.world_size, topk), device=device)
    all_kth = torch.empty(workspace.rows*group.world_size, device=device)
    group.all_gather_into_tensor(all_values, local_values)
    group.all_gather_into_tensor(all_kth, local_kth)
    audit_oracle = oracle()
    def observe_audit(logits, selected, start, stop):
        audit_oracle.inspect(logits, selected, start, stop, comparisons=[
            (reference[start:stop], reference_values[start:stop], reference_kth[start:stop]),
            (result[start:stop], all_values[start:stop], all_kth[start:stop])])
    run_original(observe_audit)
    audit_stats = _check(audit_oracle, group, 'original_M_audit_selected_union')
    return result, reference, dict(reference=reference_stats, candidate=candidate_stats, audit=audit_stats)
