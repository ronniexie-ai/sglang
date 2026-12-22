# SPDX-License-Identifier: Apache-2.0
"""Experimental H20 Q8 sparse-prefill head-to-token exchange.

Layout idea follows SGLang PR #48908; this module deliberately keeps the
existing GLM DCP V2 KV materialization and Q8 kernel. No sampling/model change.
Validate exact KV/scales and original rank-local attention output before scoring.
All exchanges use the existing group collective on the current stream;
there is no async_op/side stream or new communicator.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


class Q8TokenShardWorkspace:
    def __init__(self, *, tokens, local_heads, dim, topk, vdim, group, device):
        self.group = group
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.tokens = tokens
        self.rows = (tokens + self.world - 1) // self.world
        self.padded = self.rows * self.world
        self.local_heads = local_heads
        self.dim = dim
        self.vdim = vdim
        self.topk = topk
        h = local_heads * self.world
        self.q_send = torch.empty(self.padded, local_heads, dim,
                                  dtype=torch.float8_e4m3fn, device=device)
        self.q_recv = torch.empty_like(self.q_send)
        self.q_compact = torch.empty(self.rows, h, dim,
                                     dtype=torch.float8_e4m3fn, device=device)
        self.indices = torch.empty(self.rows, 1, topk, dtype=torch.int32, device=device)
        self.out = torch.empty(self.rows, h, vdim, dtype=torch.bfloat16, device=device)
        self.max_logits = torch.empty(self.rows, h, dtype=torch.float32, device=device)
        self.lse = torch.empty_like(self.max_logits)
        self.o_send = torch.empty(self.world, self.rows, local_heads, vdim,
                                  dtype=torch.bfloat16, device=device)
        self.o_recv = torch.empty_like(self.o_send)

    def _exchange_bytes(self, destination, source):
        # pynccl lacks a float8 enum. Q is native e4m3 bytes, not the 656-byte
        # scaled KV-pool format. Output exchange also uses an exact byte copy.
        self.group.all_to_all_single(destination.view(torch.uint8).reshape(-1),
                                     source.view(torch.uint8).reshape(-1))

    def scatter_q(self, q_local):
        assert q_local.shape == (self.tokens, self.local_heads, self.dim)
        assert q_local.dtype == torch.float8_e4m3fn
        self.q_send[:self.tokens].copy_(q_local)
        self.q_send[self.tokens:].zero_()
        self._exchange_bytes(self.q_recv, self.q_send)
        # Received chunk s contains source rank s's local heads of our tokens.
        self.q_compact.view(self.rows, self.world, self.local_heads, self.dim).copy_(
            self.q_recv.view(self.world, self.rows, self.local_heads, self.dim)
            .permute(1, 0, 2, 3))
        return self.q_compact

    def select_indices(self, global_indices):
        assert global_indices.shape == (self.tokens, self.topk)
        start = self.rank * self.rows
        count = max(0, min(self.rows, self.tokens - start))
        self.indices[:count, 0].copy_(global_indices[start:start + count])
        # Dummy token rows are never returned. Use zero Q and all-invalid topk
        # to keep their loads inside the original zero-padding band.
        self.indices[count:].fill_(-1)
        return self.indices

    def gather_o(self, compact_output):
        assert compact_output.shape == (self.rows, self.world * self.local_heads, self.vdim)
        self.o_send.copy_(compact_output.view(self.rows, self.world, self.local_heads, self.vdim)
                          .permute(1, 0, 2, 3))
        self._exchange_bytes(self.o_recv, self.o_send)
        return self.o_recv.view(self.padded, self.local_heads, self.vdim)[:self.tokens]

    def forward(self, q_local, kv, indices, *, sm_scale, q_scale, kv_scale, kernel):
        q = self.scatter_q(q_local)
        idx = self.select_indices(indices)
        output, _, _ = kernel(q=q, kv=kv, indices=idx, sm_scale=sm_scale,
                              q_scale=q_scale, kv_scale=kv_scale, d_v=self.vdim,
                              attn_sink=None, topk_length=None, out=self.out,
                              max_logits=self.max_logits, lse=self.lse)
        return self.gather_o(output)


def _global_fail(group, failed, message, device):
    flag = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.device_group)
    if flag.item():
        raise RuntimeError(message)


def assert_replicated_bytes(group, tensor, label):
    """Debug only: exact full-tensor comparison with rank0, fail on every rank.

    Heavy by design: no hashes or sampled checks can hide a wrong topk/KV map.
    The temporary is released each call. Do not include this in timed results.
    """
    reference = tensor.contiguous().view(torch.uint8).clone()
    group.broadcast(reference, src=0)
    same = torch.equal(reference, tensor.contiguous().view(torch.uint8))
    _global_fail(group, not same, f'Q8 token shard: {label} differs across ranks', tensor.device)


def validate_contract(group, q_local, kv, indices, q_scale, kv_scale, sm_scale):
    # Check shapes before any large broadcast. A mismatch must raise on every
    # rank, instead of one rank hanging in a later differently-sized collective.
    tensors = (q_local, kv, indices, q_scale, kv_scale)
    _global_fail(group, any(t.ndim > 8 for t in tensors),
                 'Q8 token shard: unsupported tensor ndim', q_local.device)
    metadata = torch.full((len(tensors), 10), -1, dtype=torch.int64, device=q_local.device)
    for row, tensor in enumerate(tensors):
        metadata[row, 0] = tensor.ndim
        metadata[row, 1:1 + tensor.ndim] = torch.tensor(tensor.shape, device=q_local.device)
        metadata[row, -1] = tensor.element_size()
    reference = metadata.clone()
    group.broadcast(reference, src=0)
    _global_fail(group, not torch.equal(metadata, reference),
                 'Q8 token shard: rank-inconsistent shape contract', q_local.device)
    # The current backend has scalar identity scales on all ranks. No scale
    # arrays are omitted from the Q exchange. Reject a future per-head format.
    _global_fail(group, q_scale.numel() != 1 or kv_scale.numel() != 1,
                 'Q8 token shard requires scalar Q/KV scales', q_local.device)
    for tensor, label in [(q_scale, 'q_scale'), (kv_scale, 'kv_scale'),
                          (torch.tensor([sm_scale], device=q_local.device), 'sm_scale'),
                          (kv, 'materialized KV/order')]:
        assert_replicated_bytes(group, tensor, label)
    _global_fail(group, bool(((indices < -1) | (indices >= kv.shape[0] - indices.shape[-1])).any()),
                 'Q8 token shard: out-of-range topk index', q_local.device)
    _global_fail(group, q_scale.item() != 1.0 or kv_scale.item() != 1.0,
                 'Q8 token shard prototype requires identity scales', q_local.device)


def compare_attention_outputs(group, actual, reference, *, atol=0.002, rtol=0.02,
                              normalized_rmse_limit=0.005, chunk_rows=256):
    """Every element on every rank is checked; no sampling or relaxed ties."""
    device = actual.device
    _global_fail(group, actual.shape != reference.shape,
                 'Q8 token shard: attention reference shape mismatch', device)
    error_sq = torch.zeros((), dtype=torch.float64, device=device)
    reference_sq = torch.zeros_like(error_sq)
    maximum = torch.zeros((), device=device)
    exact = torch.zeros((), dtype=torch.int64, device=device)
    bad = torch.zeros_like(exact)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for start in range(0, actual.shape[0], chunk_rows):
        got = actual[start:start+chunk_rows].float()
        ref = reference[start:start+chunk_rows].float()
        finite &= torch.isfinite(got).all() & torch.isfinite(ref).all()
        difference = (got-ref).abs()
        error_sq += difference.square().sum(dtype=torch.float64)
        reference_sq += ref.square().sum(dtype=torch.float64)
        maximum = torch.maximum(maximum, difference.max())
        exact += (difference == 0).sum()
        bad += (difference > atol+rtol*ref.abs()).sum()
    nrmse = (error_sq/reference_sq.clamp_min(1e-24)).sqrt()
    local_failed = not bool(finite) or int(bad) > 0 or float(nrmse) > normalized_rmse_limit
    values = torch.tensor([float(maximum), float(nrmse),
        1.0-float(exact)/actual.numel(), float(bad), float(not bool(finite))],
        dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group.device_group)
    metrics = dict(max_abs=float(values[0]), normalized_rmse=float(values[1]),
        min_exact_element_fraction=1.0-float(values[2]),
        max_out_of_tolerance_per_rank=int(values[3]), nonfinite_rank_present=bool(values[4]),
        atol=atol, rtol=rtol, normalized_rmse_limit=normalized_rmse_limit)
    _global_fail(group, local_failed, f'Q8 attention numerical validation failed: {metrics}', device)
    return metrics


def topk_difference_metrics(group, actual, reference):
    """Diagnostic only: score-oracle validation belongs to the indexer."""
    _global_fail(group, actual.shape != reference.shape,
                 'Q8 token shard: topk reference shape mismatch', actual.device)
    order_rows = torch.zeros((), dtype=torch.int64, device=actual.device)
    set_rows = torch.zeros_like(order_rows)
    elements = torch.zeros_like(order_rows)
    for start in range(0, actual.shape[0], 256):
        a, b = actual[start:start+256], reference[start:start+256]
        elements += (a != b).sum()
        order_rows += (a != b).any(-1).sum()
        set_rows += (a.sort(-1).values != b.sort(-1).values).any(-1).sum()
    counters = torch.stack([order_rows, set_rows, elements])
    dist.all_reduce(counters, op=dist.ReduceOp.MAX, group=group.device_group)
    return dict(max_order_different_rows_per_rank=int(counters[0]),
                max_set_different_rows_per_rank=int(counters[1]),
                max_order_different_elements_per_rank=int(counters[2]), rows=actual.shape[0])


def original_attention_reference(q_fp8, kv, indices, *, local_heads, sm_scale,
                                 identity_scale, vdim, kernel, chunk_rows=1024):
    """Original 64-head padded Q8 kernel with THIS rank's original indices.

    Chunk only the independent query dimension to bound debug memory. No Q/KV
    conversion, topk canonicalization or head/token exchange enters this path.
    """
    rows = min(q_fp8.shape[0], chunk_rows)
    reference = torch.empty(q_fp8.shape[0], local_heads, vdim,
                            dtype=torch.bfloat16, device=q_fp8.device)
    out = torch.empty(rows, q_fp8.shape[1], vdim, dtype=torch.bfloat16, device=q_fp8.device)
    maximum = torch.empty(rows, q_fp8.shape[1], device=q_fp8.device)
    lse = torch.empty_like(maximum)
    for start in range(0, q_fp8.shape[0], rows):
        stop = min(start+rows, q_fp8.shape[0])
        n = stop-start
        result, _, _ = kernel(q=q_fp8[start:stop], kv=kv,
            indices=indices[start:stop].unsqueeze(1), sm_scale=sm_scale,
            q_scale=identity_scale, kv_scale=identity_scale, d_v=vdim,
            attn_sink=None, topk_length=None, out=out[:n],
            max_logits=maximum[:n], lse=lse[:n])
        reference[start:stop].copy_(result[:, :local_heads])
    return reference


def gather_used_indices(workspace):
    gathered = torch.empty(workspace.padded, workspace.topk, dtype=torch.int32,
                            device=workspace.indices.device)
    workspace.group.all_gather_into_tensor(gathered, workspace.indices.view(workspace.rows, workspace.topk))
    return gathered[:workspace.tokens]


def resolve_reference_indices(backend, *, group, indices, source_topk_indices,
                              forward_batch):
    """Keep the unsharded indexer reference across all index-sharing layers."""
    if os.environ.get('SGLANG_EXPERIMENTAL_DCP_INDEXER_ROW_SHARD', '0') != '1':
        return indices, 'rank-local-original-indexer'
    bridge = getattr(backend, '_indexer_row_shard_reference', None)
    valid = isinstance(bridge, dict)
    if valid:
        candidate = bridge.get('candidate_topk')
        original = bridge.get('reference_topk')
        valid = (torch.is_tensor(candidate) and torch.is_tensor(original)
                 and torch.is_tensor(source_topk_indices)
                 and forward_batch is not None
                 and bridge.get('forward_batch') is forward_batch
                 and candidate.data_ptr() == source_topk_indices.data_ptr()
                 and candidate.shape == source_topk_indices.shape
                 and bool(getattr(backend, 'use_fused_topk', False))
                 and original.dtype == torch.int32 and original.ndim == 2
                 and original.shape[0] <= indices.shape[0]
                 and original.shape[1] <= indices.shape[1])
    _global_fail(group, not valid,
        'Q8 token shard: missing/stale unsharded indexer reference or unsupported unfused mapping', indices.device)
    # Fused SGL topk already returns flattened materialized-KV indices. Mirror
    # token/width padding without using the mutable backend padding workspace.
    if original.shape == indices.shape:
        return original, 'rank-local-unsharded-indexer-bridge'
    padded = torch.full_like(indices, -1)
    padded[:original.shape[0], :original.shape[1]].copy_(original)
    return padded, 'rank-local-unsharded-indexer-bridge'


def maybe_token_shard_attention(backend, *, q_fp8, local_heads, kv, indices,
                                sm_scale, identity_scale, vdim, kernel,
                                forward_batch=None, source_topk_indices=None,
                                attention_layer_id=None):
    """Return None for the unchanged path, or a local-head output tensor.

    Caller invokes only from plain EXTEND + DCP V2 materialized full KV path.
    Environment/topology/forward shapes must be consistent across TP ranks,
    as for all existing model collectives. VALIDATE=1 checks actual every-layer
    KV/scales exactly and original rank-local attention output every call.
    """
    if os.environ.get('SGLANG_EXPERIMENTAL_DCP_Q8_TOKEN_SHARD', '0') != '1':
        return None
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    group = parallel.dcp_group
    minimum = int(os.environ.get('SGLANG_DCP_Q8_TOKEN_SHARD_MIN_TOKENS', '8192'))
    tokens = q_fp8.shape[0]
    if torch.cuda.is_current_stream_capturing():
        return None
    validation = os.environ.get('SGLANG_DCP_Q8_TOKEN_SHARD_VALIDATE', '0') == '1'
    eligible = not (tokens < minimum or tokens == 0
            or group.world_size != 8 or local_heads != 8 or vdim != 512
            or q_fp8.shape[-1] != 576 or q_fp8.dtype != torch.float8_e4m3fn
            or kv.dtype != torch.float8_e4m3fn or indices.dtype != torch.int32
            or indices.shape[0] != tokens or indices.shape[-1] % 128
            or tuple(group.ranks) != tuple(parallel.attn_tp_group.ranks)
            or torch.cuda.get_device_capability(q_fp8.device)[0] != 9
            or identity_scale.numel() != 1)
    if validation:
        flags = torch.tensor([int(eligible), -int(eligible)], dtype=torch.int32, device=q_fp8.device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group.device_group)
        if flags[0].item() != -flags[1].item():
            raise RuntimeError('Q8 token shard: rank-inconsistent eligibility')
    if not eligible:
        return None
    q_local = q_fp8[:, :local_heads]
    if validation:
        validate_contract(group, q_local, kv, indices, identity_scale, identity_scale, sm_scale)
    # One last-shape workspace, no unbounded per-shape cache. Ordinary EXTEND
    # is eager and the following V/o projection consumes the output before
    # the next layer can reuse it on this same stream.
    key = (tokens, local_heads, q_fp8.shape[-1], indices.shape[-1], vdim,
           q_fp8.device.index, tuple(group.ranks))
    if getattr(backend, '_q8_token_shard_key', None) != key:
        backend._q8_token_shard_workspace = Q8TokenShardWorkspace(
            tokens=tokens, local_heads=local_heads, dim=q_fp8.shape[-1],
            topk=indices.shape[-1], vdim=vdim, group=group, device=q_fp8.device)
        backend._q8_token_shard_key = key
    if not getattr(backend, '_q8_token_shard_logged', False):
        logger.info('Experimental DCP Q8 token shard engaged: rank=%s tokens=%s validate=%s',
                    group.rank_in_group, tokens, validation)
        backend._q8_token_shard_logged = True
    workspace = backend._q8_token_shard_workspace
    reference = None
    if validation:
        reference_indices, reference_source = resolve_reference_indices(
            backend, group=group, indices=indices,
            source_topk_indices=source_topk_indices, forward_batch=forward_batch)
        _global_fail(group, bool(((reference_indices < -1) | (reference_indices >= kv.shape[0]-indices.shape[-1])).any()),
                     'Q8 token shard: invalid reference topk', indices.device)
        reference = original_attention_reference(q_fp8, kv, reference_indices,
            local_heads=local_heads, sm_scale=sm_scale, identity_scale=identity_scale,
            vdim=vdim, kernel=kernel)
    result = workspace.forward(q_local, kv, indices, sm_scale=sm_scale,
        q_scale=identity_scale, kv_scale=identity_scale, kernel=kernel)
    if validation:
        used_indices = gather_used_indices(workspace)
        topk_metrics = topk_difference_metrics(group, used_indices, reference_indices)
        metrics = compare_attention_outputs(group, result, reference)
        producer_layer = getattr(backend, '_indexer_row_shard_reference', {}).get('producer_layer_id')
        logger.info('Q8 original-attention validation PASS attention_layer=%s producer_layer=%s source=%s numerical=%s topk=%s',
                    attention_layer_id, producer_layer, reference_source, metrics, topk_metrics)
    return result
