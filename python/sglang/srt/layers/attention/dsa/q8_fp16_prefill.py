# SPDX-License-Identifier: Apache-2.0
"""Optional C11 prefill path: exact FP8 input expansion, preserved FP8 P."""
import logging
import os

import torch

_configuration_checked = False
logger = logging.getLogger(__name__)


def _check_prefill_configuration(environ):
    """C46 explicitly permits only production indexer-row-shard plus C22.

    This changes configuration admission only. It neither validates numerical
    equivalence nor changes any attention/kernel/layout guard below.
    """
    fp8_retile = environ.get('SGLANG_ENABLE_DSA_Q8_FP8_RETILE_PREFILL', '0')
    if fp8_retile not in ('0', '1'):
        raise RuntimeError('FP8 retile opt-in must be exactly 0 or 1')
    if fp8_retile == '1' and environ.get('SGLANG_ENABLE_DSA_Q8_FP16_HEAD8_PREFILL') != '1':
        raise RuntimeError('FP8 retile requires the existing head8 admission path')
    opt_in = environ.get('SGLANG_C46_INDEXER_ONLY_WITH_C22', '0')
    if opt_in not in ('0', '1'):
        raise RuntimeError('C46 opt-in must be exactly 0 or 1')
    if opt_in == '0':
        if any(environ.get(k, '0') != '0' for k in (
            'SGLANG_EXPERIMENTAL_DCP_Q8_TOKEN_SHARD',
            'SGLANG_EXPERIMENTAL_DCP_INDEXER_ROW_SHARD',
            'SGLANG_EXPERIMENTAL_DSA_Q8_FP16_PREFILL_DIAG',
            'SGLANG_Q8_FACTORED_DIAGNOSTIC',
        )):
            raise RuntimeError('FP16 prefill requires original unsharded indexer/token paths and no diagnostic mode')
        return
    # Require explicit values: missing or malformed controls fail closed.
    required = {
        'SGLANG_EXPERIMENTAL_DCP_INDEXER_ROW_SHARD': '1',
        'SGLANG_DCP_INDEXER_ROW_SHARD_VALIDATE': '0',
        'SGLANG_EXPERIMENTAL_DCP_Q8_TOKEN_SHARD': '0',
        'SGLANG_DCP_Q8_TOKEN_SHARD_VALIDATE': '0',
        'SGLANG_ENABLE_DSA_Q8_FP16_PREFILL': '1',
        'SGLANG_ENABLE_DSA_Q8_FP16_HEAD8_PREFILL': '1',
        'SGLANG_EXPERIMENTAL_DSA_Q8_FP16_PREFILL_DIAG': '0',
        'SGLANG_Q8_FACTORED_DIAGNOSTIC': '0',
        'SGLANG_INDEXER_PRUNE_CAPTURE': '0',
        'SGLANG_INDEXER_PRUNE_DIAGNOSTIC': '0',
        'SGLANG_C32_PROFILE_STAGE_NAME_FIX': '0',
        'SGLANG_PROFILE_V2': '0',
        'SGLANG_C36_PREFILL_SHADOW': '0',
        'SGLANG_DCP_DECODE_COMPACTION_SHADOW': '0',
        'SGLANG_C31_DFLASH_DP': '0',
    }
    differing = {k: environ.get(k) for k, v in required.items()
                 if environ.get(k) != v}
    if differing:
        raise RuntimeError(f'C46 requires the exact indexer-only production configuration: {differing}')


def maybe_fp16_prefill(backend, *, q_fp8, kv, indices, local_heads, sm_scale,
                      identity_scale, vdim, forward_batch, dcp_v2):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_exec, get_parallel
    global _configuration_checked
    if not _configuration_checked:
        _check_prefill_configuration(os.environ)
        _configuration_checked = True
    if (not dcp_v2 or getattr(forward_batch, 'forward_mode', None) != ForwardMode.EXTEND
            or q_fp8.shape[0] < 8192 or local_heads != 8 or vdim != 512
            or q_fp8.shape[1:] != (64,576) or kv.ndim != 3 or kv.shape[1:] != (1,576)
            or q_fp8.dtype != torch.float8_e4m3fn or kv.dtype != torch.float8_e4m3fn
            or not q_fp8.is_contiguous() or not kv.is_contiguous()
            or indices.ndim != 2 or indices.dtype != torch.int32 or not indices.is_contiguous()
            or indices.shape[0] != q_fp8.shape[0] or indices.shape[1] <= 0 or indices.shape[1] % 128
            or kv.shape[0] <= indices.shape[1] or kv.shape[0]*576 >= 2**31
            or identity_scale.numel() != 1 or identity_scale.dtype != torch.float32
            or identity_scale is not backend._q8kv8_identity_scale
            or sm_scale != .0625 or backend.device_sm_major != 9
            or backend._q8kv8_topk_length_enabled or get_exec().overlap.enable_two_batch_overlap
            or torch.cuda.is_current_stream_capturing()):
        return None
    parallel = get_parallel()
    if (parallel.dcp_group.world_size != 8
            or tuple(parallel.dcp_group.ranks) != tuple(parallel.attn_tp_group.ranks)):
        return None
    # The pinned existing backend creates its cached identity scalar as1 and
    # never mutates it. Object identity above preserves that source contract.
    from sglang.srt.environ import envs
    head8 = envs.SGLANG_ENABLE_DSA_Q8_FP16_HEAD8_PREFILL.get()
    if (head8 and os.environ.get('SGLANG_ENABLE_DSA_Q8_FP8_RETILE_PREFILL', '0') == '1'
            and indices.shape[1] == 2048
            and all(t.data_ptr() % 16 == 0 for t in (q_fp8, kv, indices))):
        from .q8_fp8_retile_loader import launch
        tokens = q_fp8.shape[0]
        fp8_key = (tokens, q_fp8.device.index)
        if getattr(backend, '_q8_fp8_retile_workspace_key', None) != fp8_key:
            backend._q8_fp8_retile_workspace = (
                torch.empty((tokens, 8, 512), device=q_fp8.device, dtype=torch.bfloat16),
                torch.full((tokens,), 2048, device=q_fp8.device, dtype=torch.int32),
            )
            backend._q8_fp8_retile_workspace_key = fp8_key
        result, lengths = backend._q8_fp8_retile_workspace
        # Same current stream and last-shape ownership as the admitted C22 path.
        # No KV representation change, Q/K pack, top-k reorder, or cache mutation.
        launch(q_fp8, kv.view(-1, 576), indices, lengths, result, sm_scale, 2048)
        if not getattr(backend, '_q8_fp8_retile_engaged_logged', False):
            logger.info('C67 FP8 retile prefill engaged rank=%s tokens=%s kv_rows=%s topk=2048',
                        parallel.dcp_group.rank_in_group, tokens, kv.shape[0])
            backend._q8_fp8_retile_engaged_logged = True
        return result
    if head8:
        from .q8_fp16_head8_prefill_kernel import transposed_head8_kernel
        kernel = transposed_head8_kernel
    else:
        from .q8_fp16_prefill_kernel import _sparse_mla_prefill_kernel
        kernel = _sparse_mla_prefill_kernel
    tokens, topk = q_fp8.shape[0], indices.shape[1]
    if not getattr(backend, '_q8_fp16_engaged_logged', False):
        logger.info('%s FP16 prefill engaged rank=%s tokens=%s kv_rows=%s topk=%s',
                    'C22 head8 W4s1' if head8 else 'C12',
                    parallel.dcp_group.rank_in_group, tokens, kv.shape[0], topk)
        backend._q8_fp16_engaged_logged = True
    key = (tokens, kv.shape[0], topk, q_fp8.device.index)
    if getattr(backend, '_q8_fp16_workspace_key', None) != key:
        workspace = (torch.empty((tokens,8,576), device=q_fp8.device, dtype=torch.float16),
                     torch.empty((kv.shape[0],576), device=q_fp8.device, dtype=torch.float16),
                     torch.empty((tokens,8,512), device=q_fp8.device, dtype=torch.bfloat16),
                     torch.full((tokens,), topk, device=q_fp8.device, dtype=torch.int32))
        backend._q8_fp16_workspace = workspace
        backend._q8_fp16_workspace_key = key
    q_half, kv_half, result, lengths = backend._q8_fp16_workspace
    # Same stream and last-shape buffer lifetime as the existing native Q8 path.
    # Full lengths preserve -1 holes and the exact original per-row index order.
    q_half.copy_(q_fp8[:,:8])
    kv_half.copy_(kv.view(-1,576))
    kernel[(tokens,)](q_half,kv_half,indices,lengths,result,
        sm_scale,topk,H=8,BLOCK_H=8 if head8 else 16,D_QK=576,D_V=512,BLOCK_N=64,
        IDX64=False,num_warps=4 if head8 else 8,num_stages=1 if head8 else 2)
    return result
