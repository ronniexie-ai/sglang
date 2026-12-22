"""C36 bounded original-return EXTEND shadow. Parent arms one existing request.

The producer keeps its native scores alive until selection evidence is copied.
Only one actual first chunk of layer10 per rank is sampled. Consumers10/11 use
the current C22 converted inputs with separate outputs; original outputs are
never written by this module. All evidence writes finish on the model thread.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import traceback

ENABLED = os.environ.get('SGLANG_C36_PREFILL_SHADOW', '0') == '1'
MAX_ORACLE_ROWS = 64
MAX_ROWS = 8192
MAX_KEYS = 300000
MAX_HOST_BYTES_PER_RANK = 768 * 1024**2
MAX_FAILURE_BYTES = 128 * 1024**2
_attempted = False
_pending = None
_written_bytes = 0


def _directory():
    p = Path(os.environ.get('SGLANG_C36_SHADOW_DIR', ''))
    if not p.is_absolute() or not str(p).startswith('/workspace/tuning/results/'):
        raise ValueError('C36 requires a dedicated absolute results directory')
    return p


def _write_json(path, data):
    if path.exists():
        raise FileExistsError(str(path))
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    tmp.replace(path)


def _save_tensors(torch, path, tensors):
    global _written_bytes
    if path.exists():
        raise FileExistsError(str(path))
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    if any(t.device.type != 'cpu' for t in tensors.values()):
        raise ValueError('C36 writer may only own completed CPU tensors')
    if _written_bytes + size > MAX_HOST_BYTES_PER_RANK:
        raise MemoryError('C36 per-rank raw evidence budget exceeded; evidence unconfirmed')
    torch.save(tensors, path)
    _written_bytes += size
    return dict(file=path.name, tensor_bytes=size, file_bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _failed(rank, stage, exc):
    global _pending
    value = dict(status='TOOL_OR_EVIDENCE_FAILURE', rank=rank, stage=stage,
        error=repr(exc), traceback=traceback.format_exc(), original_output_returned=True,
        memory_evidence=getattr(exc, 'evidence', None), unix_ns=time.time_ns())
    try:
        _write_json(_directory() / f'rank{rank}-FAILED-{stage}.json', value)
    except Exception:
        logging.getLogger(__name__).exception('C36 failed to save diagnostic failure; evidence unconfirmed')
    finally:
        _pending = None


def _failure_rows(examples, energies, maximum=8):
    """Bound saved replay even when eight distinct element failures exist."""
    rows = sorted({x['token'] for x in examples})[:maximum]
    for row in sorted(range(len(energies)),
                      key=lambda r: energies[r] if energies[r] == energies[r] else float('inf'),
                      reverse=True):
        if len(rows) >= maximum:
            break
        if row not in rows:
            rows.append(row)
    return rows


def indexer_chunk(*, owner, forward_batch, layer_id, source_topk, native_topk,
                  q, kv, weights, ks, ke, lengths, offsets, logits,
                  global_row_start, total_rows):
    """Called after native top-k and before releasing its full-M logits.

    Only the batch1/ks0/offset0 RAGGED case is selected. This is deliberate
    finite diagnostic scope, not a generic production selector integration.
    """
    global _attempted, _pending
    if not ENABLED or _attempted or layer_id != 10 or global_row_start != 0:
        return
    if total_rows < 8192 or q.shape[0] > MAX_ROWS or not 131072 <= kv[0].shape[0] <= MAX_KEYS:
        return
    if len(forward_batch.extend_seq_lens_cpu) != 1:
        return
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    if forward_batch.forward_mode != ForwardMode.EXTEND:
        return
    directory = _directory()
    if not (directory / 'ARMED').is_file():
        return
    import torch
    import numpy as np
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.environ import envs
    rank = get_parallel().dcp_group.rank_in_group
    _attempted = True
    started = time.monotonic()
    try:
        _write_json(directory / f'rank{rank}-CLAIMED.json', dict(rank=rank, pid=os.getpid(),
            layer=layer_id, global_row_start=0, chunk_rows=q.shape[0], total_rows=total_rows,
            keys=kv[0].shape[0], seq_lens=forward_batch.seq_lens_cpu.tolist(),
            extend_lens=list(forward_batch.extend_seq_lens_cpu), unix_ns=time.time_ns()))
        assert not torch.cuda.is_current_stream_capturing()
        assert not owner.dsa_enable_prefill_cp
        assert owner.num_init_tokens == owner.num_local_tokens == 0
        assert owner.index_topk == 2048
        assert envs.SGLANG_DSA_FUSE_TOPK.get() and envs.SGLANG_OPT_USE_TOPK_V2.get()
        assert not envs.SGLANG_DSA_TOPK_BROADCAST.get()
        assert get_parallel().dcp_group.world_size == 8
        assert offsets is not None
        m, k = q.shape[0], kv[0].shape[0]
        assert tuple(native_topk.shape) == (m, 2048)
        assert tuple(source_topk.shape) == (total_rows, 2048)
        assert tuple(logits.shape) == (m, k) and logits.dtype == torch.float32
        ks_cpu, ke_cpu, lengths_cpu, offsets_cpu = [x.cpu() for x in (ks, ke, lengths, offsets)]
        assert bool((ks_cpu == 0).all()) and bool((offsets_cpu == 0).all())
        assert torch.equal(ke_cpu - ks_cpu, lengths_cpu)
        assert bool((lengths_cpu >= 2048).all())
        from .c36_flashtopk_adapter import run_aligned
        candidate, selected_scores, info = run_aligned(q, kv[0], weights, ks, ke, kv[1])
        native_cpu, candidate_cpu = native_topk.cpu(), candidate.cpu()
        info_cpu = dict(pruned=info.pruned, estimate=info.estimate, health=info.health.cpu().tolist(),
            memory_preflight=getattr(info, 'c36_memory_preflight', None))
        record = dict(rank=rank, producer_layer=10, chunk_start=0, chunk_rows=m,
            total_rows=total_rows, keys=k, gate_scope='same native full-M logits, not recomputed sub-M',
            original_output_returned=True, info=info_cpu, raw=[])
        record['raw'].append(_save_tensors(torch, directory / f'rank{rank}-indexer-indices.pt',
            dict(native_indices=native_cpu, candidate_indices=candidate_cpu,
                 ks=ks_cpu, ke=ke_cpu, lengths=lengths_cpu, offsets=offsets_cpu)))
        old, new = native_cpu.numpy(), candidate_cpu.numpy()
        old_sort, new_sort = np.sort(old, axis=1), np.sort(new, axis=1)
        for name, arr, ordered in [('native', old, old_sort), ('candidate', new, new_sort)]:
            assert not ((arr < 0) | (arr >= ke_cpu.numpy()[:, None])).any(), (name, 'window')
            assert not (ordered[:, 1:] == ordered[:, :-1]).any(), (name, 'duplicate')
        differing = np.flatnonzero((old_sort != new_sort).any(axis=1)).tolist()
        del old_sort, new_sort
        fixed = list(range(max(0, m//2-8), min(m, m//2+8)))
        oracle_rows = sorted(set(differing + fixed))
        record.update(differing_set_rows=differing, oracle_rows=oracle_rows,
            same_set_rows=m-len(differing), all_rows_valid_unique=True)
        if len(oracle_rows) > MAX_ORACLE_ROWS:
            _write_json(directory / f'rank{rank}-indexer.json', dict(record,
                status='ORACLE_BUDGET_EXCEEDED_UNCONFIRMED', elapsed_s=time.monotonic()-started))
            raise RuntimeError('All differing rows exceed64-row oracle budget; none silently omitted')
        # Copies happen now while the original native logits are still alive.
        # Read one contiguous row at a time, avoiding a full-M score copy.
        score_cpu = torch.stack([logits[r].cpu() for r in oracle_rows])
        chosen_score_cpu = torch.stack([selected_scores[r].cpu() for r in oracle_rows])
        record['raw'].append(_save_tensors(torch, directory / f'rank{rank}-indexer-oracle.pt',
            dict(row_ids=torch.tensor(oracle_rows, dtype=torch.int64),
                 native_logits=score_cpu, candidate_selected_scores=chosen_score_cpu)))
        checks = []
        for i, row in enumerate(oracle_rows):
            lo, hi = int(ks_cpu[row]), int(ke_cpu[row])
            window = score_cpu[i, lo:hi].numpy()
            assert np.isfinite(window).all(), 'Native oracle nonfinite'
            kth = float(np.partition(window, len(window)-2048)[len(window)-2048])
            strict = np.flatnonzero(window > kth) + lo
            entry = dict(row=row, kth=kth)
            for name, arr in [('native', old), ('candidate', new)]:
                values = score_cpu[i].numpy()[arr[row]]
                entry[name] = dict(below_kth=int((values < kth).sum()),
                    missing_strict=int((~np.isin(strict, arr[row])).sum()))
            actual = chosen_score_cpu[i].numpy()
            expected = score_cpu[i].numpy()[new[row]]
            entry['selected_scores_exact_native'] = bool(np.array_equal(actual, expected))
            entry['selected_scores_finite'] = bool(np.isfinite(actual).all())
            entry['selected_score_nrmse'] = (float(np.sqrt(np.mean((actual.astype(np.float64)-expected)**2)) /
                max(float(np.sqrt(np.mean(expected.astype(np.float64)**2))), 1e-12))
                if entry['selected_scores_finite'] else None)
            checks.append(entry)
        record['checks'] = checks
        strict_ok = all(not c[a]['below_kth'] and not c[a]['missing_strict']
                        for c in checks for a in ('native', 'candidate'))
        # Same local score sanity gate as C33; exact equality is evidence only.
        scores_ok = all(c['selected_scores_finite'] and c['selected_score_nrmse'] <= .005 for c in checks)
        record.update(status='SELECTION_PASSED' if strict_ok and scores_ok else 'SELECTION_FAILED',
            all_differing_rows_have_native_oracle=True, elapsed_s=time.monotonic()-started)
        if not strict_ok or not scores_ok:
            record['failed_input_replay'] = _save_tensors(torch,
                directory / f'rank{rank}-indexer-failure-inputs.pt', dict(
                    q_u8=q.view(torch.uint8).cpu(), k_u8=kv[0].view(torch.uint8).cpu(),
                    weights=weights.cpu(), k_scales=kv[1].cpu(), ks=ks_cpu, ke=ke_cpu,
                    lengths=lengths_cpu, offsets=offsets_cpu))
        _write_json(directory / f'rank{rank}-indexer.json', record)
        if not strict_ok or not scores_ok or not info_cpu['pruned']:
            native_failed = any(c['native']['below_kth'] or c['native']['missing_strict'] for c in checks)
            status = ('BASELINE_ORACLE_FAILURE' if native_failed else 'SELECTION_FAILED'
                      if not strict_ok or not scores_ok else 'PRUNING_NOT_EXERCISED_UNCONFIRMED')
            _write_json(directory / f'rank{rank}-FINISHED.json', dict(rank=rank, status=status,
                consumers=[], original_output_returned=True, unix_ns=time.time_ns()))
            return
        _pending = dict(rank=rank, forward_batch=forward_batch, source_topk=source_topk,
            native_cpu=native_cpu, candidate_cpu=candidate_cpu, candidate=candidate,
            rows=m, keys=k, total_rows=total_rows, consumed=[], hard_passed=[])
        # No selector arena, score matrix or indexer operands survive this call.
    except Exception as exc:
        _failed(rank, 'indexer', exc)


def attention(*, backend, forward_batch, layer_id, source_topk, q_fp8, kv,
              indices, original_output, local_heads, sm_scale, identity_scale, vdim):
    """Run only after actual C22 produced its original persistent result.

    This function never returns a tensor to replace model output and never
    writes the original output/indices/Q/K/workspace. No extra collectives.
    """
    global _pending
    if not ENABLED or _pending is None or layer_id not in (10, 11):
        return
    state = _pending
    rank, m = state['rank'], state['rows']
    started = time.monotonic()
    directory = _directory()
    try:
        import torch
        from .c36_numerical_gate import compare, GATE
        from sglang.srt.environ import envs
        from .q8_fp16_head8_prefill_kernel import transposed_head8_kernel
        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import sparse_mla_q8kv8_prefill_fwd
        assert forward_batch is state['forward_batch'], 'Forward identity changed before shared consumer'
        assert source_topk is state['source_topk'], 'Original producer tensor identity changed'
        assert list(state['consumed']) == ([] if layer_id == 10 else [10]), 'Consumer ordering changed'
        assert local_heads == 8 and vdim == 512 and sm_scale == .0625
        assert q_fp8.shape == (state['total_rows'], 64, 576)
        assert kv.shape == (state['keys']+2048, 1, 576)
        assert indices.shape == (state['total_rows'], 2048)
        assert not torch.cuda.is_current_stream_capturing()
        assert envs.SGLANG_ENABLE_DSA_Q8_FP16_HEAD8_PREFILL.get()
        assert torch.equal(indices[:m].cpu(), state['native_cpu']), 'Attention index mapping differs from captured native'
        q_half, kv_half, workspace_output, lengths = backend._q8_fp16_workspace
        assert original_output.data_ptr() == workspace_output.data_ptr()
        assert bool((lengths[:m] == 2048).all())
        # Candidate has its own output. Never invoke maybe_fp16_prefill twice.
        candidate_output = torch.empty((m, 8, 512), dtype=torch.bfloat16, device=q_fp8.device)
        assert candidate_output.data_ptr() != original_output.data_ptr()
        transposed_head8_kernel[(m,)](q_half[:m], kv_half, state['candidate'], lengths[:m],
            candidate_output, sm_scale, 2048, H=8, BLOCK_H=8, D_QK=576, D_V=512,
            BLOCK_N=64, IDX64=False, num_warps=4, num_stages=1)
        # Native Q8 is the original C11/C22 reference; default fresh buffers
        # avoid the backend's persistent native output workspace as well.
        reference, max_logits, lse = sparse_mla_q8kv8_prefill_fwd(
            q=q_fp8[:m], kv=kv, indices=indices[:m].unsqueeze(1),
            sm_scale=sm_scale, q_scale=identity_scale, kv_scale=identity_scale,
            d_v=512, attn_sink=None, topk_length=None)
        assert reference.data_ptr() not in (original_output.data_ptr(), candidate_output.data_ptr())
        cpu = dict(candidate=candidate_output.cpu(), current_c22=original_output[:m].cpu(),
                   native_reference=reference[:, :8].contiguous().cpu())
        del reference, max_logits, lse, candidate_output
        # Save before parsing/comparison; parser fixes never require re-inference.
        raw = _save_tensors(torch, directory / f'rank{rank}-layer{layer_id}-outputs.pt', cpu)
        hard = compare(torch, cpu['candidate'], cpu['native_reference'])
        incremental = compare(torch, cpu['candidate'], cpu['current_c22'])
        base_attribution = compare(torch, cpu['current_c22'], cpu['native_reference'])
        result = dict(status='NUMERICAL_PASSED' if hard['passed'] else 'NUMERICAL_FAILED',
            rank=rank, layer=layer_id, producer_layer=10, cohort=dict(start=0, rows=m, heads=8, vdim=512),
            gate=GATE, hard_candidate_vs_original_native=hard,
            incremental_candidate_vs_current_c22=incremental,
            current_c22_vs_native_attribution_only=base_attribution,
            original_output_returned=True, no_extra_collectives=True,
            raw=raw, elapsed_s=time.monotonic()-started)
        _write_json(directory / f'rank{rank}-layer{layer_id}-gate.json', result)
        if not hard['passed']:
            # At most8 failing query rows and their actually selected keys;
            # never dump the whole physical pool or all model-layer tensors.
            # NRMSE-only failures may have no per-element failure_examples.
            # Fill the bounded replay rows from saved CPU per-row error energy.
            energies = []
            for lo in range(0, m, 128):
                diff = cpu['candidate'][lo:lo+128].float() - cpu['native_reference'][lo:lo+128].float()
                row_energy = diff.double().square().sum(dim=(1, 2))
                energies.extend(float(v) for v in row_energy)
            bad_rows = _failure_rows(hard['failure_examples'], energies)
            row_ids = torch.tensor(bad_rows, device=q_fp8.device, dtype=torch.int64)
            old_i = indices[:m].index_select(0, row_ids)
            new_i = state['candidate'].index_select(0, row_ids)
            key_ids = torch.unique(torch.cat((old_i.reshape(-1), new_i.reshape(-1))))
            key_ids = key_ids[key_ids >= 0].to(torch.int64)
            replay = dict(query_rows=row_ids.cpu(), q_u8=q_fp8.view(torch.uint8).index_select(0, row_ids).cpu(),
                key_rows=key_ids.cpu(), kv_u8=kv.view(torch.uint8).view(-1,576).index_select(0,key_ids).cpu(),
                original_indices=old_i.cpu(), candidate_indices=new_i.cpu(),
                original_kv_shape=torch.tensor(list(kv.shape)),
                identity_scale=identity_scale.cpu(),
                candidate_output=cpu['candidate'][bad_rows], current_c22_output=cpu['current_c22'][bad_rows],
                native_output=cpu['native_reference'][bad_rows])
            if sum(t.numel()*t.element_size() for t in replay.values()) > MAX_FAILURE_BYTES:
                raise MemoryError('Bounded failure replay payload exceeds budget')
            result['failure_replay'] = _save_tensors(torch,
                directory / f'rank{rank}-layer{layer_id}-failure-replay.pt', replay)
            result['failure_replay_scope'] = 'First<=8 failing query rows; selected key bytes at original absolute positions, original FP8 dtype; other keys/pad reconstruct as zero. Not every failed coordinate.'
        result['elapsed_s'] = time.monotonic()-started
        _write_json(directory / f'rank{rank}-layer{layer_id}.json', result)
        state['consumed'].append(layer_id)
        state['hard_passed'].append(hard['passed'])
        if layer_id == 11:
            _write_json(directory / f'rank{rank}-FINISHED.json', dict(rank=rank,
                status='NUMERICAL_PASSED' if all(state['hard_passed']) else 'NUMERICAL_FAILED',
                consumers=state['consumed'], original_output_returned=True,
                raw_tensor_bytes=_written_bytes, unix_ns=time.time_ns()))
            _pending = None
    except Exception as exc:
        _failed(rank, f'attention{layer_id}', exc)
