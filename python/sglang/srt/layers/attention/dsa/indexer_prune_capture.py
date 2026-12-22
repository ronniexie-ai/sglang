"""One explicitly armed real Indexer chunk, <=96 MiB pinned D2H, diagnostic only.

All copies are queued on the original producer stream before native logits
mask/topk/reuse. No GPU allocation/clone/gather. The background writer owns
only CPU tensors, scalar metadata and completion/timing event handles.
"""
import json
import logging
import os
from pathlib import Path
import threading
import time

import torch

from .indexer_prune_capture_plan import long_window_plan

logger = logging.getLogger(__name__)
PRUNE_CAPTURE_ENABLED = (os.environ.get("SGLANG_INDEXER_PRUNE_CAPTURE", "0") == "1"
                         and os.environ.get("SGLANG_INDEXER_PRUNE_DIAGNOSTIC", "0") == "1")
_ATTEMPTED = False
MAX_BYTES = 96 * 1024 * 1024


def _cpu_int_list(value):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("Refuse hidden D2H of metadata")
        return [int(x) for x in value.tolist()]
    return [int(x) for x in value]


def _finish(directory, record):
    final = directory / "FINISHED.json"
    if final.exists():
        return
    temporary = directory / ("FINISHED." + str(os.getpid()) + ".tmp")
    with temporary.open("x") as output:
        json.dump(record, output, indent=2)
    os.replace(temporary, final)


def _failure(directory, stage, exc):
    try:
        record = dict(status="CAPTURE_FAILED", stage=stage, error=repr(exc), host_finished_unix_ns=time.time_ns())
        with (directory / "FAILED.json").open("x") as output:
            json.dump(record, output)
        _finish(directory, record)
    except OSError:
        logger.exception("Could not preserve capture failure record")


@torch.no_grad()
def maybe_capture_indexer_pruning(*, rank, layer_id, q_fp8, weights, kv_fp8,
                                 logits, ks, ke, lengths, row_to_batch,
                                 indexer_seq_lens_cpu, extend_seq_lens_cpu,
                                 capture_contract_supported, global_row_start,
                                 global_topk_offsets, req_pool_indices,
                                 num_init_tokens, num_local_tokens, index_topk):
    global _ATTEMPTED
    if not PRUNE_CAPTURE_ENABLED or _ATTEMPTED or rank != 0 or not capture_contract_supported:
        return
    requested_layer = os.environ.get("SGLANG_INDEXER_PRUNE_CAPTURE_LAYER", "10")
    if not requested_layer.isdecimal() or int(requested_layer) != int(layer_id):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    k_fp8, k_scale = kv_fp8
    rows, heads, dim = q_fp8.shape
    keys = k_fp8.shape[0]
    if (heads, dim) != (32, 128) or rows < 16 or keys < 131072:
        return
    if q_fp8.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) or k_fp8.dtype != q_fp8.dtype:
        return
    if weights.dtype != torch.float32 or k_scale.dtype != torch.float32:
        return
    if weights.shape != (rows, 32) or k_fp8.shape != (keys, 128) or k_scale.shape != (keys,):
        return
    if logits.shape != (rows, keys) or logits.dtype != torch.float32 or logits.stride(1) != 1:
        return
    if any(t.ndim != 1 or t.shape[0] != rows for t in (ks, ke, lengths, row_to_batch)):
        return
    seq_lens = _cpu_int_list(indexer_seq_lens_cpu)
    extend_lens = _cpu_int_list(extend_seq_lens_cpu)
    selection = long_window_plan(rows, keys, global_row_start, seq_lens, extend_lens)
    if selection is None:
        return
    sources = dict(q_u8=q_fp8.view(torch.uint8), weights=weights,
                   k_u8=k_fp8.view(torch.uint8), k_scales=k_scale,
                   ks=ks, ke=ke, lengths=lengths, row_to_batch=row_to_batch,
                   req_pool_indices=req_pool_indices)
    if global_topk_offsets is not None:
        sources["global_topk_offsets"] = global_topk_offsets
    # Noncontiguous cross-device copies can create hidden GPU temporaries.
    # Decline such a geometry instead; raw native logits are copied row-wise.
    if any(not tensor.is_contiguous() or tensor.device != q_fp8.device for tensor in sources.values()):
        return
    payload_bytes = sum(t.numel() * t.element_size() for t in sources.values()) + 16 * keys * 4
    if payload_bytes > MAX_BYTES:
        return
    directory = Path(os.environ.get("SGLANG_INDEXER_PRUNE_CAPTURE_DIR", ""))
    if not directory.is_absolute() or not str(directory).startswith("/workspace/tuning/results/"):
        return
    armed, claimed = directory / "ARMED", directory / "CLAIMED.json"
    if not armed.is_file() or claimed.exists():
        return
    _ATTEMPTED = True
    started = time.monotonic()
    try:
        with claimed.open("x") as output:
            json.dump(dict(pid=os.getpid(), rank=rank, layer_id=int(layer_id), host_claim_unix_ns=time.time_ns()), output)
        armed.unlink()
        metadata = dict(status="CAPTURE_PLANNED", rank=rank, layer_id=int(layer_id),
            source="real CUDA Indexer._get_topk_ragged; final native DeepGEMM operands",
            chunk_global_row_start=int(global_row_start), chunk_rows=rows, concat_key_count=keys,
            indexer_seq_lens_cpu=seq_lens, extend_seq_lens_cpu=extend_lens,
            selection=selection, q_dtype=str(q_fp8.dtype), k_dtype=str(k_fp8.dtype),
            score_stage="pre-init/local-mask native logits; invalid windows undefined and masked on CPU after copy",
            weights_semantics="Final folded query-scale/softmax/head-normalization weights, exactly passed to DeepGEMM",
            num_init_tokens=int(num_init_tokens), num_local_tokens=int(num_local_tokens), index_topk=int(index_topk),
            payload_tensor_bytes=payload_bytes, max_payload_bytes=MAX_BYTES,
            capture_min_concat_keys=131072, minimum_effective_window=65536,
            host_claim_unix_ns=time.time_ns(),
            capture_marker=f"C32_INDEXER_CAPTURE_LAYER{layer_id}_Q{global_row_start}_M{rows}_K{keys}",
            source_layout={name: dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype)) for name, t in sources.items()},
            native_logits_source_stride=list(logits.stride()),
            mapping_scope="Full chunk rows map via row_to_batch; K columns are implicit range(K) partitioned by CPU seq lengths; original ks/ke/lengths/topk offsets retained",
            diagnostic_only=True, output_semantics_changed=False)
        (directory / "PLAN.json").write_text(json.dumps(metadata, indent=2) + "\n")
        host = {name: torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True) for name, t in sources.items()}
        host["native_logits_16"] = torch.empty((16, keys), dtype=torch.float32, device="cpu", pin_memory=True)
        copy_start = torch.cuda.Event(enable_timing=True)
        copied = torch.cuda.Event(enable_timing=True)
        producer = torch.cuda.current_stream(q_fp8.device)
        first = selection["chunk_local_first"]
        with torch.profiler.record_function(metadata["capture_marker"]):
            copy_start.record(producer)
            for name, tensor in sources.items():
                host[name].copy_(tensor, non_blocking=True)
            # Each one-dimensional row is contiguous even when DeepGEMM pads
            # the 2D row stride. This enqueues 16 direct DMA copies, no gather.
            for index in range(16):
                host["native_logits_16"][index].copy_(logits[first + index], non_blocking=True)
            copied.record(producer)
        metadata["enqueue_cpu_s"] = time.monotonic() - started
        del sources

        def write_after_copy():
            # Only CPU payload/metadata/scalars and two event handles captured.
            try:
                copied.synchronize()
                metadata["d2h_producer_gpu_ms"] = copy_start.elapsed_time(copied)
                selected_ks = _cpu_int_list(host["ks"][first:first + 16])
                selected_ke = _cpu_int_list(host["ke"][first:first + 16])
                selected_batch = _cpu_int_list(host["row_to_batch"][first:first + 16])
                windows = [end - begin for begin, end in zip(selected_ks, selected_ke)]
                valid = (selected_ks == selection["predicted_ks"] and selected_ke == selection["predicted_ke"]
                         and selected_batch == selection["predicted_row_to_batch"] and min(windows) >= 65536)
                metadata["actual_selected_window_lengths"] = windows
                metadata["cpu_prediction_matches_actual_gpu_windows"] = valid
                # All GPU work is complete. Mask undefined native scores on
                # CPU; keep raw Q/K/W/scales and full row metadata unmodified.
                for index, (begin, end) in enumerate(zip(selected_ks, selected_ke)):
                    host["native_logits_16"][index, :max(0, begin)].fill_(float("nan"))
                    host["native_logits_16"][index, min(keys, end):].fill_(float("nan"))
                save_started = time.monotonic()
                torch.save(host, directory / "sample.pt")
                metadata["save_cpu_s"] = time.monotonic() - save_started
                metadata["total_wall_s"] = time.monotonic() - started
                metadata["host_finished_unix_ns"] = time.time_ns()
                metadata["status"] = "CAPTURE_COMPLETE" if valid else "INVALID_WINDOW_EVIDENCE"
                name = "CAPTURE_COMPLETE.json" if valid else "INVALID_WINDOW_EVIDENCE.json"
                (directory / name).write_text(json.dumps(metadata, indent=2) + "\n")
                _finish(directory, {key: metadata[key] for key in (
                    "status", "capture_marker", "host_claim_unix_ns", "host_finished_unix_ns", "layer_id",
                    "chunk_global_row_start", "chunk_rows", "concat_key_count", "indexer_seq_lens_cpu",
                    "extend_seq_lens_cpu", "actual_selected_window_lengths", "payload_tensor_bytes")})
            except Exception as exc:
                _failure(directory, "background_copy_or_save", exc)
                logger.exception("Full Indexer diagnostic capture failed")

        threading.Thread(target=write_after_copy, name="indexer-fullchunk-capture-writer", daemon=True).start()
    except Exception as exc:
        _failure(directory, "enqueue", exc)
        logger.exception("Full Indexer diagnostic enqueue failed")
