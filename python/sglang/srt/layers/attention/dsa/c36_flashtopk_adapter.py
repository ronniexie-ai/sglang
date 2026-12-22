"""Bounded C36 diagnostic adapter; default off, no numeric imports until armed.

Return CUDA tensors and device Info only. Never replace production indices or
read health/numerical tensors on CPU here. The shadow hook owns interpretation.
"""
import os
from pathlib import Path

MAX_ROWS = 8192
MAX_KEYS = 300000
MIN_KEYS = 131072
MAX_WORKSPACE_BYTES = 5 * 1024**3 // 4
CACHE_DIR = "/root/.cache/sglang/c36_flashtopk_aligned_ae76889b"


def _segment_evidence(segments, device_index):
    """Only whole inactive DEFAULT-pool segments count as reclaimable evidence."""
    rows = []
    reclaimable = 0
    unknown = 0
    for segment in segments:
        if segment.get("device") != device_index:
            continue
        pool = segment.get("segment_pool_id")
        active = segment.get("active_size")
        total = segment.get("total_size")
        if not isinstance(pool, (tuple, list)) or len(pool) != 2 or active is None or total is None:
            unknown += 1
            continue
        eligible = tuple(pool) == (0, 0) and active == 0
        if eligible:
            reclaimable += total
        rows.append(dict(pool=list(pool), active_bytes=active, total_bytes=total,
                         fully_reclaimable_default_pool=eligible))
    return dict(default_pool_fully_inactive_bytes=reclaimable,
                segments=rows, unknown_segment_count=unknown)


def run_aligned(q, kv, weights, ks, ke, scales, *, out=None):
    """Return (absolute_concat_indices, corresponding_scores, device_Info).

    All returned tensors are owned references. No persistent Selector/arena is
    cached: once run is enqueued, normal same-stream allocator lifetime handles
    its temporaries. Selected score view retains only its score allocation.
    Caller must finish reading scores/Info before dropping them, then retain
    only indices until the matching attention consumers have completed.
    """
    if os.environ.get("SGLANG_C36_PREFILL_SHADOW", "0") != "1":
        raise RuntimeError("C36 adapter disabled; diagnostic hook must not invoke it")
    directory = os.environ.get("SGLANG_C36_SHADOW_DIR")
    if not directory or not (Path(directory) / "ARMED").is_file():
        raise RuntimeError("C36 adapter requires existing shared ARMED marker")
    if os.environ.get("CUTE_DSL_CACHE_DIR") != CACHE_DIR:
        raise RuntimeError("C36 requires isolated CuTe cache set before service imports")
    if any(name.startswith("FLASHTOPK_") for name in os.environ):
        raise RuntimeError("C36 does not permit unrecorded upstream environment overrides")

    import torch
    from . import c36_flashtopk as vendor

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("C36 is plain EXTEND diagnostic only; CUDA graph execution unsupported")
    m, k = q.shape[0], kv.shape[0]
    if not (0 < m <= MAX_ROWS and MIN_KEYS <= k <= MAX_KEYS):
        raise ValueError(f"C36 input outside frozen shape scope: M={m}, K={k}")
    if tuple(q.shape) != (m, 32, 128) or tuple(kv.shape) != (k, 128):
        raise ValueError("C36 only covers captured FP8 32-head/128-dimension indexer ABI")
    if q.dtype != torch.float8_e4m3fn or kv.dtype != q.dtype:
        raise TypeError("C36 requires unchanged FP8 E4M3FN operands")
    if q.device.type != "cuda" or any(x.device != q.device for x in (kv, weights, ks, ke, scales)):
        raise ValueError("C36 operands must share one CUDA device/producer stream")
    if tuple(weights.shape) != (m, 32) or weights.dtype != torch.float32:
        raise ValueError("C36 requires final folded FP32 native weights")
    if tuple(scales.shape) != (k,) or scales.dtype != torch.float32:
        raise ValueError("C36 requires actual per-key FP32 native scales")
    if any(tuple(x.shape) != (m,) or x.dtype != torch.int32 for x in (ks, ke)):
        raise ValueError("C36 requires unchanged int32 full-chunk windows")
    if out is not None and (tuple(out.shape) != (m, 2048) or out.dtype != torch.int32 or out.device != q.device):
        raise ValueError("C36 optional output must be matching int32 CUDA [M,2048]")
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        raise RuntimeError("C36 aligned scorer evidence is SM90 only")
    workspace = vendor.workspace_bytes(m, k, topk=2048, chunk_size=m)
    if workspace > MAX_WORKSPACE_BYTES:
        raise MemoryError(f"C36 workspace estimate {workspace} exceeds frozen bound")
    # Conservative bound for same-stream per-call planner, possible contiguous
    # copies and output. Never shrink actual native M/K to fit this diagnostic.
    input_copy_bound = sum(x.numel() * x.element_size() for x in (q, kv, weights, ks, ke, scales))
    reserve = workspace + m * 2048 * 4 + input_copy_bound + 384 * 1024**2
    free_bytes, total_bytes = torch.cuda.mem_get_info(q.device)
    stats = torch.cuda.memory_stats(q.device)
    keys = ("allocated_bytes.all.current", "reserved_bytes.all.current", "active_bytes.all.current",
            "inactive_split_bytes.all.current", "num_alloc_retries", "num_ooms")
    evidence = dict(cuda_free_bytes=free_bytes, cuda_total_bytes=total_bytes,
        workspace_estimate_bytes=workspace, additional_reserve_estimate_bytes=reserve,
        allocator_stats={key: stats.get(key) for key in keys},
        scope="Advisory allocator evidence, never reject using cudaFree alone; one natural allocation attempt, no retry/empty_cache")
    try:
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
        evidence.update(_segment_evidence(snapshot, q.device.index))
        evidence["free_plus_reclaimable_default_bytes"] = free_bytes + evidence["default_pool_fully_inactive_bytes"]
        del snapshot
    except Exception as snapshot_error:
        # Observability failure is not an allocation failure. Retain it and use
        # the actual bounded allocator result instead of inventing free space.
        evidence["snapshot_unavailable"] = repr(snapshot_error)
    try:
        selector = vendor.Selector(topk=2048, dtype=q.dtype, device=q.device,
                                   pruning="adaptive", chunk_size=m)
        selector.plan(m, k, warmup=False)
        indices = selector.run(q, kv, weights, ks, ke, scales, out=out)
        # num_q==chunk_size guarantees these are full-M FINAL post-recovery scores.
        scores = selector._scores[:m]
    except torch.cuda.OutOfMemoryError as error:
        after = torch.cuda.memory_stats(q.device)
        evidence["allocation_result"] = "actual_cuda_out_of_memory_no_retry"
        evidence["after_allocator_stats"] = {key: after.get(key) for key in keys}
        error.evidence = evidence
        raise
    evidence["allocation_result"] = "bounded_single_attempt_succeeded"
    selector.last_info.c36_memory_preflight = evidence
    return indices, scores, selector.last_info
