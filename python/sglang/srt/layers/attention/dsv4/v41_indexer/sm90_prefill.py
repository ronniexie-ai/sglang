"""The SM90 prefill indexer behind ``dsv41_sm90_on("indexer")``: each request's
visible index K is unpacked once to E4M3 and scored with FP8 tensor-core dots,
then selected with the deterministic-tie top-k v2 and a fused finish.

Scores match the torch BF16 path only within tolerance: the head sum runs in
FP32 here, in BF16 there."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
    finalize_prefill_topk,
    fp8_index_logits_prefill,
    keys_major_min_scores,
    quantize_bf16_index_queries_fp8,
    unpack_fp4_index_keys_to_fp8,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

from .types import PrefillInputs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

# Arbitrary cap on one fp32 [rows, width] score chunk.
_SCORE_BUDGET_BYTES = 1 << 30
# Fixed reserve (prefix_buf + allocator segment rounding) for W19 2*lc cap.
_W19_FIXED_AUX_RESERVE_BYTES = 2 << 20  # 2 MiB
# The top-k v2 limit.
_MAX_TOPK = 2048

_W19_K128_ENABLED_FN: Optional[Callable[..., bool]] = None
_W22_BLOCKMAX_HOOKS: Any = None


def _set_w19_k128_budget_enabled(fn_or_flag: Any) -> None:
    global _W19_K128_ENABLED_FN
    if callable(fn_or_flag):
        _W19_K128_ENABLED_FN = fn_or_flag
    elif fn_or_flag:
        mod = sys.modules.get("sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128")
        fn = getattr(mod, "w19_p_indexer_k128_enabled", None)
        _W19_K128_ENABLED_FN = fn if callable(fn) else None
    else:
        _W19_K128_ENABLED_FN = None


def _set_w22_blockmax_hooks(hooks: Any) -> None:
    global _W22_BLOCKMAX_HOOKS
    _W22_BLOCKMAX_HOOKS = hooks


_w19_idx_mod = sys.modules.get(
    "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128"
)
_w19_idx_installed_fn = getattr(
    _w19_idx_mod, "w19_p_indexer_k128_hooks_installed", None
)
_w19_idx_enabled_fn = getattr(_w19_idx_mod, "w19_p_indexer_k128_enabled", None)
if (
    callable(_w19_idx_installed_fn)
    and callable(_w19_idx_enabled_fn)
    and _w19_idx_installed_fn()
):
    _set_w19_k128_budget_enabled(_w19_idx_enabled_fn)

_w22_bm_mod = sys.modules.get(
    "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_blockmax_topk"
)
_w22_bm_installed_fn = getattr(
    _w22_bm_mod, "w22_p_blockmax_topk_hooks_installed", None
)
_w22_bm_hooks_fn = getattr(_w22_bm_mod, "get_w22_p_blockmax_topk_hooks", None)
if (
    callable(_w22_bm_installed_fn)
    and callable(_w22_bm_hooks_fn)
    and _w22_bm_installed_fn()
):
    _set_w22_blockmax_hooks(_w22_bm_hooks_fn())
# Forward-scoped cache slots stored in inputs.index_plans (negative int keys
# cannot collide with positive compress_ratio entries in scoring.py).
_UNPACKED_K_CACHE_KEY = -101
_COMPRESS_LENS_CACHE_KEY = -102
_ZERO_OFFSETS_CACHE_KEY = -103
_UNPACKED_K_BYTES_KEY = -104
# Hard byte cap on cached unpacked FP8 index-K tensors per shared KV table:
# covers S1 4K (~0.5 MiB), S5 1M (~128 MiB), and up to 16x128K S4H batches
# while preventing multi-GB HBM spikes on 128-request prefix-hit bursts.
_UNPACKED_K_CACHE_MAX_BYTES = 256 << 20
# Work cap for the linear-scan Triton _drop_non_candidates kernel (each CTA
# scans num_cand entries): guarantees zero O(rows * num_blocks * num_cand)
# regression on medium/long prefill chunks while covering S1 4K TAIL (16x128x128).
_DROP_TRITON_MAX_CTAS = 16384
_DROP_TRITON_MAX_WORK = 4_194_304
_DROP_TRITON_FAILED = False

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _scoped_cuda_device(device: torch.device) -> Iterator[None]:
    """Bind CUDA current device to ``device`` before capture/prewarm checks."""
    if getattr(device, "type", None) == "cuda":
        cuda_device_ctx = getattr(torch.cuda, "device", None)
        if callable(cuda_device_ctx):
            dev_idx = (
                int(device.index)
                if device.index is not None
                else int(torch.cuda.current_device())
            )
            with cuda_device_ctx(dev_idx):
                yield
            return
    yield


def _w19_oom_error_types() -> tuple[type[BaseException], ...]:
    """Available PyTorch OOM exception classes for exact-score chunk shrink."""
    out: list[type[BaseException]] = []
    oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom, type) and issubclass(oom, BaseException):
        out.append(oom)
    cuda_mod = getattr(torch, "cuda", None)
    cuda_oom = getattr(cuda_mod, "OutOfMemoryError", None)
    if (
        isinstance(cuda_oom, type)
        and issubclass(cuda_oom, BaseException)
        and cuda_oom not in out
    ):
        out.append(cuda_oom)
    return tuple(out)


def normalize_prefill_window_bounds(
    lens: torch.Tensor,
    max_len: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Normalize per-row visibility windows ``[ks, ke)`` against ``[0, max_len]``.

    Returns ``(eff_starts, eff_lens, eff_ends)`` where:
      - Prefix mode (``row_starts is None``, ``ks == 0``): ``eff_starts is None``
        and ``eff_lens == eff_ends == clamp(lens, 0, max_len)``.
      - Shifted mode (``row_starts is not None``): ``eff_starts = clamp(ks, 0, cap)``,
        ``eff_lens = clamp(clamp(ke, 0, cap) - eff_starts, min=0)``, and
        ``eff_ends = eff_starts + eff_lens`` (reversed / empty / negative /
        past-end windows collapse to ``eff_lens == 0`` and never read past
        ``max_len``).
    """
    cap = max(int(max_len), 0)
    clamped_ends = lens.clamp(0, cap)
    if row_starts is None:
        return None, clamped_ends, clamped_ends
    ks = row_starts.to(dtype=lens.dtype).clamp(0, cap)
    eff_lens = (clamped_ends - ks).clamp(min=0)
    eff_ends = ks + eff_lens
    return ks, eff_lens, eff_ends


def _sm90_indexer_slim_enabled() -> bool:
    return os.getenv("SGLANG_OPT_DSV4_SM90_INDEXER_SLIM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _w72_s1_host_break_slim_enabled() -> bool:
    return os.getenv("SGLANG_OPT_W72_S1_HOST_BREAK_SLIM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _can_skip_prefill_reset_outputs(
    inputs: PrefillInputs, num_rows: int, ratio: int
) -> bool:
    """True iff finalize_prefill_topk will overwrite every row & column of
    out_raw_indices (and out_page_indices when present), making reset_outputs()
    provably redundant. Falls back (returns False) on SUB8/short/padded shapes."""
    if not _w72_s1_host_break_slim_enabled() or num_rows <= 0:
        return False
    if len(inputs.rows_per_request) != len(inputs.seq_lens_cpu):
        return False
    topk = inputs.indexer.index_topk
    raw = inputs.out_raw_indices
    if raw is None or raw.ndim != 2 or raw.shape[0] != num_rows or raw.shape[1] != topk:
        return False
    page = inputs.out_page_indices
    if page is not None and (page.ndim != 2 or page.shape != raw.shape):
        return False
    for num_req_rows, seq_len in zip(inputs.rows_per_request, inputs.seq_lens_cpu):
        if num_req_rows < 0:
            return False
        if num_req_rows == 0:
            continue
        if int(seq_len) // ratio < topk:
            return False
    return True


def _tensor_storage_nbytes(t: Any) -> int:
    """Best-effort backing storage size in bytes (survives tensor slicing)."""
    if t is None:
        return 0
    try:
        us = getattr(t, "untyped_storage", None)
        if callable(us):
            st = us()
            nb = getattr(st, "nbytes", None)
            if callable(nb):
                return max(0, int(nb()))
    except Exception:
        pass
    try:
        return max(0, int(t.numel()) * int(t.element_size()))
    except Exception:
        return 0


def _w22_retained_zero_offsets_bytes(inputs: PrefillInputs, ratio: int) -> int:
    """Exact upper bound (bytes) on ``_ZERO_OFFSETS_CACHE_KEY`` backing storage
    retained in ``inputs.index_plans`` across all requests and phases of a batch.

    ``_zero_offsets`` drops any existing cached entry before allocating a larger
    or different-key replacement, so cached backing bytes never exceed
    ``max(existing_bytes, 4 * max_active_request_rows)``.
    """
    plans = getattr(inputs, "index_plans", None)
    if plans is None:
        return 0
    existing = 0
    cache = plans.get(_ZERO_OFFSETS_CACHE_KEY)
    if isinstance(cache, tuple) and len(cache) >= 2:
        existing = _tensor_storage_nbytes(cache[1])
    if not _sm90_indexer_slim_enabled():
        return existing
    rows_per_req = getattr(inputs, "rows_per_request", None) or ()
    seq_lens = getattr(inputs, "seq_lens_cpu", None) or ()
    max_req_rows = 0
    if len(rows_per_req) == len(seq_lens) and ratio > 0:
        for nr, sl in zip(rows_per_req, seq_lens):
            if nr > 0 and (int(sl) // ratio) > 0 and int(nr) > max_req_rows:
                max_req_rows = int(nr)
    else:
        max_req_rows = max((int(nr) for nr in rows_per_req if nr > 0), default=0)
    return max(existing, 4 * max_req_rows)


def _zero_offsets(inputs: PrefillInputs, lens: torch.Tensor) -> torch.Tensor:
    if not _sm90_indexer_slim_enabled() or inputs.index_plans is None:
        return torch.zeros_like(lens)
    with _scoped_cuda_device(lens.device):
        if lens.is_cuda and torch.cuda.is_current_stream_capturing():
            return torch.zeros_like(lens)
        cache = inputs.index_plans.get(_ZERO_OFFSETS_CACHE_KEY)
        key = (lens.device, lens.dtype)
        if cache is None or cache[0] != key or cache[1].shape[0] < lens.shape[0]:
            # Release any prior cached backing before allocating a replacement so
            # old and new zero-offset buffers never coexist at peak.
            cache = None
            inputs.index_plans.pop(_ZERO_OFFSETS_CACHE_KEY, None)
            buf = torch.zeros((lens.shape[0],), dtype=lens.dtype, device=lens.device)
            inputs.index_plans[_ZERO_OFFSETS_CACHE_KEY] = (key, buf)
        else:
            buf = cache[1]
        return buf[: lens.shape[0]]


@functools.cache
def _get_drop_non_candidates_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _drop_non_candidates_kernel(
        scores_ptr,
        blocks_ptr,
        stride_score_row,
        stride_block_row,
        width,
        num_cand,
        block_size,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        b_row = blocks_ptr + row * stride_block_row
        kept = tl.zeros((), dtype=tl.int32)
        for n_start in range(0, num_cand, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            cand = tl.load(b_row + offs_n, mask=offs_n < num_cand, other=-1)
            kept = tl.maximum(kept, tl.max((cand == blk).to(tl.int32), axis=0))
        if kept == 0:
            col_start = blk * block_size
            col_end = tl.minimum(col_start + block_size, width)
            s_row = scores_ptr + row * stride_score_row
            neg_inf = tl.full((BLOCK_C,), float("-inf"), scores_ptr.dtype.element_ty)
            for c_start in range(col_start, col_end, BLOCK_C):
                offs_c = c_start + tl.arange(0, BLOCK_C)
                tl.store(
                    s_row + offs_c,
                    neg_inf,
                    mask=offs_c < col_end,
                )

    return _drop_non_candidates_kernel


class Sm90PrefillRequest(msgspec.Struct, frozen=True):
    lc: int  # compressed positions visible at the request's newest row
    k: int
    slots: torch.Tensor  # [lc] int64 index-K pool slot of each position


class Sm90PrefillChunk(msgspec.Struct, frozen=True):
    rows: slice  # into the inputs' query rows
    lens: torch.Tensor  # [rows] int32 compressed positions each row sees
    # [rows, lc] fp32 or bf16, -inf past each row's length; row stride aligned for top-k.
    scores: torch.Tensor
    lens_validated: bool = False  # True iff lens is already clamped to [0, lc]
    # Optional [rows, ceil(lc / 64)] per-block max (PropagateNan.ALL) emitted by W22 #70.
    block_max: Optional[torch.Tensor] = None
    # True iff chunk rows_per_chunk / score slab used W22 #70 budget (preserved through fallback).
    used_w22_budget: bool = False


def sm90_prefill_supported(inputs: PrefillInputs) -> bool:
    """The per-request host lengths the FP8 path walks without a device read,
    and a k within top-k v2's limit."""
    return (
        inputs.seq_lens_cpu is not None
        and inputs.rows_per_request is not None
        and inputs.indexer.index_topk <= _MAX_TOPK
    )


def sm90_prefill_requests(
    *,
    inputs: PrefillInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    allow_w19_k128: bool = False,
    allow_w22_blockmax_publish: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    enforce_w22_batch_budget: bool = False,
) -> Iterator[tuple[Sm90PrefillRequest, Iterator[Sm90PrefillChunk]]]:
    """Requests with no query row or nothing visible yet are skipped; resets
    the selection buffers first."""
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    # Padding past the last request's rows is not a query row.
    num_rows = sum(inputs.rows_per_request)
    if not _can_skip_prefill_reset_outputs(inputs, num_rows, ratio):
        inputs.reset_outputs()
    if num_rows == 0:
        return
    pos = inputs.positions[:num_rows]
    q = indexer.queries(inputs.q_lora[:num_rows], inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x[:num_rows])
    # Defensive double-guard: W19 K=128 & 2*lc budget are strictly scoped to
    # HEAD 3L Sm90FullTopKIndexer on an authorized/warmed CUDA device.
    w19_enabled_fn = _W19_K128_ENABLED_FN
    use_w19_k128 = (
        allow_w19_k128
        and w19_enabled_fn is not None
        and q.is_cuda
        and not getattr(indexer, "is_candidate_source", False)
        and not getattr(indexer, "uses_candidates", False)
        and bool(w19_enabled_fn(q.device))
    )
    slim = _sm90_indexer_slim_enabled()
    w72_slim = _w72_s1_host_break_slim_enabled()
    with _scoped_cuda_device(pos.device):
        capturing = pos.is_cuda and torch.cuda.is_current_stream_capturing()
    plans = inputs.index_plans if (slim and not capturing) else None
    compress_lens_i64 = None
    # A compressed position is visible once the query has passed its last token.
    if plans is not None:
        lens_key = (pos.data_ptr(), num_rows, ratio, getattr(pos, "_version", 0))
        cached_lens = plans.get(_COMPRESS_LENS_CACHE_KEY)
        if cached_lens is not None and cached_lens[0] == lens_key:
            compress_lens = cached_lens[2]
            if w72_slim:
                if len(cached_lens) >= 4 and cached_lens[3] is not None:
                    compress_lens_i64 = cached_lens[3]
                else:
                    compress_lens_i64 = compress_lens.to(torch.int64)
                    plans[_COMPRESS_LENS_CACHE_KEY] = (
                        lens_key,
                        pos,
                        compress_lens,
                        compress_lens_i64,
                    )
        else:
            cached_lens = None
            plans.pop(_COMPRESS_LENS_CACHE_KEY, None)
            if w72_slim and pos.dtype == torch.int64:
                compress_lens_i64 = (pos + 1) // ratio
                compress_lens = compress_lens_i64.to(torch.int32)
            else:
                compress_lens = ((pos + 1) // ratio).to(torch.int32)
                if w72_slim:
                    compress_lens_i64 = compress_lens.to(torch.int64)
            # Keep a reference to pos so its data_ptr cannot be recycled while cached.
            plans[_COMPRESS_LENS_CACHE_KEY] = (
                (lens_key, pos, compress_lens, compress_lens_i64)
                if w72_slim
                else (lens_key, pos, compress_lens)
            )
    else:
        compress_lens = ((pos + 1) // ratio).to(torch.int32)
    table = token_to_kv_pool.get_index_k_with_scale_buffer(inputs.layer_id)
    page_size = table.shape[1] // 68
    if q.is_cuda:
        with _scoped_cuda_device(q.device):
            if not torch.cuda.is_current_stream_capturing():
                q_dev_idx = (
                    int(q.device.index)
                    if q.device.index is not None
                    else int(torch.cuda.current_device())
                )
                _prewarm_keys_major(q_dev_idx, q.shape[1])
    table_entries = None
    if plans is not None:
        table_key = (
            table.data_ptr(),
            tuple(table.shape),
            page_size,
            getattr(table, "_version", 0),
        )
        cached_table = plans.get(_UNPACKED_K_CACHE_KEY)
        if cached_table is not None and cached_table[0] == table_key:
            table_entries = cached_table[2]
        else:
            # Evict the prior table's unpacked keys immediately so peak extra
            # HBM stays bounded to at most one shared KV-source table.
            table_entries = {}
            plans[_UNPACKED_K_CACHE_KEY] = (table_key, table, table_entries)
            plans[_UNPACKED_K_BYTES_KEY] = 0
    assert len(inputs.rows_per_request) == len(inputs.seq_lens_cpu)
    # Batch-scoped tensors retained across all chunks: compress_lens (4B/row) +
    # optional compress_lens_i64 (8B/row) + cached index_plans zero_offsets +
    # preallocated publish `blocks` (4*max_width B/row).
    total_pos_rows = int(inputs.positions.shape[0])
    retained_output_bytes = (
        12 * total_pos_rows + _w22_retained_zero_offsets_bytes(inputs, ratio)
    )
    if (
        (allow_w22_blockmax_publish or enforce_w22_batch_budget)
        and candidate_block_size > 0
        and candidate_topk_blocks > 0
    ):
        publish_max_width = 0
        for nr_i, sl_i in zip(inputs.rows_per_request, inputs.seq_lens_cpu):
            lc_i = sl_i // ratio
            if lc_i > 0 and nr_i > 0:
                n_blk_i = (lc_i + candidate_block_size - 1) // candidate_block_size
                w_i = min(candidate_topk_blocks, n_blk_i)
                if w_i > publish_max_width:
                    publish_max_width = w_i
        retained_output_bytes += 4 * total_pos_rows * publish_max_width
    row = column = 0
    # inputs.k_slots lays the requests out back to back, s // ratio columns each.
    for num_request_rows, seq_len in zip(inputs.rows_per_request, inputs.seq_lens_cpu):
        lc = seq_len // ratio
        rows = slice(row, row + num_request_rows)
        slots = inputs.k_slots[column : column + lc]
        row += num_request_rows
        column += lc
        if lc == 0 or num_request_rows == 0:
            continue
        request = Sm90PrefillRequest(lc=lc, k=min(indexer.index_topk, lc), slots=slots)
        if table_entries is not None:
            req_key = (slots.data_ptr(), lc, getattr(slots, "_version", 0))
            cached_entry = table_entries.get(req_key)
            if cached_entry is not None:
                index_k = cached_entry[1]
            else:
                with _scoped_cuda_device(slots.device):
                    index_k = unpack_fp4_index_keys_to_fp8(slots, table, page_size)
                elem_bytes = (
                    index_k.element_size() if hasattr(index_k, "element_size") else 1
                )
                entry_bytes = index_k.numel() * elem_bytes
                cached_bytes = plans.get(_UNPACKED_K_BYTES_KEY, 0)
                if cached_bytes + entry_bytes <= _UNPACKED_K_CACHE_MAX_BYTES:
                    # Keep a reference to slots so its data_ptr cannot be recycled.
                    table_entries[req_key] = (slots, index_k)
                    plans[_UNPACKED_K_BYTES_KEY] = cached_bytes + entry_bytes
        else:
            with _scoped_cuda_device(slots.device):
                index_k = unpack_fp4_index_keys_to_fp8(slots, table, page_size)
        yield (
            request,
            _score_chunks(
                q=q,
                weights=weights,
                compress_lens=compress_lens,
                compress_lens_i64=compress_lens_i64,
                rows=rows,
                index_k=index_k,
                request_k=request.k,
                use_w19_k128=use_w19_k128,
                compress_ratio=ratio,
                is_candidate_source=bool(getattr(indexer, "is_candidate_source", False)),
                uses_candidates=bool(getattr(indexer, "uses_candidates", False)),
                allow_w22_blockmax_publish=allow_w22_blockmax_publish,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                retained_output_bytes=retained_output_bytes,
                enforce_w22_batch_budget=enforce_w22_batch_budget,
            ),
        )


_PREFILL_SCORE_ALIGN32_ENV = "SGLANG_OPT_H200_PREFILL_SCORE_ALIGN32"
_PREFILL_SCORE_ROW_BLOCK = 32


def _parse_prefill_align32() -> bool:
    import os

    raw = os.getenv(_PREFILL_SCORE_ALIGN32_ENV)
    if raw is None:
        return False
    val = raw.strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"Invalid {_PREFILL_SCORE_ALIGN32_ENV}={raw!r}; expected 0/1/true/false/on/off"
    )


def _prefill_score_rows_per_chunk(lc: int) -> int:
    rows_per_chunk = max(1, _SCORE_BUDGET_BYTES // (4 * ((lc + 3) // 4 * 4)))
    if _parse_prefill_align32() and rows_per_chunk >= _PREFILL_SCORE_ROW_BLOCK:
        rows_per_chunk = (
            rows_per_chunk // _PREFILL_SCORE_ROW_BLOCK
        ) * _PREFILL_SCORE_ROW_BLOCK
    return rows_per_chunk


def _prefill_score_chunk_budget_w19(
    lc: int,
    *,
    k: int,
    num_heads: int,
    use_bf16: bool,
    align_rows: int = _PREFILL_SCORE_ROW_BLOCK,
) -> tuple[int, int]:
    """Compute ``(rows_per_chunk, max_score_slab_bytes)`` strictly ``<= 1024 MiB``.

    Locks element width 1:1 to ``use_bf16`` (never uses ``2*lc`` on FP32 fallback),
    uses exact 16-elem BF16 / 4-elem FP32 stride, reserves per-row transient aux
    (``selected`` + ``q_fp8`` + ``zero_offsets``) + 2 MiB fixed reserve, and caps
    ``_w72_alloc_score_storage`` slab bucketing so peak ``scores + aux <= 1024 MiB``
    for every ``lc`` from ``1`` to ``1,048,576``.
    """
    elem_bytes = 2 if use_bf16 else 4
    out_width = ((lc + 15) // 16 * 16) if use_bf16 else ((lc + 3) // 4 * 4)
    aux_per_row = min(max(k, 0), _MAX_TOPK) * 4 + max(num_heads, 0) * 128 + 4
    row_total_bytes = elem_bytes * out_width + aux_per_row
    eff_budget = _SCORE_BUDGET_BYTES - _W19_FIXED_AUX_RESERVE_BYTES
    rpc = max(1, eff_budget // row_total_bytes)
    if align_rows > 1 and rpc >= align_rows:
        rpc = (rpc // align_rows) * align_rows
    aux_total = rpc * aux_per_row + _W19_FIXED_AUX_RESERVE_BYTES
    max_score_slab_bytes = max(
        elem_bytes * out_width, _SCORE_BUDGET_BYTES - aux_total
    )
    return rpc, max_score_slab_bytes


_W22_PUBLISH_RESERVE_BYTES = 16 << 20  # 16 MiB reserve matching W22 budget


def _w22_stock_subchunk_rows(block_size: int) -> int:
    if block_size < 8 or (block_size >= 64 and (block_size % 64) == 0):
        return 8
    return 16


def _w22_batch_stock_chunk_budget(
    lc: int,
    *,
    k: int,
    num_heads: int,
    use_bf16: bool,
    retained_output_bytes: int,
    topk_blocks: int,
    candidate_block_size: int,
    align_rows: int = _PREFILL_SCORE_ROW_BLOCK,
) -> tuple[int, int]:
    """Batch-aware ``(rows_per_chunk, max_score_slab_bytes)`` for non-W22 /
    post-retraction requests inside a W22 preallocated-``blocks`` batch.

    Strictly bounds peak live bytes ``<= 1,024 MiB`` (including ``16 MiB``
    reserve and full ``retained_output_bytes``) for BOTH BF16 (2 B/elem) and
    FP32 (4 B/elem) across Phase 1 (stock scorer), Phase 2 (in-place subchunked
    stock candidate selection), and Phase 3 (stock ``write_sm90_prefill_topk``
    ``selected[rpc, k]`` + ``zero_offsets``). Passing ``max_score_slab_bytes``
    to ``fp8_index_logits_prefill`` also caps W72 slab bucketing strictly
    ``<= max_score_slab_bytes``. Returns ``(0, 0)`` if even 1 row cannot fit.
    """
    if lc <= 0:
        return 0, 0
    elem_bytes = 2 if use_bf16 else 4
    out_width = ((lc + 15) // 16 * 16) if use_bf16 else ((lc + 3) // 4 * 4)
    score_row_bytes = elem_bytes * out_width
    scorer_aux_row_bytes = max(int(num_heads), 0) * (128 + 2) + 12
    chunk_meta_row_bytes = 24
    bs = max(int(candidate_block_size), 1)
    n_cand = (lc + bs - 1) // bs
    k_out = min(max(int(topk_blocks), 0), n_cand)
    selected_row_bytes = 4 * min(max(int(k), 0), _MAX_TOPK) + 4
    sub_cap = _w22_stock_subchunk_rows(bs)
    padded_lc = n_cand * bs
    has_pad = (lc % bs) != 0
    ret = max(int(retained_output_bytes), 0)

    def _non_score_peak(rpc_val: int) -> int:
        p1 = ret + rpc_val * scorer_aux_row_bytes + _W22_PUBLISH_RESERVE_BYTES
        sub = min(rpc_val, sub_cap)
        pad_b = (elem_bytes * sub * padded_lc) if has_pad else 0
        p2_pad = pad_b + elem_bytes * sub * n_cand
        p2_mask = (2 * elem_bytes + 1) * sub * n_cand + 8 * n_cand + 16 * sub
        p2_topk = (
            elem_bytes * sub * n_cand
            + (elem_bytes + 14) * sub * k_out
            + 8 * sub
        )
        p2 = (
            ret
            + rpc_val * chunk_meta_row_bytes
            + max(p2_pad, p2_mask, p2_topk)
            + _W22_PUBLISH_RESERVE_BYTES
        )
        p3 = (
            ret
            + rpc_val * (chunk_meta_row_bytes + selected_row_bytes)
            + _W22_PUBLISH_RESERVE_BYTES
        )
        return max(p1, p2, p3)

    def _total_peak(rpc_val: int) -> int:
        return rpc_val * score_row_bytes + _non_score_peak(rpc_val)

    if _total_peak(1) > _SCORE_BUDGET_BYTES:
        return 0, 0
    lo = 1
    hi = max(
        1,
        (_SCORE_BUDGET_BYTES - _W22_PUBLISH_RESERVE_BYTES)
        // max(1, score_row_bytes),
    )
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _total_peak(mid) <= _SCORE_BUDGET_BYTES:
            lo = mid
        else:
            hi = mid - 1
    rpc = lo
    if align_rows > 1 and rpc >= align_rows:
        rpc = (rpc // align_rows) * align_rows
    while rpc > 1 and _total_peak(rpc) > _SCORE_BUDGET_BYTES:
        rpc = (
            max(1, rpc - align_rows)
            if (align_rows > 1 and rpc > align_rows)
            else rpc - 1
        )
    non_score_peak = _non_score_peak(rpc)
    max_score_slab_bytes = _SCORE_BUDGET_BYTES - non_score_peak
    if max_score_slab_bytes < score_row_bytes:
        return 0, 0
    return rpc, max_score_slab_bytes


def _retract_w19_device_on_capture_failure(dev_idx: Optional[int]) -> None:
    """Retract W19 K128 authorization/warmup/cache/hooks on capture failure without
    issuing any additional CUDA queries."""
    if dev_idx is None:
        return
    mod = sys.modules.get("sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128")
    retract_fn = getattr(mod, "_retract_device_on_runtime_failure", None)
    if callable(retract_fn):
        retract_fn(dev_idx)


def _is_recoverable_fallback_oom(exc: BaseException, bm_hooks: Any) -> bool:
    """Verify an allocation OOM on the fallback path carries NO fatal CUDA markers."""
    is_rec_fn = getattr(bm_hooks, "is_recoverable_oom", None)
    if callable(is_rec_fn):
        return bool(is_rec_fn(exc))
    mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_blockmax_topk"
    )
    mod_fn = getattr(mod, "_is_recoverable_blockmax_oom_error", None)
    if callable(mod_fn):
        return bool(mod_fn(exc))
    # Pure W19 path when #70 controller is not imported: reject obvious sticky CUDA faults.
    try:
        msg = str(exc).lower()
    except BaseException:
        return False
    for bad in (
        "illegal memory access",
        "illegal instruction",
        "misaligned address",
        "device-side assert",
        "device side assert",
        "unspecified launch failure",
        "launch failure",
        "launch timed out",
        "initialization error",
        "unknown error",
        "cuda_error_illegal",
        "cudaerrorillegal",
    ):
        if bad in msg:
            return False
    return True


def _retract_w22_blockmax_device(dev_idx: Optional[int]) -> None:
    """Unconditionally retract W22 #70 BlockMax hooks/state without CUDA queries."""
    global _W22_BLOCKMAX_HOOKS
    hooks = _W22_BLOCKMAX_HOOKS
    _W22_BLOCKMAX_HOOKS = None
    if hooks is not None and callable(getattr(hooks, "retract_device", None)):
        hooks.retract_device(dev_idx)
        return
    mod = sys.modules.get(
        "sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_blockmax_topk"
    )
    retract_fn = getattr(mod, "_retract_device_on_runtime_failure", None)
    if callable(retract_fn):
        retract_fn(dev_idx)


def _build_w19_prefill_chunk(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    compress_lens_i64: torch.Tensor | None,
    index_k: torch.Tensor,
    rows_stop: int,
    lc: int,
    use_bf16: bool,
    out_dtype: torch.dtype,
    base_max_score_budget_bytes: int,
    state: list[int],
    use_w19_k128: bool = True,
    use_w22_blockmax: bool = False,
) -> Sm90PrefillChunk:
    """Score one W19 / W22 BlockMax chunk inside its own frame so the calling
    generator never retains the previous chunk's ``scores`` (or ``block_max``)
    tensor across ``yield``.

    Clamps both ``lens`` and ``score_lens`` to ``[0, lc]`` (prefix contract
    ``ks == 0``), shrinks the chunk ONLY on verified recoverable allocation OOM
    outside capture (NEVER on scorer errors or fatal CUDA faults), and retracts
    W22 #70 (and W19 when active) state without retry or extra CUDA queries on
    any fatal / capture fault.
    """
    start = state[0]
    cur_rpc = min(state[1], rows_stop - start)
    oom_shrunk = bool(state[2])
    elem_bytes = 2 if use_bf16 else 4
    out_width = ((lc + 15) // 16 * 16) if use_bf16 else ((lc + 3) // 4 * 4)
    q_dev_idx: Optional[int] = None
    with _scoped_cuda_device(q.device):
        if q.is_cuda:
            q_dev_idx = (
                int(q.device.index)
                if q.device.index is not None
                else int(torch.cuda.current_device())
            )
            capturing = bool(torch.cuda.is_current_stream_capturing())
        else:
            capturing = False
    oom_types = () if capturing else _w19_oom_error_types()

    while True:
        end = min(rows_stop, start + cur_rpc)
        chunk = slice(start, end)
        n_rows = end - start
        eff_lens = compress_lens[chunk].clamp(0, lc)
        eff_score_lens = (
            compress_lens_i64[chunk].clamp(0, lc)
            if compress_lens_i64 is not None
            else eff_lens
        )
        cur_budget = (
            n_rows * elem_bytes * out_width
            if oom_shrunk
            else base_max_score_budget_bytes
        )
        bm_hooks = _W22_BLOCKMAX_HOOKS if (use_w22_blockmax and use_bf16) else None
        if bm_hooks is not None and n_rows > 0 and lc > 0:
            from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
                _w72_alloc_score_storage,
            )

            n_blocks = (lc + 63) // 64
            bm_stride = ((n_blocks + 7) // 8) * 8
            storage = scores = bm_slab = block_max = q_fp8 = w_bf16 = k_contig = None
            # Phase A: Pure tensor allocation ONLY (0 kernel launches; strictly
            # verified recoverable allocation OOM may shrink cur_rpc).
            try:
                storage = _w72_alloc_score_storage(
                    n_rows,
                    out_width,
                    torch.bfloat16,
                    q.device,
                    max_budget_bytes=cur_budget,
                )
                scores = storage[:, :lc]
                bm_slab = torch.empty(
                    (n_rows, bm_stride), dtype=torch.bfloat16, device=q.device
                )
                block_max = bm_slab[:, :n_blocks]
                w_bf16 = weights[chunk].to(torch.bfloat16).contiguous()
                k_contig = index_k.contiguous()
            except oom_types as exc:
                block_max = bm_slab = scores = storage = q_fp8 = w_bf16 = k_contig = None
                is_rec_oom_fn = getattr(bm_hooks, "is_recoverable_oom", None)
                if not (callable(is_rec_oom_fn) and bool(is_rec_oom_fn(exc))):
                    _retract_w22_blockmax_device(q_dev_idx)
                    if capturing and use_w19_k128:
                        _retract_w19_device_on_capture_failure(q_dev_idx)
                    raise
                if cur_rpc <= 1:
                    raise
                next_rpc = cur_rpc // 2
                if next_rpc >= _PREFILL_SCORE_ROW_BLOCK:
                    next_rpc = (
                        next_rpc // _PREFILL_SCORE_ROW_BLOCK
                    ) * _PREFILL_SCORE_ROW_BLOCK
                cur_rpc = max(1, next_rpc)
                oom_shrunk = True
                logger.warning(
                    "[W22-P-BLOCKMAX-TOPK] Score+block_max allocation OOM at start=%d "
                    "lc=%d; shrinking chunk rows_per_chunk -> %d (eager retry).",
                    start,
                    lc,
                    cur_rpc,
                )
                continue
            except BaseException as exc:
                block_max = bm_slab = scores = storage = q_fp8 = w_bf16 = k_contig = None
                if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    _retract_w22_blockmax_device(q_dev_idx)
                    if capturing and use_w19_k128:
                        _retract_w19_device_on_capture_failure(q_dev_idx)
                raise

            # Phase B: Quantize + scorer launch ONLY (NEVER caught by OOM chunk shrink).
            try:
                q_fp8 = quantize_bf16_index_queries_fp8(q[chunk])
                bm_ok = bm_hooks.score(
                    q_fp8, w_bf16, k_contig, eff_score_lens, scores, block_max
                )
                q_fp8 = w_bf16 = k_contig = None
            except BaseException as exc:
                block_max = bm_slab = scores = storage = q_fp8 = w_bf16 = k_contig = None
                if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    _retract_w22_blockmax_device(q_dev_idx)
                    if capturing and use_w19_k128:
                        _retract_w19_device_on_capture_failure(q_dev_idx)
                raise

            if bm_ok:
                state[0] = end
                if oom_shrunk:
                    state[1] = min(state[1], cur_rpc)
                    state[2] = 1
                return Sm90PrefillChunk(
                    rows=chunk,
                    lens=eff_lens,
                    scores=scores,
                    lens_validated=True,
                    block_max=block_max,
                    used_w22_budget=True,
                )
            block_max = bm_slab = scores = storage = None

        if capturing:
            try:
                scores = fp8_index_logits_prefill(
                    quantize_bf16_index_queries_fp8(q[chunk]),
                    weights[chunk],
                    index_k,
                    eff_score_lens,
                    out_dtype=out_dtype,
                    allow_w19_k128=use_w19_k128,
                    max_score_budget_bytes=cur_budget,
                )
            except BaseException as exc:
                if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    if use_w19_k128:
                        _retract_w19_device_on_capture_failure(q_dev_idx)
                raise
        elif not use_w19_k128:
            # Publish fallback path (W19 off): NEVER shrink/retry on scorer or
            # fatal OOM faults — propagate directly to match stock publish_prefill.
            scores = fp8_index_logits_prefill(
                quantize_bf16_index_queries_fp8(q[chunk]),
                weights[chunk],
                index_k,
                eff_score_lens,
                out_dtype=out_dtype,
                allow_w19_k128=False,
                max_score_budget_bytes=cur_budget,
            )
        else:
            try:
                scores = fp8_index_logits_prefill(
                    quantize_bf16_index_queries_fp8(q[chunk]),
                    weights[chunk],
                    index_k,
                    eff_score_lens,
                    out_dtype=out_dtype,
                    allow_w19_k128=True,
                    max_score_budget_bytes=cur_budget,
                )
            except oom_types as exc:
                if not _is_recoverable_fallback_oom(exc, bm_hooks):
                    raise
                if cur_rpc <= 1:
                    raise
                next_rpc = cur_rpc // 2
                if next_rpc >= _PREFILL_SCORE_ROW_BLOCK:
                    next_rpc = (
                        next_rpc // _PREFILL_SCORE_ROW_BLOCK
                    ) * _PREFILL_SCORE_ROW_BLOCK
                cur_rpc = max(1, next_rpc)
                oom_shrunk = True
                logger.warning(
                    "[W19-P-INDEXER-K128] Exact score allocation OOM at start=%d "
                    "lc=%d; shrinking chunk rows_per_chunk -> %d (eager retry).",
                    start,
                    lc,
                    cur_rpc,
                )
                continue
        state[0] = end
        if oom_shrunk:
            state[1] = min(state[1], cur_rpc)
            state[2] = 1
        return Sm90PrefillChunk(
            rows=chunk,
            lens=eff_lens,
            scores=scores,
            lens_validated=True,
            used_w22_budget=use_w22_blockmax,
        )


def _build_w22_stock_prefill_chunk(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    compress_lens_i64: torch.Tensor | None,
    index_k: torch.Tensor,
    chunk: slice,
    lc: int,
    out_dtype: torch.dtype,
    max_score_budget_bytes: int,
) -> Sm90PrefillChunk:
    """Score one batch-budgeted stock/post-retraction chunk inside its own frame
    so the calling generator never retains the previous chunk's ``eff_lens``,
    ``eff_score_lens``, or ``scores`` across ``yield``."""
    eff_lens = compress_lens[chunk].clamp(0, lc)
    eff_score_lens = (
        compress_lens_i64[chunk].clamp(0, lc)
        if compress_lens_i64 is not None
        else eff_lens
    )
    scores = fp8_index_logits_prefill(
        quantize_bf16_index_queries_fp8(q[chunk]),
        weights[chunk],
        index_k,
        eff_score_lens,
        out_dtype=out_dtype,
        max_score_budget_bytes=max(1, int(max_score_budget_bytes)),
    )
    return Sm90PrefillChunk(
        rows=chunk,
        lens=eff_lens,
        scores=scores,
        lens_validated=True,
        used_w22_budget=True,
    )


def _score_chunks(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    compress_lens_i64: torch.Tensor | None = None,
    rows: slice,
    index_k: torch.Tensor,
    request_k: int = _MAX_TOPK,
    use_w19_k128: bool = False,
    compress_ratio: int = 1,
    is_candidate_source: bool = False,
    uses_candidates: bool = False,
    allow_w22_blockmax_publish: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    retained_output_bytes: int = 0,
    enforce_w22_batch_budget: bool = False,
) -> Iterator[Sm90PrefillChunk]:
    """index_k: the request's visible keys [lc, 128] e4m3, decoded once and
    reused by every chunk of its rows."""
    lc = index_k.shape[0]
    bm_hooks = _W22_BLOCKMAX_HOOKS
    may_use_w22_publish = (
        allow_w22_blockmax_publish
        and bm_hooks is not None
        and q.is_cuda
        and compress_ratio in (1, 2)
        and not uses_candidates
        and candidate_block_size > 0
    )
    if use_w19_k128 or may_use_w22_publish:
        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
            bf16_topk_enabled,
        )
        from sglang.kernels.ops.attention.dsv4.topk import BF16_TOPK_MIN_SEQ_LEN

        use_bf16 = bf16_topk_enabled() and lc >= BF16_TOPK_MIN_SEQ_LEN
        out_dtype = torch.bfloat16 if use_bf16 else torch.float32
        use_w22_blockmax = False
        rows_per_chunk = 0
        max_score_budget_bytes = 0
        if bm_hooks is not None:
            try:
                use_w22_blockmax = bool(
                    bm_hooks.enabled_for_request(
                        compress_ratio=compress_ratio,
                        use_bf16=use_bf16,
                        lc=lc,
                        device=q.device,
                        is_candidate_source=is_candidate_source,
                        uses_candidates=uses_candidates,
                        allow_publish=allow_w22_blockmax_publish,
                        candidate_block_size=candidate_block_size,
                    )
                )
                if use_w22_blockmax:
                    budget_kwargs: dict[str, Any] = {
                        "k": request_k,
                        "num_heads": int(q.shape[1]),
                        "publish": bool(
                            allow_w22_blockmax_publish or is_candidate_source
                        ),
                    }
                    if candidate_topk_blocks > 0:
                        budget_kwargs["topk_blocks"] = int(candidate_topk_blocks)
                    if candidate_block_size > 0:
                        budget_kwargs["candidate_block_size"] = int(candidate_block_size)
                    if retained_output_bytes > 0:
                        budget_kwargs["retained_output_bytes"] = int(
                            retained_output_bytes
                        )
                    rows_per_chunk, max_score_budget_bytes = bm_hooks.budget(
                        lc, **budget_kwargs
                    )
                    if rows_per_chunk <= 0 or max_score_budget_bytes <= 0:
                        use_w22_blockmax = False
            except BaseException as exc:
                if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    dev_idx = getattr(q.device, "index", None)
                    _retract_w22_blockmax_device(
                        int(dev_idx) if dev_idx is not None else None
                    )
                raise
        if use_w19_k128 or use_w22_blockmax:
            if not use_w22_blockmax:
                rows_per_chunk, max_score_budget_bytes = (
                    _prefill_score_chunk_budget_w19(
                        lc,
                        k=request_k,
                        num_heads=int(q.shape[1]),
                        use_bf16=use_bf16,
                    )
                )
            # Mutable cursor [next_start, active_rpc, oom_shrunk_flag]; yielding the
            # helper result inline guarantees ZERO reference to previous scores in
            # this generator frame across yield boundaries.
            state = [rows.start, rows_per_chunk, 0]
            while state[0] < rows.stop:
                yield _build_w19_prefill_chunk(
                    q=q,
                    weights=weights,
                    compress_lens=compress_lens,
                    compress_lens_i64=compress_lens_i64,
                    index_k=index_k,
                    rows_stop=rows.stop,
                    lc=lc,
                    use_bf16=use_bf16,
                    out_dtype=out_dtype,
                    base_max_score_budget_bytes=max_score_budget_bytes,
                    state=state,
                    use_w19_k128=use_w19_k128,
                    use_w22_blockmax=use_w22_blockmax,
                )
            return

    if enforce_w22_batch_budget:
        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
            bf16_topk_enabled,
        )
        from sglang.kernels.ops.attention.dsv4.topk import BF16_TOPK_MIN_SEQ_LEN

        use_bf16_stock = bf16_topk_enabled() and lc >= BF16_TOPK_MIN_SEQ_LEN
        out_dtype_stock = torch.bfloat16 if use_bf16_stock else torch.float32
        rows_per_chunk, max_score_budget_bytes = _w22_batch_stock_chunk_budget(
            lc,
            k=request_k,
            num_heads=int(q.shape[1]),
            use_bf16=use_bf16_stock,
            retained_output_bytes=retained_output_bytes,
            topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
        )
        rows_per_chunk = max(1, rows_per_chunk)
        for start in range(rows.start, rows.stop, rows_per_chunk):
            yield _build_w22_stock_prefill_chunk(
                q=q,
                weights=weights,
                compress_lens=compress_lens,
                compress_lens_i64=compress_lens_i64,
                index_k=index_k,
                chunk=slice(start, min(rows.stop, start + rows_per_chunk)),
                lc=lc,
                out_dtype=out_dtype_stock,
                max_score_budget_bytes=max_score_budget_bytes,
            )
        return

    rows_per_chunk = _prefill_score_rows_per_chunk(lc)
    for start in range(rows.start, rows.stop, rows_per_chunk):
        chunk = slice(start, min(rows.stop, start + rows_per_chunk))
        lens = compress_lens[chunk]
        score_lens = (
            compress_lens_i64[chunk] if compress_lens_i64 is not None else lens
        )
        # Built inline so the generator holds no reference once the caller drops it.
        yield Sm90PrefillChunk(
            rows=chunk,
            lens=lens,
            scores=fp8_index_logits_prefill(
                quantize_bf16_index_queries_fp8(q[chunk]),
                weights[chunk],
                index_k,
                score_lens,
            ),
        )


def write_sm90_prefill_topk(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    *,
    mask_scores: bool,
    row_starts: Optional[torch.Tensor] = None,
) -> None:
    """Top-k of the chunk's scores into the selection buffers, sorted, -1 padded;
    mask_scores drops picks whose score is -inf (masked candidates, underfill).

    Enforces bounded window coordinates ``[ks, ks + eff_len)`` inside
    ``[0, chunk.scores.shape[1]]`` across both top-k selection and finalization
    so negative, oversize, empty, reversed, or shifted bounds never read OOB.
    """
    rows = chunk.rows
    score_width = int(chunk.scores.shape[1])
    if row_starts is not None:
        eff_starts, eff_lens, eff_ends = normalize_prefill_window_bounds(
            chunk.lens, score_width, row_starts=row_starts
        )
    elif getattr(chunk, "lens_validated", False) and score_width == int(request.lc):
        # Proven bounded to [0, score_width] at chunk construction time:
        # reuse directly without allocating another tensor.
        eff_starts = None
        eff_lens = chunk.lens
        eff_ends = chunk.lens
    else:
        eff_starts, eff_lens, eff_ends = normalize_prefill_window_bounds(
            chunk.lens, score_width, row_starts=None
        )
    bm_hooks = _W22_BLOCKMAX_HOOKS
    if (
        bm_hooks is not None
        and eff_starts is None
        and getattr(chunk, "block_max", None) is not None
    ):
        try:
            if bm_hooks.topk_finalize(
                scores=chunk.scores,
                block_max=chunk.block_max,
                lens=eff_ends,
                slots=request.slots,
                page_indices=(
                    inputs.out_page_indices[rows]
                    if inputs.out_page_indices is not None
                    else None
                ),
                raw_indices=(
                    inputs.out_raw_indices[rows]
                    if inputs.out_raw_indices is not None
                    else None
                ),
                topk=request.k,
                mask_scores=mask_scores,
            ):
                return
        except BaseException as exc:
            if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                dev_idx = getattr(chunk.scores.device, "index", None)
                _retract_w22_blockmax_device(
                    int(dev_idx) if dev_idx is not None else None
                )
            raise
    selected = torch.empty(
        (rows.stop - rows.start, request.k), dtype=torch.int32, device=eff_lens.device
    )
    if eff_starts is None:
        topk_transform_ragged_v2(
            chunk.scores,
            eff_lens,
            out_offsets=_zero_offsets(inputs, eff_lens),
            out_indices=selected,
            det_ties=True,
        )
    else:
        topk_transform_ragged_v2(
            chunk.scores,
            eff_lens,
            out_offsets=eff_starts,
            out_indices=selected,
            row_starts=eff_starts,
            det_ties=True,
        )
    finalize_prefill_topk(
        selected=selected,
        scores=chunk.scores,
        lens=eff_ends,
        slots=request.slots,
        page_indices=(
            inputs.out_page_indices[rows]
            if inputs.out_page_indices is not None
            else None
        ),
        raw_indices=inputs.out_raw_indices[rows],
        mask_scores=mask_scores,
    )


# The consumer gathers its candidate columns once the context is this many
# times their width; below it, dropping the other columns in place is cheaper.
# H20, 2048 rows x 16K candidates: dropped / gathered 5.17 / 5.54 ms at 4x,
# 7.85 / 7.66 ms at 6x, 42.4 / 35.7 ms at 32x.
_COMPACT_CONSUMER_MIN_RATIO = 6


def consume_sm90_prefill_chunk(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    *,
    blocks: torch.Tensor,
    block_size: int,
) -> None:
    """Top-k among the source's candidate ``blocks`` [rows, n] (int32, unordered,
    -1 padded) only, ties to the lowest position."""
    width = blocks.shape[1] * block_size
    if width >= request.lc:
        # A source keeps every reachable block when it has at most n of them.
        write_sm90_prefill_topk(inputs, request, chunk, mask_scores=True)
    elif request.lc >= _COMPACT_CONSUMER_MIN_RATIO * width:
        _topk_among_gathered_blocks(inputs, request, chunk, blocks, block_size)
    else:
        _drop_non_candidates(chunk.scores, blocks, block_size)
        write_sm90_prefill_topk(inputs, request, chunk, mask_scores=True)


def _drop_non_candidates(
    scores: torch.Tensor, blocks: torch.Tensor, block_size: int
) -> None:
    """-inf in place outside each row's blocks, through a per-block keep table."""
    rows, width = scores.shape
    if rows == 0 or width == 0:
        return
    global _DROP_TRITON_FAILED
    num_blocks = -(-width // block_size)
    num_ctas = rows * num_blocks
    if (
        _sm90_indexer_slim_enabled()
        and not _DROP_TRITON_FAILED
        and scores.is_cuda
        and blocks.is_cuda
        and scores.dtype == torch.float32
        and blocks.dtype == torch.int32
        and scores.stride(1) == 1
        and blocks.stride(1) == 1
        and num_blocks <= 65535
        and blocks.shape[1] <= 1024
        and num_ctas <= _DROP_TRITON_MAX_CTAS
        and num_ctas * blocks.shape[1] <= _DROP_TRITON_MAX_WORK
        and not torch.cuda.is_current_stream_capturing()
    ):
        try:
            kernel = _get_drop_non_candidates_kernel()
            kernel[(rows, num_blocks)](
                scores,
                blocks,
                scores.stride(0),
                blocks.stride(0),
                width,
                blocks.shape[1],
                block_size,
                BLOCK_N=128,
                BLOCK_C=64,
                num_warps=4,
            )
            return
        except Exception as exc:
            _DROP_TRITON_FAILED = True
            logger.warning(
                "IDX01 Triton _drop_non_candidates failed (%s: %s); "
                "falling back to PyTorch scatter path.",
                type(exc).__name__,
                exc,
            )
    keep = torch.zeros((rows, num_blocks + 1), dtype=torch.bool, device=scores.device)
    keep.scatter_(1, blocks.to(torch.int64).masked_fill(blocks < 0, num_blocks), True)
    drop = ~keep[:, :num_blocks, None]
    whole = width // block_size
    scores[:, : whole * block_size].unflatten(1, (whole, block_size)).masked_fill_(
        drop[:, :whole], -torch.inf
    )
    if whole < num_blocks:
        scores[:, whole * block_size :].masked_fill_(drop[:, whole], -torch.inf)


def _topk_among_gathered_blocks(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    blocks: torch.Tensor,
    block_size: int,
) -> None:
    """The candidate columns gathered in ascending position order, so the top-k
    reads n * block_size columns, not the context, and ties keep their order."""
    rows = chunk.lens.shape[0]
    num_blocks = -(-request.lc // block_size)
    ids = blocks.masked_fill(blocks < 0, num_blocks).sort(dim=1).values
    offsets = torch.arange(block_size, device=ids.device)
    positions = (ids.to(torch.int64)[:, :, None] * block_size + offsets).flatten(1)
    # Every candidate block but the newest lies wholly before the row's length,
    # so the visible candidate columns are a prefix of the gathered row.
    counts = (positions < chunk.lens[:, None]).sum(dim=1, dtype=torch.int32)
    compact = chunk.scores.gather(1, positions.clamp_max(request.lc - 1))
    selected = torch.empty((rows, request.k), dtype=torch.int32, device=compact.device)
    topk_transform_ragged_v2(
        compact,
        counts,
        out_offsets=_zero_offsets(inputs, counts),
        out_indices=selected,
        det_ties=True,
    )
    del compact
    picked = torch.where(
        selected >= 0, positions.gather(1, selected.clamp_min(0).to(torch.int64)), -1
    ).to(torch.int32)
    finalize_prefill_topk(
        selected=picked,
        scores=chunk.scores,
        lens=chunk.lens,
        slots=request.slots,
        page_indices=(
            inputs.out_page_indices[chunk.rows]
            if inputs.out_page_indices is not None
            else None
        ),
        raw_indices=inputs.out_raw_indices[chunk.rows],
        mask_scores=True,
    )


@functools.cache
def _prewarm_keys_major(device_index: int, heads: int) -> None:
    """Load every serving variant of the keys-major scorer at the first prefill,
    so a later chunk shape or length alignment compiles nothing mid-serving."""
    device = torch.device("cuda", device_index)
    if keys_major_min_scores(device) is None:
        return
    # Lazy: the Gluon Hopper API is experimental; import it only when it runs.
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
        prewarm_keys_major_scores,
    )

    prewarm_keys_major_scores(device, heads)
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import bf16_topk_enabled

    if bf16_topk_enabled():
        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major_bf16 import (
            prewarm_keys_major_scores_bf16,
        )

        prewarm_keys_major_scores_bf16(device, heads)
