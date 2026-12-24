"""The SM90 decode / verify indexer behind ``dsv41_sm90_on("indexer")``: rows are
scored straight from the request table with the Hopper FP4 kernels (verify
rows of a request share each decoded key tile, wgmma where it applies), chunked
at a static score budget, and selected with top-k v2. A candidate source
publishes its sorted top blocks with their fused block maxima, and a consumer
scores only those blocks instead of masking the whole context.

Logits are bitwise the upstream paged kernel's except on the wgmma kernels,
which are bitwise while every fp32 partial dot is exact (block-scale spans up
to 2^9) and may round differently past that. Ties go to the lowest position,
except where top-k v2's cluster path (long rows, small batches) truncates a
threshold bin of more than 2048 candidates."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.sm90_candidate import (
    candidate_block_state,
    candidate_position_counts,
    finalize_candidate_topk,
)
from sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer import fp4_index_logits_decode
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)

from .types import CandidateMetadata, DecodeInputs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

# Eight bytes per scored (row, column): the fp32 scores plus their transients.
# 1 GiB measured on H20 (b128 decode, ~570 MiB scratch peak, no extra chunk).
_SCORE_BUDGET_BYTES = 1 << 30
# A source publishes compactly from this many candidate windows of context: a
# consumer then scores topk_blocks * block_size positions instead of lmax.
_COMPACT_MIN_WINDOWS = 16
_COMPACT_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64)
# The top-k v2 limit.
_MAX_TOPK = 2048


def _sm90_indexer_slim_enabled() -> bool:
    return os.getenv("SGLANG_OPT_DSV4_SM90_INDEXER_SLIM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class Sm90DecodeCandidates(CandidateMetadata, msgspec.Struct):
    ratio: int
    block_size: int
    # [rows, topk_blocks] int32 logical block ids, ascending, the number of
    # blocks of the source's capacity past each row's valid ones
    blocks: torch.Tensor
    counts: torch.Tensor  # [rows] int32 positions the valid blocks hold
    topk_plan: torch.Tensor  # top-k v2 plan over counts, for the whole batch


def sm90_decode_lmax(inputs: DecodeInputs, req_to_token: torch.Tensor) -> int:
    """The graph-stable replay bound of compressed positions, never a host read
    of the live lengths."""
    return min(
        inputs.paged_metadata.max_compressed_seq_len,
        req_to_token.shape[1] // inputs.compress_ratio,
    )


def sm90_decode_supported(inputs: DecodeInputs) -> bool:
    return inputs.paged_metadata.use_topk_v2 and inputs.indexer.index_topk <= _MAX_TOPK


def publishes_compact(*, lmax: int, topk_blocks: int, block_size: int) -> bool:
    return (
        block_size in _COMPACT_BLOCK_SIZES
        and 0 < topk_blocks <= _MAX_TOPK
        and lmax >= _COMPACT_MIN_WINDOWS * topk_blocks * block_size
    )


_MIN_DECODE_SCORE_BUDGET_MB = 256
_MAX_DECODE_SCORE_BUDGET_MB = 4096
_MAX_DECODE_SCORE_BUDGET_BYTES = _MAX_DECODE_SCORE_BUDGET_MB << 20
# Verified decode score chunk budget whitelist in MiB (Batch 6 GPU 1: 1024/2048/
# 4096 MiB 50/50 bitwise exact; 256/512 MiB strictly sub-default memory savers).
_ALLOWED_DECODE_SCORE_BUDGET_MB = frozenset((256, 512, 1024, 2048, 4096))
# Runtime free-HBM safety guard: keep >= 2 GiB headroom and never exceed 50% of
# free HBM (actual fp32 scores + block maxima peak <= 0.53125 * budget because
# _rows_per_chunk divides by width * 8 bytes).
_SCORE_BUDGET_HBM_RESERVE_BYTES = 2 << 30
_SCORE_BUDGET_MAX_FREE_FRACTION = 0.50
_SCORE_BUDGET_LOW_FREE_FRACTION = 0.25
_LAST_FREE_HBM_BYTES: dict[int, int] = {}
_WARNED_SCORE_BUDGET_CLAMP: set[tuple[int, int]] = set()


def _parse_decode_score_budget_bytes() -> tuple[int, bool]:
    """Parse ``SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB`` with strict whitelist.

    Unset, empty, or ``0`` preserves upstream ``_SCORE_BUDGET_BYTES`` (1024 MiB)
    with zero behavioral change. Explicit non-zero overrides must belong to the
    verified whitelist ``{256, 512, 1024, 2048, 4096}`` MiB (hard cap 4096 MiB);
    out-of-range or malformed values fail fast with ``ValueError``.
    """
    import os

    raw = os.getenv("SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB", "").strip()
    if raw in ("", "0"):
        return _SCORE_BUDGET_BYTES, False
    try:
        mb = int(raw)
    except ValueError as exc:
        raise ValueError(
            "SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB must be 0 or an integer in "
            f"verified whitelist {sorted(_ALLOWED_DECODE_SCORE_BUDGET_MB)} MiB, "
            f"got {raw!r}"
        ) from exc
    if mb not in _ALLOWED_DECODE_SCORE_BUDGET_MB:
        raise ValueError(
            "SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB must be in verified H200 "
            f"whitelist {sorted(_ALLOWED_DECODE_SCORE_BUDGET_MB)} MiB "
            f"(hard bounds [{_MIN_DECODE_SCORE_BUDGET_MB}, "
            f"{_MAX_DECODE_SCORE_BUDGET_MB}] MiB, or 0 for default), got {mb}"
        )
    return mb << 20, True


def _safe_budget_from_free_hbm(free_bytes: int) -> int:
    """Compute a safe score-chunk budget ceiling from live free HBM bytes."""
    if free_bytes <= 0:
        return 1
    headroom_cap = max(
        int(free_bytes * _SCORE_BUDGET_LOW_FREE_FRACTION),
        free_bytes - _SCORE_BUDGET_HBM_RESERVE_BYTES,
    )
    frac_cap = int(free_bytes * _SCORE_BUDGET_MAX_FREE_FRACTION)
    return max(1, min(frac_cap, headroom_cap))


def _query_safe_free_hbm_bytes(device: Optional[int] = None) -> Optional[int]:
    """Return capture-safe dynamic HBM ceiling in bytes, or None if unavailable.

    Outside CUDA graph capture, queries ``torch.cuda.mem_get_info`` and caches
    the free-HBM observation per device. Inside CUDA graph capture, avoids the
    synchronizing ``mem_get_info`` call and falls back to the minimum of cached
    pre-capture free HBM, host-only ``total_memory - memory_reserved``, and the
    configured ``1 - mem_fraction_static`` static free-HBM bound.
    """
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return None
    is_available = getattr(cuda, "is_available", None)
    if callable(is_available) and not is_available():
        return None
    is_initialized = getattr(cuda, "is_initialized", None)
    if callable(is_initialized) and not is_initialized():
        return None
    try:
        dev = int(cuda.current_device()) if device is None else int(device)
    except Exception:
        return None

    is_capturing_fn = getattr(cuda, "is_current_stream_capturing", None)
    capturing = bool(callable(is_capturing_fn) and is_capturing_fn())
    if not capturing:
        mem_get_info = getattr(cuda, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_bytes, _total_bytes = mem_get_info(dev)
                free_int = max(0, int(free_bytes))
                _LAST_FREE_HBM_BYTES[dev] = free_int
                return _safe_budget_from_free_hbm(free_int)
            except Exception:
                pass

    estimates: list[int] = []
    if dev in _LAST_FREE_HBM_BYTES:
        estimates.append(_LAST_FREE_HBM_BYTES[dev])
    get_props = getattr(cuda, "get_device_properties", None)
    if callable(get_props):
        try:
            total_bytes = int(get_props(dev).total_memory)
            mem_reserved = getattr(cuda, "memory_reserved", None)
            if callable(mem_reserved):
                estimates.append(max(0, total_bytes - int(mem_reserved(dev))))
            try:
                from sglang.srt.runtime_context import get_schedule

                mem_frac = get_schedule().mem_fraction_static
                if mem_frac is not None:
                    estimates.append(
                        int(total_bytes * max(0.0, 1.0 - float(mem_frac)))
                    )
            except Exception:
                pass
        except Exception:
            pass
    if not estimates:
        return None
    return _safe_budget_from_free_hbm(min(estimates))


def _decode_score_budget_bytes(device: Optional[int] = None) -> int:
    """Resolve effective decode score budget in bytes with hard cap + HBM guard."""
    requested, is_override = _parse_decode_score_budget_bytes()
    if not is_override:
        return requested
    safe_free = _query_safe_free_hbm_bytes(device=device)
    if safe_free is not None and safe_free < requested:
        warn_key = (requested, safe_free)
        if warn_key not in _WARNED_SCORE_BUDGET_CLAMP:
            import logging

            _WARNED_SCORE_BUDGET_CLAMP.add(warn_key)
            logging.getLogger(__name__).warning(
                "SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB requested %d MiB, "
                "clamped to %.1f MiB by dynamic free-HBM guard to prevent OOM.",
                requested >> 20,
                safe_free / float(1 << 20),
            )
        return safe_free
    return requested


def _rows_per_chunk(
    width: int, rows_per_request: int, budget_bytes: Optional[int] = None
) -> int:
    if budget_bytes is not None:
        if (
            isinstance(budget_bytes, bool)
            or not isinstance(budget_bytes, int)
            or budget_bytes <= 0
            or budget_bytes > _MAX_DECODE_SCORE_BUDGET_BYTES
        ):
            raise ValueError(
                "budget_bytes must be an int in "
                f"[1, {_MAX_DECODE_SCORE_BUDGET_BYTES}] (<= "
                f"{_MAX_DECODE_SCORE_BUDGET_MB} MiB), got {budget_bytes!r}"
            )
        budget = budget_bytes
    else:
        budget = _decode_score_budget_bytes()
    rows = max(1, budget // (width * 8))
    # A request's verify rows split across chunks score exactly but decode twice.
    if rows >= rows_per_request:
        rows -= rows % rows_per_request
    return rows


def sm90_decode_topk(
    *,
    inputs: DecodeInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    candidates: Optional[Sm90DecodeCandidates] = None,
    publish_blocks: int = 0,
    block_size: int = 1,
) -> Optional[Sm90DecodeCandidates]:
    """Top-k of every row into ``inputs.out_page_indices``: among ``candidates``
    when given, else over the row's whole visible context. ``publish_blocks`` > 0
    also returns the source's ``publish_blocks`` best blocks of ``block_size``."""
    slim = _sm90_indexer_slim_enabled()
    indexer, ratio = inputs.indexer, inputs.compress_ratio
    req, pos = inputs.req_rows, inputs.positions
    bs = req.shape[0]
    lmax = sm90_decode_lmax(inputs, req_to_token)
    if not slim or bs == 0 or lmax == 0 or inputs.out_page_indices.shape[0] != bs:
        inputs.reset_outputs()
    if bs == 0 or lmax == 0:
        return None
    assert pos.shape[0] == bs, f"one request row per query, {pos.shape=} {bs=}"
    lens = ((pos + 1) // ratio).clamp(0, lmax).to(torch.int32)
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    table = token_to_kv_pool.get_index_k_with_scale_buffer(inputs.layer_id)
    blocks, score_lens, shared_plan = None, lens, None
    width = lmax
    if candidates is not None:
        assert candidates.blocks.shape[0] == bs, "candidate query mapping changed"
        blocks, score_lens = candidates.blocks, candidates.counts
        block_size = candidates.block_size
        if ratio == candidates.ratio:
            shared_plan = candidates.topk_plan
        else:
            score_lens = candidate_position_counts(
                blocks, candidates.counts, lens, block_size=block_size
            )
        width = blocks.shape[1] * block_size
    rows_per_request = inputs.paged_metadata.rows_per_request if inputs.is_verify else 1
    rows_per_chunk = _rows_per_chunk(width, rows_per_request)
    uniform_groups = (
        slim
        and inputs.is_verify
        and rows_per_request > 1
        and bs % rows_per_request == 0
        and (
            inputs.row_offset is None or inputs.row_offset % rows_per_request == 0
        )
        and (rows_per_chunk >= bs or rows_per_chunk % rows_per_request == 0)
    )
    publish = publish_blocks > 0
    if publish:
        published_blocks = torch.empty(
            (bs, publish_blocks), dtype=torch.int32, device=pos.device
        )
        published_counts = torch.empty(bs, dtype=torch.int32, device=pos.device)
    k = min(indexer.index_topk, width)
    for start in range(0, bs, rows_per_chunk):
        rows = slice(start, min(start + rows_per_chunk, bs))
        lengths = score_lens[rows]
        # A plan must not be the kernel right before the top-k that reads it,
        # so every plan is built ahead of the scores.
        plan = shared_plan if bs <= rows_per_chunk else None
        if plan is None:
            plan = plan_topk_v2(lengths)
        if publish:
            num_blocks = -(-lmax // block_size)
            block_lens = (-(-lengths // block_size)).clamp(0, num_blocks)
            block_plan = plan_topk_v2(block_lens)
        scores = fp4_index_logits_decode(
            q[rows],
            weights[rows],
            req_to_token,
            lengths,
            table,
            table.shape[1] // 68,
            req_indices=req[rows],
            compress_ratio=ratio,
            max_seq_len=lmax,
            # Compact candidate windows have no long invisible tail to bound.
            bounded_grid=blocks is None,
            prefix_only=True,
            candidate_blocks=blocks[rows] if blocks is not None else None,
            candidate_block_size=block_size,
            return_block_scores=publish,
            rows_per_group=rows_per_request,
            bits_decode=True,
            use_wgmma=True,
            uniform_groups=uniform_groups,
        )
        if publish:
            scores, block_scores = scores
            published_blocks[rows], published_counts[rows] = candidate_block_state(
                block_scores,
                lengths,
                topk_blocks=publish_blocks,
                block_size=block_size,
                block_lens=block_lens,
                plan=block_plan,
            )
            del block_scores
        selected = torch.empty((len(q[rows]), k), dtype=torch.int32, device=q.device)
        topk_transform_paged_v2(scores, lengths, None, selected, 1, plan, det_ties=True)
        finalize_candidate_topk(
            selected,
            scores,
            lengths,
            req_to_token,
            req[rows],
            inputs.out_page_indices[rows],
            None,
            ratio=ratio,
            candidate_blocks=blocks[rows] if blocks is not None else None,
            candidate_block_size=block_size,
        )
        # Release the large scratch before the next chunk allocates its own,
        # including when CUDA graph capture assigns private-pool storage.
        del scores, selected
    if not publish:
        return None
    return Sm90DecodeCandidates(
        ratio=ratio,
        block_size=block_size,
        blocks=published_blocks,
        counts=published_counts,
        topk_plan=plan_topk_v2(published_counts),
    )
