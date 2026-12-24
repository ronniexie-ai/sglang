"""DeepSeek-V4.1 decode attention on SM90 (dsv41_sm90 "decode").

The H20 tile schedule for FlashMLA's legacy sparse decode, and the DSpark draft
rows of a request packed into one FlashMLA row. Neither is bitwise to the stock
path: another split-KV partition changes the combine, by at most one bf16 ulp of
a row's largest output on H20, with the same error against an fp64 reference.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Callable, Optional, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

# The JIT scheduler stages its schedules in 48 KB of shared memory.
_SCHED_MAX_BATCH = 1024
# Devices the scheduler's cost model was fitted on (one 78-SM die); others keep
# FlashMLA's own schedule unless explicitly opted in on verified H200 132-SM SM90.
_SCHED_DEVICES = ("NVIDIA H20", "NVIDIA H20-3e")
_H200_DEVICE_NAME_PREFIX = "NVIDIA H200"
_H200_SM_COUNT = 132
_H200_CAPABILITY = (9, 0)
# Safe non-negative integer upper bound per cost weight (in 0.1 us units) so
# int32_t conversion and per-partition linear makespan scoring cannot overflow.
_H200_MAX_COST_VALUE = 100_000
_INT32_MAX = (1 << 31) - 1
# Proportional H200 (132-SM, 4.8 TB/s) starting cost model in 0.1 us units
# (per 64-tok block, per piece, per split piece, once on combine). Refit on
# H200 silicon via SGLANG_OPT_H200_FLASHMLA_SCHED_COST="b,p,s,c" if needed.
_H200_DEFAULT_COST: Tuple[int, int, int, int] = (40, 18, 18, 35)
_H200_DEFAULT_OVERHEADS: Tuple[int, ...] = (5, 3, 2, 1)
_LOGGED_H200_FLASHMLA_SCHED = False
# FlashMLA's SM90 sparse decode takes these head counts only.
_DECODE_HEADS = (64, 128)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _device_props(device_index: int) -> Tuple[str, int, int, int]:
    props = torch.cuda.get_device_properties(device_index)
    name = str(getattr(props, "name", "") or "")
    if not name:
        name = str(torch.cuda.get_device_name(device_index))
    major = int(getattr(props, "major", 0))
    minor = int(getattr(props, "minor", 0))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    return (name, major, minor, sm_count)


def _resolve_cuda_device_index(device) -> Optional[int]:
    if isinstance(device, bool):
        return None
    if isinstance(device, int):
        return device if device >= 0 else None
    if isinstance(device, str):
        try:
            device = torch.device(device)
        except Exception:
            return None
    if device is not None:
        if getattr(device, "type", None) != "cuda":
            return None
        idx = getattr(device, "index", None)
        if idx is not None:
            return int(idx)
    cur_fn = getattr(getattr(torch, "cuda", None), "current_device", None)
    if not callable(cur_fn):
        return None
    try:
        return int(cur_fn())
    except Exception:
        return None


def _is_h200_132sm_sm90(device: torch.device) -> bool:
    """Strict triple-lock hardware gate matching WOA v3: real NVIDIA H200
    (excluding H20/H20-3e/H100/B200/NVL), SM90 capability ``(9, 0)``, and
    exact ``132`` SMs. All other devices safely fall back."""
    idx = _resolve_cuda_device_index(device)
    if idx is None:
        return False
    try:
        name, major, minor, sm_count = _device_props(idx)
    except Exception:
        return False
    return (
        _H200_DEVICE_NAME_PREFIX in name
        and "NVL" not in name.upper()
        and (major, minor) == _H200_CAPABILITY
        and sm_count == _H200_SM_COUNT
    )


def _parse_strict_int_csv(env_name: str, raw: str) -> Tuple[int, ...]:
    """Parse a non-empty comma-separated list of integers, strictly rejecting
    any empty field (e.g. ``'5,,3'``, ``',5'``, ``'5,'``) or non-integer token."""
    parts = raw.split(",")
    vals = []
    for part in parts:
        tok = part.strip()
        if not tok:
            raise ValueError(
                f"Invalid {env_name}={raw!r}: empty CSV field is not allowed"
            )
        try:
            vals.append(int(tok))
        except ValueError as exc:
            raise ValueError(
                f"Invalid {env_name}={raw!r}: {tok!r} is not a valid integer"
            ) from exc
    return tuple(vals)


def _h200_flashmla_sched_enabled() -> bool:
    """Opt-in Wave 8 switch enabling parallel sparse FlashMLA metadata + 132-SM
    split-KV overhead selection on verified H200 (132-SM, SM90). Default OFF."""
    raw = os.getenv("SGLANG_OPT_H200_FLASHMLA_SPARSE_SCHED", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_FLASHMLA_SPARSE_SCHED={raw!r}: expected 0/1/true/false"
    )


def _h200_flashmla_sched_overheads() -> Tuple[int, ...]:
    """Candidate overhead list (1..4 ints in [0, 16]).

    - ``"5"``: single stock overhead candidate; expected to match stock
      FlashMLA greedy scheduling on the locked legacy ABI (H200 output parity
      to be verified on silicon).
    - Default ``"5,3,2,1"``: enables multi-candidate 132-SM split-KV
      rebalancing; alters split-KV reduction partitioning (per-element and
      row-normalized numerical error vs stock/FP64 to be verified on H200).
    """
    raw = os.getenv("SGLANG_OPT_H200_FLASHMLA_SCHED_OVERHEADS", "").strip()
    if not raw:
        return _H200_DEFAULT_OVERHEADS
    vals = _parse_strict_int_csv("SGLANG_OPT_H200_FLASHMLA_SCHED_OVERHEADS", raw)
    if not (1 <= len(vals) <= 4) or any(v < 0 or v > 16 for v in vals):
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_FLASHMLA_SCHED_OVERHEADS={raw!r}: "
            "expected 1..4 integers in [0, 16]"
        )
    return vals


def _h200_flashmla_sched_cost() -> Tuple[int, int, int, int]:
    """Optional 4-int CSV override for H200 cost model (block,piece,split,combine).

    Each weight is strictly validated and bounded to ``[0, 100_000]`` so the
    underlying ``int32_t`` FFI cast and linear scoring arithmetic cannot overflow.
    """
    raw = os.getenv("SGLANG_OPT_H200_FLASHMLA_SCHED_COST", "").strip()
    if not raw:
        return _H200_DEFAULT_COST
    vals = _parse_strict_int_csv("SGLANG_OPT_H200_FLASHMLA_SCHED_COST", raw)
    if len(vals) != 4 or any(v < 0 or v > _H200_MAX_COST_VALUE for v in vals):
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_FLASHMLA_SCHED_COST={raw!r}: "
            f"expected 4 integers in [0, {_H200_MAX_COST_VALUE}]"
        )
    return vals  # type: ignore[return-value]


def _sched_score_fits_int32(
    *,
    b: int,
    topk: int,
    extra_topk: int,
    num_sm_parts: int,
    overheads: Tuple[int, ...],
    cost: Tuple[int, int, int, int],
) -> bool:
    """Verify worst-case per-partition linear score stays strictly below INT32_MAX."""
    blk = 64
    if extra_topk > 0:
        blocks_per_req = (topk + blk - 1) // blk + (extra_topk + blk - 1) // blk
    else:
        blocks_per_req = (max(topk, 1) + blk - 1) // blk
    max_total = b * blocks_per_req
    max_ov = max(overheads)
    max_payload = (max_total + b * max_ov + num_sm_parts - 1) // num_sm_parts + max_ov
    worst_score = max_payload * cost[0] + b * cost[1] + max(b, 2) * cost[2] + cost[3]
    return worst_score < _INT32_MAX


def flashmla_sched_tuned(device: torch.device) -> bool:
    idx = _resolve_cuda_device_index(device)
    if idx is None:
        return False
    try:
        name = _device_props(idx)[0]
    except Exception:
        name = ""
    if name in _SCHED_DEVICES:
        return True
    if not _h200_flashmla_sched_enabled():
        return False
    # Fail-fast at attention backend initialization on any malformed H200
    # OVERHEADS / COST env var before the first forward or graph capture.
    _h200_flashmla_sched_overheads()
    _h200_flashmla_sched_cost()
    return _is_h200_132sm_sm90(device)


def fill_flashmla_sched_meta(
    flashmla_metadata,
    *,
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
) -> None:
    """Hand an unscheduled FlashMLASchedMeta the SM90 cost-model schedule, so the
    legacy decode skips its own get_mla_metadata_kernel; other shapes keep it.

    Note: ``flashmla_sparse_sched_meta`` allocates ``meta`` and ``num_splits``
    tensors (managed by the CUDA graph pool during graph capture).
    """
    global _LOGGED_H200_FLASHMLA_SCHED
    if (
        flashmla_metadata is None
        or flashmla_metadata.tile_scheduler_metadata is not None
        or topk_length is None
    ):
        return
    b, s_q, h_q = q.shape[0], q.shape[1], q.shape[2]
    if s_q != 1 or h_q not in _DECODE_HEADS or b > _SCHED_MAX_BATCH:
        return
    from sglang.kernels.ops.attention.dsv4.flashmla_sparse_sched import (
        DEFAULT_COST,
        DEFAULT_OVERHEADS,
        flashmla_sparse_sched_meta,
    )

    is_h200 = _is_h200_132sm_sm90(q.device)
    if is_h200:
        if not _h200_flashmla_sched_enabled():
            return
        overheads = _h200_flashmla_sched_overheads()
        cost = _h200_flashmla_sched_cost()
        if not _LOGGED_H200_FLASHMLA_SCHED:
            _LOGGED_H200_FLASHMLA_SCHED = True
            logger.info(
                "[W8-D1-FLASHMLA-SCHED] Enabled H200 132-SM SM90 parallel sparse "
                "FlashMLA scheduler (overheads=%s, cost=%s, stock_overhead_only=%s).",
                overheads,
                cost,
                overheads == (5,),
            )
    else:
        overheads = DEFAULT_OVERHEADS
        cost = DEFAULT_COST

    # Legacy Decode_Sm90_Impl::get_meta: num_sm_parts = num_sms / s_q / (h_q / 64).
    dev_idx = _resolve_cuda_device_index(q.device)
    if dev_idx is None:
        return
    num_sm_parts = max(_num_sms(dev_idx) // (h_q // 64), 1)
    topk = indices.shape[-1]
    extra_topk = 0 if extra_indices is None else extra_indices.shape[-1]
    if is_h200 and not _sched_score_fits_int32(
        b=b,
        topk=topk,
        extra_topk=extra_topk,
        num_sm_parts=num_sm_parts,
        overheads=overheads,
        cost=cost,
    ):
        return
    meta, num_splits = flashmla_sparse_sched_meta(
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        topk=topk,
        extra_topk=extra_topk,
        num_sm_parts=num_sm_parts,
        overheads=overheads,
        cost=cost,
        # Same schedule as the per-request walk; on H20 from 6 rows up 0.4-28 us
        # faster per call (b=384 SWA128+512: 29.5 -> 12.2 us), 0.3 us slower at 1.
        per_part=True,
    )
    flashmla_metadata.tile_scheduler_metadata = meta
    flashmla_metadata.num_splits = num_splits


def packed_draft_rows_per_req(*, rows_per_req: int, num_heads: int) -> int:
    """Draft rows per FlashMLA row when the rows' heads fit one decode row, else 0."""
    if num_heads >= _DECODE_HEADS[0] or rows_per_req * num_heads > _DECODE_HEADS[-1]:
        return 0
    return rows_per_req


class PackedDraftSwa(msgspec.Struct, frozen=True):
    """One SWA index set per request, shared by the draft layers of a forward."""

    # The forward's swa_page_indices these were cut from; every forward assigns
    # a new tensor, while a draft metadata object outlives warmup into capture.
    source: torch.Tensor
    indices: torch.Tensor
    topk_lengths: torch.Tensor
    flashmla_metadata: object


def forward_packed_draft(
    *,
    flash_mla_with_kvcache: Callable,
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_page_indices: torch.Tensor,
    swa_topk_lengths: torch.Tensor,
    attn_sink: torch.Tensor,
    rows_per_req: int,
    cached: Optional[PackedDraftSwa],
    source: torch.Tensor,
    head_dim_v: int,
    softmax_scale: float,
    tuned_sched: bool,
) -> tuple[torch.Tensor, PackedDraftSwa]:
    """q [rows, 1, H, D] -> o [rows, H, Dv]. The draft rows of a request attend
    one SWA index set, so request r runs as one FlashMLA row whose heads are
    [row 0 heads | row 1 heads | ...] zero-padded to 64 or 128."""
    from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata

    rows, _, heads, dim = q.shape
    assert rows % rows_per_req == 0, (rows, rows_per_req)
    reqs = rows // rows_per_req
    packed_heads = rows_per_req * heads
    padded_heads = next(h for h in _DECODE_HEADS if packed_heads <= h)
    q_packed = q.new_zeros(reqs, 1, padded_heads, dim)
    q_packed[:, 0, :packed_heads].copy_(q.reshape(reqs, packed_heads, dim))
    sink = attn_sink.new_zeros(padded_heads)
    sink[:packed_heads].copy_(attn_sink[:heads].repeat(rows_per_req))
    if cached is None or cached.source is not source:
        cached = PackedDraftSwa(
            source=source,
            indices=swa_page_indices[::rows_per_req].contiguous(),
            topk_lengths=swa_topk_lengths[::rows_per_req].contiguous(),
            flashmla_metadata=get_mla_metadata()[0],
        )
    if tuned_sched:
        fill_flashmla_sched_meta(
            cached.flashmla_metadata,
            q=q_packed,
            indices=cached.indices,
            topk_length=cached.topk_lengths,
            extra_indices=None,
            extra_topk_length=None,
        )
    o = flash_mla_with_kvcache(
        q=q_packed,
        k_cache=swa_k_cache,
        head_dim_v=head_dim_v,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=cached.flashmla_metadata,
        softmax_scale=softmax_scale,
        is_fp8_kvcache=True,
        indices=cached.indices,
        topk_length=cached.topk_lengths,
        attn_sink=sink,
    )[0]
    return o[:, 0, :packed_heads].reshape(rows, heads, o.shape[-1]), cached
