from __future__ import annotations

import os
import sys
from typing import Callable, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_xpu

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .utils import make_name


@cache_once
def _jit_topk_v1_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_v1"),
        *args,
        cuda_files=["deepseek_v4/topk_v1.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKKernel<{args}>::transform")],
    )


@cache_once
def _jit_topk_v2_module():
    return _load_topk_v2_module(det_ties=False)


@cache_once
def _jit_topk_v2_det_ties_module():
    return _load_topk_v2_module(det_ties=True)


_BF16_TOPK_MODE_ENV = "SGLANG_OPT_H200_INDEXER_BF16_TOPK_MODE"
_BF16_TOPK_MODE_WHITELIST = frozenset({"off", "bf16_13", "bf16_14"})
# Batch 8/9 H200 silicon crossover: <=64K regresses on BF16, while >=128K wins
# cleanly (recommended production mode: bf16_14; bf16_13 remains whitelisted).
BF16_TOPK_MIN_SEQ_LEN = 131072


def parse_bf16_topk_mode(raw: Optional[str]) -> str:
    """Validate and canonicalize Wave 7.2 native BF16 Top-K mode (strict whitelist).

    Default is 'off'. Recommended enabled mode is 'bf16_14' (also selected by
    boolean truthy values '1'/'true'/'yes'/'on'); 'bf16_13' remains whitelisted
    for explicit opt-in.

    IEEE-754 numeric contract for native BF16 Top-K v3:
      - Signed-zero: -0.0 is canonicalized to +0.0 (exact IEEE-754 equality;
        under det_ties=True, -0.0 and +0.0 break ties by lowest column index).
      - +inf: upper bound uses qNaN above +inf without upper-bin overflow.
      - NaN: all NaNs map below -inf and never enter selection on long rows
        (seq_len > topk); when fewer than topk valid non-NaN candidates exist,
        remaining slots receive literal -1 (bypassing out_offsets) with zero
        duplicate valid indices. Short rows (seq_len <= topk) follow stock
        index enumeration and rely on finalize_prefill_topk for NaN masking.
    """
    if raw is None:
        return "off"
    val = raw.strip().lower()
    if val in ("", "0", "false", "no", "none", "off"):
        return "off"
    if val in ("1", "true", "yes", "on", "bf16_14"):
        return "bf16_14"
    if val == "bf16_13":
        return "bf16_13"
    raise ValueError(
        f"Invalid {_BF16_TOPK_MODE_ENV}={raw!r}; allowed values are "
        f"{sorted(_BF16_TOPK_MODE_WHITELIST)} (or boolean 0/1)"
    )


def active_bf16_topk_mode() -> str:
    """Active Wave 7.2 BF16 Top-K mode from env (default 'off')."""
    return parse_bf16_topk_mode(os.getenv(_BF16_TOPK_MODE_ENV))


def active_bf16_topk_hist_bits() -> int:
    """Coarse radix width (14 or 13) for active BF16 Top-K mode (defaults to 14)."""
    return 13 if active_bf16_topk_mode() == "bf16_13" else 14


_W22_TOPK_BF16_13_HIST_BITS_HOOK: Optional[
    Callable[[torch.device], Optional[int]]
] = None


def _set_w22_topk_bf16_13_hist_bits_hook(
    hook: Optional[Callable[[torch.device], Optional[int]]],
) -> None:
    global _W22_TOPK_BF16_13_HIST_BITS_HOOK
    _W22_TOPK_BF16_13_HIST_BITS_HOOK = hook


def _retract_w22_topk_bf16_13_hook_on_fault(
    device: Optional[torch.device] = None,
) -> None:
    """Revoke global hook AND all process-wide Top-K BF16-13 authorization state."""
    global _W22_TOPK_BF16_13_HIST_BITS_HOOK
    _W22_TOPK_BF16_13_HIST_BITS_HOOK = None
    opt_mod = sys.modules.get("sglang.kernels.ops.attention.dsv4.topk_bf16_13_opt")
    if opt_mod is not None:
        retract_all = getattr(opt_mod, "_retract_all_on_runtime_failure", None)
        if callable(retract_all):
            try:
                retract_all()
                return
            except Exception:
                pass
        retract_fn = getattr(opt_mod, "_retract_device_on_runtime_failure", None)
        if callable(retract_fn):
            try:
                retract_fn(None)
            except Exception:
                pass


_w22_topk13_mod = sys.modules.get("sglang.kernels.ops.attention.dsv4.topk_bf16_13_opt")
_w22_topk13_installed_fn = getattr(
    _w22_topk13_mod, "w22_p_topk_bf16_13_hooks_installed", None
)
_w22_topk13_hook_fn = getattr(
    _w22_topk13_mod, "resolve_w22_p_topk_bf16_13_hist_bits", None
)
if (
    callable(_w22_topk13_installed_fn)
    and callable(_w22_topk13_hook_fn)
    and _w22_topk13_installed_fn()
):
    _set_w22_topk_bf16_13_hist_bits_hook(_w22_topk13_hook_fn)


def _load_topk_v2_bf16_module(*, det_ties: bool):
    args = make_cpp_args(is_arch_support_pdl())
    extra_cuda_cflags = []
    markers = list(args)
    if det_ties:
        extra_cuda_cflags.append("-DSGL_TOPK_DET_TIES=1")
        markers = ["det_ties", *markers]
    kernel = f"TopKBF16RaggedKernel<{args}>"
    return load_jit(
        make_name("topk_v2_bf16_v6"),
        *markers,
        extra_cuda_cflags=extra_cuda_cflags,
        cuda_files=["deepseek_v4/topk_v2_bf16.cuh"],
        cuda_wrappers=[("topk_transform_ragged_bf16", f"{kernel}::transform_ragged_bf16")],
    )


@cache_once
def _jit_topk_v2_bf16_module():
    return _load_topk_v2_bf16_module(det_ties=False)


@cache_once
def _jit_topk_v2_bf16_det_ties_module():
    return _load_topk_v2_bf16_module(det_ties=True)


def topk_transform_ragged_v2_bf16(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    det_ties: bool = False,
    hist_bits: int = 14,
) -> None:
    """Native BF16 ragged Top-K v6 with 14-bit (64 KiB, recommended) or 13-bit
    (32 KiB) radix histogram.

    Validates CUDA device consistency and normalizes both row-stride (multiple
    of 8 BF16 elems = 16 B) AND base-pointer (data_ptr() % 16 == 0) alignment
    prior to launching 128-bit vectorized loads.
    """
    if hist_bits not in (13, 14):
        raise ValueError(f"hist_bits must be 13 or 14, got {hist_bits!r}")
    assert scores.is_cuda, f"BF16 Top-K requires CUDA scores, got {scores.device}"
    assert scores.ndim == 2 and scores.dtype == torch.bfloat16 and scores.stride(1) == 1
    dev = scores.device
    for name, tensor in (
        ("seq_lens", seq_lens),
        ("out_offsets", out_offsets),
        ("out_indices", out_indices),
        ("row_starts", row_starts),
    ):
        if tensor is not None:
            assert tensor.is_cuda and tensor.device == dev, (
                f"BF16 Top-K requires {name} on {dev}, got {tensor.device}"
            )
    rows, width = scores.shape
    needs_realign = scores.stride(0) % 8 != 0 or (
        rows > 0 and width > 0 and int(scores.data_ptr()) % 16 != 0
    )
    if needs_realign:
        padded_w = ((width + 7) // 8) * 8
        padded = torch.empty(
            (rows, padded_w), dtype=scores.dtype, device=scores.device
        )
        if rows > 0 and width > 0:
            padded[:, :width].copy_(scores)
            if padded_w > width:
                padded[:, width:].fill_(float("-inf"))
        scores = padded[:, :width]
    module = (
        _jit_topk_v2_bf16_det_ties_module() if det_ties else _jit_topk_v2_bf16_module()
    )
    module.topk_transform_ragged_bf16(
        scores, seq_lens, row_starts, out_offsets, out_indices, hist_bits
    )


def _load_topk_v2_module(*, det_ties: bool):
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    args = make_cpp_args(is_arch_support_pdl())
    # Enable each cluster path only when its occupancy probe reports capacity.
    extra_cuda_cflags = []
    if is_arch_support_pdl():  # set the persistent cluster size after hopper
        for cluster_size, occupancy in ((8, 2), (16, 1)):
            try:
                max_active_clusters = get_max_active_clusters(
                    cluster_size, occupancy=occupancy
                )
            except NoSchedulableClustersError:
                max_active_clusters = 0
            extra_cuda_cflags.append(
                f"-DSGL_TOPK_V2_MAX_C{cluster_size}_OCC{occupancy}={max_active_clusters}"
            )
    kernel = f"TopKKernel<{args}>"
    wrappers = [
        ("topk_transform_paged", f"{kernel}::transform_paged"),
        ("topk_transform_ragged", f"{kernel}::transform_ragged"),
        ("topk_plan", f"{kernel}::plan"),
        ("topk_transform_kpool", f"{kernel}::transform_kpool"),
        ("topk_transform_kpool_ragged", f"{kernel}::transform_kpool_ragged"),
    ]
    if is_hip_runtime():
        # transform_packed only exists under USE_ROCM, see topk_v2.cuh
        wrappers.append(("topk_transform_packed", f"{kernel}::transform_packed"))
    markers = list(args)
    if det_ties:
        extra_cuda_cflags.append("-DSGL_TOPK_DET_TIES=1")
        markers = ["det_ties", *markers]
    return load_jit(
        make_name("topk_v2"),
        *markers,
        extra_cuda_cflags=extra_cuda_cflags,
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=wrappers,
    )


@cache_once
def _jit_topk_bf16_small_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_bf16_small"),
        *args,
        cuda_files=["deepseek_v4/topk_bf16_small.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKBF16Kernel<{args}>::transform")],
    )


def topk_transform_bf16_small(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
) -> None:
    """bf16 top-k for rows of at most 16384 scores (the DeepSeek-V4.1 sparse
    indexer's consumer rows), fused with a page-table transform.

    Row ``b`` selects the ``k = out_page_indices.shape[1]`` best of its first
    ``seq_lens[b]`` scores (``k`` at most 2048); a selected index ``i`` is
    written as ``page_table[b, i // page_size] * page_size + i % page_size``,
    in no particular order, and ``-1`` fills the slots past
    ``min(k, seq_lens[b])``. Selection is exact (two radix passes over the raw
    bf16 bytes locate the k-th largest value); which of the elements equal to
    it fill the last slots is arbitrary. NaN scores are not supported.
    """
    _jit_topk_bf16_small_module().topk_transform(
        scores, seq_lens, page_table, out_page_indices, page_size
    )


def topk_transform_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    if is_hip_runtime():
        torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    elif is_xpu():
        torch.ops.sgl_kernel.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    else:
        module = _jit_topk_v1_module()
        module.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )


# metadata is (batch+1, 2) int32: row 0 = {cluster_threshold, num_cluster_items};
# rows 1..N = {batch_id, seq_len} of items routed to the persistent cluster pool.
_PLAN_METADATA_INTS_PER_BATCH = 2


def plan_topk_v2(
    seq_lens: torch.Tensor,
    static_threshold: int = -1,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Preprocess the per-batch routing plan for :func:`topk_transform_paged_v2`.
    NOTE: every entry of ``seq_lens`` must be NON-NEGATIVE.

    :param static_threshold: If a batch item has `seq_len` > `static_threshold`,
                             prefer the cluster implementation.
                             Negative number means internal heuristic.
    """
    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]
    metadata = (
        seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH)
        if out is None
        else out
    )
    module.topk_plan(seq_lens, metadata, static_threshold)
    return metadata


def topk_v2_plan_is_written(seq_lens: torch.Tensor) -> bool:
    """Whether :func:`plan_topk_v2` writes a plan for these lengths. Small
    batches and devices without clusters leave the plan buffer untouched."""
    probe = torch.full(
        (seq_lens.shape[0] + 1, _PLAN_METADATA_INTS_PER_BATCH),
        -1,
        dtype=torch.int32,
        device=seq_lens.device,
    )
    _jit_topk_v2_module().topk_plan(seq_lens, probe, -1)
    return probe[0, 1].item() != -1


def topk_transform_ragged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    det_ties: bool = False,
) -> None:
    """Ragged (prefill) fused top-k for a contiguous-KV score matrix.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks =
    row_starts[i]``, 0 when ``row_starts`` is omitted) and writes
    ``selected_position + out_offsets[i]`` into ``out_indices``, ``-1`` padded.
    With the production convention ``out_offsets == row_starts`` that is the
    column index itself, i.e. the token's slot in the batch's flattened KV.

    Unlike :func:`topk_transform_paged_v2` this needs no page table and no plan
    (the cluster path only pays off for very few rows, and prefill has many).

    NOTE: ``scores`` is written in place -- the <= 3 columns ahead of each
    row's window that the 16-byte-aligned read base pulls in are masked out.
    They are invalid for that row and the buffer must have no other consumer.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    ``det_ties`` (CUDA) keeps the lowest positions among exact copies of the
    k-th score instead of an arrival-order subset.
    """
    if scores.dtype == torch.bfloat16 and not is_xpu():
        if scores.shape[1] >= BF16_TOPK_MIN_SEQ_LEN:
            hist_bits_hook = _W22_TOPK_BF16_13_HIST_BITS_HOOK
            if hist_bits_hook is None:
                hist_bits = active_bf16_topk_hist_bits()
            else:
                try:
                    hist_bits = hist_bits_hook(scores.device)
                except Exception:
                    _retract_w22_topk_bf16_13_hook_on_fault(scores.device)
                    raise
                if hist_bits is None:
                    hist_bits = active_bf16_topk_hist_bits()
            topk_transform_ragged_v2_bf16(
                scores,
                seq_lens,
                out_offsets=out_offsets,
                out_indices=out_indices,
                row_starts=row_starts,
                det_ties=det_ties,
                hist_bits=hist_bits,
            )
            return
        # Short rows (< 128K) route back to stock FP32 topk_v2 to eliminate
        # 16K/32K/64K BF16 histogram overhead while keeping >=128K gains.
        width = scores.shape[1]
        aligned_w = ((width + 3) // 4) * 4
        if aligned_w == width:
            scores = scores.to(torch.float32).contiguous()
        else:
            padded = torch.empty(
                (scores.shape[0], aligned_w), dtype=torch.float32, device=scores.device
            )
            padded[:, :width].copy_(scores)
            scores = padded[:, :width]
    if is_xpu():
        torch.ops.sgl_kernel.topk_transform_ragged(
            scores,
            seq_lens,
            out_indices,
            out_offsets,
            row_starts,
        )
        return
    module = _jit_topk_v2_det_ties_module() if det_ties else _jit_topk_v2_module()
    module.topk_transform_ragged(scores, seq_lens, row_starts, out_offsets, out_indices)


def topk_transform_paged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
    out_raw_indices: Optional[torch.Tensor] = None,
    det_ties: bool = False,
) -> None:
    """Fused top-k + optional page-table transform (DeepSeek-V4 top-k v2 kernel).

    Output mode is chosen from ``page_tables`` and ``out_raw_indices`` and
    resolved to a device-side template parameter, so an unused page-table gather
    is compiled out rather than skipped at runtime:

    * ``page_tables=None`` -- ``out_page_indices`` receives the raw selected
      indices and no page table is read.
    * ``page_tables`` given -- ``out_page_indices`` receives the page-table
      transform of them.
    * Both outputs given -- ``out_page_indices`` receives the page-table
      transform and ``out_raw_indices`` receives the selected raw indices.

    For the packed (DSA extend prefill) layout see
    :func:`topk_transform_packed_v2`.

    NOTE: every entry of `seq_lens` must be NON-NEGATIVE, and `metadata` must
    come from :func:`plan_topk_v2` over the same `seq_lens` values.
    A length of 0 is the valid way to express "no tokens": the row takes the
    trivial path and the output is guaranteed to be all -1. ``det_ties`` (CUDA)
    as for :func:`topk_transform_ragged_v2`; the plan does not depend on it.
    """
    if is_xpu():
        if out_raw_indices is not None:
            topk_transform_paged(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
            return
        torch.ops.sgl_kernel.topk_transform_paged(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            metadata,
        )
        return
    module = _jit_topk_v2_det_ties_module() if det_ties else _jit_topk_v2_module()
    module.topk_transform_paged(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        metadata,
        out_raw_indices,
    )


def topk_transform_kpool_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    metadata: torch.Tensor,
    *,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """GLM k-pool top-k over per-pool scores, fused with pool expansion, the
    ``token_seq_lens % pool_size`` tail and the page-table or offset transform.

    ``metadata`` is :func:`plan_topk_v2` over ``pool_lens``.
    """
    _jit_topk_v2_module().topk_transform_kpool(
        scores,
        pool_lens,
        token_seq_lens,
        page_table,
        out_offsets,
        out,
        page_size,
        pool_size,
        metadata,
    )


def topk_transform_kpool_ragged_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """Ragged (prefill) :func:`topk_transform_kpool_v2`: row ``i`` selects among
    ``scores[i, ks : ks + pool_lens[i]]`` (``ks = row_starts[i]``, 0 when omitted);
    no plan is needed.

    NOTE: ``scores`` is written in place, as in :func:`topk_transform_ragged_v2`.
    """
    _jit_topk_v2_module().topk_transform_kpool_ragged(
        scores,
        pool_lens,
        row_starts,
        token_seq_lens,
        page_table,
        page_table_row_index,
        out_offsets,
        out,
        page_size,
        pool_size,
    )


def topk_transform_packed_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    *,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
) -> None:
    """Packed (DSA extend prefill) fused top-k + page-table transform.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]``
    (``ks = row_starts[i]``) and writes the page-table transform of the selected
    row-local positions into ``out_page_indices``, ``-1`` padded. Prefill expands
    one request into many query-token rows, so ``row_to_batch[i]`` (optional,
    ``(rows,)`` int32) names the ``page_tables`` row of the request row ``i``
    belongs to; omitting it indexes the table by score row. ``row_to_batch`` is
    not range-checked.

    This is :func:`topk_transform_ragged_v2` with a page-table output instead of
    an additive offset. Like ragged, it dispatches the implementation per row at
    runtime, so it needs no plan and no :func:`plan_topk_v2` metadata.

    NOTE: ``scores`` is MODIFIED IN PLACE -- the <= 3 columns ahead of each row's
    window that the 16-byte-aligned read base pulls in are masked out. They are
    invalid for that row and the buffer must have no other consumer, so do not
    pass a view with overlapping rows.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.

    ROCm only: the kernel is compiled under ``USE_ROCM`` so that CUDA and XPU
    builds are untouched. Nothing in it is AMD-specific -- no non-ROCm caller
    produces this layout today.
    """
    assert is_hip_runtime(), "topk_transform_packed_v2 is compiled under USE_ROCM only"
    module = _jit_topk_v2_module()
    module.topk_transform_packed(
        scores,
        seq_lens,
        row_starts,
        page_tables,
        out_page_indices,
        page_size,
        row_to_batch,
    )


def topk_transform_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    """Top-``k`` (``k = out_indices.shape[1]``) of each row of the bf16 sparse
    ``logits`` within its first ``valid_lens[b]`` columns, ``-1`` padded, unordered;
    column ``j`` is written as ``blocks[b, j // 8] * 8 + j % 8``: pool slots for the
    published blocks as pool slots / 8, compressed positions for logical ids."""
    topk_transform_bf16_small(
        logits, valid_lens, blocks, out_indices, CANDIDATE_BLOCK_SIZE
    )
