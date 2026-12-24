"""The V4.1 indexer backends on SM90 behind ``dsv41_sm90_on("indexer")``: FP8
prefill scoring (``sm90_prefill``) and the compact-candidate decode / verify
indexer (``sm90_decode``); anything they do not cover keeps the upstream path."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    select_candidate_block_ids_from_block_max,
)

from .dense_blocks import BlockIds, DenseBlocksBackend
from .full_topk import FullTopKIndexer
from .sm90_decode import (
    Sm90DecodeCandidates,
    publishes_compact,
    sm90_decode_lmax,
    sm90_decode_supported,
    sm90_decode_topk,
)
from .sm90_prefill import (
    consume_sm90_prefill_chunk,
    sm90_prefill_requests,
    sm90_prefill_supported,
    write_sm90_prefill_topk,
)
from .types import DecodeInputs, PrefillInputs


class Sm90FullTopKIndexer(FullTopKIndexer):
    def topk_prefill(self, inputs: PrefillInputs) -> None:
        if not sm90_prefill_supported(inputs):
            super().topk_prefill(inputs)
            return
        requests = sm90_prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            allow_w19_k128=True,
        )
        for request, chunks in requests:
            for chunk in chunks:
                write_sm90_prefill_topk(inputs, request, chunk, mask_scores=False)
                # Free this chunk's scores before the generator scores the next one.
                del chunk

    def topk_decode(self, inputs: DecodeInputs) -> None:
        if not sm90_decode_supported(inputs):
            super().topk_decode(inputs)
            return
        sm90_decode_topk(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
        )


def _w22_stock_publish_subchunk_rows(block_size: int) -> int:
    """Bounded row subchunk size for stock ``select_candidate_block_ids`` on W22 #70 chunks.

    Uses ``16`` rows for ``block_size >= 8`` (non-multiple of 64, e.g. live ``L20 bs=8``),
    and ``8`` rows for ``block_size < 8`` or ``block_size % 64 == 0`` scorer-fallback
    chunks (bounding unaligned ``F.pad`` to ``<= 16 MiB`` at 1M context).
    """
    if block_size < 8 or (block_size >= 64 and (block_size % 64) == 0):
        return 8
    return 16


def _select_candidate_block_ids_subchunked(
    scores: torch.Tensor,
    lens: torch.Tensor,
    *,
    topk_blocks: int,
    block_size: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run stock ``select_candidate_block_ids`` in bounded row subchunks so peak
    temporary HBM (``F.pad`` / ``amax`` / ``masked_fill`` / ``topk``) stays
    strictly within the 1,024 MiB chunk budget alongside live ``scores`` + ``block_max``.

    When ``out`` is supplied (a zero-copy slice view of preallocated batch ``blocks``),
    writes each subchunk directly into ``out[r0:r1, :k_out]`` with zero per-chunk
    ``[n_rows, k_out]`` temporary allocation.
    """
    n_rows = int(scores.shape[0])
    width = int(scores.shape[1])
    num_blocks = (width + block_size - 1) // block_size
    k_out = min(topk_blocks, num_blocks)
    if n_rows == 0 or k_out == 0:
        if out is not None:
            return out
        return torch.empty((n_rows, k_out), dtype=torch.int32, device=scores.device)
    sub_rows = _w22_stock_publish_subchunk_rows(block_size)
    if n_rows <= sub_rows:
        sub_ids = select_candidate_block_ids(
            scores,
            lens[:, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        if out is not None:
            out[:, :k_out] = sub_ids
            del sub_ids
            return out
        return sub_ids
    target = (
        out
        if out is not None
        else torch.empty((n_rows, k_out), dtype=torch.int32, device=scores.device)
    )
    for r0 in range(0, n_rows, sub_rows):
        r1 = min(n_rows, r0 + sub_rows)
        sub_ids = select_candidate_block_ids(
            scores[r0:r1],
            lens[r0:r1, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        target[r0:r1, :k_out] = sub_ids
        del sub_ids
    return target


class Sm90DenseBlocksBackend(DenseBlocksBackend):
    def publish_decode(self, inputs: DecodeInputs):
        compact = sm90_decode_supported(inputs) and publishes_compact(
            lmax=sm90_decode_lmax(inputs, self.req_to_token),
            topk_blocks=self.topk_blocks,
            block_size=self.block_size,
        )
        if not compact:
            return super().publish_decode(inputs)
        return sm90_decode_topk(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            publish_blocks=self.topk_blocks,
            block_size=self.block_size,
        )

    def consume_decode(self, inputs: DecodeInputs, published) -> None:
        # Consumers follow their source: ratios 1 and 2 can straddle the
        # compact capacity threshold in the same forward.
        if not isinstance(published, Sm90DecodeCandidates):
            super().consume_decode(inputs, published)
            return
        sm90_decode_topk(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidates=published,
        )

    def publish_prefill(self, inputs: PrefillInputs) -> BlockIds:
        if not sm90_prefill_supported(inputs):
            return super().publish_prefill(inputs)
        ratio = inputs.compress_ratio
        publish_max_width = 0
        has_w22_candidate_req = False
        from sglang.kernels.ops.attention.dsv4.topk import BF16_TOPK_MIN_SEQ_LEN
        from . import sm90_prefill as _sm90_prefill_mod

        for num_req_rows, seq_len in zip(
            inputs.rows_per_request, inputs.seq_lens_cpu
        ):
            lc_req = seq_len // ratio
            if lc_req > 0 and num_req_rows > 0:
                n_blk_req = (lc_req + self.block_size - 1) // self.block_size
                w_req = min(self.topk_blocks, n_blk_req)
                if w_req > publish_max_width:
                    publish_max_width = w_req
                if lc_req >= BF16_TOPK_MIN_SEQ_LEN:
                    has_w22_candidate_req = True

        total_pos_rows = int(inputs.positions.shape[0])
        retained_output_bytes = (
            12 * total_pos_rows
            + 4 * total_pos_rows * publish_max_width
            + _sm90_prefill_mod._w22_retained_zero_offsets_bytes(inputs, ratio)
        )
        bm_hooks = _sm90_prefill_mod._W22_BLOCKMAX_HOOKS
        w22_batch_feasible = False
        if (
            bm_hooks is not None
            and has_w22_candidate_req
            and ratio in (1, 2)
            and not getattr(inputs.indexer, "uses_candidates", False)
            and self.block_size > 0
            and inputs.positions.is_cuda
            and retained_output_bytes + _sm90_prefill_mod._W22_PUBLISH_RESERVE_BYTES
            < _sm90_prefill_mod._SCORE_BUDGET_BYTES
        ):
            from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
                bf16_topk_enabled,
            )

            if bf16_topk_enabled():
                raw_heads = getattr(
                    inputs.indexer,
                    "n_heads",
                    getattr(inputs.indexer, "index_n_heads", 32),
                )
                num_heads = (
                    int(raw_heads)
                    if isinstance(raw_heads, int)
                    and not isinstance(raw_heads, bool)
                    and raw_heads > 0
                    else 32
                )
                all_req_ok = True
                any_w22_enabled = False
                for num_req_rows, seq_len in zip(
                    inputs.rows_per_request, inputs.seq_lens_cpu
                ):
                    lc_req = seq_len // ratio
                    if lc_req <= 0 or num_req_rows <= 0:
                        continue
                    req_k = min(int(inputs.indexer.index_topk), lc_req)
                    use_bf16_req = lc_req >= BF16_TOPK_MIN_SEQ_LEN
                    req_w22 = False
                    if use_bf16_req:
                        try:
                            req_w22 = bool(
                                bm_hooks.enabled_for_request(
                                    compress_ratio=ratio,
                                    use_bf16=True,
                                    lc=lc_req,
                                    device=inputs.positions.device,
                                    is_candidate_source=bool(
                                        getattr(
                                            inputs.indexer,
                                            "is_candidate_source",
                                            False,
                                        )
                                    ),
                                    uses_candidates=False,
                                    allow_publish=True,
                                    candidate_block_size=self.block_size,
                                )
                            )
                            if req_w22:
                                any_w22_enabled = True
                                b_kw: dict[str, object] = {
                                    "k": req_k,
                                    "num_heads": num_heads,
                                    "publish": True,
                                }
                                if self.topk_blocks > 0:
                                    b_kw["topk_blocks"] = int(self.topk_blocks)
                                if self.block_size > 0:
                                    b_kw["candidate_block_size"] = int(self.block_size)
                                if retained_output_bytes > 0:
                                    b_kw["retained_output_bytes"] = int(
                                        retained_output_bytes
                                    )
                                r_w22, s_w22 = bm_hooks.budget(lc_req, **b_kw)
                                if r_w22 <= 0 or s_w22 <= 0:
                                    all_req_ok = False
                                    break
                        except BaseException as exc:
                            if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                                dev_idx = getattr(inputs.positions.device, "index", None)
                                _sm90_prefill_mod._retract_w22_blockmax_device(
                                    int(dev_idx) if dev_idx is not None else None
                                )
                            raise
                    # Verify batch-aware stock budget fits (covers non-W22 FP32
                    # requests AND post-retraction BF16 requests in this batch).
                    r_st, s_st = _sm90_prefill_mod._w22_batch_stock_chunk_budget(
                        lc_req,
                        k=req_k,
                        num_heads=num_heads,
                        use_bf16=use_bf16_req,
                        retained_output_bytes=retained_output_bytes,
                        topk_blocks=self.topk_blocks,
                        candidate_block_size=self.block_size,
                    )
                    if r_st <= 0 or s_st <= 0:
                        all_req_ok = False
                        break
                w22_batch_feasible = any_w22_enabled and all_req_ok

        blocks: Optional[torch.Tensor] = None
        if w22_batch_feasible:
            # Pre-allocate ONE batch output tensor up front ONLY after verifying
            # every request fits <= 1,024 MiB (ZERO `picked` accumulation, ZERO
            # final-assembly 2x peak, ZERO oversized pre-allocation).
            blocks = torch.full(
                (total_pos_rows, publish_max_width),
                -1,
                dtype=torch.int32,
                device=inputs.positions.device,
            )

        picked = []  # (query rows, their block ids) per scored chunk when non-W22
        requests = sm90_prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            allow_w22_blockmax_publish=w22_batch_feasible,
            candidate_block_size=self.block_size,
            candidate_topk_blocks=self.topk_blocks,
            enforce_w22_batch_budget=w22_batch_feasible,
        )
        for request, chunks in requests:
            for chunk in chunks:
                is_w22_chunk = chunk.block_max is not None or getattr(
                    chunk, "used_w22_budget", False
                )
                if blocks is None and is_w22_chunk:
                    blocks = torch.full(
                        (inputs.positions.shape[0], publish_max_width),
                        -1,
                        dtype=torch.int32,
                        device=inputs.positions.device,
                    )
                    for prev_rows, prev_ids in picked:
                        blocks[prev_rows, : prev_ids.shape[1]] = prev_ids
                    picked.clear()

                if (
                    chunk.block_max is not None
                    and self.block_size >= 64
                    and self.block_size % 64 == 0
                ):
                    ids = select_candidate_block_ids_from_block_max(
                        chunk.block_max,
                        chunk.lens[:, None],
                        topk_blocks=self.topk_blocks,
                        block_size=self.block_size,
                        logits=chunk.scores,
                    )
                    if blocks is not None:
                        blocks[chunk.rows, : ids.shape[1]] = ids
                        del ids
                    else:
                        picked.append((chunk.rows, ids))
                elif is_w22_chunk or blocks is not None:
                    if blocks is not None:
                        _select_candidate_block_ids_subchunked(
                            chunk.scores,
                            chunk.lens,
                            topk_blocks=self.topk_blocks,
                            block_size=self.block_size,
                            out=blocks[chunk.rows],
                        )
                    else:
                        ids = _select_candidate_block_ids_subchunked(
                            chunk.scores,
                            chunk.lens,
                            topk_blocks=self.topk_blocks,
                            block_size=self.block_size,
                        )
                        picked.append((chunk.rows, ids))
                else:
                    ids = select_candidate_block_ids(
                        chunk.scores,
                        chunk.lens[:, None],
                        topk_blocks=self.topk_blocks,
                        block_size=self.block_size,
                    )
                    picked.append((chunk.rows, ids))
                write_sm90_prefill_topk(inputs, request, chunk, mask_scores=False)
                del chunk
        if blocks is not None:
            return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)
        width = max((ids.shape[1] for _, ids in picked), default=0)
        blocks = torch.full(
            (inputs.positions.shape[0], width),
            -1,
            dtype=torch.int32,
            device=inputs.positions.device,
        )
        for rows, ids in picked:
            blocks[rows, : ids.shape[1]] = ids
        return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)

    def consume_prefill(
        self, inputs: PrefillInputs, published: Optional[BlockIds]
    ) -> None:
        if not sm90_prefill_supported(inputs):
            super().consume_prefill(inputs, published)
            return
        assert published is not None
        requests = sm90_prefill_requests(
            inputs=inputs, token_to_kv_pool=self.token_to_kv_pool
        )
        for request, chunks in requests:
            for chunk in chunks:
                consume_sm90_prefill_chunk(
                    inputs,
                    request,
                    chunk,
                    blocks=published.blocks[chunk.rows],
                    block_size=self.block_size,
                )
                del chunk
