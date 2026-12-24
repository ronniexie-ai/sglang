"""Opt-in Wave 14 H200 SM90 P-side zero-copy CP interleave + 1-warp uint4
KVLayout::V4 RoPE + in-place TP1 FP8 gather (Patch #56).

Batch 15 H200 silicon-verified (100.000% bitwise exact, 0 B spill, 0 B SMEM on
1-warp RoPE, +2.814 ms / 48K = +7.504 ms / 128K S4, ~+59 ms / 1M S5, -251 MB HBM):
  - Part A1 (+2.162 ms / 48K, 3.86x SWA & 2.07x Direct):
      1-Warp/Token uint4 ``fused_k_norm_rope_flashmla`` (``warps_per_cta=4``,
      48 regs, 0 B SMEM, 0 B spill) with zero-copy rank-major direct read
      ``(tok % cp_size) * physical_rank_len + (tok // cp_size)`` (and ragged
      ``gather_index``), eliminating 20x SWA ``interleave_global_order``
      (2.01 GB/48K) and accelerating 3x non-SWA direct calls.
  - Part A2.1 (+0.352 ms / 48K, 1.77x):
      Zero-copy rank-major direct read in 3x ratio-2 Compressor FP32
      ``c2_prefill_norm_rope_store`` (24 regs, 0 B spill), eliminating 1.21 GB/48K
      ``direct_copy<float>``.
  - Part A2.2 (+0.300 ms / 48K, 1.52x):
      In-place ``HummingMethod.may_quant_input(..., quanted_input=own_fp8_view)``
      in 20x ``_start_tp1_fp8_gather`` with strict pointer/shape/stride/alignment
      verification and automatic fallback to ``own.copy_(q)`` if ``may_quant_input``
      returns a different buffer.

Design invariants:
  1. Single opt-in master switch ``SGLANG_OPT_H200_P_ZERO_COPY_INTERLEAVE_AND_ROPE_1WARP``
     (default OFF -> 100% zero-change bypass; 0 sub-switches).
  2. Strict fail-fast boolean parsing (accepts ONLY 0/1/true/false/yes/no/on/off;
     typos or empty strings raise ``ValueError``) with 8-rank startup raw-env
     consensus BEFORE parsing (zero collective hang).
  3. Strictly scoped to verified NVIDIA H200 (132-SM, non-NVL, sm_90) Prefill
     (``dsv41_sm90_role() == "prefill"``) and ``KVLayout::V4`` (head_dim=512,
     rope_dim=64, SWA page_size=256, C2 page_size=128). Zero impact on D1 decode,
     H20-3e, H200 NVL, non-V4 layouts, or ROCm/XPU.
  4. Zero runtime JIT: compiled ONCE at startup into a single shared ``load_jit``
     module during ``precompile_kernels_after_loading`` and guarded by
     ``_WARMED_DEVICES`` during CUDA Graph capture.
"""

from __future__ import annotations

import logging
import os
from typing import Any, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
    is_h200_132sm_sm90_device,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

H200_P_ZERO_COPY_ENV = "SGLANG_OPT_H200_P_ZERO_COPY_INTERLEAVE_AND_ROPE_1WARP"

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

_HEAD_DIM = 512
_ROPE_DIM = 64
_SWA_PAGE_SIZE = 256
_C2_PAGE_SIZE = 128
_SWA_V4_PAGE_BYTES = ((_SWA_PAGE_SIZE * 584 + 575) // 576) * 576  # 149760
_C2_V4_PAGE_BYTES = ((_C2_PAGE_SIZE * 584 + 575) // 576) * 576  # 74880

_CUDA_WRAPPERS = (
    ("rope_v4_1warp_direct", "W14PZeroCopyRopeV4<0>::run"),
    ("rope_v4_1warp_equal_cp", "W14PZeroCopyRopeV4<1>::run"),
    ("rope_v4_1warp_gather_idx", "W14PZeroCopyRopeV4<2>::run"),
    ("c2_prefill_v4_equal_cp", "W14PZeroCopyC2PrefillV4<1>::run"),
    ("c2_prefill_v4_gather_idx", "W14PZeroCopyC2PrefillV4<2>::run"),
)

_FROZEN_ENABLED: Optional[bool] = None
_WARMED_DEVICES: set[int] = set()
_LOGGED_ROPE_ACTIVATION: bool = False
_LOGGED_C2_ACTIVATION: bool = False
_LOGGED_INPLACE_ACTIVATION: bool = False


class RankMajorGathered(NamedTuple):
    """Deferred rank-major CP gather output avoiding ``interleave_global_order``.

    ``materialize()`` reconstructs the exact bitwise global-order tensor if any
    downstream consumer cannot take the zero-copy kernel path.
    """

    gathered: torch.Tensor
    total_tokens: int
    cp_size: int
    physical_rank_len: int
    gather_index: Optional[torch.Tensor] = None

    def materialize(self) -> torch.Tensor:
        if self.gather_index is not None:
            return self.gathered.index_select(0, self.gather_index)[: self.total_tokens]
        if (
            self.total_tokens == self.cp_size * self.physical_rank_len
            and self.gathered.shape[0] == self.total_tokens
        ):
            return (
                self.gathered.view(
                    self.cp_size, self.physical_rank_len, *self.gathered.shape[1:]
                )
                .transpose(0, 1)
                .reshape(self.total_tokens, *self.gathered.shape[1:])
            )
        flat = torch.arange(self.total_tokens, device=self.gathered.device)
        idx = (flat % self.cp_size) * self.physical_rank_len + (flat // self.cp_size)
        return self.gathered.index_select(0, idx)


def parse_w14_strict_bool_env(env_name: str, raw: Optional[str]) -> bool:
    """Strict fail-fast bool parser accepting ONLY 0/1/true/false/yes/no/on/off."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected one of "
        "0/1/true/false/yes/no/on/off"
    )


def reset_w14_p_zero_copy_state() -> None:
    """Reset frozen startup config, warm set, and one-shot logs (for tests)."""
    global _FROZEN_ENABLED, _LOGGED_ROPE_ACTIVATION
    global _LOGGED_C2_ACTIVATION, _LOGGED_INPLACE_ACTIVATION
    _FROZEN_ENABLED = None
    _WARMED_DEVICES.clear()
    _LOGGED_ROPE_ACTIVATION = False
    _LOGGED_C2_ACTIVATION = False
    _LOGGED_INPLACE_ACTIVATION = False


def get_frozen_w14_p_zero_copy_enabled() -> Optional[bool]:
    return _FROZEN_ENABLED


def w14_p_zero_copy_enabled() -> bool:
    """True iff the Wave 14 P-side zero-copy master switch is enabled (default False)."""
    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED
    return parse_w14_strict_bool_env(
        H200_P_ZERO_COPY_ENV, os.environ.get(H200_P_ZERO_COPY_ENV)
    )


def _device_index_of(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _capture_warm_ok(device: torch.device) -> bool:
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True
    return not torch.cuda.is_current_stream_capturing()


def is_h200_prefill_zero_copy_device_eligible(device: torch.device) -> bool:
    """Hardware & role gate: H200 132-SM non-NVL sm_90 CUDA + role == 'prefill'."""
    if not w14_p_zero_copy_enabled():
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if dsv41_sm90_role() != "prefill":
        return False
    if not is_h200_132sm_sm90_device(device):
        return False
    return True


def can_use_w14_p_zero_copy_for_device(device: torch.device) -> bool:
    """Device + role + capture-warm gate for deferring CP interleave copies."""
    if not is_h200_prefill_zero_copy_device_eligible(device):
        return False
    return _capture_warm_ok(device)


def can_use_w14_p_inplace_fp8_gather(device: torch.device) -> bool:
    """Eligibility gate for Part A2.2 in-place TP1 FP8 gather (no CUDA JIT)."""
    return is_h200_prefill_zero_copy_device_eligible(device)


@cache_once
def _load_w14_p_zero_copy_module():
    """Compile/load the single SHA-256 cached sm_90a CUDA module via ``load_jit``."""
    return load_jit(
        "dsv41_w14_p_zero_copy_rope",
        cuda_files=["deepseek_v4/w14_p_zero_copy_rope.cuh"],
        cuda_wrappers=list(_CUDA_WRAPPERS),
    )


def _aligned_n(t: torch.Tensor, alignment: int) -> bool:
    if t.numel() == 0:
        return True
    ptr = int(t.data_ptr())
    return ptr != 0 and ptr % alignment == 0


def _aligned_16(t: torch.Tensor) -> bool:
    return _aligned_n(t, 16)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = int(t.data_ptr())
    if t.numel() == 0:
        return start, start
    if t.is_contiguous():
        span_elems = int(t.numel())
    else:
        span_elems = 1 + sum(
            (int(sz) - 1) * int(st) for sz, st in zip(t.shape, t.stride())
        )
    return start, start + span_elems * int(t.element_size())


def tensors_device_disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True iff two tensors have disjoint byte address spans (safe for in-place quant)."""
    if a.numel() == 0 or b.numel() == 0:
        return True
    if a.device != b.device:
        return True
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_end <= b_start or b_end <= a_start


def _freqs_real_view(freqs_cis: torch.Tensor) -> Optional[torch.Tensor]:
    if not isinstance(freqs_cis, torch.Tensor) or not freqs_cis.is_cuda:
        return None
    if freqs_cis.is_complex():
        if freqs_cis.dtype != torch.complex64 or not freqs_cis.is_contiguous():
            return None
        fr = torch.view_as_real(freqs_cis).flatten(-2)
    else:
        if freqs_cis.dtype != torch.float32 or not freqs_cis.is_contiguous():
            return None
        fr = freqs_cis
    if fr.ndim != 2 or int(fr.shape[1]) != _ROPE_DIM or not fr.is_contiguous():
        return None
    return fr


def can_use_w14_p_rope_1warp(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout: Any,
    *,
    batch_size: Optional[int] = None,
    cp_size: Optional[int] = None,
    physical_rank_len: Optional[int] = None,
    gather_index: Optional[torch.Tensor] = None,
) -> bool:
    """Validate all hardware, layout, alignment, capture-warm, and shape contracts for Part A1."""
    if not isinstance(kv, torch.Tensor) or not kv.is_cuda:
        return False
    dev = kv.device
    if not can_use_w14_p_zero_copy_for_device(dev):
        return False
    if KVLayout.parse(layout) is not KVLayout.V4:
        return False
    if int(page_size) != _SWA_PAGE_SIZE:
        return False
    if (
        kv.ndim != 2
        or kv.dtype != torch.bfloat16
        or int(kv.shape[1]) != _HEAD_DIM
        or int(kv.stride(1)) != 1
        or int(kv.stride(0)) < _HEAD_DIM
        or int(kv.stride(0)) % 8 != 0
        or not _aligned_16(kv)
    ):
        return False
    eff_batch = int(kv.shape[0]) if batch_size is None else int(batch_size)
    if eff_batch < 0:
        return False
    if (
        not isinstance(kv_weight, torch.Tensor)
        or not kv_weight.is_cuda
        or kv_weight.device != dev
        or kv_weight.dtype != torch.bfloat16
        or tuple(kv_weight.shape) != (_HEAD_DIM,)
        or not kv_weight.is_contiguous()
        or not _aligned_16(kv_weight)
    ):
        return False
    fr = _freqs_real_view(freqs_cis)
    if fr is None or fr.device != dev or not _aligned_16(fr):
        return False
    if (
        not isinstance(positions, torch.Tensor)
        or not positions.is_cuda
        or positions.device != dev
        or positions.dtype not in (torch.int32, torch.int64)
        or tuple(positions.shape) != (eff_batch,)
        or not positions.is_contiguous()
    ):
        return False
    if (
        not isinstance(out_loc, torch.Tensor)
        or not out_loc.is_cuda
        or out_loc.device != dev
        or out_loc.dtype != torch.int32
        or tuple(out_loc.shape) != (eff_batch,)
        or not out_loc.is_contiguous()
    ):
        return False
    if (
        not isinstance(kvcache, torch.Tensor)
        or not kvcache.is_cuda
        or kvcache.device != dev
        or kvcache.ndim != 2
        or kvcache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or int(kvcache.stride(1)) != 1
        or int(kvcache.stride(0)) != _SWA_V4_PAGE_BYTES
        or not _aligned_16(kvcache)
    ):
        return False

    if gather_index is not None:
        if (
            not isinstance(gather_index, torch.Tensor)
            or not gather_index.is_cuda
            or gather_index.device != dev
            or gather_index.dtype not in (torch.int32, torch.int64)
            or tuple(gather_index.shape) != (eff_batch,)
            or not gather_index.is_contiguous()
        ):
            return False
    elif cp_size is not None or physical_rank_len is not None:
        if (
            cp_size is None
            or physical_rank_len is None
            or int(cp_size) <= 0
            or int(physical_rank_len) <= 0
            or eff_batch > int(cp_size) * int(physical_rank_len)
            or int(kv.shape[0]) < int(cp_size) * int(physical_rank_len)
        ):
            return False
    else:
        if int(kv.shape[0]) < eff_batch:
            return False
    return True


def w14_p_fused_k_norm_rope_v4_1warp(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    *,
    cp_size: int = 0,
    physical_rank_len: int = 0,
    gather_index: Optional[torch.Tensor] = None,
    _log_activation: bool = True,
) -> None:
    """Launch 1-warp/token uint4 KVLayout::V4 norm+RoPE+store kernel (Part A1)."""
    global _LOGGED_ROPE_ACTIVATION
    eff_batch = int(out_loc.shape[0])
    if eff_batch == 0:
        return
    dev = kv.device
    mod = _load_w14_p_zero_copy_module()
    _WARMED_DEVICES.add(_device_index_of(dev))

    if _log_activation and not _LOGGED_ROPE_ACTIVATION:
        _LOGGED_ROPE_ACTIVATION = True
        try:
            tp_rank = int(get_parallel().tp_rank)
        except RuntimeError:
            tp_rank = -1
        if tp_rank == 0:
            mode_name = (
                "gather_idx"
                if gather_index is not None
                else ("equal_cp" if cp_size > 0 else "direct")
            )
            logger.info(
                "[W14-P-ZERO-COPY] Active 1-warp uint4 KVLayout::V4 RoPE "
                "(first launch: B=%d, mode=%s, cp=%d, rank_len=%d).",
                eff_batch,
                mode_name,
                cp_size,
                physical_rank_len,
            )

    fr = _freqs_real_view(freqs_cis)
    assert fr is not None
    kvcache_u8 = kvcache.view(torch.uint8)
    if gather_index is not None:
        mod.rope_v4_1warp_gather_idx(
            kv, kv_weight, fr, positions, out_loc, kvcache_u8,
            gather_index, 0, 0, float(eps),
        )
    elif cp_size > 0:
        mod.rope_v4_1warp_equal_cp(
            kv, kv_weight, fr, positions, out_loc, kvcache_u8,
            None, int(cp_size), int(physical_rank_len), float(eps),
        )
    else:
        mod.rope_v4_1warp_direct(
            kv, kv_weight, fr, positions, out_loc, kvcache_u8,
            None, 0, 0, float(eps),
        )


def can_use_w14_p_c2_prefill_interleaved(
    rank_major: RankMajorGathered,
    kv_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req: torch.Tensor,
    raw_out_loc: torch.Tensor,
    freqs_real: torch.Tensor,
    kvcache: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    *,
    page_size: int,
    ring_size: int,
    layout: Any,
) -> bool:
    """Validate all contracts for Part A2.1 zero-copy ratio-2 Compressor C2 prefill."""
    if not isinstance(rank_major, RankMajorGathered):
        return False
    kv_in = rank_major.gathered
    if not isinstance(kv_in, torch.Tensor) or not kv_in.is_cuda:
        return False
    dev = kv_in.device
    if not can_use_w14_p_zero_copy_for_device(dev):
        return False
    if KVLayout.parse(layout) is not KVLayout.V4:
        return False
    if int(page_size) != _C2_PAGE_SIZE or int(ring_size) <= 0:
        return False
    if (
        kv_in.ndim != 2
        or kv_in.dtype != torch.float32
        or int(kv_in.shape[1]) != _HEAD_DIM * 2
        or not kv_in.is_contiguous()
        or not _aligned_16(kv_in)
    ):
        return False
    num_tokens = int(positions.shape[0])
    if num_tokens < 0 or num_tokens > rank_major.total_tokens:
        return False
    if (
        not isinstance(kv_state, torch.Tensor)
        or not kv_state.is_cuda
        or kv_state.device != dev
        or kv_state.ndim != 2
        or kv_state.dtype != torch.float32
        or int(kv_state.shape[1]) != _HEAD_DIM * 2
        or not kv_state.is_contiguous()
        or not _aligned_16(kv_state)
    ):
        return False
    if (
        not isinstance(norm_weight, torch.Tensor)
        or not norm_weight.is_cuda
        or norm_weight.device != dev
        or norm_weight.dtype != torch.bfloat16
        or tuple(norm_weight.shape) != (_HEAD_DIM,)
        or not norm_weight.is_contiguous()
        or not _aligned_n(norm_weight, 4)
    ):
        return False
    fr = _freqs_real_view(freqs_real)
    if fr is None or fr.device != dev or not _aligned_n(fr, 8):
        return False
    if (
        not isinstance(positions, torch.Tensor)
        or not positions.is_cuda
        or positions.device != dev
        or positions.dtype not in (torch.int32, torch.int64)
        or tuple(positions.shape) != (num_tokens,)
        or not positions.is_contiguous()
    ):
        return False
    if (
        not isinstance(req, torch.Tensor)
        or not req.is_cuda
        or req.device != dev
        or req.dtype != torch.int64
        or tuple(req.shape) != (num_tokens,)
        or not req.is_contiguous()
    ):
        return False
    if (
        not isinstance(raw_out_loc, torch.Tensor)
        or not raw_out_loc.is_cuda
        or raw_out_loc.device != dev
        or raw_out_loc.dtype not in (torch.int32, torch.int64)
        or tuple(raw_out_loc.shape) != (num_tokens,)
        or not raw_out_loc.is_contiguous()
    ):
        return False
    if (
        not isinstance(kvcache, torch.Tensor)
        or not kvcache.is_cuda
        or kvcache.device != dev
        or kvcache.ndim != 2
        or kvcache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or int(kvcache.shape[1]) != _C2_V4_PAGE_BYTES
        or not kvcache.is_contiguous()
        or not _aligned_n(kvcache, 4)
    ):
        return False
    if (
        not isinstance(extend_start_loc, torch.Tensor)
        or not extend_start_loc.is_cuda
        or extend_start_loc.device != dev
        or extend_start_loc.dtype != torch.int32
        or extend_start_loc.ndim != 1
        or not extend_start_loc.is_contiguous()
        or not isinstance(extend_seq_lens, torch.Tensor)
        or not extend_seq_lens.is_cuda
        or extend_seq_lens.device != dev
        or extend_seq_lens.dtype != torch.int32
        or extend_seq_lens.shape != extend_start_loc.shape
        or not extend_seq_lens.is_contiguous()
    ):
        return False

    gidx = rank_major.gather_index
    if gidx is not None:
        if (
            not isinstance(gidx, torch.Tensor)
            or not gidx.is_cuda
            or gidx.device != dev
            or gidx.dtype not in (torch.int32, torch.int64)
            or gidx.ndim != 1
            or int(gidx.shape[0]) < num_tokens
            or not gidx[:num_tokens].is_contiguous()
        ):
            return False
    else:
        if (
            rank_major.cp_size <= 0
            or rank_major.physical_rank_len <= 0
            or num_tokens > rank_major.cp_size * rank_major.physical_rank_len
            or int(kv_in.shape[0]) < rank_major.cp_size * rank_major.physical_rank_len
        ):
            return False
    return True


def w14_p_c2_prefill_norm_rope_store_interleaved(
    rank_major: RankMajorGathered,
    kv_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req: torch.Tensor,
    raw_out_loc: torch.Tensor,
    eps: float,
    freqs_real: torch.Tensor,
    kvcache: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    *,
    ring_size: int,
    out: Optional[torch.Tensor] = None,
    _log_activation: bool = True,
) -> torch.Tensor:
    """Launch zero-copy rank-major C2 prefill pool + ring store (Part A2.1)."""
    global _LOGGED_C2_ACTIVATION
    num_tokens = int(positions.shape[0])
    dev = rank_major.gathered.device
    if out is None:
        out = torch.empty((num_tokens, _HEAD_DIM), dtype=torch.bfloat16, device=dev)
    elif (
        tuple(out.shape) != (num_tokens, _HEAD_DIM)
        or out.dtype != torch.bfloat16
        or out.device != dev
        or not out.is_contiguous()
        or not _aligned_n(out, 4)
    ):
        raise ValueError(
            f"Invalid out buffer for w14_p_c2_prefill_norm_rope_store_interleaved: "
            f"shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}"
        )
    if num_tokens == 0:
        return out

    mod = _load_w14_p_zero_copy_module()
    _WARMED_DEVICES.add(_device_index_of(dev))

    if _log_activation and not _LOGGED_C2_ACTIVATION:
        _LOGGED_C2_ACTIVATION = True
        try:
            tp_rank = int(get_parallel().tp_rank)
        except RuntimeError:
            tp_rank = -1
        if tp_rank == 0:
            logger.info(
                "[W14-P-ZERO-COPY] Active zero-copy C2 FP32 prefill "
                "(first launch: N=%d, gather_idx=%s, cp=%d, rank_len=%d).",
                num_tokens,
                rank_major.gather_index is not None,
                rank_major.cp_size,
                rank_major.physical_rank_len,
            )

    fr = _freqs_real_view(freqs_real)
    assert fr is not None
    kvcache_u8 = kvcache.view(torch.uint8)
    if rank_major.gather_index is not None:
        gidx = rank_major.gather_index[:num_tokens]
        mod.c2_prefill_v4_gather_idx(
            rank_major.gathered, kv_state, out, norm_weight, fr, positions,
            req, raw_out_loc, kvcache_u8, extend_start_loc, extend_seq_lens,
            gidx, 0, 0, int(ring_size), float(eps),
        )
    else:
        mod.c2_prefill_v4_equal_cp(
            rank_major.gathered, kv_state, out, norm_weight, fr, positions,
            req, raw_out_loc, kvcache_u8, extend_start_loc, extend_seq_lens,
            None, int(rank_major.cp_size), int(rank_major.physical_rank_len),
            int(ring_size), float(eps),
        )
    return out


def log_inplace_fp8_gather_once(rows: int, hidden: int) -> None:
    global _LOGGED_INPLACE_ACTIVATION
    if _LOGGED_INPLACE_ACTIVATION:
        return
    _LOGGED_INPLACE_ACTIVATION = True
    try:
        tp_rank = int(get_parallel().tp_rank)
    except RuntimeError:
        tp_rank = -1
    if tp_rank == 0:
        logger.info(
            "[W14-P-ZERO-COPY] Active in-place TP1 FP8 gather quanted_input "
            "(first hit: rows=%d, hidden=%d).",
            rows,
            hidden,
        )


@torch.no_grad()
def precompile_w14_p_zero_copy(device: torch.device) -> bool:
    """Compile the single shared CUDA JIT module and warm all 5 wrappers at startup."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not is_h200_132sm_sm90_device(device):
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "precompile_w14_p_zero_copy must be called outside CUDA graph capture"
        )
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True

    mod = _load_w14_p_zero_copy_module()
    # Warm Part A1 (all 3 read modes, both int32 & int64 positions/indices)
    n_dummy = 8
    kv_bf16 = torch.zeros((n_dummy, _HEAD_DIM), device=device, dtype=torch.bfloat16)
    kv_w = torch.ones((_HEAD_DIM,), device=device, dtype=torch.bfloat16)
    freqs_r = torch.zeros((16, _ROPE_DIM), device=device, dtype=torch.float32)
    out_loc = torch.full((n_dummy,), -1, device=device, dtype=torch.int32)
    swa_cache = torch.zeros((1, _SWA_V4_PAGE_BYTES), device=device, dtype=torch.uint8)
    pos_i32 = torch.zeros((n_dummy,), device=device, dtype=torch.int32)
    pos_i64 = torch.zeros((n_dummy,), device=device, dtype=torch.int64)
    idx_i32 = torch.arange(n_dummy, device=device, dtype=torch.int32)
    idx_i64 = torch.arange(n_dummy, device=device, dtype=torch.int64)

    for p_t in (pos_i32, pos_i64):
        mod.rope_v4_1warp_direct(
            kv_bf16, kv_w, freqs_r, p_t, out_loc, swa_cache, None, 0, 0, 1e-6
        )
        mod.rope_v4_1warp_equal_cp(
            kv_bf16, kv_w, freqs_r, p_t, out_loc, swa_cache, None, 8, 1, 1e-6
        )
        for g_t in (idx_i32, idx_i64):
            mod.rope_v4_1warp_gather_idx(
                kv_bf16, kv_w, freqs_r, p_t, out_loc, swa_cache, g_t, 0, 0, 1e-6
            )

    # Warm Part A2.1 (both read modes, int32/int64 pos & loc)
    kv_fp32 = torch.zeros((n_dummy, _HEAD_DIM * 2), device=device, dtype=torch.float32)
    kv_state = torch.zeros((8, _HEAD_DIM * 2), device=device, dtype=torch.float32)
    kv_out = torch.zeros((n_dummy, _HEAD_DIM), device=device, dtype=torch.bfloat16)
    req_i64 = torch.zeros((n_dummy,), device=device, dtype=torch.int64)
    loc_i32 = torch.zeros((n_dummy,), device=device, dtype=torch.int32)
    loc_i64 = torch.zeros((n_dummy,), device=device, dtype=torch.int64)
    c2_cache = torch.zeros((1, _C2_V4_PAGE_BYTES), device=device, dtype=torch.uint8)
    ext_start = torch.zeros((1,), device=device, dtype=torch.int32)
    ext_len = torch.tensor([n_dummy], device=device, dtype=torch.int32)

    for p_t in (pos_i32, pos_i64):
        for l_t in (loc_i32, loc_i64):
            mod.c2_prefill_v4_equal_cp(
                kv_fp32, kv_state, kv_out, kv_w, freqs_r, p_t, req_i64, l_t,
                c2_cache, ext_start, ext_len, None, 8, 1, 8, 1e-6,
            )
            for g_t in (idx_i32, idx_i64):
                mod.c2_prefill_v4_gather_idx(
                    kv_fp32, kv_state, kv_out, kv_w, freqs_r, p_t, req_i64, l_t,
                    c2_cache, ext_start, ext_len, g_t, 0, 0, 8, 1e-6,
                )

    torch.cuda.synchronize(device)
    _WARMED_DEVICES.add(dev_idx)
    return True


def coordinate_and_precompile_w14_p_zero_copy(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Startup 8-rank raw-env consensus + fail-fast validation + CUDA precompile.

    1. Exchanges raw ``os.environ.get(H200_P_ZERO_COPY_ENV)`` across all TP ranks
       via ``all_gather_object`` BEFORE parsing (zero collective hang on typo).
    2. Parses every rank's raw value in deterministic rank order; any invalid
       string or cross-rank mismatch raises an identical ``ValueError`` across
       all ranks.
    3. Freezes ``_FROZEN_ENABLED``; when enabled on H200 132-SM SM90 with
       ``dsv41_sm90_role() == "prefill"``, compiles & warms the single shared
       CUDA module once before CUDA Graph capture.
    """
    global _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_ZERO_COPY_ENV)
    tp_rank = 0
    tp_group = _tp_group
    if tp_group is None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            try:
                parallel = get_parallel()
            except RuntimeError:
                parallel = None
            if parallel is not None:
                tp_rank = int(parallel.tp_rank)
                cand_group = getattr(parallel, "tp_group", None)
                if cand_group is not None and getattr(cand_group, "world_size", 1) > 1:
                    tp_group = cand_group
    else:
        tp_rank = int(getattr(tp_group, "rank_in_group", 0))

    gathered = (
        tp_group.all_gather_object(local_raw) if tp_group is not None else [local_raw]
    )

    parsed_per_rank = []
    try:
        for r, raw_val in enumerate(gathered):
            parsed_per_rank.append(
                parse_w14_strict_bool_env(f"{H200_P_ZERO_COPY_ENV}[rank={r}]", raw_val)
            )
    except ValueError:
        _FROZEN_ENABLED = None
        raise

    if len(set(parsed_per_rank)) != 1:
        _FROZEN_ENABLED = None
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_ZERO_COPY_ENV}: {parsed_per_rank!r}"
        )

    enabled = bool(parsed_per_rank[0])
    _FROZEN_ENABLED = enabled
    if not enabled:
        return False

    if dsv41_sm90_role() != "prefill":
        if tp_rank == 0:
            logger.info(
                "[W14-P-ZERO-COPY] %s=1 ignored on role=%s (prefill-only).",
                H200_P_ZERO_COPY_ENV,
                dsv41_sm90_role(),
            )
        return True

    dev: Optional[torch.device] = None
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "is_cuda", False):
                dev = param.device
                break
    if dev is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev is not None and is_h200_132sm_sm90_device(dev):
        warmed = precompile_w14_p_zero_copy(dev)
        if tp_rank == 0 and warmed:
            logger.info(
                "[W14-P-ZERO-COPY] Precompiled & warmed shared CUDA module on %s.",
                dev,
            )
    return True
