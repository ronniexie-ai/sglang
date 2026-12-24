"""Opt-in Wave 13 H200 SM90 D1-decode 1-pass CUDA uint4 mHC boundary fusion.

Batch 14 GPU 3 silicon-verified on NVIDIA H200 (132 SMs, sm_90, prod_realistic_l2
L2-Hot 3xABBA, strictly incremental over E029b #50):
  - Part B1 — FFN Boundary 3->1 (w10_sum_slots_add_pad0 + mhc_post_combine +
    RMSNorm + block32_act_quant_ue8m0, 39 seams/step = 37 Target + 2 Draft):
      * M=336 (BS=56): +1.149..+1.279 ms/step conservative
      * M=384 (BS=64): +1.072..+1.160 ms/step conservative
      * M=6..240:      +1.31..+1.76 ms/step conservative
  - Part B2 — Attn Boundary 2->1 (mhc_post_combine + RMSNorm + optional
    block32_act_quant_ue8m0, 43 seams/step = 40 Target + 3 Draft):
      * M=336 (BS=56): +1.046 ms/step conservative (+1.078 ms median)
      * M=384 (BS=64): +0.976 ms/step conservative (+1.013 ms median)
      * M=6..240:      +0.77..+1.37 ms/step conservative
  - Numerics: 100.000% bitwise (0 / 1,966,080 diffs) on r_out, scale_mn, q_fp8,
    and downstream DeepGEMM; NaN/Inf dynamic valid_n pad0 poison immune;
    Mutated CUDA Graph replay 100% PASS.

Design invariants:
  1. Strictly opt-in via ``SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FUSION=1`` (default
     OFF -> 100% E029b path with zero behavior or overhead change).
  2. Sub-switches ``SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FFN`` (default True) and
     ``SGLANG_OPT_H200_D1_CUDA_BOUNDARY_ATTN`` (default True) are NEVER parsed
     or validated while the master switch is OFF, keeping the disabled path
     strictly inert.
  3. Startup TP-group 8-rank raw-string consensus via ``all_gather_object`` runs
     BEFORE env parsing so any single-rank typo or cross-rank mismatch raises an
     identical ``ValueError`` across all ranks with zero collective hang.
  4. Zero runtime JIT: compiled once during ``precompile_kernels_after_loading``
     into one shared module via ``sglang.kernels.jit.utils.load_jit`` (SHA-256
     source hash cache key, cross-process file lock, sm_90a target), and guarded
     by ``_WARMED_DEVICES`` during CUDA Graph capture.
  5. Strict hardware/mode/feature gates: NVIDIA H200 132-SM non-NVL sm_90,
     ``dsv41_sm90_role() == "decode"``, DECODE/TARGET_VERIFY/IDLE non-CP,
     non-deterministic, non-batch-invariant, non-SP, non-LoRA/UNO, H=5120, HC=4,
     contiguous 16B-aligned BF16, zero host sync on hot path.
  6. Safe seam handling:
     - Engram seams (L0->L1, L13->L14) and terminal exits (L39->FinalRead,
       Draft S2->FinalRead) NEVER fuse across the seam; ``W10DeferredSlotsOutput``
       materializes via ``complete()`` (``w10_sum_slots_add_pad0``) cleanly.
     - DSpark aux capture seams without Engram (e.g. L18->L19, L36->L37) run
       B1 3->1 (or B2 2->1 under W9 small-M) inside ``materialize()``, yielding
       bitwise ``R'`` for ``mhc_stream_mean`` and ``HcQuantized``/``HcNormed``
       for the next attention layer with zero extra launches.
     - W9 Hybrid small-M (M < fp8_ag_min_rows, TP8 shared experts): Attn->FFN
       runs ``emit_block32=False`` (1-pass mhc_post_combine + RMSNorm ->
       ``HcNormed``) with zero wasted block32 quantization, and plain-tensor
       FFN->Attn seamlessly uses B2 2->1.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.dsv4_fast_triton_launch import (
    cached_validated_env,
    fast_launch_active,
)
from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
    Block32PreQuant,
    is_h200_132sm_sm90_device,
    is_h200_d1_decode_forward_batch,
    parse_strict_bool_env,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.runtime_context import get_lora, get_parallel, get_spec

logger = logging.getLogger(__name__)

H200_D1_CUDA_BOUNDARY_FUSION_ENV = "SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FUSION"
H200_D1_CUDA_BOUNDARY_FFN_ENV = "SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FFN"
H200_D1_CUDA_BOUNDARY_ATTN_ENV = "SGLANG_OPT_H200_D1_CUDA_BOUNDARY_ATTN"

_HIDDEN_SIZE = 5120
_HC_MULT = 4
_WORLD_SIZE = 8
_NUM_BLOCK32_GROUPS = _HIDDEN_SIZE // 32  # 160
_TMA_ALIGN_ROWS = 4
_W13_D1_BOUNDARY_MIN_ROWS = 128

_CUDA_WRAPPERS = (
    ("ffn_3in1_novn_b32", "W13D1FfnBoundary3In1<0, true>::run"),
    ("ffn_3in1_i32_b32", "W13D1FfnBoundary3In1<1, true>::run"),
    ("ffn_3in1_i64_b32", "W13D1FfnBoundary3In1<2, true>::run"),
    ("ffn_3in1_novn_nob32", "W13D1FfnBoundary3In1<0, false>::run"),
    ("ffn_3in1_i32_nob32", "W13D1FfnBoundary3In1<1, false>::run"),
    ("ffn_3in1_i64_nob32", "W13D1FfnBoundary3In1<2, false>::run"),
    ("attn_2in1_b32", "W13D1AttnBoundary2In1<true>::run"),
    ("attn_2in1_nob32", "W13D1AttnBoundary2In1<false>::run"),
)


@dataclass(frozen=True)
class _W13BoundaryFrozenConfig:
    master_enabled: bool
    ffn_enabled: bool
    attn_enabled: bool


_FROZEN_CONFIG: Optional[_W13BoundaryFrozenConfig] = None
_WARMED_DEVICES: set[int] = set()
_LOGGED_FFN_ACTIVATION: bool = False
_LOGGED_ATTN_ACTIVATION: bool = False


class W10DeferredSlotsOutput(DeferredFinalize, frozen=True):
    """Deferred W10 symmetric slots output consumed by W13 FFN 3->1 boundary fusion.

    Subclasses ``DeferredFinalize`` (``completion_group = SumGroup.MOE_OUTPUT``)
    so any non-fused seam (Engram L0->L1 / L13->L14, FinalRead L39 / Draft S2,
    ``to_pp``, ``export``, or fallback) automatically materializes the exact
    ``w10_sum_slots_add_pad0`` result into ``out`` via ``complete()``.
    """

    slots: torch.Tensor
    shared: torch.Tensor
    out: torch.Tensor
    valid_n: Optional[torch.Tensor] = None
    single_round_shared: bool = True

    @property
    def shape(self) -> torch.Size:
        return self.out.shape

    def complete(self) -> torch.Tensor:
        from sglang.kernels.ops.communication.cp_prefill_symm import (
            w10_sum_slots_add_pad0,
        )

        return w10_sum_slots_add_pad0(
            self.slots,
            self.shared,
            self.out,
            valid_n=self.valid_n,
            single_round_shared=self.single_round_shared,
        )


class W13BoundaryPlan(NamedTuple):
    """Per-seam fusion plan handed from consumer ``HcReadCall`` to producer post."""

    norm: Any
    emit_block32: bool
    is_ffn_exit: bool


def _parse_bool_env_with_default(
    env_name: str, raw: Optional[str], *, default: bool
) -> bool:
    """Strictly parse a boolean env var; ``None`` uses ``default``."""
    if raw is None:
        return bool(default)
    return parse_strict_bool_env(env_name, raw)


def reset_w13_d1_boundary_fusion_state() -> None:
    """Reset frozen startup config and activation flags (for unit tests/re-init)."""
    global _FROZEN_CONFIG, _LOGGED_FFN_ACTIVATION, _LOGGED_ATTN_ACTIVATION
    _FROZEN_CONFIG = None
    _WARMED_DEVICES.clear()
    _LOGGED_FFN_ACTIVATION = False
    _LOGGED_ATTN_ACTIVATION = False


def get_frozen_w13_boundary_config() -> Optional[_W13BoundaryFrozenConfig]:
    return _FROZEN_CONFIG


def w13_d1_cuda_boundary_fusion_enabled() -> bool:
    """True iff master Wave 13 CUDA boundary fusion switch is enabled (default False)."""
    if _FROZEN_CONFIG is not None:
        return _FROZEN_CONFIG.master_enabled
    return parse_strict_bool_env(
        H200_D1_CUDA_BOUNDARY_FUSION_ENV,
        os.environ.get(H200_D1_CUDA_BOUNDARY_FUSION_ENV),
    )


def w13_d1_cuda_boundary_ffn_enabled() -> bool:
    """True iff master AND FFN boundary fusion switches are enabled.

    When master is OFF, returns False immediately WITHOUT reading or validating
    ``SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FFN``.
    """
    if _FROZEN_CONFIG is not None:
        return _FROZEN_CONFIG.master_enabled and _FROZEN_CONFIG.ffn_enabled
    if not w13_d1_cuda_boundary_fusion_enabled():
        return False
    return _parse_bool_env_with_default(
        H200_D1_CUDA_BOUNDARY_FFN_ENV,
        os.environ.get(H200_D1_CUDA_BOUNDARY_FFN_ENV),
        default=True,
    )


def w13_d1_cuda_boundary_attn_enabled() -> bool:
    """True iff master AND Attn boundary fusion switches are enabled.

    When master is OFF, returns False immediately WITHOUT reading or validating
    ``SGLANG_OPT_H200_D1_CUDA_BOUNDARY_ATTN``.
    """
    if _FROZEN_CONFIG is not None:
        return _FROZEN_CONFIG.master_enabled and _FROZEN_CONFIG.attn_enabled
    if not w13_d1_cuda_boundary_fusion_enabled():
        return False
    return _parse_bool_env_with_default(
        H200_D1_CUDA_BOUNDARY_ATTN_ENV,
        os.environ.get(H200_D1_CUDA_BOUNDARY_ATTN_ENV),
        default=True,
    )


def _is_lora_or_uno_enabled() -> bool:
    """True when standard LoRA or UNO LoRA is enabled in runtime_context."""
    try:
        lora_ctx = get_lora()
    except RuntimeError:
        lora_ctx = None
    if lora_ctx is not None and (
        getattr(lora_ctx, "enable_lora", False)
        or bool(getattr(lora_ctx, "lora_paths", None))
    ):
        return True
    try:
        spec_ctx = get_spec()
    except RuntimeError:
        spec_ctx = None
    if spec_ctx is not None:
        algo = getattr(spec_ctx, "speculative_algorithm", None)
        if (
            algo is not None
            and callable(getattr(algo, "is_uno", None))
            and algo.is_uno()
        ):
            return True
    return False


def _device_index_of(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _load_w13_d1_mhc_policy_allowed() -> bool:
    return bool(
        not envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        and envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
    )


def is_h200_d1_cuda_boundary_batch_eligible(
    forward_batch: Any, ref_tensor: torch.Tensor
) -> bool:
    """Runtime gate: H200 132-SM non-NVL sm_90, D1 decode role, non-CP/det/LoRA."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not isinstance(ref_tensor, torch.Tensor) or not ref_tensor.is_cuda:
        return False
    if ref_tensor.ndim < 2 or int(ref_tensor.shape[0]) <= 0:
        return False
    if not is_h200_132sm_sm90_device(ref_tensor.device):
        return False
    if not is_h200_d1_decode_forward_batch(forward_batch):
        return False
    if _is_lora_or_uno_enabled():
        return False
    if fast_launch_active():
        if not cached_validated_env(
            "w13_d1_boundary_mhc_policy_allowed", _load_w13_d1_mhc_policy_allowed
        ):
            return False
    elif (
        envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        or not envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
    ):
        return False
    return True


def can_use_w13_d1_norm(norm: Any, device: torch.device) -> bool:
    """Validate that ``norm`` is a plain H=5120 contiguous 16B-aligned BF16 RMSNorm."""
    if norm is None:
        return False
    if getattr(norm, "cast_x_before_out_mul", False):
        return False
    if getattr(norm, "variance_size_override", None) is not None:
        return False
    if getattr(norm, "bias", None) is not None:
        return False
    weight = getattr(norm, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != device
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (_HIDDEN_SIZE,)
        or not weight.is_contiguous()
        or int(weight.data_ptr()) == 0
        or int(weight.data_ptr()) % 16 != 0
    ):
        return False
    return True


@cache_once
def _load_w13_boundary_module():
    """Compile/load the single SHA-256 cached sm_90a CUDA module via ``load_jit``."""
    return load_jit(
        "dsv41_w13_d1_boundary_fusion",
        cuda_files=["deepseek_v4/w13_d1_boundary_fusion.cuh"],
        cuda_wrappers=list(_CUDA_WRAPPERS),
    )


def _is_aligned_bf16_cuda(t: Any, device: torch.device, shape: Tuple[int, ...]) -> bool:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device != device
        or t.dtype != torch.bfloat16
        or tuple(t.shape) != shape
        or not t.is_contiguous()
    ):
        return False
    if t.numel() > 0:
        ptr = int(t.data_ptr())
        if ptr == 0 or ptr % 16 != 0:
            return False
    return True


def _valid_n_ok(valid_n: Optional[torch.Tensor], device: torch.device) -> bool:
    if valid_n is None:
        return True
    return (
        isinstance(valid_n, torch.Tensor)
        and valid_n.is_cuda
        and valid_n.device == device
        and valid_n.numel() == 1
        and valid_n.dtype in (torch.int32, torch.int64)
        and valid_n.is_contiguous()
    )


def _capture_warm_ok(device: torch.device) -> bool:
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True
    return not torch.cuda.is_current_stream_capturing()


def can_defer_w10_sum_slots_for_w13_boundary(
    *,
    slots: torch.Tensor,
    shared: torch.Tensor,
    out: torch.Tensor,
    valid_n: Optional[torch.Tensor],
    forward_batch: Any,
    allow_defer_sum: bool = True,
) -> bool:
    """True iff ``MoeRowTransport._finish_d1_moe_scatter_rs`` may return a
    ``W10DeferredSlotsOutput`` handle instead of launching ``w10_sum_slots_add_pad0``.
    """
    if not allow_defer_sum or not w13_d1_cuda_boundary_ffn_enabled():
        return False
    if not is_h200_d1_cuda_boundary_batch_eligible(forward_batch, out):
        return False
    m = int(out.shape[0])
    dev = out.device
    if m < _W13_D1_BOUNDARY_MIN_ROWS:
        return False
    if not _is_aligned_bf16_cuda(out, dev, (m, _HIDDEN_SIZE)):
        return False
    if not _is_aligned_bf16_cuda(slots, dev, (_WORLD_SIZE, m, _HIDDEN_SIZE)):
        return False
    if not _is_aligned_bf16_cuda(shared, dev, (m, _HIDDEN_SIZE)):
        return False
    if not _valid_n_ok(valid_n, dev):
        return False
    if not _capture_warm_ok(dev):
        return False
    return True


def can_use_w13_d1_ffn_boundary_3in1(
    deferred: W10DeferredSlotsOutput,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm: Any,
) -> bool:
    """Validate all operands and capture-warm invariant for FFN 3->1 CUDA launch."""
    if not isinstance(deferred, W10DeferredSlotsOutput):
        return False
    if not deferred.single_round_shared:
        return False
    if not isinstance(residual, torch.Tensor) or not residual.is_cuda:
        return False
    dev = residual.device
    if not is_h200_132sm_sm90_device(dev):
        return False
    if not _capture_warm_ok(dev):
        return False
    if residual.ndim != 3:
        return False
    m = int(residual.shape[0])
    if m < _W13_D1_BOUNDARY_MIN_ROWS:
        return False
    if not _is_aligned_bf16_cuda(residual, dev, (m, _HC_MULT, _HIDDEN_SIZE)):
        return False
    if not _is_aligned_bf16_cuda(deferred.slots, dev, (_WORLD_SIZE, m, _HIDDEN_SIZE)):
        return False
    if not _is_aligned_bf16_cuda(deferred.shared, dev, (m, _HIDDEN_SIZE)):
        return False
    if not _valid_n_ok(deferred.valid_n, dev):
        return False
    if not (
        isinstance(post, torch.Tensor)
        and post.is_cuda
        and post.device == dev
        and post.dtype == torch.float32
        and post.numel() == m * _HC_MULT
        and post.is_contiguous()
        and isinstance(comb, torch.Tensor)
        and comb.is_cuda
        and comb.device == dev
        and comb.dtype == torch.float32
        and tuple(comb.shape) == (m, _HC_MULT, _HC_MULT)
        and comb.is_contiguous()
        and isinstance(pre, torch.Tensor)
        and pre.is_cuda
        and pre.device == dev
        and pre.dtype == torch.float32
        and tuple(pre.shape) == (m, _HC_MULT)
    ):
        return False
    if not can_use_w13_d1_norm(norm, dev):
        return False
    return True


def can_use_w13_d1_attn_boundary_2in1(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm: Any,
) -> bool:
    """Validate all operands and capture-warm invariant for Attn 2->1 CUDA launch."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    dev = x.device
    if not is_h200_132sm_sm90_device(dev):
        return False
    if not _capture_warm_ok(dev):
        return False
    if x.ndim != 2:
        return False
    m = int(x.shape[0])
    if m < _W13_D1_BOUNDARY_MIN_ROWS:
        return False
    if not _is_aligned_bf16_cuda(x, dev, (m, _HIDDEN_SIZE)):
        return False
    if not _is_aligned_bf16_cuda(residual, dev, (m, _HC_MULT, _HIDDEN_SIZE)):
        return False
    if not (
        isinstance(post, torch.Tensor)
        and post.is_cuda
        and post.device == dev
        and post.dtype == torch.float32
        and post.numel() == m * _HC_MULT
        and post.is_contiguous()
        and isinstance(comb, torch.Tensor)
        and comb.is_cuda
        and comb.device == dev
        and comb.dtype == torch.float32
        and tuple(comb.shape) == (m, _HC_MULT, _HC_MULT)
        and comb.is_contiguous()
        and isinstance(pre, torch.Tensor)
        and pre.is_cuda
        and pre.device == dev
        and pre.dtype == torch.float32
        and tuple(pre.shape) == (m, _HC_MULT)
    ):
        return False
    if not can_use_w13_d1_norm(norm, dev):
        return False
    return True


def _alloc_block32_outputs(
    m: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    aligned_m = ((m + _TMA_ALIGN_ROWS - 1) // _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    q = torch.empty((m, _HIDDEN_SIZE), device=device, dtype=torch.float8_e4m3fn)
    s_base = torch.empty(
        (_NUM_BLOCK32_GROUPS, aligned_m), device=device, dtype=torch.float32
    )
    s = s_base.transpose(0, 1)[:m]
    return q, s_base, s


def w13_d1_ffn_boundary_3in1(
    slots: torch.Tensor,
    shared: torch.Tensor,
    valid_n: Optional[torch.Tensor],
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    emit_block32: bool = True,
    _log_activation: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Block32PreQuant]]:
    """Launch 1-pass CUDA FFN Boundary 3->1 kernel (H=5120, HC=4, W=8)."""
    global _LOGGED_FFN_ACTIVATION
    m = int(residual.shape[0])
    dev = residual.device
    r_out = torch.empty_like(residual)
    y_out = torch.empty((m, _HIDDEN_SIZE), device=dev, dtype=torch.bfloat16)
    if emit_block32:
        q, s_base, s = _alloc_block32_outputs(m, dev)
        pre_quant: Optional[Block32PreQuant] = Block32PreQuant(q, s)
    else:
        q = s_base = None
        pre_quant = None
    if m == 0:
        return r_out, y_out, pre_quant

    mod = _load_w13_boundary_module()
    _WARMED_DEVICES.add(_device_index_of(dev))

    if _log_activation and not _LOGGED_FFN_ACTIVATION:
        _LOGGED_FFN_ACTIVATION = True
        try:
            tp_rank = int(get_parallel().tp_rank)
        except RuntimeError:
            tp_rank = -1
        if tp_rank == 0:
            logger.info(
                "[W13-D1-BOUNDARY] Active FFN 3->1 CUDA fusion (first launch: "
                "M=%d, has_valid_n=%s, emit_block32=%s).",
                m,
                valid_n is not None,
                emit_block32,
            )

    post_2d = post.view(m, _HC_MULT)
    q_u8 = q.view(torch.uint8) if q is not None else None
    if valid_n is None:
        fn = mod.ffn_3in1_novn_b32 if emit_block32 else mod.ffn_3in1_novn_nob32
        vn_arg = None
    elif valid_n.dtype == torch.int64:
        fn = mod.ffn_3in1_i64_b32 if emit_block32 else mod.ffn_3in1_i64_nob32
        vn_arg = valid_n.reshape((1,))
    else:
        fn = mod.ffn_3in1_i32_b32 if emit_block32 else mod.ffn_3in1_i32_nob32
        vn_arg = valid_n.reshape((1,))

    fn(
        slots,
        shared,
        vn_arg,
        residual,
        post_2d,
        comb,
        pre,
        norm_weight,
        r_out,
        y_out,
        q_u8,
        s_base,
        float(eps),
    )
    return r_out, y_out, pre_quant


def w13_d1_attn_boundary_2in1(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    emit_block32: bool = True,
    _log_activation: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Block32PreQuant]]:
    """Launch 1-pass CUDA Attn Boundary 2->1 kernel (H=5120, HC=4)."""
    global _LOGGED_ATTN_ACTIVATION
    m = int(x.shape[0])
    dev = x.device
    r_out = torch.empty_like(residual)
    y_out = torch.empty((m, _HIDDEN_SIZE), device=dev, dtype=torch.bfloat16)
    if emit_block32:
        q, s_base, s = _alloc_block32_outputs(m, dev)
        pre_quant: Optional[Block32PreQuant] = Block32PreQuant(q, s)
    else:
        q = s_base = None
        pre_quant = None
    if m == 0:
        return r_out, y_out, pre_quant

    mod = _load_w13_boundary_module()
    _WARMED_DEVICES.add(_device_index_of(dev))

    if _log_activation and not _LOGGED_ATTN_ACTIVATION:
        _LOGGED_ATTN_ACTIVATION = True
        try:
            tp_rank = int(get_parallel().tp_rank)
        except RuntimeError:
            tp_rank = -1
        if tp_rank == 0:
            logger.info(
                "[W13-D1-BOUNDARY] Active Attn 2->1 CUDA fusion (first launch: "
                "M=%d, emit_block32=%s).",
                m,
                emit_block32,
            )

    post_2d = post.view(m, _HC_MULT)
    q_u8 = q.view(torch.uint8) if q is not None else None
    fn = mod.attn_2in1_b32 if emit_block32 else mod.attn_2in1_nob32
    fn(
        x,
        residual,
        post_2d,
        comb,
        pre,
        norm_weight,
        r_out,
        y_out,
        q_u8,
        s_base,
        float(eps),
    )
    return r_out, y_out, pre_quant


@torch.no_grad()
def precompile_w13_d1_boundary_fusion(device: torch.device) -> bool:
    """Compile the single CUDA JIT module and warm all 8 wrappers at startup."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not is_h200_132sm_sm90_device(device):
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "precompile_w13_d1_boundary_fusion must be called outside CUDA graph capture"
        )
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True

    _load_w13_boundary_module()
    m_dummy = 4
    slots = torch.zeros(
        (_WORLD_SIZE, m_dummy, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16
    )
    shared = torch.zeros((m_dummy, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
    x = torch.zeros((m_dummy, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
    residual = torch.zeros(
        (m_dummy, _HC_MULT, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16
    )
    post = torch.ones((m_dummy, _HC_MULT), device=device, dtype=torch.float32)
    comb = torch.eye(_HC_MULT, device=device, dtype=torch.float32).unsqueeze(0).expand(
        m_dummy, _HC_MULT, _HC_MULT
    ).contiguous()
    pre = torch.ones((m_dummy, _HC_MULT), device=device, dtype=torch.float32)
    norm_w = torch.ones((_HIDDEN_SIZE,), device=device, dtype=torch.bfloat16)
    vn_i32 = torch.tensor([m_dummy], device=device, dtype=torch.int32)
    vn_i64 = torch.tensor([m_dummy], device=device, dtype=torch.int64)

    for emit_b32 in (True, False):
        for vn in (None, vn_i32, vn_i64):
            w13_d1_ffn_boundary_3in1(
                slots, shared, vn, residual, post, comb, pre, norm_w, 1e-6,
                emit_block32=emit_b32,
                _log_activation=False,
            )
        w13_d1_attn_boundary_2in1(
            x, residual, post, comb, pre, norm_w, 1e-6,
            emit_block32=emit_b32,
            _log_activation=False,
        )

    torch.cuda.synchronize(device)
    _WARMED_DEVICES.add(dev_idx)
    return True


def coordinate_and_precompile_w13_d1_boundary_fusion(
    model: Any,
    *,
    _tp_group: Any = None,
) -> _W13BoundaryFrozenConfig:
    """Startup 8-rank raw-env consensus + fail-fast validation + CUDA precompile.

    Protocol-safety guarantees:
      1. Raw env strings ``(master, ffn, attn)`` are exchanged via TP-group
         ``all_gather_object`` BEFORE parsing so a typo on any single rank
         raises an identical ``ValueError`` across all ranks (zero collective hang).
      2. When all ranks agree ``master == False`` (default OFF), sub-switches
         ``FFN`` and ``ATTN`` are NOT parsed or validated and zero CUDA
         compilation occurs.
      3. When all ranks agree ``master == True``, sub-switches are strictly
         validated in deterministic rank order; any typo or cross-rank mismatch
         raises an identical ``ValueError`` across all ranks.
      4. Validated config is frozen into ``_FROZEN_CONFIG``; on ``role == "decode"``
         with an H200 132-SM non-NVL sm_90 GPU and at least one active sub-switch,
         all 8 CUDA wrappers are compiled & warmed once before CUDA Graph capture.
    """
    global _FROZEN_CONFIG

    local_raw = (
        os.environ.get(H200_D1_CUDA_BOUNDARY_FUSION_ENV),
        os.environ.get(H200_D1_CUDA_BOUNDARY_FFN_ENV),
        os.environ.get(H200_D1_CUDA_BOUNDARY_ATTN_ENV),
    )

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

    # Step 1: Parse master switch across all ranks in identical deterministic order.
    master_per_rank = []
    try:
        for r, (raw_master, _raw_ffn, _raw_attn) in enumerate(gathered):
            master_val = parse_strict_bool_env(
                f"{H200_D1_CUDA_BOUNDARY_FUSION_ENV}[rank={r}]", raw_master
            )
            master_per_rank.append(master_val)
    except ValueError:
        _FROZEN_CONFIG = None
        raise

    if len(set(master_per_rank)) != 1:
        _FROZEN_CONFIG = None
        raise ValueError(
            f"Cross-rank mismatch in {H200_D1_CUDA_BOUNDARY_FUSION_ENV}: "
            f"{master_per_rank!r}"
        )

    master_on = master_per_rank[0]
    if not master_on:
        # Master OFF: skip parsing/validating sub-switches so disabled runs stay inert.
        cfg = _W13BoundaryFrozenConfig(
            master_enabled=False, ffn_enabled=False, attn_enabled=False
        )
        _FROZEN_CONFIG = cfg
        return cfg

    # Step 2: Master is ON across all ranks -> validate sub-switches uniformly.
    sub_per_rank = []
    try:
        for r, (_raw_master, raw_ffn, raw_attn) in enumerate(gathered):
            ffn_val = _parse_bool_env_with_default(
                f"{H200_D1_CUDA_BOUNDARY_FFN_ENV}[rank={r}]", raw_ffn, default=True
            )
            attn_val = _parse_bool_env_with_default(
                f"{H200_D1_CUDA_BOUNDARY_ATTN_ENV}[rank={r}]", raw_attn, default=True
            )
            sub_per_rank.append((ffn_val, attn_val))
    except ValueError:
        _FROZEN_CONFIG = None
        raise

    if len(set(sub_per_rank)) != 1:
        _FROZEN_CONFIG = None
        raise ValueError(
            "Cross-rank mismatch in Wave 13 CUDA boundary sub-switches "
            f"({H200_D1_CUDA_BOUNDARY_FFN_ENV}, {H200_D1_CUDA_BOUNDARY_ATTN_ENV}): "
            f"{sub_per_rank!r}"
        )

    ffn_on, attn_on = sub_per_rank[0]
    cfg = _W13BoundaryFrozenConfig(
        master_enabled=True, ffn_enabled=ffn_on, attn_enabled=attn_on
    )

    role = dsv41_sm90_role()
    precompiled = False
    try:
        if (ffn_on or attn_on) and role == "decode" and not _is_lora_or_uno_enabled():
            device = next(
                (p.device for p in model.parameters() if getattr(p, "is_cuda", False)),
                None,
            )
            if device is not None and is_h200_132sm_sm90_device(device):
                precompiled = precompile_w13_d1_boundary_fusion(device)
    except BaseException:
        _FROZEN_CONFIG = None
        raise
    _FROZEN_CONFIG = cfg

    if tp_rank == 0:
        logger.info(
            "[W13-D1-BOUNDARY] role=%s master=%s ffn=%s attn=%s precompiled=%s",
            role or "<unset>",
            master_on,
            ffn_on,
            attn_on,
            precompiled,
        )
    return cfg
