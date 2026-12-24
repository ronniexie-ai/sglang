"""Opt-in H200 SM90 D1-decode 1-pass fused RMSNorm + block-32 ue8m0 FP8 quant.

Batch 13 Wave A silicon-verified on NVIDIA H200 (132 SMs, sm_90, cold L2 3xABBA):
  - K=5120 (86 calls/step): 22.5-23.6 us -> 8.5-9.3 us (+57.6%..+60.8% conservative)
  - K=1280 (43 calls/step): 22.1-23.5 us -> 6.4-6.8 us (+69.0%..+70.9% conservative)
  - Combined 129 calls/step: +1.77..+1.83 ms/step conservative (+1.86..+1.95 ms median)

Design invariants:
  1. Strictly opt-in via ``SGLANG_OPT_H200_D1_FUSED_RMSNORM_BLOCK32_QUANT=1``
     (default OFF -> 100% stock path with zero overhead).
  2. Strictly scoped to verified NVIDIA H200 (132-SM, non-NVL, sm_90) D1 decode
     (``dsv41_sm90_role() == "decode"`` and decode/target_verify/idle batch,
     non-CP, non-deterministic, non-batch-invariant, non-SP, non-LoRA).
     Zero impact on Prefill (``role == "prefill"`` or ``EXTEND``/``MIXED``).
  3. Multi-consumer safety: supports ``emit_bf16=True`` (writes BOTH the BF16
     RMSNorm output ``y`` AND MN-major ``(q_fp8, s_mn)`` in one pass so BF16
     consumers such as MoE router, Humming routed quant, indexer, and compressor
     receive exact BF16 rows) and ``emit_bf16=False`` (single-consumer ``q_norm``
     sites with zero downstream BF16 readers).
  4. Handles contiguous AND inner-contiguous strided 2D BF16 inputs (such as
     ``qkv_a[..., :1280]`` with ``stride=(1792, 1)``) without a copy.
  5. Exact ``fp8_block32_act_quant_ue8m0_mn_major`` quantization math (1e-10
     amax floor, ue8m0 power-of-two scale, [-448, 448] clamp, satfinite e4m3,
     TMA-aligned ``[K // 32, align(M, 4)].t()[:M]`` MN-major scale layout).
  6. 100% CUDA-Graph capture/replay safe (zero host sync, static grid & buffers)
     and startup-precompiled via ``precompile_kernels_after_loading``.
"""

from functools import lru_cache, partial
import logging
import os
from typing import Any, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

H200_D1_FUSED_RMSNORM_QUANT_ENV = "SGLANG_OPT_H200_D1_FUSED_RMSNORM_BLOCK32_QUANT"

_ALLOWED_K = frozenset((1280, 5120))
_TMA_ALIGN_ROWS = 4
_DEFAULT_NUM_WARPS = 8

_LORA_ATTRS = (
    "base_layer",
    "lora_a",
    "lora_b",
    "A_buffer",
    "B_buffer",
    "lora_a_stacked",
    "lora_b_stacked",
)

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("", "0", "false", "no", "off", "none"))

_PRECOMPILED_DEVICES: set[int] = set()
_LOGGED_ACTIVATION: bool = False


class Block32PreQuant(NamedTuple):
    """Pre-quantized block-32 ue8m0 MN-major activation pair ``(q_fp8, scale_mn)``.

    Subclasses ``tuple`` so ``Fp8LinearMethod.apply`` consumes it directly as
    ``(input, input_scale)`` with zero changes to ``fp8.py``, while remaining
    strictly distinguishable from ``Mxfp8SwizzledInput`` and arbitrary tuples via
    ``isinstance(x, Block32PreQuant)``.
    """

    q: torch.Tensor
    scale: torch.Tensor


def parse_strict_bool_env(env_name: str, raw: Optional[str]) -> bool:
    """Parse an opt-in boolean env var with fail-fast ``ValueError`` on typos."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _FALSE_VALUES:
        return False
    if norm in _TRUE_VALUES:
        return True
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected one of "
        f"'0', '1', 'false', 'true', 'off', 'on', 'no', 'yes'."
    )


def h200_d1_fused_rmsnorm_block32_quant_enabled() -> bool:
    """Validated opt-in switch for H200 D1 1-pass RMSNorm + block32 FP8 quant."""
    return parse_strict_bool_env(
        H200_D1_FUSED_RMSNORM_QUANT_ENV,
        os.environ.get(H200_D1_FUSED_RMSNORM_QUANT_ENV),
    )


@lru_cache(maxsize=None)
def _is_h200_132sm_sm90_device_index(device_index: int) -> bool:
    if device_index < 0 or not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(device_index)
        name = str(getattr(props, "name", "") or "")
        sm_count = int(getattr(props, "multi_processor_count", 0))
        major = getattr(props, "major", None)
        minor = getattr(props, "minor", None)
        if major is None or minor is None:
            return False
        cap = (int(major), int(minor))
    except (RuntimeError, AssertionError):
        return False
    return (
        "NVIDIA H200" in name
        and "NVL" not in name.upper()
        and sm_count == 132
        and cap == (9, 0)
    )


def is_h200_132sm_sm90_device(device: torch.device) -> bool:
    if getattr(device, "type", None) != "cuda":
        return False
    idx = device.index
    if idx is None:
        try:
            idx = torch.cuda.current_device()
        except (RuntimeError, AssertionError):
            return False
    return _is_h200_132sm_sm90_device_index(int(idx))


def _is_lora_globally_enabled() -> bool:
    from sglang.srt.runtime_context import get_lora

    try:
        lora_ctx = get_lora()
    except RuntimeError:
        return False
    return bool(
        lora_ctx is not None
        and (
            getattr(lora_ctx, "enable_lora", False)
            or bool(getattr(lora_ctx, "lora_paths", None))
        )
    )


def _linear_has_lora_wrapper(linear: Any) -> bool:
    if linear is None:
        return False
    if "lora" in type(linear).__name__.lower():
        return True
    for attr in _LORA_ATTRS:
        if getattr(linear, attr, None) is not None:
            return True
    return False


def is_h200_d1_decode_forward_batch(forward_batch: Any) -> bool:
    """True iff running in D1 decode role on a decode/verify/idle non-CP batch."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
    from sglang.srt.runtime_context import get_exec, get_forward

    if dsv41_sm90_role() != "decode":
        return False
    if forward_batch is None:
        return False
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None:
        return False
    if not (mode.is_decode() or mode.is_target_verify() or mode.is_idle()):
        return False
    if is_cp_active(forward_batch):
        return False
    if is_batch_invariant_mode_enabled():
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    fwd = get_forward()
    if getattr(fwd, "sp_active", False) or getattr(
        fwd, "flashinfer_trtllm_bypass", False
    ):
        return False
    return True


def linear_accepts_h200_block32_ue8m0_prequant(
    linear: Any, *, m: int, expected_k: int
) -> bool:
    """True iff ``linear((q_fp8, s_mn))`` safely executes ``block32_routed_linear``."""
    if linear is None or m <= 0 or expected_k not in _ALLOWED_K:
        return False
    if _is_lora_globally_enabled() or _linear_has_lora_wrapper(linear):
        return False
    qm = getattr(linear, "quant_method", None)
    if qm is None or not callable(getattr(qm, "apply", None)):
        return False
    if not getattr(qm, "block_quant", False):
        return False
    if list(getattr(qm, "weight_block_size", None) or ()) != [32, 32]:
        return False
    if (
        getattr(qm, "use_marlin", False)
        or getattr(qm, "use_mxfp8", False)
        or getattr(qm, "block_fp8_as_mxfp8", False)
        or getattr(linear, "block_fp8_mxfp8_ready", False)
        or getattr(linear, "_block_fp8_bf16_weight", None) is not None
    ):
        return False
    w8a8_fn = getattr(qm, "w8a8_block_fp8_linear", None)
    if not isinstance(w8a8_fn, partial):
        return False
    kw = w8a8_fn.keywords or {}
    routes = kw.get("block32_routes")
    if routes is None or kw.get("act_scale_ue8m0") is not True:
        return False
    if m <= int(getattr(routes, "triton_max_m", 0)):
        return False
    weight = getattr(linear, "weight", None)
    weight_scale = getattr(linear, "weight_scale_inv", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(weight_scale, torch.Tensor)
        or not weight.is_cuda
        or not weight_scale.is_cuda
        or weight.device != weight_scale.device
        or weight.ndim != 2
        or weight_scale.ndim != 2
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype != torch.float32
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
        or int(weight.shape[0]) <= 0
        or int(weight.shape[1]) != expected_k
        or tuple(weight_scale.shape)
        != ((int(weight.shape[0]) + 31) // 32, expected_k // 32)
    ):
        return False
    return True


def can_use_h200_d1_fused_rmsnorm_block32_quant_tensor(
    x: torch.Tensor,
    norm: Any,
    *,
    expected_k: Optional[int] = None,
) -> bool:
    """Validate input tensor, RMSNorm module, and H200 device eligibility."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    if x.ndim != 2 or x.shape[0] <= 0 or x.stride(1) != 1:
        return False
    k = int(x.shape[1])
    if k not in _ALLOWED_K or (expected_k is not None and k != expected_k):
        return False
    if x.dtype != torch.bfloat16:
        return False
    if norm is None:
        return False
    weight = getattr(norm, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or tuple(weight.shape) != (k,)
    ):
        return False
    if getattr(norm, "cast_x_before_out_mul", False):
        return False
    if getattr(norm, "variance_size_override", None) is not None:
        return False
    if getattr(norm, "bias", None) is not None:
        return False
    if not is_h200_132sm_sm90_device(x.device):
        return False
    return True


@triton.jit
def _fused_rmsnorm_block32_act_quant_ue8m0_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    s_ptr,
    x_stride,
    y_stride,
    q_stride,
    s_stride_g,
    eps,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_G_PAD: tl.constexpr,
    INV_K: tl.constexpr,
    EMIT_BF16: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * INV_K + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(y_ptr + row * y_stride + offs, y, mask=mask)
    yg = tl.reshape(y.to(tl.float32), (NUM_G_PAD, 32))
    # Exact fp8_block32_act_quant_ue8m0_mn_major math: amax floor 1e-10,
    # e = log2_ceil(amax / 448), multiply by 2^-e, clamp [-448, 448], satfinite e4m3.
    amax = tl.maximum(tl.max(tl.abs(yg), axis=1), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(yg * scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    g = tl.arange(0, NUM_G_PAD)
    g_mask = g < (K // 32)
    q_offs = tl.reshape(offs, (NUM_G_PAD, 32))
    tl.store(q_ptr + row * q_stride + q_offs, q, mask=g_mask[:, None])
    tl.store(s_ptr + g.to(tl.int64) * s_stride_g + row, scale_inv, mask=g_mask)


def fused_rmsnorm_block32_act_quant_ue8m0(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    emit_bf16: bool = True,
) -> Tuple[Optional[torch.Tensor], Block32PreQuant]:
    """1-pass RMSNorm + block-32 ue8m0 MN-major FP8 quantization.

    Args:
        x: 2D CUDA bfloat16 tensor ``[M, K]`` with ``stride(1) == 1`` and
            ``K in (1280, 5120)``. Arbitrary ``stride(0)`` is supported.
        weight: Contiguous 1D CUDA bfloat16 RMSNorm weight ``[K]``.
        eps: RMSNorm epsilon (float).
        emit_bf16: When True, also materializes and returns the BF16 normalized
            output ``y`` in the same kernel launch; when False, returns
            ``(None, Block32PreQuant(q, s))`` with zero BF16 store traffic.

    Returns:
        ``(y_bf16_or_none, Block32PreQuant(q_fp8, s_mn_major))``.
    """
    global _LOGGED_ACTIVATION
    if not (x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16 and x.stride(1) == 1):
        raise ValueError(
            f"Expected 2D CUDA bf16 tensor with stride(1)==1, got shape={tuple(x.shape)}, "
            f"stride={tuple(x.stride())}, dtype={x.dtype}, device={x.device}"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    if k not in _ALLOWED_K:
        raise ValueError(f"Unsupported K={k}; expected one of {sorted(_ALLOWED_K)}")
    if not (
        weight.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and tuple(weight.shape) == (k,)
    ):
        raise ValueError(
            f"Expected contiguous CUDA bf16 weight ({k},) on {x.device}, got "
            f"shape={tuple(weight.shape)}, dtype={weight.dtype}, device={weight.device}"
        )

    num_groups = k // 32
    aligned_m = triton.cdiv(m, _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    y = torch.empty((m, k), device=x.device, dtype=torch.bfloat16) if emit_bf16 else None
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        (num_groups, aligned_m), device=x.device, dtype=torch.float32
    ).transpose(0, 1)[:m]
    if m == 0:
        return y, Block32PreQuant(q, s)

    if not _LOGGED_ACTIVATION:
        _LOGGED_ACTIVATION = True
        from sglang.srt.runtime_context import get_parallel

        try:
            tp_rank = get_parallel().tp_rank
        except RuntimeError:
            tp_rank = -1
        if tp_rank == 0:
            logger.info(
                "[W12-D1-NORMQUANT] Active %s=1 (first launch: M=%d, K=%d, "
                "emit_bf16=%s, x_stride=%d).",
                H200_D1_FUSED_RMSNORM_QUANT_ENV,
                m,
                k,
                emit_bf16,
                int(x.stride(0)),
            )

    block_k = triton.next_power_of_2(k)
    _fused_rmsnorm_block32_act_quant_ue8m0_kernel[(m,)](
        x,
        weight,
        y if y is not None else q,
        q,
        s,
        int(x.stride(0)),
        int(y.stride(0)) if y is not None else 0,
        int(q.stride(0)),
        int(s.stride(1)),
        float(eps),
        K=k,
        BLOCK_K=block_k,
        NUM_G_PAD=block_k // 32,
        INV_K=1.0 / float(k),
        EMIT_BF16=bool(emit_bf16),
        num_warps=_DEFAULT_NUM_WARPS,
    )
    return y, Block32PreQuant(q, s)


@torch.no_grad()
def precompile_h200_d1_fused_rmsnorm_block32_quant(device: torch.device) -> bool:
    """Compile all 4 production specializations at startup (zero online JIT)."""
    if not is_h200_132sm_sm90_device(device):
        return False
    idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if idx in _PRECOMPILED_DEVICES:
        return True
    # Cover exact production (K, x_stride, emit_bf16) shapes:
    #   1. (5120, 5120, True)  -- input_layernorm & post_attention_layernorm (86 sites)
    #   2. (1280, 1280, False) -- Draft q_norm / non-fused wq_a (3 sites)
    #   3. (1280, 1792, False) -- Target strided qkv_a[..., :1280] non-indexer (~32 sites)
    #   4. (1280, 1792, True)  -- Target strided qkv_a[..., :1280] indexer (~8 sites)
    m_dummy = 16
    x_5120 = torch.zeros((m_dummy, 5120), device=device, dtype=torch.bfloat16)
    w_5120 = torch.ones((5120,), device=device, dtype=torch.bfloat16)
    fused_rmsnorm_block32_act_quant_ue8m0(x_5120, w_5120, 1e-6, emit_bf16=True)

    x_1280 = torch.zeros((m_dummy, 1280), device=device, dtype=torch.bfloat16)
    w_1280 = torch.ones((1280,), device=device, dtype=torch.bfloat16)
    fused_rmsnorm_block32_act_quant_ue8m0(x_1280, w_1280, 1e-6, emit_bf16=False)

    qkv_a = torch.zeros((m_dummy, 1792), device=device, dtype=torch.bfloat16)
    q_strided = qkv_a[:, :1280]
    fused_rmsnorm_block32_act_quant_ue8m0(q_strided, w_1280, 1e-6, emit_bf16=False)
    fused_rmsnorm_block32_act_quant_ue8m0(q_strided, w_1280, 1e-6, emit_bf16=True)

    torch.cuda.synchronize(device)
    _PRECOMPILED_DEVICES.add(idx)
    return True


def coordinate_and_precompile_w12_d1_pack(model: Any) -> None:
    """Rank-uniform fail-fast env validation + startup Triton precompile.

    Validates all 3 Wave 12 D1 switches plus SGLANG_OPT_H200_WO_A_ROPE_QUANT_MODE
    across all TP ranks before serving or CUDA Graph capture so a misconfigured
    or rank-divergent switch never causes a collective hang or rank-local kernel
    divergence, then precompiles the 4 Triton specializations for Winner #1 when
    active.
    """
    from sglang.kernels.ops.attention.dsv4.wo_a_rope_quant import (
        H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV,
        validate_h200_wo_a_rope_quant_config,
    )
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
    from sglang.srt.layers.quantization.fp8_block32_sm90 import (
        H200_D1_WOA_S3_SMALL_M_ENV,
        parse_h200_d1_woa_s3_small_m_env,
    )

    woa_mode_env = "SGLANG_OPT_H200_WO_A_ROPE_QUANT_MODE"
    local_raw = (
        os.environ.get(H200_D1_FUSED_RMSNORM_QUANT_ENV),
        os.environ.get(H200_D1_WOA_S3_SMALL_M_ENV),
        os.environ.get(H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV),
        os.environ.get(woa_mode_env),
    )

    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel

    tp_rank = 0
    tp_group = None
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

    gathered = (
        tp_group.all_gather_object(local_raw) if tp_group is not None else [local_raw]
    )

    # Validate every rank's raw strings in deterministic rank order so all ranks
    # raise identically if ANY rank has a typo or cross-rank config divergence.
    parsed_per_rank = []
    for raw_nq, raw_s3, raw_rq_all, raw_rq_mode in gathered:
        nq = parse_strict_bool_env(H200_D1_FUSED_RMSNORM_QUANT_ENV, raw_nq)
        s3 = parse_h200_d1_woa_s3_small_m_env(raw_s3)
        rq_all = parse_strict_bool_env(H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV, raw_rq_all)
        rq_mode = validate_h200_wo_a_rope_quant_config(
            mode_override=raw_rq_mode, all_m_override=raw_rq_all
        )
        parsed_per_rank.append((nq, s3, rq_all, rq_mode))

    if len(set(parsed_per_rank)) != 1:
        field_names = (
            H200_D1_FUSED_RMSNORM_QUANT_ENV,
            H200_D1_WOA_S3_SMALL_M_ENV,
            H200_D1_WO_A_ROPE_QUANT_ALL_M_ENV,
            woa_mode_env,
        )
        mismatched = [
            f"{name}={[cfg[idx] for cfg in parsed_per_rank]!r}"
            for idx, name in enumerate(field_names)
            if len({cfg[idx] for cfg in parsed_per_rank}) > 1
        ]
        raise ValueError(
            "Cross-rank mismatch in Wave 12 D1 switches "
            f"[{', '.join(mismatched)}] "
            f"(fields={field_names!r}, per_rank={parsed_per_rank!r})"
        )

    normq_on, woa_s3_on, rope_all_m_on, woa_mode = parsed_per_rank[0]

    if not (normq_on or woa_s3_on or rope_all_m_on):
        return

    role = dsv41_sm90_role()
    precompiled = False
    if normq_on and role == "decode":
        device = next(
            (p.device for p in model.parameters() if getattr(p, "is_cuda", False)),
            None,
        )
        if device is not None and is_h200_132sm_sm90_device(device):
            precompiled = precompile_h200_d1_fused_rmsnorm_block32_quant(device)

    if tp_rank == 0:
        logger.info(
            "[W12-D1-PACK] role=%s fused_rmsnorm_block32_quant=%s (precompiled=%s) "
            "woa_s3_small_m=%s woa_rope_quant_coalesced_all_m=%s woa_rope_quant_mode=%s",
            role or "<unset>",
            normq_on,
            precompiled,
            woa_s3_on,
            rope_all_m_on,
            woa_mode,
        )
