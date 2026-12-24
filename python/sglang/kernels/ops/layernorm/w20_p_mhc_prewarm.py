"""Opt-in Wave 20 H200 SM90 Prefill-only mHC WGMMA ``slice_w`` ``per_cta==16`` boot prewarm (v3).

Eliminates the ~0.95-1.00 s online Gluon WGMMA JIT stalls observed on live
32xH200 prefill nodes (E032 ``S4 C=40`` ``tym-7 L726`` 1,166.44 ms at
``39,982`` tokens -> ``M=5000``; E032 ``S4H C=256`` ``tym-5/6`` 1.00 s at
``~39.4K`` tokens -> ``M=4928``).

Root cause:
  On ``NVIDIA H200`` (132 SMs, ``_CTAS_PER_SM_LARGE=3`` -> ``396`` CTAs,
  ``K=20480``, ``num_slices=80``, ``K_PER_SLICE=256``):
    - Across all integer ``M`` in ``[1024..6144]``, the full ``per_cta == 16``
      band is ``M in [4737..5056]`` (320 integer rows, ``n_m_tiles in {75..79}``;
      4736 -> 74 tiles / ``per_cta=15``, 5057 -> 80 tiles / ``per_cta=17``).
    - Under CP=8 aligned rows (step 8), the band starts at ``M=4744`` (40 rows).
    - None of the 4 ``_hc_mix_partial_wgmma_slice_w_kernel`` entries in
      ``dsv41_sm90.json`` carry ``tt.divisibility=16`` on ``units_per_cta``.
    - Because no tile count in ``{75..79}`` is divisible by 16, prewarming the
      two aligned shapes ``M=4928`` (``M % 16 == 0``) and ``M=5000``
      (``M % 16 == 8``) covers 100% of all 320 integer ``per_cta == 16`` rows.

Design invariants:
  1. Single opt-in master switch ``SGLANG_OPT_H200_P_MHC_PERCTA16_PREWARM``
     (default OFF, strict fail-fast boolean, 0 sub-switches, 0 JSON edits).
  2. Resolve TP CPU communication group FIRST (safely handling unwritten derived
     attributes on confirmed singletons while remaining fail-closed for
     multi-rank jobs). Wrap all local discovery probes in exception-safe,
     non-throwing bounded diagnostic packaging before the single raw-env
     ``all_gather_object`` so OFF NEVER depends on hardware/model discovery and
     no single-rank probe or unprintable-exception error can hang peers at
     either barrier.
  3. Default-OFF / D1 / mix / encoder (including ``model.encoder_only`` &
     ``model.config.encoder_only``) / mhc-disabled / non-H200 / non-K=20480:
     0 Triton/Gluon/mHC imports, 0 JIT compile, 0 extra HBM, 0 hot-path
     ``os.getenv``, and only 1 startup gather (0 second gather, 0 per-step Gloo).
  4. When enabled on homogeneous verified ``NVIDIA H200`` 132-SM SM90 prefill
     ranks with ``K=20480`` / ``hc_mult=4`` / ``num_slices=80`` / ``K_PER_SLICE=256``:
     runs local prewarm inside ``_scoped_cuda_device(dev_idx)`` (refusing CUDA
     graph capture and ``torch.compile`` before any allocation), ALWAYS attempts
     ``torch.cuda.synchronize(device)`` inside the scoped device BEFORE freeing
     transient buffers (including on partial-launch / OOM failures, preserving
     primary exceptions while attaching best-effort cleanup notes), compares and
     forwards raw unstripped ``props.name`` (100% parity with ``sm90_hc_rows``),
     and executes a mandatory startup outcome ``all_gather_object`` BEFORE committing
     frozen state so no rank ever raises while healthy peers proceed to the next
     collective.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, Iterator, Optional

import torch

from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_MHC_PERCTA16_PREWARM_ENV = "SGLANG_OPT_H200_P_MHC_PERCTA16_PREWARM"

# Exact DSV4.1 H200 production mHC slice_w per_cta==16 target contract:
#   - Full integer per_cta==16 band: M in [4737..5056] (320 rows, tiles 75..79)
#   - Step-8 CP-local band:          M in [4744..5056] (40 rows)
#   - Two aligned signatures cover 100% of all 320 integer rows:
#       M=4928 (M % 16 == 0, tiles=77, units=6160, per_cta=16, grid=385)
#       M=5000 (M % 16 == 8, tiles=79, units=6320, per_cta=16, grid=395)
W20_MHC_PERCTA16_M_SHAPES: tuple[int, int] = (4928, 5000)
W20_MHC_PERCTA16_INT_MIN_M = 4737
W20_MHC_PERCTA16_INT_MAX_M = 5056
W20_H200_EXACT_DEVICE_NAME = "NVIDIA H200"
W20_H200_SM_COUNT = 132
W20_MHC_BLOCK_M = 64
W20_MHC_BLOCK_K = 64
W20_MHC_LARGE_M = 1024
W20_MHC_CTAS_PER_SM_LARGE = 3
W20_MHC_SLICE_W_MAX_K = 256
W20_MHC_TARGET_PER_CTA = 16
W20_MHC_EXPECTED_HIDDEN_SIZE = 5120
W20_MHC_EXPECTED_HC_MULT = 4
W20_MHC_EXPECTED_K = W20_MHC_EXPECTED_HIDDEN_SIZE * W20_MHC_EXPECTED_HC_MULT  # 20480
W20_MHC_EXPECTED_NUM_SLICES = 80
W20_MHC_EXPECTED_K_PER_SLICE = W20_MHC_EXPECTED_K // W20_MHC_EXPECTED_NUM_SLICES  # 256

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_UNSET = object()
_W20_MAX_EXC_DIAG_CHARS = 512

_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_WARMED_DEVICES: set[int] = set()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _safe_format_exc(
    exc: BaseException, *, max_chars: int = _W20_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded exception diagnostic with literal fallback.

    Never raises even if ``str(exc)`` fails (e.g., ``RuntimeError(10**5000)``
    under Python 3.12's int-to-str digit limit, or broken custom ``__str__`` /
    ``__name__``). Always returns a plain built-in ``str`` safe for
    ``all_gather_object``.
    """
    try:
        raw_name = type(exc).__name__
        if isinstance(raw_name, str) and raw_name:
            exc_name = str.__str__(raw_name)[:128]
        else:
            exc_name = "Exception"
    except BaseException:
        exc_name = "Exception"
    try:
        raw_detail = str(exc)
        if not isinstance(raw_detail, str):
            return f"{exc_name}: <unprintable exception>"
        detail = str.__str__(raw_detail)
        if len(detail) > max_chars:
            detail = f"{detail[:max_chars]}...<truncated>"
        return f"{exc_name}: {detail}" if detail else exc_name
    except BaseException:
        return f"{exc_name}: <unprintable exception>"


def _safe_add_note(
    exc: BaseException, prefix: str, secondary_exc: BaseException
) -> None:
    """Best-effort ``exc.add_note(...)`` that never raises or masks ``exc``."""
    try:
        add_note = getattr(exc, "add_note", None)
        if callable(add_note):
            add_note(f"{prefix}: {_safe_format_exc(secondary_exc)}")
    except BaseException:
        pass


def parse_w20_p_mhc_prewarm_env(env_name: str, raw: Optional[str]) -> bool:
    """Strict fail-fast boolean parser matching ``EnvStrictBool(False)``."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid value for {env_name}: {raw!r}; expected one of "
        "0/1/true/false/yes/no/on/off"
    )


def _device_index_of(device: torch.device) -> int:
    return (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )


@contextlib.contextmanager
def _scoped_cuda_device(dev_idx: int) -> Iterator[None]:
    """Bind CUDA device context to ``dev_idx`` when supported by ``torch.cuda``."""
    cuda_device_ctx = getattr(torch.cuda, "device", None)
    if callable(cuda_device_ctx):
        with cuda_device_ctx(dev_idx):
            yield
    else:
        yield


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None:
        fn = getattr(compiler, "is_compiling", None)
        if callable(fn):
            return bool(fn())
    return False


def _safe_parallel_attr(parallel: Any, name: str) -> Any:
    """Read an attribute on ``get_parallel()`` without raising on unwritten derived fields."""
    if parallel is None:
        return _UNSET
    try:
        return getattr(parallel, name)
    except (AttributeError, RuntimeError, ValueError):
        return _UNSET


def _model_is_encoder_only(model: Any) -> bool:
    """Veto encoder-only models regardless of stale runtime role flags."""
    if model is None:
        return False
    if bool(getattr(model, "encoder_only", False)):
        return True
    cfg = getattr(model, "config", None)
    if cfg is not None and bool(getattr(cfg, "encoder_only", False)):
        return True
    return False


def _model_has_sm90_mhc_disabled(model: Any) -> bool:
    """True iff decoder layers exist and explicitly disabled SM90 mHC wgmma dispatch."""
    if model is None:
        return False
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is None:
        layers = getattr(model, "layers", None)
    if not layers:
        return False
    saw_hc_layer = False
    for layer in layers:
        has_flag = hasattr(layer, "hc_pre_from_prev_sublayer")
        hc_cfg = getattr(layer, "hc_cfg", None)
        attn_hc = getattr(layer, "attn_hc", None)
        ffn_hc = getattr(layer, "ffn_hc", None)
        if not has_flag and hc_cfg is None and attn_hc is None and ffn_hc is None:
            continue
        saw_hc_layer = True
        if has_flag and not bool(getattr(layer, "hc_pre_from_prev_sublayer")):
            continue
        cfgs = [
            c
            for c in (
                hc_cfg,
                getattr(attn_hc, "cfg", None),
                getattr(ffn_hc, "cfg", None),
            )
            if c is not None
        ]
        if not cfgs:
            return False
        for c in cfgs:
            sm90_cfg = getattr(c, "sm90", _UNSET)
            if sm90_cfg is _UNSET:
                return False
            if (
                sm90_cfg is not None
                and getattr(sm90_cfg, "partial_wgmma_min", None) is not None
            ):
                return False
    return saw_hc_layer


def _resolve_live_role(model: Any) -> str:
    """Resolve effective role; any encoder or non-prefill signal vetoes prefill."""
    if _model_is_encoder_only(model):
        return "encoder"
    sm90_role = str(dsv41_sm90_role() or "")
    try:
        disagg = get_disagg()
    except RuntimeError:
        disagg = None
    if disagg is None:
        return sm90_role
    if bool(getattr(disagg, "encoder_only", False)):
        return "encoder"
    mode = str(getattr(disagg, "disaggregation_mode", ""))
    live_role = mode if mode in ("prefill", "decode") else "mix"
    if sm90_role and sm90_role != live_role:
        return live_role if live_role != "prefill" else sm90_role
    return sm90_role or live_role


def is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Strict per-device ``NVIDIA H200`` 132-SM SM90 CUDA check (zero Triton imports).

    Matches production ``deepseek_v4_mhc._SM90_ROWS`` exact device-name contract
    (rejecting HIP, non-SM90, H20/H20-3e, H100, and synthetic names like
    ``NVIDIA H2000``).
    """
    if device is None:
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not torch.cuda.is_available():
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        dev_idx = _device_index_of(device)
        props = torch.cuda.get_device_properties(dev_idx)
    except Exception:
        return False
    major = int(getattr(props, "major", 0))
    minor = int(getattr(props, "minor", 0))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    raw_name = getattr(props, "name", "")
    name = raw_name if isinstance(raw_name, str) else ""
    return (
        major == 9
        and minor == 0
        and sm_count == W20_H200_SM_COUNT
        and name == W20_H200_EXACT_DEVICE_NAME
    )


def _resolve_model_cuda_device(model: Any) -> Optional[torch.device]:
    if getattr(torch.version, "hip", None) is not None:
        return None
    if not torch.cuda.is_available():
        return None
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "is_cuda", False):
                return param.device
    return torch.device("cuda", torch.cuda.current_device())


def _extract_model_dims(model: Any) -> Optional[tuple[int, int]]:
    """Extract exact DSV4.1 ``(5120, 4)`` mHC dims from ``model.config`` (0 imports)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    hidden_size = getattr(cfg, "hidden_size", None)
    hc_mult = getattr(cfg, "hc_mult", None)
    if (
        not isinstance(hidden_size, int)
        or isinstance(hidden_size, bool)
        or not isinstance(hc_mult, int)
        or isinstance(hc_mult, bool)
    ):
        return None
    if (
        hidden_size != W20_MHC_EXPECTED_HIDDEN_SIZE
        or hc_mult != W20_MHC_EXPECTED_HC_MULT
    ):
        return None
    return (hidden_size, hc_mult)


def _resolve_validated_num_slices(
    hidden_size: int, hc_mult: int, num_sms: int, device_name: str
) -> Optional[int]:
    """Validate against production ``mhc._num_slices_for`` and ``sm90_hc_rows``."""
    if (
        hidden_size != W20_MHC_EXPECTED_HIDDEN_SIZE
        or hc_mult != W20_MHC_EXPECTED_HC_MULT
        or num_sms != W20_H200_SM_COUNT
    ):
        return None
    k = hidden_size * hc_mult
    if k != W20_MHC_EXPECTED_K or k % W20_MHC_BLOCK_K != 0:
        return None

    from sglang.srt.models.deepseek_v4_mhc import sm90_hc_rows

    hc_rows = sm90_hc_rows(device_name)
    if hc_rows.partial_wgmma_min is None:
        return None

    from sglang.kernels.ops.layernorm.mhc import _num_slices_for

    num_slices = int(_num_slices_for(k))
    if (
        num_slices != W20_MHC_EXPECTED_NUM_SLICES
        or k % (num_slices * W20_MHC_BLOCK_K) != 0
        or (k // num_slices) != W20_MHC_EXPECTED_K_PER_SLICE
        or (k // num_slices) > W20_MHC_SLICE_W_MAX_K
    ):
        return None

    ctas = num_sms * W20_MHC_CTAS_PER_SM_LARGE
    for m in W20_MHC_PERCTA16_M_SHAPES:
        if m < W20_MHC_LARGE_M or m < hc_rows.partial_wgmma_min:
            return None
        n_units = _cdiv(m, W20_MHC_BLOCK_M) * num_slices
        per_cta = _cdiv(n_units, min(n_units, ctas))
        if per_cta != W20_MHC_TARGET_PER_CTA:
            return None
    return num_slices


def _configured_multi_rank_world(model: Any) -> int:
    """Detect whether a multi-rank TP/distributed job is configured prior to dist init."""
    try:
        parallel = get_parallel()
    except RuntimeError:
        parallel = None
    if parallel is not None:
        for attr in ("tp_size", "world_size"):
            val = _safe_parallel_attr(parallel, attr)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
        pg = _safe_parallel_attr(parallel, "tp_group")
        if pg is not _UNSET and pg is not None:
            w = getattr(pg, "world_size", None)
            if isinstance(w, int) and not isinstance(w, bool) and w > 1:
                return w

    if model is not None:
        objs = [model]
        for sub_attr in ("config", "model_config", "server_args"):
            try:
                sub_obj = getattr(model, sub_attr, None)
            except Exception:
                sub_obj = None
            if sub_obj is not None:
                objs.append(sub_obj)
        for obj in objs:
            for attr in ("tp_size", "tensor_parallel_size", "world_size"):
                try:
                    val = getattr(obj, attr, None)
                except Exception:
                    val = None
                if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                    return val

    for env_key in ("WORLD_SIZE", "SGLANG_TP_SIZE"):
        raw = os.environ.get(env_key)
        if raw is not None:
            try:
                val = int(raw.strip())
                if val > 1:
                    return val
            except ValueError:
                pass
    return 1


def _resolve_tp_group(model: Any, _tp_group: Any) -> tuple[Any, int, int]:
    """Resolve TP CPU communication group BEFORE any local discovery probes.

    Handles unwritten derived ``tp_group`` fields on confirmed singleton jobs
    while remaining strictly fail-closed whenever multi-rank execution is
    active or configured.
    """
    if _tp_group is not None:
        tp_rank = int(getattr(_tp_group, "rank_in_group", 0))
        expected_world = int(getattr(_tp_group, "world_size", 1))
        return _tp_group, tp_rank, expected_world

    dist_inited = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    if dist_inited:
        dist_world = int(torch.distributed.get_world_size())
        try:
            parallel = get_parallel()
        except RuntimeError as exc:
            if dist_world > 1:
                raise RuntimeError(
                    "W20 P mHC per_cta==16 prewarm startup consensus requires "
                    f"initialized parallel tp_group when distributed world_size={dist_world} > 1"
                ) from exc
            parallel = None

        if parallel is None:
            return None, 0, 1

        rank_val = _safe_parallel_attr(parallel, "tp_rank")
        tp_rank = (
            int(rank_val)
            if isinstance(rank_val, int) and not isinstance(rank_val, bool)
            else 0
        )
        tp_size_val = _safe_parallel_attr(parallel, "tp_size")
        tp_size_int = (
            int(tp_size_val)
            if isinstance(tp_size_val, int) and not isinstance(tp_size_val, bool)
            else None
        )
        cand_group = _safe_parallel_attr(parallel, "tp_group")

        if cand_group is _UNSET or cand_group is None:
            if (tp_size_int is not None and tp_size_int > 1) or dist_world > 1:
                raise RuntimeError(
                    "W20 P mHC per_cta==16 prewarm startup consensus cannot "
                    f"skip tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return None, tp_rank, 1

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W20 P mHC per_cta==16 prewarm tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return cand_group, tp_rank, cand_world
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W20 P mHC per_cta==16 prewarm startup consensus got "
                f"single-rank tp_group under distributed world_size={dist_world}"
            )
        return None, tp_rank, 1

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        raise RuntimeError(
            "W20 P mHC per_cta==16 prewarm startup consensus cannot freeze as "
            f"singleton before torch.distributed is initialized "
            f"(configured world_size={configured_world})"
        )
    return None, 0, 1


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, Optional[tuple[int, int]], Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into the raw-env exchange.

    Never raises before ``all_gather_object``: recoverable probe failures are
    captured as ``discovery_err`` so OFF ranks still converge cleanly and ON
    ranks abort symmetrically across all TP ranks.
    """
    try:
        local_role = _resolve_live_role(model)
        local_mhc_on = bool(dsv41_sm90_on("mhc")) and not _model_has_sm90_mhc_disabled(
            model
        )
        local_device = _resolve_model_cuda_device(model)
        local_hw_ok = is_verified_h200_sm90_device(local_device)
        local_dims = _extract_model_dims(model) if local_hw_ok else None
        return (local_role, local_hw_ok, local_mhc_on, local_dims, local_device, None)
    except Exception as exc:
        return ("", False, False, None, None, _safe_format_exc(exc))


def reset_w20_p_mhc_prewarm_state() -> None:
    """Clear frozen consensus and warmed-device state (for isolated tests)."""
    global _FROZEN_ENABLED, _FROZEN_ROLE
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _WARMED_DEVICES.clear()


def w20_p_mhc_prewarm_enabled() -> bool:
    """Read-only frozen status (0 ``os.getenv`` on hot path)."""
    return bool(_FROZEN_ENABLED)


def w20_p_mhc_prewarmed_devices() -> frozenset[int]:
    """Read-only snapshot of CUDA device indices warmed at startup."""
    return frozenset(_WARMED_DEVICES)


@torch.no_grad()
def _precompile_w20_p_mhc_percta16(
    device: torch.device,
    *,
    hidden_size: int,
    hc_mult: int = W20_MHC_EXPECTED_HC_MULT,
) -> tuple[bool, int]:
    """Internal startup prewarm for ``_hc_mix_partial_wgmma_slice_w_kernel`` ``per_cta==16``.

    Always validates against production ``mhc._num_slices_for`` and
    ``deepseek_v4_mhc.sm90_hc_rows`` (no override parameter). Refuses execution
    during CUDA graph capture or ``torch.compile`` before any allocation.
    Always attempts ``torch.cuda.synchronize(device)`` inside
    ``_scoped_cuda_device(dev_idx)`` BEFORE releasing transient tensor owners,
    including on partial-launch or OOM failure, preserving the primary exception
    while surfacing cleanup sync errors. Does NOT mutate ``_WARMED_DEVICES``
    directly; the coordinator commits state only after cross-rank outcome
    agreement.
    """
    if _is_torch_compiling():
        raise RuntimeError(
            "_precompile_w20_p_mhc_percta16 must be called outside torch.compile"
        )
    if not is_verified_h200_sm90_device(device):
        return (False, -1)

    dev_idx = _device_index_of(device)
    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "_precompile_w20_p_mhc_percta16 must be called outside CUDA graph capture"
            )
        if dev_idx in _WARMED_DEVICES:
            return (True, dev_idx)

        props = torch.cuda.get_device_properties(dev_idx)
        num_sms = int(getattr(props, "multi_processor_count", 0))
        raw_name = getattr(props, "name", "")
        dev_name = raw_name if isinstance(raw_name, str) else ""
        num_slices = _resolve_validated_num_slices(
            hidden_size, hc_mult, num_sms, dev_name
        )
        if num_slices is None:
            return (False, dev_idx)

        k = hidden_size * hc_mult
        mix = (2 + hc_mult) * hc_mult

        from sglang.kernels.ops.layernorm.mhc_mix_wgmma import hc_mix_partial_wgmma

        m_max = max(W20_MHC_PERCTA16_M_SHAPES)
        x_flat_buf = None
        hc_fn = None
        part_mix_buf = None
        part_sq_buf = None
        x_view = None
        pm_view = None
        ps_view = None
        primary_exc: Optional[BaseException] = None
        gpu_work_may_be_pending = False
        try:
            try:
                gpu_work_may_be_pending = True
                x_flat_buf = torch.zeros(
                    (m_max, k), device=device, dtype=torch.bfloat16
                )
                hc_fn = torch.zeros((mix, k), device=device, dtype=torch.float32)
                part_mix_buf = torch.empty(
                    (num_slices * m_max * mix,), device=device, dtype=torch.float32
                )
                part_sq_buf = torch.empty(
                    (num_slices * m_max,), device=device, dtype=torch.float32
                )

                for m in W20_MHC_PERCTA16_M_SHAPES:
                    x_view = x_flat_buf[:m]
                    pm_view = part_mix_buf[: num_slices * m * mix].view(
                        num_slices, m, mix
                    )
                    ps_view = part_sq_buf[: num_slices * m].view(num_slices, m)
                    hc_mix_partial_wgmma(
                        x_view,
                        hc_fn,
                        pm_view,
                        ps_view,
                        num_slices,
                        slice_w=True,
                    )
                    x_view = None
                    pm_view = None
                    ps_view = None
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                # Sync inside scoped device BEFORE dropping owners, even on failure.
                if gpu_work_may_be_pending:
                    try:
                        torch.cuda.synchronize(device)
                    except BaseException as sync_exc:
                        if primary_exc is None:
                            raise
                        _safe_add_note(
                            primary_exc,
                            f"W20 cleanup synchronize(cuda:{dev_idx}) also failed",
                            sync_exc,
                        )
        finally:
            del x_view, pm_view, ps_view, x_flat_buf, hc_fn, part_mix_buf, part_sq_buf

    return (True, dev_idx)


def coordinate_and_precompile_w20_p_mhc_prewarm(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Startup fail-closed TP CPU-group raw-env + outcome consensus.

    1. Idempotent once frozen (runs at most ONCE per worker; 0 per-step Gloo).
    2. Resolves the TP CPU communication group FIRST (singleton-safe for
       unwritten derived fields; fail-closed for multi-rank jobs).
    3. Packages local discovery (including any probe exception) into ONE
       raw-env ``all_gather_object`` BEFORE strict boolean parsing. When OFF,
       returns ``False`` immediately regardless of local probe errors (0 extra
       gathers, 0 Triton/Gluon/mHC imports, 0 HBM).
    4. When enabled on homogeneous verified ``NVIDIA H200`` 132-SM SM90 prefill
       ranks with exact DSV4.1 ``K=20480`` / ``hc_mult=4``, runs local prewarm
       and exchanges per-rank outcomes via a mandatory second startup
       ``all_gather_object`` BEFORE committing state so any single-rank failure
       or skip produces an identical decision across all TP ranks.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    raw_env = os.environ.get(H200_P_MHC_PERCTA16_PREWARM_ENV)
    try:
        tp_group, tp_rank, expected_world = _resolve_tp_group(model, _tp_group)
    except Exception:
        reset_w20_p_mhc_prewarm_state()
        raise

    (
        local_role,
        local_hw_ok,
        local_mhc_on,
        local_dims,
        local_device,
        local_disc_err,
    ) = _probe_local_eligibility(model)
    local_payload = (
        raw_env,
        local_role,
        local_hw_ok,
        local_mhc_on,
        local_dims,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w20_p_mhc_prewarm_state()
        raise RuntimeError(
            f"W20 P mHC per_cta==16 prewarm consensus gathered {len(gathered)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    mhc_flags: list[bool] = []
    dims_list: list[Optional[tuple[int, int]]] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            raw_val, role_val, hw_val, mhc_val, dims_val, derr_val = item
            parsed_flags.append(
                parse_w20_p_mhc_prewarm_env(
                    f"{H200_P_MHC_PERCTA16_PREWARM_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            mhc_flags.append(bool(mhc_val))
            dims_list.append(dims_val)
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w20_p_mhc_prewarm_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w20_p_mhc_prewarm_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_MHC_PERCTA16_PREWARM_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        return False

    if disc_errs:
        reset_w20_p_mhc_prewarm_state()
        err_summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W20 P mHC per_cta==16 prewarm local discovery failed with "
            f"{H200_P_MHC_PERCTA16_PREWARM_ENV}=1: {err_summary}"
        )

    if len(set(roles)) != 1:
        reset_w20_p_mhc_prewarm_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_MHC_PERCTA16_PREWARM_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        if tp_rank == 0:
            logger.info(
                "[W20-P-MHC-PREWARM] %s=1 disabled on role=%s "
                "(strictly prefill-only; decode/mix/encoder forbidden).",
                H200_P_MHC_PERCTA16_PREWARM_ENV,
                agreed_role,
            )
        return False

    if not all(mhc_flags):
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        if tp_rank == 0:
            logger.info(
                "[W20-P-MHC-PREWARM] %s=1 disabled because dsv41_sm90('mhc') is off.",
                H200_P_MHC_PERCTA16_PREWARM_ENV,
            )
        return False

    if not all(hw_flags) or local_device is None:
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        if tp_rank == 0:
            logger.info(
                "[W20-P-MHC-PREWARM] %s=1 disabled (requires homogeneous verified "
                "NVIDIA H200 132-SM SM90 CUDA devices).",
                H200_P_MHC_PERCTA16_PREWARM_ENV,
            )
        return False

    if any(d is None for d in dims_list) or len(set(dims_list)) != 1:
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        if tp_rank == 0:
            logger.info(
                "[W20-P-MHC-PREWARM] %s=1 skipped (model dims %r do not match "
                "exact DSV4.1 H200 K=20480 mHC per_cta==16 contract).",
                H200_P_MHC_PERCTA16_PREWARM_ENV,
                dims_list[0],
            )
        return False

    hidden_size, hc_mult = dims_list[0]
    local_exc: Optional[BaseException] = None
    local_dev_idx = -1
    try:
        warmed, local_dev_idx = _precompile_w20_p_mhc_percta16(
            local_device,
            hidden_size=hidden_size,
            hc_mult=hc_mult,
        )
        local_outcome = ("ok" if warmed else "skip", local_dev_idx, "")
    except BaseException as exc:
        local_exc = exc
        local_outcome = ("err", local_dev_idx, _safe_format_exc(exc))

    # Mandatory startup outcome barrier BEFORE committing frozen state so no
    # rank raises while healthy peers proceed to the next collective.
    try:
        outcomes = (
            tp_group.all_gather_object(local_outcome)
            if tp_group is not None
            else [local_outcome]
        )
    except BaseException as barrier_exc:
        reset_w20_p_mhc_prewarm_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W20 startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise
    if len(outcomes) != expected_world:
        reset_w20_p_mhc_prewarm_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W20 P mHC per_cta==16 prewarm outcome barrier gathered "
            f"{len(outcomes)} outcomes, expected all {expected_world} TP ranks"
        )

    err_ranks = [
        (r, msg) for r, (status, _d, msg) in enumerate(outcomes) if status == "err"
    ]
    if err_ranks:
        reset_w20_p_mhc_prewarm_state()
        if local_exc is not None:
            raise local_exc
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in err_ranks)
        raise RuntimeError(
            f"W20 P mHC per_cta==16 prewarm aborted due to peer rank failure(s): "
            f"{summary}"
        )

    if any(status != "ok" for status, _d, _msg in outcomes):
        _WARMED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        if tp_rank == 0:
            logger.info(
                "[W20-P-MHC-PREWARM] %s=1 skipped symmetrically across all %d ranks.",
                H200_P_MHC_PERCTA16_PREWARM_ENV,
                expected_world,
            )
        return False

    if local_dev_idx >= 0:
        _WARMED_DEVICES.add(local_dev_idx)
    _FROZEN_ROLE = agreed_role
    _FROZEN_ENABLED = True
    if tp_rank == 0:
        logger.info(
            "[W20-P-MHC-PREWARM] Prewarmed _hc_mix_partial_wgmma_slice_w_kernel "
            "per_cta=16 shapes M=%s (K=%d, num_slices=%d, 0 B persistent HBM).",
            W20_MHC_PERCTA16_M_SHAPES,
            W20_MHC_EXPECTED_K,
            W20_MHC_EXPECTED_NUM_SLICES,
        )
    return True
