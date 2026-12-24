import functools
import logging
import os
from typing import Any, Optional

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
    is_h200_132sm_sm90_device,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import get_device_capability

logger = logging.getLogger(__name__)

H200_MOE_SCATTER_CUDA_ENV = "SGLANG_OPT_H200_MOE_SCATTER_CUDA"
H200_MOE_SCATTER_CUDA_V4_ENV = "SGLANG_OPT_H200_MOE_SCATTER_CUDA_V4"
_V4_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_V4_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

_SCATTER_CUDA_STORE_MODES = {"wt": 0, "cs": 1, "default": 2}
_SCATTER_CUDA_SUPPORTED_WORLD = 8
_SCATTER_CUDA_WARMED_KEYS: set[tuple[int, torch.dtype, int, bool, int]] = set()
_SCATTER_CUDA_V4_WARMED_KEYS: set[tuple[int, torch.dtype, int, bool, int]] = set()

_V4_PREFILL_DEFAULT_STORE_MODE = 2  # "default" (Batch 16b 8-GPU NVLink champion)
_V4_PREFILL_DEFAULT_GROUP_ROWS = 128
_V4_DECODE_DEFAULT_STORE_MODE = 1  # "cs" (Batch 16b 8-GPU D1 NVLink champion)
_V4_DECODE_DEFAULT_GROUP_ROWS = 16

_FROZEN_V4_ENABLED: Optional[bool] = None
_FROZEN_LEGACY_SCATTER_CUDA_ENABLED: Optional[bool] = None
_FROZEN_V4_ENV_STORE_MODE: Optional[int] = None
_FROZEN_V4_ENV_GROUP_ROWS: Optional[int] = None
_FROZEN_V4_ROLE: Optional[str] = None
_FROZEN_V4_CONSENSUS_WORLD_SIZE: Optional[int] = None
_LOGGED_V4_ACTIVATION: bool = False


def parse_w15_strict_bool_env(env_name: str, raw: Optional[str]) -> bool:
    """Strict fail-fast bool parser accepting ONLY 0/1/true/false/yes/no/on/off."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _V4_TRUE_VALUES:
        return True
    if norm in _V4_FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected one of "
        "0/1/true/false/yes/no/on/off"
    )


def reset_w15_moe_scatter_v4_state() -> None:
    """Reset frozen Wave 15 v4_b state, warm set, and one-shot log (for tests)."""
    global _FROZEN_V4_ENABLED, _FROZEN_LEGACY_SCATTER_CUDA_ENABLED
    global _FROZEN_V4_ENV_STORE_MODE, _FROZEN_V4_ENV_GROUP_ROWS
    global _FROZEN_V4_ROLE, _FROZEN_V4_CONSENSUS_WORLD_SIZE
    global _LOGGED_V4_ACTIVATION
    _FROZEN_V4_ENABLED = None
    _FROZEN_LEGACY_SCATTER_CUDA_ENABLED = None
    _FROZEN_V4_ENV_STORE_MODE = None
    _FROZEN_V4_ENV_GROUP_ROWS = None
    _FROZEN_V4_ROLE = None
    _FROZEN_V4_CONSENSUS_WORLD_SIZE = None
    _LOGGED_V4_ACTIVATION = False
    _SCATTER_CUDA_V4_WARMED_KEYS.clear()


def get_frozen_w15_moe_scatter_v4_enabled() -> Optional[bool]:
    return _FROZEN_V4_ENABLED


def get_frozen_legacy_moe_scatter_cuda_enabled() -> Optional[bool]:
    return _FROZEN_LEGACY_SCATTER_CUDA_ENABLED


def get_frozen_w15_moe_scatter_v4_consensus_world_size() -> Optional[int]:
    return _FROZEN_V4_CONSENSUS_WORLD_SIZE


def w15_moe_scatter_v4_enabled() -> bool:
    """True iff SGLANG_OPT_H200_MOE_SCATTER_CUDA_V4 is enabled (default False).

    Zero hot-path env/sync overhead once frozen by startup consensus.
    """
    if _FROZEN_V4_ENABLED is not None:
        return _FROZEN_V4_ENABLED
    return parse_w15_strict_bool_env(
        H200_MOE_SCATTER_CUDA_V4_ENV, os.environ.get(H200_MOE_SCATTER_CUDA_V4_ENV)
    )


def is_h200_scatter_v4_device_eligible(device: torch.device) -> bool:
    """Hardware gate: verified NVIDIA H200 132-SM non-NVL sm_90 CUDA only."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    return is_h200_132sm_sm90_device(device)


def _resolve_v4_role() -> str:
    if _FROZEN_V4_ROLE is not None:
        return _FROZEN_V4_ROLE
    return dsv41_sm90_role()


def _resolve_v4_effective_store_mode(
    store_mode: str | int | None, *, force_cuda: bool
) -> int:
    if store_mode is not None:
        return _resolve_scatter_cuda_store_mode(store_mode)
    if _FROZEN_V4_ENABLED is not None:
        if _FROZEN_V4_ENV_STORE_MODE is not None:
            return _FROZEN_V4_ENV_STORE_MODE
    else:
        raw = os.environ.get("SGLANG_OPT_H200_MOE_SCATTER_STORE_MODE")
        if raw is not None and raw.strip():
            return _resolve_scatter_cuda_store_mode(raw)
    if not force_cuda and _resolve_v4_role() == "prefill":
        return _V4_PREFILL_DEFAULT_STORE_MODE
    return _V4_DECODE_DEFAULT_STORE_MODE


def _resolve_v4_effective_group_rows(
    group_rows: int | None, *, force_cuda: bool
) -> int:
    if group_rows is not None:
        return _resolve_scatter_cuda_group_rows(group_rows)
    if _FROZEN_V4_ENABLED is not None:
        if _FROZEN_V4_ENV_GROUP_ROWS is not None:
            return _FROZEN_V4_ENV_GROUP_ROWS
    else:
        raw = os.environ.get("SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS")
        if raw is not None and raw.strip():
            return _moe_scatter_cuda_group_rows()
    if not force_cuda and _resolve_v4_role() == "prefill":
        return _V4_PREFILL_DEFAULT_GROUP_ROWS
    return _V4_DECODE_DEFAULT_GROUP_ROWS


def _moe_scatter_cuda_enabled() -> bool:
    if _FROZEN_LEGACY_SCATTER_CUDA_ENABLED is not None:
        return _FROZEN_LEGACY_SCATTER_CUDA_ENABLED
    return os.getenv(H200_MOE_SCATTER_CUDA_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _moe_scatter_cuda_group_rows() -> int:
    raw = os.getenv("SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS", "16").strip()
    if not raw:
        return 16
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS={raw!r}: expected positive int"
        ) from exc
    if val <= 0 or val > 4096:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS={val}: expected int in [1, 4096]"
        )
    return val


def _moe_scatter_cuda_store_mode() -> int:
    raw = os.getenv("SGLANG_OPT_H200_MOE_SCATTER_STORE_MODE", "wt").strip().lower()
    if not raw:
        return 0
    if raw not in _SCATTER_CUDA_STORE_MODES:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_MOE_SCATTER_STORE_MODE={raw!r}: "
            f"expected one of {sorted(_SCATTER_CUDA_STORE_MODES)}"
        )
    return _SCATTER_CUDA_STORE_MODES[raw]


def _resolve_scatter_cuda_group_rows(group_rows: int | None) -> int:
    if group_rows is None:
        return _moe_scatter_cuda_group_rows()
    if isinstance(group_rows, bool) or not isinstance(group_rows, int):
        raise ValueError(
            f"Invalid group_rows={group_rows!r}: expected positive int in [1, 4096]"
        )
    if group_rows <= 0 or group_rows > 4096:
        raise ValueError(
            f"Invalid group_rows={group_rows}: expected int in [1, 4096]"
        )
    return group_rows


def _resolve_scatter_cuda_store_mode(store_mode: str | int | None) -> int:
    if store_mode is None:
        return _moe_scatter_cuda_store_mode()
    if isinstance(store_mode, str):
        norm = store_mode.strip().lower()
        if norm not in _SCATTER_CUDA_STORE_MODES:
            raise ValueError(
                f"Invalid store_mode={store_mode!r}: "
                f"expected one of {sorted(_SCATTER_CUDA_STORE_MODES)}"
            )
        return _SCATTER_CUDA_STORE_MODES[norm]
    if (
        not isinstance(store_mode, bool)
        and isinstance(store_mode, int)
        and store_mode in _SCATTER_CUDA_STORE_MODES.values()
    ):
        return store_mode
    raise ValueError(
        f"Invalid store_mode={store_mode!r}: "
        f"expected one of {sorted(_SCATTER_CUDA_STORE_MODES)}"
    )


def prewarm_moe_scatter_cuda(
    *,
    device: torch.device | int | None = None,
    id_dtypes: tuple[torch.dtype, ...] = (torch.int32,),
    world: int = _SCATTER_CUDA_SUPPORTED_WORLD,
    has_shared: bool = False,
    store_mode: str | int = "cs",
) -> None:
    """Eagerly compile and register CUDA scatter JIT modules before CUDA graph capture."""
    if getattr(torch.version, "hip", None) is not None:
        raise RuntimeError("prewarm_moe_scatter_cuda is CUDA-only")
    if not torch.cuda.is_available():
        raise RuntimeError("prewarm_moe_scatter_cuda requires CUDA")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prewarm_moe_scatter_cuda must be called outside CUDA graph capture"
        )
    mode_id = _resolve_scatter_cuda_store_mode(store_mode)
    if world != _SCATTER_CUDA_SUPPORTED_WORLD:
        raise ValueError(
            f"Unsupported world={world}: expected {_SCATTER_CUDA_SUPPORTED_WORLD}"
        )
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
    if not _scatter_cuda_sm80_supported(dev_idx):
        raise RuntimeError(
            f"prewarm_moe_scatter_cuda requires SM80+ GPU, device {dev_idx} unsupported"
        )
    for id_dtype in id_dtypes:
        if id_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Unsupported id_dtype={id_dtype!r}")
        _jit_moe_scatter_cuda_module(id_dtype, world, has_shared, mode_id)
        _SCATTER_CUDA_WARMED_KEYS.add((dev_idx, id_dtype, world, has_shared, mode_id))
    dev_obj = torch.device("cuda", dev_idx)
    if w15_moe_scatter_v4_enabled() and is_h200_scatter_v4_device_eligible(dev_obj):
        prewarm_moe_scatter_cuda_v4(
            device=dev_obj,
            id_dtypes=id_dtypes,
            world=world,
            has_shared=has_shared,
            store_mode=mode_id,
        )


def prewarm_moe_scatter_cuda_v4(
    *,
    device: torch.device | int | None = None,
    id_dtypes: tuple[torch.dtype, ...] = (torch.int32,),
    world: int = _SCATTER_CUDA_SUPPORTED_WORLD,
    has_shared: bool = False,
    store_mode: str | int = "cs",
) -> None:
    """Eagerly compile and register Wave 15 v4_b CUDA JIT modules before graph capture."""
    if getattr(torch.version, "hip", None) is not None:
        raise RuntimeError("prewarm_moe_scatter_cuda_v4 is CUDA-only")
    if not torch.cuda.is_available():
        raise RuntimeError("prewarm_moe_scatter_cuda_v4 requires CUDA")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prewarm_moe_scatter_cuda_v4 must be called outside CUDA graph capture"
        )
    mode_id = _resolve_scatter_cuda_store_mode(store_mode)
    if world != _SCATTER_CUDA_SUPPORTED_WORLD:
        raise ValueError(
            f"Unsupported world={world}: expected {_SCATTER_CUDA_SUPPORTED_WORLD}"
        )
    if device is None:
        dev_idx = torch.cuda.current_device()
        dev_obj = torch.device("cuda", dev_idx)
    elif isinstance(device, int):
        dev_idx = device
        dev_obj = torch.device("cuda", dev_idx)
    else:
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        dev_obj = device
    if not is_h200_scatter_v4_device_eligible(dev_obj):
        return
    for id_dtype in id_dtypes:
        if id_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Unsupported id_dtype={id_dtype!r}")
        warm_key = (dev_idx, id_dtype, world, has_shared, mode_id)
        if warm_key in _SCATTER_CUDA_V4_WARMED_KEYS:
            continue
        _jit_moe_scatter_cuda_v4_module(id_dtype, world, has_shared, mode_id)
        _SCATTER_CUDA_V4_WARMED_KEYS.add(warm_key)


def coordinate_and_precompile_w15_moe_scatter_v4(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Startup TP-group raw-env consensus + fail-fast validation + v4_b precompile.

    1. Resolves the full TP group without silently skipping multi-rank consensus
       and exchanges raw env strings (v4 flag, store_mode, group_rows, legacy
       ``SGLANG_OPT_H200_MOE_SCATTER_CUDA``) via ``all_gather_object`` BEFORE
       parsing (zero collective hang on typo).
    2. Parses all ranks in deterministic rank order; any invalid string or
       cross-rank mismatch raises an identical ``ValueError`` across all ranks.
    3. Freezes ``_FROZEN_V4_ENABLED``, ``_FROZEN_LEGACY_SCATTER_CUDA_ENABLED``,
       ``_FROZEN_V4_CONSENSUS_WORLD_SIZE``, and any explicit store_mode /
       group_rows overrides for zero hot-path env/sync overhead. Requires
       ``world_size == 8`` to activate v4_b (fails closed otherwise) and
       precompiles the active role's v4_b JIT module(s) honoring explicit
       frozen store_mode overrides on both decode and prefill before capture.
    """
    global _FROZEN_V4_ENABLED, _FROZEN_LEGACY_SCATTER_CUDA_ENABLED
    global _FROZEN_V4_ENV_STORE_MODE, _FROZEN_V4_ENV_GROUP_ROWS
    global _FROZEN_V4_ROLE, _FROZEN_V4_CONSENSUS_WORLD_SIZE

    local_payload = (
        os.environ.get(H200_MOE_SCATTER_CUDA_V4_ENV),
        os.environ.get("SGLANG_OPT_H200_MOE_SCATTER_STORE_MODE"),
        os.environ.get("SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS"),
        os.environ.get(H200_MOE_SCATTER_CUDA_ENV),
    )
    tp_rank = 0
    expected_world = 1
    tp_group = _tp_group
    if tp_group is None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist_world = (
                int(dist.get_world_size()) if hasattr(dist, "get_world_size") else 1
            )
            try:
                parallel = get_parallel()
            except RuntimeError as exc:
                if dist_world > 1:
                    reset_w15_moe_scatter_v4_state()
                    raise RuntimeError(
                        "W15 MoE scatter v4 startup consensus requires initialized "
                        f"parallel tp_group when distributed world_size={dist_world} > 1"
                    ) from exc
                parallel = None
            if parallel is not None:
                tp_rank = int(parallel.tp_rank)
                cand_group = getattr(parallel, "tp_group", None)
                tp_size_attr = getattr(parallel, "tp_size", None)
                if cand_group is None:
                    if (
                        tp_size_attr is not None and int(tp_size_attr) > 1
                    ) or dist_world > 1:
                        reset_w15_moe_scatter_v4_state()
                        raise RuntimeError(
                            "W15 MoE scatter v4 startup consensus cannot skip tp_group "
                            f"(tp_size={tp_size_attr!r}, dist_world={dist_world})"
                        )
                else:
                    cand_world = int(getattr(cand_group, "world_size", 1))
                    if tp_size_attr is not None and cand_world != int(tp_size_attr):
                        reset_w15_moe_scatter_v4_state()
                        raise RuntimeError(
                            f"W15 MoE scatter v4 tp_group world_size={cand_world} "
                            f"does not match parallel.tp_size={tp_size_attr}"
                        )
                    if cand_world > 1:
                        tp_group = cand_group
                        expected_world = cand_world
                    elif dist_world > 1 and (
                        tp_size_attr is None or int(tp_size_attr) > 1
                    ):
                        reset_w15_moe_scatter_v4_state()
                        raise RuntimeError(
                            "W15 MoE scatter v4 startup consensus got single-rank "
                            f"tp_group under distributed world_size={dist_world}"
                        )
    else:
        tp_rank = int(getattr(tp_group, "rank_in_group", 0))
        expected_world = int(getattr(tp_group, "world_size", 1))

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w15_moe_scatter_v4_state()
        raise RuntimeError(
            f"W15 MoE scatter v4 consensus gathered {len(gathered)} payloads, "
            f"expected all {expected_world} TP ranks"
        )
    consensus_world = len(gathered)

    parsed_v4: list[bool] = []
    parsed_legacy: list[bool] = []
    try:
        for r, item in enumerate(gathered):
            raw_v4 = item[0]
            raw_legacy = item[3]
            parsed_v4.append(
                parse_w15_strict_bool_env(
                    f"{H200_MOE_SCATTER_CUDA_V4_ENV}[rank={r}]", raw_v4
                )
            )
            if raw_legacy is not None and str(raw_legacy).strip():
                parsed_legacy.append(
                    parse_w15_strict_bool_env(
                        f"{H200_MOE_SCATTER_CUDA_ENV}[rank={r}]", raw_legacy
                    )
                )
            else:
                parsed_legacy.append(False)
    except ValueError:
        reset_w15_moe_scatter_v4_state()
        raise

    if len(set(parsed_v4)) != 1:
        reset_w15_moe_scatter_v4_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_MOE_SCATTER_CUDA_V4_ENV}: {parsed_v4!r}"
        )
    if len(set(parsed_legacy)) != 1:
        reset_w15_moe_scatter_v4_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_MOE_SCATTER_CUDA_ENV}: {parsed_legacy!r}"
        )

    enabled = bool(parsed_v4[0])
    legacy_enabled = bool(parsed_legacy[0])
    if not enabled:
        _FROZEN_V4_ENABLED = False
        _FROZEN_LEGACY_SCATTER_CUDA_ENABLED = legacy_enabled
        _FROZEN_V4_ENV_STORE_MODE = None
        _FROZEN_V4_ENV_GROUP_ROWS = None
        _FROZEN_V4_ROLE = None
        _FROZEN_V4_CONSENSUS_WORLD_SIZE = consensus_world
        return False

    # Validate explicit store_mode / group_rows overrides consistently across all ranks.
    parsed_modes: list[Optional[int]] = []
    parsed_groups: list[Optional[int]] = []
    try:
        for r, item in enumerate(gathered):
            raw_sm, raw_gr = item[1], item[2]
            if raw_sm is not None and str(raw_sm).strip():
                parsed_modes.append(_resolve_scatter_cuda_store_mode(str(raw_sm)))
            else:
                parsed_modes.append(None)
            if raw_gr is not None and str(raw_gr).strip():
                raw_gr_s = str(raw_gr).strip()
                try:
                    gr_val = int(raw_gr_s)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS[rank={r}]={raw_gr!r}: "
                        "expected positive int in [1, 4096]"
                    ) from exc
                parsed_groups.append(_resolve_scatter_cuda_group_rows(gr_val))
            else:
                parsed_groups.append(None)
    except ValueError:
        reset_w15_moe_scatter_v4_state()
        raise

    if len(set(parsed_modes)) != 1:
        reset_w15_moe_scatter_v4_state()
        raise ValueError(
            f"Cross-rank mismatch in SGLANG_OPT_H200_MOE_SCATTER_STORE_MODE: {parsed_modes!r}"
        )
    if len(set(parsed_groups)) != 1:
        reset_w15_moe_scatter_v4_state()
        raise ValueError(
            f"Cross-rank mismatch in SGLANG_OPT_H200_MOE_SCATTER_GROUP_ROWS: {parsed_groups!r}"
        )

    if consensus_world != _SCATTER_CUDA_SUPPORTED_WORLD:
        _FROZEN_V4_ENABLED = False
        _FROZEN_LEGACY_SCATTER_CUDA_ENABLED = legacy_enabled
        _FROZEN_V4_ENV_STORE_MODE = None
        _FROZEN_V4_ENV_GROUP_ROWS = None
        _FROZEN_V4_ROLE = None
        _FROZEN_V4_CONSENSUS_WORLD_SIZE = consensus_world
        if tp_rank == 0:
            logger.warning(
                "[W15-MOE-SCAT-V4B] Disabling v4_b: requires %d-rank TP consensus, "
                "got world_size=%d.",
                _SCATTER_CUDA_SUPPORTED_WORLD,
                consensus_world,
            )
        return False

    role = dsv41_sm90_role()
    _FROZEN_V4_ENABLED = True
    _FROZEN_LEGACY_SCATTER_CUDA_ENABLED = legacy_enabled
    _FROZEN_V4_ENV_STORE_MODE = parsed_modes[0]
    _FROZEN_V4_ENV_GROUP_ROWS = parsed_groups[0]
    _FROZEN_V4_ROLE = role
    _FROZEN_V4_CONSENSUS_WORLD_SIZE = consensus_world

    dev: Optional[torch.device] = None
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "is_cuda", False):
                dev = param.device
                break
    if dev is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev is not None and is_h200_scatter_v4_device_eligible(dev):
        if role == "decode":
            eff_mode = (
                _FROZEN_V4_ENV_STORE_MODE
                if _FROZEN_V4_ENV_STORE_MODE is not None
                else _V4_DECODE_DEFAULT_STORE_MODE
            )
            eff_grp = (
                _FROZEN_V4_ENV_GROUP_ROWS
                if _FROZEN_V4_ENV_GROUP_ROWS is not None
                else _V4_DECODE_DEFAULT_GROUP_ROWS
            )
            prewarm_moe_scatter_cuda_v4(
                device=dev,
                id_dtypes=(torch.int32,),
                world=_SCATTER_CUDA_SUPPORTED_WORLD,
                has_shared=False,
                store_mode=eff_mode,
            )
            if tp_rank == 0:
                logger.info(
                    "[W15-MOE-SCAT-V4B] Precompiled v4_b for decode "
                    "(consensus_world=%d, store_mode=%d, group_rows=%d) on %s.",
                    consensus_world,
                    eff_mode,
                    eff_grp,
                    dev,
                )
        elif role == "prefill" and _FROZEN_LEGACY_SCATTER_CUDA_ENABLED:
            eff_mode = (
                _FROZEN_V4_ENV_STORE_MODE
                if _FROZEN_V4_ENV_STORE_MODE is not None
                else _V4_PREFILL_DEFAULT_STORE_MODE
            )
            eff_grp = (
                _FROZEN_V4_ENV_GROUP_ROWS
                if _FROZEN_V4_ENV_GROUP_ROWS is not None
                else _V4_PREFILL_DEFAULT_GROUP_ROWS
            )
            for has_sh in (False, True):
                prewarm_moe_scatter_cuda_v4(
                    device=dev,
                    id_dtypes=(torch.int32,),
                    world=_SCATTER_CUDA_SUPPORTED_WORLD,
                    has_shared=has_sh,
                    store_mode=eff_mode,
                )
            if tp_rank == 0:
                logger.info(
                    "[W15-MOE-SCAT-V4B] Precompiled v4_b for prefill "
                    "(consensus_world=%d, store_mode=%d, group_rows=%d) on %s.",
                    consensus_world,
                    eff_mode,
                    eff_grp,
                    dev,
                )
    return True


@functools.cache
def _scatter_cuda_sm80_supported(dev_idx: int) -> bool:
    major, _ = torch.cuda.get_device_capability(dev_idx)
    return major >= 8


@cache_once
def _jit_moe_scatter_cuda_module(
    id_dtype: torch.dtype,
    world: int,
    has_shared: bool,
    store_mode: int,
):
    args = make_cpp_args(id_dtype, world, has_shared, store_mode)
    return load_jit(
        "moe_fused_mul_sum_scatter_cuda_v3",
        *args,
        cuda_files=["moe/moe_fused_mul_sum_scatter_cuda.cuh"],
        cuda_wrappers=[
            (
                "moe_fused_mul_sum_scatter_cuda",
                f"MoeFusedMulSumScatterCudaKernel<{args}>::run",
            ),
        ],
    )


@cache_once
def _jit_moe_scatter_cuda_v4_module(
    id_dtype: torch.dtype,
    world: int,
    has_shared: bool,
    store_mode: int,
):
    args = make_cpp_args(id_dtype, world, has_shared, store_mode)
    return load_jit(
        "moe_fused_mul_sum_scatter_cuda_v4b",
        *args,
        cuda_files=["moe/w15_moe_scatter_v4b.cuh"],
        cuda_wrappers=[
            (
                "moe_fused_mul_sum_scatter_cuda_v4b",
                f"W15MoeScatterV4bKernel<{args}>::run",
            ),
        ],
    )


def _peer_cuda_accessible(local_dev_idx: int, peer_dev) -> bool:
    peer_idx = getattr(peer_dev, "index", None)
    if peer_idx is None or peer_idx == local_dev_idx:
        return True
    can_access = getattr(torch.cuda, "can_device_access_peer", None)
    if can_access is None:
        return False
    return bool(can_access(local_dev_idx, peer_idx))


def can_use_moe_scatter_cuda(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    outputs: list,
    shared: list | None,
    store_mode: int,
    rows: int | None = None,
    rank: int | None = None,
    _use_v4: bool = False,
) -> bool:
    """Whether the SM80+/SM90 128-bit vectorized CUDA scatter kernel handles
    this invocation safely (validated H200 CP=8 envelope: world==8, local CUDA
    BF16 inputs & shared, FP32 weights, int32/int64 ids, CUDA BF16 symmetric/P2P
    outputs, contiguous, 16B aligned, hidden%8==0, zero JIT inside graph capture).

    Any contract mismatch (including non-BF16/CPU/unaligned/non-contiguous shared
    or world != 8) fails soft to the typed Triton scatter implementation.
    """
    if getattr(torch.version, "hip", None) is not None:
        return False
    if (
        isinstance(inputs, FakeTensor)
        or isinstance(topk_weights, FakeTensor)
        or isinstance(topk_ids, FakeTensor)
    ):
        return False
    world = len(outputs)
    if world != _SCATTER_CUDA_SUPPORTED_WORLD:
        return False
    if (
        not inputs.is_cuda
        or len(inputs.shape) != 3
        or not inputs.is_contiguous()
        or inputs.dtype != torch.bfloat16
    ):
        return False
    num_tokens, top_k, hidden = inputs.shape
    if (
        num_tokens <= 0
        or num_tokens % world != 0
        or not (1 <= top_k <= 16)
        or hidden <= 0
        or hidden % 8 != 0
    ):
        return False
    eff_rows = num_tokens // world
    if rows is not None and rows != eff_rows:
        return False
    if rank is not None and not (0 <= rank < world):
        return False
    in_ptr = int(inputs.data_ptr())
    if in_ptr == 0 or in_ptr % 16 != 0:
        return False

    dev = inputs.device
    if (
        not topk_weights.is_cuda
        or topk_weights.device != dev
        or not topk_weights.is_contiguous()
        or topk_weights.dtype != torch.float32
        or tuple(topk_weights.shape) != (num_tokens, top_k)
        or int(topk_weights.data_ptr()) == 0
    ):
        return False
    if (
        not topk_ids.is_cuda
        or topk_ids.device != dev
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or tuple(topk_ids.shape) != (num_tokens, top_k)
        or int(topk_ids.data_ptr()) == 0
    ):
        return False

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    expected_out_shape = (eff_rows, hidden)
    for o in outputs:
        if (
            isinstance(o, FakeTensor)
            or not o.is_cuda
            or o.dtype != torch.bfloat16
            or tuple(o.shape) != expected_out_shape
            or not o.is_contiguous()
            or int(o.data_ptr()) == 0
            or int(o.data_ptr()) % 16 != 0
            or not _peer_cuda_accessible(dev_idx, o.device)
        ):
            return False

    if shared is not None:
        if len(shared) != world:
            return False
        for s in shared:
            if (
                isinstance(s, FakeTensor)
                or not s.is_cuda
                or s.device != dev
                or s.dtype != torch.bfloat16
                or tuple(s.shape) != expected_out_shape
                or not s.is_contiguous()
                or int(s.data_ptr()) == 0
                or int(s.data_ptr()) % 16 != 0
            ):
                return False

    if _use_v4:
        if not is_h200_scatter_v4_device_eligible(dev):
            return False
        warm_key = (dev_idx, topk_ids.dtype, world, shared is not None, store_mode)
        if warm_key not in _SCATTER_CUDA_V4_WARMED_KEYS and (
            torch.cuda.is_current_stream_capturing()
        ):
            return False
        return True

    if not _scatter_cuda_sm80_supported(dev_idx):
        return False
    warm_key = (dev_idx, topk_ids.dtype, world, shared is not None, store_mode)
    if warm_key not in _SCATTER_CUDA_WARMED_KEYS and (
        torch.cuda.is_current_stream_capturing()
    ):
        return False
    return True


def _run_moe_scatter_cuda_v4(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rows: int,
    rank: int,
    outputs: list,
    shared: list | None,
    routed_scaling_factor: float,
    group_rows: int,
    store_mode: int,
) -> None:
    global _LOGGED_V4_ACTIVATION
    world = len(outputs)
    has_shared = shared is not None
    dev = inputs.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _jit_moe_scatter_cuda_v4_module(topk_ids.dtype, world, has_shared, store_mode)
    _SCATTER_CUDA_V4_WARMED_KEYS.add(
        (dev_idx, topk_ids.dtype, world, has_shared, store_mode)
    )
    if not _LOGGED_V4_ACTIVATION:
        _LOGGED_V4_ACTIVATION = True
        if rank == 0:
            logger.info(
                "[W15-MOE-SCAT-V4B] Active v4_b scatter kernel "
                "(rows=%d, top_k=%d, has_shared=%s, store_mode=%d, group_rows=%d).",
                rows,
                int(inputs.shape[1]),
                has_shared,
                store_mode,
                group_rows,
            )
    out_views = list(outputs) + [None] * (8 - world)
    sh_views = (list(shared) + [None] * (8 - world)) if has_shared else [None] * 8
    mod.moe_fused_mul_sum_scatter_cuda_v4b(
        inputs,
        topk_weights,
        topk_ids,
        int(rows),
        int(rank),
        int(group_rows),
        float(routed_scaling_factor),
        *out_views,
        *sh_views,
    )


def _run_moe_scatter_cuda(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rows: int,
    rank: int,
    outputs: list,
    shared: list | None,
    routed_scaling_factor: float,
    group_rows: int,
    store_mode: int,
) -> None:
    world = len(outputs)
    has_shared = shared is not None
    dev = inputs.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _jit_moe_scatter_cuda_module(topk_ids.dtype, world, has_shared, store_mode)
    _SCATTER_CUDA_WARMED_KEYS.add(
        (dev_idx, topk_ids.dtype, world, has_shared, store_mode)
    )
    out_views = list(outputs) + [None] * (8 - world)
    sh_views = (list(shared) + [None] * (8 - world)) if has_shared else [None] * 8
    mod.moe_fused_mul_sum_scatter_cuda(
        inputs,
        topk_weights,
        topk_ids,
        int(rows),
        int(rank),
        int(group_rows),
        float(routed_scaling_factor),
        *out_views,
        *sh_views,
    )


@triton.jit
def moe_fused_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    shared_ptr,
    num_tokens,
    stride_m,
    stride_shared_m,
    has_expert_map: tl.constexpr,
    has_topk_ids: tl.constexpr,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr = False,
):
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = offs_m < num_tokens
    k_mask = offs_k < size
    mask = m_mask[:, None] & k_mask[None, :]

    a_base = inputs_ptr + (offs_m * stride_m)[:, None] + offs_k[None, :]
    b_base = topk_weights_ptr + offs_m * top_k

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n in tl.static_range(top_k):
        b_val = tl.load(b_base + n, mask=m_mask, other=0.0).to(tl.float32)
        if routed_scaling_factor != 1.0:
            b_val = b_val * routed_scaling_factor
        if has_expert_map:
            id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=-1)
            mapped_id = tl.load(
                expert_map_ptr + tl.maximum(id_val, 0),
                mask=m_mask & (id_val >= 0),
                other=-1,
            )
            expert_mask = mapped_id >= 0
            b_val = tl.where(expert_mask, b_val, 0.0)
            a_vec = tl.load(
                a_base + n * size,
                mask=mask & expert_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        elif has_topk_ids:
            id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=0)
            expert_mask = id_val >= 0
            b_val = tl.where(expert_mask, b_val, 0.0)
            a_vec = tl.load(
                a_base + n * size,
                mask=mask & expert_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            a_vec = tl.load(
                a_base + n * size,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        acc += a_vec * b_val[:, None]

    out = acc.to(outputs_ptr.dtype.element_ty)
    if HAS_SHARED:
        # Round the routed sum to the output dtype first, then add in fp32 and
        # round again: bitwise ``routed += shared`` on the stored routed sum.
        shared = tl.load(
            shared_ptr + (offs_m * stride_shared_m)[:, None] + offs_k[None, :],
            mask=mask,
            other=0.0,
        )
        out = (out.to(tl.float32) + shared.to(tl.float32)).to(
            outputs_ptr.dtype.element_ty
        )
    out_ptrs = outputs_ptr + (offs_m * size)[:, None] + offs_k[None, :]
    tl.store(out_ptrs, out, mask=mask)


def _heuristic_config(
    num_tokens: int,
    top_k: int,
    size: int,
    element_size: int,
):
    is_fp32 = element_size > 2
    major, _ = get_device_capability()
    is_sm90_plus = major is not None and major >= 9
    is_sm80_before = major is None or major < 8

    if is_sm90_plus:
        # SM90/SM100+: prefer small tiles + many CTAs.
        if is_fp32:
            BLOCK_M = 1 if num_tokens <= 4 else 2
        else:
            if num_tokens <= 4:
                BLOCK_M = 1
            elif num_tokens <= 128:
                BLOCK_M = 2
            else:
                BLOCK_M = 4
    elif is_fp32:
        if num_tokens <= 4:
            BLOCK_M = 1
        elif num_tokens <= 32:
            BLOCK_M = 2
        elif num_tokens <= 128:
            BLOCK_M = 4
        else:
            BLOCK_M = 4
    else:
        if num_tokens <= 4:
            BLOCK_M = 1
        elif num_tokens <= 32:
            BLOCK_M = 2
        elif num_tokens <= 128:
            BLOCK_M = 4
        elif num_tokens <= 1024:
            BLOCK_M = 16
        else:
            BLOCK_M = 8

    if is_fp32:
        max_block_k = 256
    elif is_sm80_before or is_sm90_plus:
        max_block_k = 512
    else:
        max_block_k = 1024
    BLOCK_K = min(triton.next_power_of_2(size), max_block_k)
    BLOCK_K = max(BLOCK_K, 256)

    total = BLOCK_M * BLOCK_K
    if is_fp32:
        num_warps = max(8, min(16, total // 64))
    else:
        num_warps = max(4, min(16, total // 256))

    if is_sm80_before:
        num_warps = min(num_warps, 8)
        num_stages = 2
    elif is_sm90_plus:
        num_warps = min(num_warps, 8)
        num_stages = 4 if total <= 2048 else 2
    else:
        num_stages = 4 if total <= 2048 else 2

    return BLOCK_M, BLOCK_K, num_warps, num_stages


def moe_fused_mul_sum(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    outputs: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    is_ep: bool = False,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Fused kernel for MoE (Mixture of Experts) to perform weighted summation
    of expert outputs.

    Args:
        inputs: The output from experts.
            Shape: (num_tokens, top_k, hidden_size).
        topk_weights: The weights assigned to each expert for each token.
            Shape: (num_tokens, top_k).
        outputs: Optional pre-allocated output tensor.
            Shape: (num_tokens, hidden_size).
        topk_ids: Optional indices of the top-k experts. Negative ids always
            skip the corresponding input load. Shape: (num_tokens, top_k).
        expert_map: Optional mapping for Expert Parallelism. A value < 0
            indicates an invalid token/expert pair that will be skipped.
        shared: Optional (num_tokens, hidden_size) tensor (e.g. the shared
            expert output) added to the weighted sum after it is rounded to
            the output dtype, exactly like a separate in-place add.

    Returns:
        The fused weighted sum of expert outputs.
        Shape: (num_tokens, hidden_size).
    """
    assert inputs.ndim == 3
    assert topk_weights.ndim == 2
    assert inputs.is_contiguous()
    assert topk_weights.is_contiguous()
    assert inputs.dtype in (torch.float32, torch.float16, torch.bfloat16)
    assert topk_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)

    # Keep is_ep as a compatible host argument; route validity follows ids.
    num_tokens, top_k, size = inputs.shape
    output_shape = (num_tokens, size)
    if outputs is None:
        outputs = torch.empty(output_shape, dtype=inputs.dtype, device=inputs.device)

    assert outputs.shape == output_shape
    assert topk_weights.shape == (num_tokens, top_k)
    if shared is not None:
        assert shared.shape == output_shape and shared.stride(1) == 1

    if not isinstance(inputs, FakeTensor):
        BLOCK_M, BLOCK_K, num_warps, num_stages = _heuristic_config(
            num_tokens,
            top_k,
            size,
            inputs.element_size(),
        )
        grid = (triton.cdiv(size, BLOCK_K), triton.cdiv(num_tokens, BLOCK_M))
        moe_fused_mul_sum_kernel[grid](
            inputs,
            topk_weights,
            outputs,
            topk_ids,
            expert_map,
            shared,
            num_tokens,
            top_k * size,
            shared.stride(0) if shared is not None else 0,
            expert_map is not None,
            topk_ids is not None,
            top_k,
            size,
            1.0 if routed_scaling_factor is None else routed_scaling_factor,
            BLOCK_M,
            BLOCK_K,
            HAS_SHARED=shared is not None,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return outputs


@triton.jit
def _mul_sum_rows_store(
    inputs_ptr,
    topk_weights_ptr,
    top_ids_ptr,
    out_ptr,
    shared_ptr,
    offs_m,
    offs_r,
    offs_k,
    m_mask,
    mask,
    stride_m,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    # moe_fused_mul_sum_kernel's arithmetic (with topk_ids, no expert map) for rows
    # offs_m, stored at rows offs_r of out_ptr; shared_ptr rows are offs_r too.
    a_base = inputs_ptr + (offs_m * stride_m)[:, None] + offs_k[None, :]
    b_base = topk_weights_ptr + offs_m * top_k
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n in tl.static_range(top_k):
        b_val = tl.load(b_base + n, mask=m_mask, other=0.0).to(tl.float32)
        if routed_scaling_factor != 1.0:
            b_val = b_val * routed_scaling_factor
        id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=0)
        expert_mask = id_val >= 0
        b_val = tl.where(expert_mask, b_val, 0.0)
        a_vec = tl.load(
            a_base + n * size, mask=mask & expert_mask[:, None], other=0.0
        ).to(tl.float32)
        acc += a_vec * b_val[:, None]
    out = acc.to(out_ptr.dtype.element_ty)
    if HAS_SHARED:
        shared = tl.load(
            shared_ptr + (offs_r * size)[:, None] + offs_k[None, :],
            mask=mask,
            other=0.0,
        )
        out = (out.to(tl.float32) + shared.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_r * size)[:, None] + offs_k[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["rows", "rank"])
def _moe_fused_mul_sum_scatter_kernel(
    inputs_ptr,
    topk_weights_ptr,
    top_ids_ptr,
    out_ptrs,
    shared_ptrs,
    rows,
    rank,
    stride_m,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid = tl.program_id(1)
    # Consecutive programs take consecutive targets (own rows last), so every
    # target's writes are in flight at once.
    t = pid % WORLD
    m_block = (pid // WORLD).to(tl.int64)
    p = (rank + 1 + t) % WORLD
    offs_r = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_r < rows
    mask = m_mask[:, None] & (offs_k < size)[None, :]
    offs_m = p.to(tl.int64) * rows + offs_r
    for i in tl.static_range(WORLD):
        if p == i:
            _mul_sum_rows_store(
                inputs_ptr,
                topk_weights_ptr,
                top_ids_ptr,
                out_ptrs[i],
                shared_ptrs[i],
                offs_m,
                offs_r,
                offs_k,
                m_mask,
                mask,
                stride_m,
                top_k,
                size,
                routed_scaling_factor,
                BLOCK_M,
                BLOCK_K,
                HAS_SHARED,
            )


def moe_fused_mul_sum_scatter(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rows: int,
    rank: int,
    outputs: list,
    shared: list | None = None,
    routed_scaling_factor: float | None = None,
    force_cuda: bool = False,
    store_mode: str | int | None = None,
    group_rows: int | None = None,
) -> None:
    """moe_fused_mul_sum (with ``topk_ids``) of ``W = len(outputs)`` consecutive row
    blocks in one launch: the weighted sum of rows ``[p * rows, (p + 1) * rows)``,
    plus ``shared[p]`` as the ``shared=`` path adds it, goes to ``outputs[p]``
    ([rows, hidden] contiguous, e.g. a peer's symmetric slot). Bitwise
    ``moe_fused_mul_sum(inputs[p * rows:(p + 1) * rows], ..., outputs=outputs[p],
    shared=shared[p])`` for every p: the per-row arithmetic does not depend on the
    tiling."""
    assert inputs.ndim == 3 and inputs.is_contiguous() and topk_weights.is_contiguous()
    num_tokens, top_k, size = inputs.shape
    world = len(outputs)
    assert num_tokens == world * rows and topk_weights.shape == (num_tokens, top_k)
    assert topk_ids.shape == (num_tokens, top_k) and topk_ids.is_contiguous()
    for out in outputs:
        assert out.shape == (rows, size) and out.is_contiguous()
        assert out.dtype == inputs.dtype
    if shared is not None:
        assert len(shared) == world
        for sh in shared:
            assert sh.shape == (rows, size) and sh.is_contiguous()
    if rows == 0 or isinstance(inputs, FakeTensor):
        return
    scale_factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    if force_cuda or _moe_scatter_cuda_enabled():
        if w15_moe_scatter_v4_enabled() and inputs.is_cuda and is_h200_scatter_v4_device_eligible(inputs.device):
            v4_store_mode = _resolve_v4_effective_store_mode(
                store_mode, force_cuda=force_cuda
            )
            v4_group_rows = _resolve_v4_effective_group_rows(
                group_rows, force_cuda=force_cuda
            )
            if can_use_moe_scatter_cuda(
                inputs,
                topk_weights,
                topk_ids,
                outputs=outputs,
                shared=shared,
                store_mode=v4_store_mode,
                rows=rows,
                rank=rank,
                _use_v4=True,
            ):
                _run_moe_scatter_cuda_v4(
                    inputs,
                    topk_weights,
                    topk_ids,
                    rows=rows,
                    rank=rank,
                    outputs=outputs,
                    shared=shared,
                    routed_scaling_factor=scale_factor,
                    group_rows=v4_group_rows,
                    store_mode=v4_store_mode,
                )
                return
        eff_store_mode = _resolve_scatter_cuda_store_mode(store_mode)
        eff_group_rows = _resolve_scatter_cuda_group_rows(group_rows)
        if can_use_moe_scatter_cuda(
            inputs,
            topk_weights,
            topk_ids,
            outputs=outputs,
            shared=shared,
            store_mode=eff_store_mode,
            rows=rows,
            rank=rank,
        ):
            _run_moe_scatter_cuda(
                inputs,
                topk_weights,
                topk_ids,
                rows=rows,
                rank=rank,
                outputs=outputs,
                shared=shared,
                routed_scaling_factor=scale_factor,
                group_rows=eff_group_rows,
                store_mode=eff_store_mode,
            )
            return
    if not inputs.is_cuda:
        zero_row = torch.zeros((rows, size), dtype=torch.float32, device=inputs.device)
        zero_w = torch.zeros((rows,), dtype=torch.float32, device=inputs.device)
        for t in range(world):
            p = (rank + 1 + t) % world
            sl = slice(p * rows, (p + 1) * rows)
            acc = torch.zeros((rows, size), dtype=torch.float32, device=inputs.device)
            for n in range(top_k):
                expert_mask = topk_ids[sl, n] >= 0
                b_val = topk_weights[sl, n].to(torch.float32)
                if scale_factor != 1.0:
                    b_val = b_val * scale_factor
                b_val = torch.where(expert_mask, b_val, zero_w)
                a_vec = torch.where(
                    expert_mask.unsqueeze(1),
                    inputs[sl, n].to(torch.float32),
                    zero_row,
                )
                acc = acc + a_vec * b_val.unsqueeze(1)
            out_val = acc.to(outputs[p].dtype)
            if shared is not None:
                out_val = (
                    out_val.to(torch.float32) + shared[p].to(torch.float32)
                ).to(outputs[p].dtype)
            outputs[p].copy_(out_val)
        return
    BLOCK_M, BLOCK_K, num_warps, num_stages = _heuristic_config(
        rows, top_k, size, inputs.element_size()
    )
    grid = (triton.cdiv(size, BLOCK_K), world * triton.cdiv(rows, BLOCK_M))
    _moe_fused_mul_sum_scatter_kernel[grid](
        inputs,
        topk_weights,
        topk_ids,
        tuple(outputs),
        tuple(shared) if shared is not None else tuple(outputs),
        rows,
        rank,
        top_k * size,
        top_k,
        size,
        scale_factor,
        world,
        BLOCK_M,
        BLOCK_K,
        HAS_SHARED=shared is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
