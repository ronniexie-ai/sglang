"""H20-measured routes of SM90 block-[32, 32] FP8 linears (DeepSeek-V4.1, ``fp8_gemm``).

Upstream quantizes the activation row-major and runs DeepGEMM at every row count.
With ``dsv41_sm90_on("fp8_gemm")`` a ue8m0 checkpoint's linear instead:

* quantizes straight into DeepGEMM's MN-major scale layout (the same FP8 values
  and scales, without DeepGEMM's transpose launch);
* takes the swap-AB Gluon GEMM at the row counts the device's table lists for the
  shape (split 1 is bitwise DeepGEMM; split > 1 sums fp32 K partials in a fixed
  order);
* takes the measured split-K Triton GEMM at decode-sized M on narrow-N/long-K or
  short-K shapes, which SM90 DeepGEMM (no split-K) leaves mostly idle.

The tables are looked up by device name and role. A device without them keeps
DeepGEMM at every row count; only the MN-major quantization stays.
"""

import logging
import os
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.gemm.fp8_block32_swapab import (
    SwapABConfig,
    SwapABTable,
    block32_swapab_gemm,
    load_swapab_table,
    lookup_swapab,
    num_tiles,
)
from sglang.kernels.ops.gemm.fp8_block32_swapab_bw128 import (
    block32_swapab_h200_gemm,
)
from sglang.kernels.ops.gemm.fp8_kernel import (
    get_w8a8_block32_small_m_configs,
    w8a8_block_fp8_matmul_deepgemm,
    w8a8_block_fp8_matmul_triton,
)
from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
    block32_act_quant_ue8m0_mn_major,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.layers.launch_slim import (
    get_active_launch_slim as _get_active_launch_slim,
)
from sglang.srt.utils.common import log_info_on_rank0

logger = logging.getLogger(__name__)

_BLOCK = [32, 32]
# Measured on H20-3e at M = 5, Triton vs DeepGEMM: 1792x5120 12.7 vs 14.5 us,
# 576x5120 9.1 vs 13.7 us, 5120x288 3.9 vs 5.0 us; 4096x1280 and 5120x1024 lose.
_TRITON_MAX_M = 16
# A Triton-routed shape the device table lacks: 16 is the smallest FP8 MMA M tile,
# with the same K accumulation and scale boundaries as the default config.
_TRITON_SMALL_M_DEFAULT = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 3,
}


# M002 H200 microbench-verified grouped wo_a (G=8, N_group=1024, K=4096) split=1
# swap-AB table: +39.83%~+54.60% (16 < M <= 256) and +28.01%~+31.99% (M=384),
# 100% bitwise identical to DeepGEMM. M <= 16 stays on wo_a_block32_small_gemm
# (Triton) in wo_a_fp8_block32_gemm; single-group block32_linear shapes stay
# 100% untouched DeepGEMM (all 16 regressed -28%~-60% on H200 in M002).
_H200_WO_A_GROUPED_KEY = (1024, 4096, 8)
_H200_WO_A_GROUPED_ENTRIES: Tuple[Tuple[int, SwapABConfig], ...] = (
    (32, SwapABConfig(bt1=32, bt2=0, stages=3, split=1, maxnreg=64)),
    (48, SwapABConfig(bt1=32, bt2=16, stages=2, split=1, maxnreg=64)),
    (64, SwapABConfig(bt1=64, bt2=0, stages=2, split=1, maxnreg=72)),
    (96, SwapABConfig(bt1=32, bt2=16, stages=2, split=1, maxnreg=64)),
    (128, SwapABConfig(bt1=32, bt2=0, stages=2, split=1, maxnreg=64)),
    (144, SwapABConfig(bt1=32, bt2=16, stages=2, split=1, maxnreg=64)),
    (192, SwapABConfig(bt1=64, bt2=0, stages=2, split=1, maxnreg=72)),
    (256, SwapABConfig(bt1=64, bt2=0, stages=2, split=1, maxnreg=80)),
    (384, SwapABConfig(bt1=64, bt2=0, stages=2, split=1, maxnreg=80)),
)


def _h200_wo_a_swapab_enabled() -> bool:
    """Opt-in switch for H200 grouped wo_a (G=8, 16 < M <= 384, split=1).

    Defaults to off ("0") for 100% B9 parity; set
    ``SGLANG_OPT_H200_WO_A_SWAPAB=1`` to enable and ``=0`` to roll back.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.fp8_wo_a_swapab
    return os.getenv("SGLANG_OPT_H200_WO_A_SWAPAB", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class Block32Routes(msgspec.Struct, frozen=True):
    swapab: SwapABTable
    triton_small_m: Dict[Tuple[int, int], Dict[int, Dict[str, Any]]]
    # Rows up to which the Triton shapes leave DeepGEMM; 0 on unmeasured devices.
    triton_max_m: int


@lru_cache(maxsize=None)
def _load_block32_routes_cached(
    device_name: str, role: str, h200_wo_a_swapab: bool
) -> Block32Routes:
    swapab = load_swapab_table(device_name, role)
    h200_wo_a_injected = False
    if (
        h200_wo_a_swapab
        and device_name == "NVIDIA H200"
        and _H200_WO_A_GROUPED_KEY not in swapab
    ):
        swapab = {**swapab, _H200_WO_A_GROUPED_KEY: _H200_WO_A_GROUPED_ENTRIES}
        h200_wo_a_injected = True
    triton_small_m = get_w8a8_block32_small_m_configs(device_name)
    routes = Block32Routes(
        swapab=swapab,
        triton_small_m=triton_small_m,
        triton_max_m=_TRITON_MAX_M if triton_small_m else 0,
    )
    h200_note = (
        " (H200 wo_a G=8 M<=384 split=1 only; single-group linears unchanged)"
        if h200_wo_a_injected
        else ""
    )
    log_info_on_rank0(
        logger,
        f"SM90 block32 FP8 linears on {device_name} ({role}): swap-AB rows for "
        f"{len(swapab)} shapes{h200_note}, Triton up to M={routes.triton_max_m} for "
        "narrow-N/long-K and short-K shapes, DeepGEMM otherwise.",
    )
    return routes


def load_block32_routes(*, device_name: str, role: str) -> Block32Routes:
    h200_wo_a_swapab = (
        device_name == "NVIDIA H200" and _h200_wo_a_swapab_enabled()
    )
    return _load_block32_routes_cached(device_name, role, h200_wo_a_swapab)


load_block32_routes.cache_clear = _load_block32_routes_cached.cache_clear  # type: ignore[attr-defined]
load_block32_routes.cache_info = _load_block32_routes_cached.cache_info  # type: ignore[attr-defined]


def _prefers_triton(*, routes: Block32Routes, m: int, n: int, k: int) -> bool:
    if m > routes.triton_max_m or not ((n <= 2048 and k >= 4096) or k <= 512):
        return False
    # A row count the swap-AB table lists takes it over Triton.
    return torch._dynamo.is_compiling() or lookup_swapab(routes.swapab, n, k, m) is None


def keeps_deepgemm_bits(*, routes: Block32Routes, n: int, k: int) -> bool:
    """Whether an (n, k) linear gets DeepGEMM's bits at every row count on these
    routes: no Triton row and no swap-AB row with split > 1 (split 1 is bitwise
    DeepGEMM)."""
    if any(
        _prefers_triton(routes=routes, m=m, n=n, k=k)
        for m in range(1, routes.triton_max_m + 1)
    ):
        return False
    return all(
        cfg is None or cfg.split == 1 for _, cfg in routes.swapab.get((n, k), ())
    )


def _triton_config(*, routes: Block32Routes, m: int, n: int, k: int) -> dict:
    configs = routes.triton_small_m.get((n, k))
    if not configs:
        return _TRITON_SMALL_M_DEFAULT
    return configs[min(configs.keys(), key=lambda x: abs(x - m))]


def _operands_fit(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: Optional[torch.Tensor],
) -> bool:
    # TMA: 16-byte aligned base addresses and row strides, unit inner stride.
    n, k = weight.shape
    return (
        q.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and q.stride(1) == 1
        and q.stride(0) % 16 == 0
        and q.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and k % 32 == 0
        and n % 8 == 0
        and x_scale.dtype == torch.float32
        and x_scale.stride(0) == 1
        and x_scale.stride(1) % 4 == 0
        and x_scale.data_ptr() % 16 == 0
        and weight_scale.dtype == torch.float32
        and weight_scale.is_contiguous()
        and tuple(weight_scale.shape) == ((n + 31) // 32, k // 32)
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.stride(1) == 1
                and out.stride(0) % 8 == 0
                and out.data_ptr() % 16 == 0
            )
        )
    )


# (device index, weight data_ptr) -> int32 tile counters, zero between calls.
_split_counters: Dict[Tuple[int, int], torch.Tensor] = {}
# Replaced counter buffers stay alive: captured graphs keep their addresses.
_retired_counters = []


def _max_split_tiles(table: SwapABTable, n: int, k: int) -> int:
    # Tiles grow with m for a fixed config, and m never exceeds its entry's key.
    return max(
        (
            num_tiles(n, m, cfg.bt1, cfg.bt2)
            for m, cfg in table.get((n, k), ())
            if cfg and cfg.split > 1
        ),
        default=0,
    )


def _counters_for(
    weight: torch.Tensor, tiles: int, table: SwapABTable
) -> Optional[torch.Tensor]:
    # One buffer per weight: two concurrent split GEMMs on the same weight
    # would share counters, which no decode graph does.
    key = (weight.device.index, weight.data_ptr())
    buf = _split_counters.get(key)
    if buf is None or buf.numel() < tiles:
        if torch.cuda.is_current_stream_capturing():
            # A buffer allocated here would live in this graph's pool.
            return None
        if buf is not None:
            _retired_counters.append(buf)
        size = max(tiles, _max_split_tiles(table, *weight.shape))
        buf = torch.zeros(size, dtype=torch.int32, device=weight.device)
        _split_counters[key] = buf
    return buf


def block32_swapab_matmul(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    table: SwapABTable,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """bf16 [M, N] from the swap-AB GEMM, or None to keep DeepGEMM.

    q [M, K] e4m3 with x_scale its MN-major fp32 view [M, K / 32] (as from
    block32_act_quant_ue8m0_mn_major); weight [N, K] e4m3 with weight_scale
    [ceil(N / 32), K / 32] fp32.
    """
    if torch._dynamo.is_compiling():
        return None
    m, k = q.shape
    n = weight.shape[0]
    cfg = lookup_swapab(table, n, k, m)
    if cfg is None or not _operands_fit(q, x_scale, weight, weight_scale, out):
        return None
    counters = None
    if cfg.split > 1:
        counters = _counters_for(weight, num_tiles(n, m, cfg.bt1, cfg.bt2), table)
        if counters is None:
            return None
    return block32_swapab_gemm(
        q,
        x_scale,
        weight,
        weight_scale,
        bt1=cfg.bt1,
        bt2=cfg.bt2,
        stages=cfg.stages,
        split=cfg.split,
        maxnreg=cfg.maxnreg,
        counters=counters,
        out=out,
    )


_H200_WO_A_EXT_GROUPED_KEY = (1024, 4096, 8)
_H200_WO_A_DEFAULT_MAX_M = 384
# Silicon-verified H200 grouped wo_a (G=8, N_group=1024, K=4096, split=1) upper
# M whitelist (Batch 6 GPU 3: 12/12 bitwise identical to DeepGEMM, +40.9%~+51.6%
# steady conservative speedup with bt1=64, bt2=0, stages=2, split=1, maxnreg=80).
_H200_WO_A_ALLOWED_MAX_M = frozenset((384, 408, 432, 456))
_H200_WO_A_VERIFIED_TAIL_SPEC = (64, 0, 2, 1, 80)


def _h200_wo_a_swapab_max_m() -> int:
    """Validated upper M bound for H200 grouped wo_a swap-AB (default 384).

    Accepts only Batch-6 H200 silicon-verified values ``{384, 408, 432, 456}``
    via ``SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M``; rejects all unverified or
    out-of-range values fail-fast with ``ValueError``.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.fp8_wo_a_swapab_max_m
    import os

    raw = os.getenv("SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M", "").strip()
    if not raw:
        return _H200_WO_A_DEFAULT_MAX_M
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            "SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M must be an integer in verified "
            f"H200 whitelist {sorted(_H200_WO_A_ALLOWED_MAX_M)}, got {raw!r}"
        ) from exc
    if val not in _H200_WO_A_ALLOWED_MAX_M:
        raise ValueError(
            "SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M must be in verified H200 "
            f"whitelist {sorted(_H200_WO_A_ALLOWED_MAX_M)}, got {val}"
        )
    return val


def _lookup_h200_wo_a_grouped_swapab(
    table: SwapABTable,
    group_n: int,
    k: int,
    m: int,
    groups: int,
):
    cfg = lookup_swapab(table, group_n, k, m, groups)
    if (group_n, k, groups) != _H200_WO_A_EXT_GROUPED_KEY:
        return cfg
    # Always validate env fail-fast on the grouped wo_a shape so misconfigured
    # values (e.g. 512 / 0 / -1 / abc) surface immediately even when m <= 384.
    max_m = _h200_wo_a_swapab_max_m()
    if cfg is not None or max_m <= _H200_WO_A_DEFAULT_MAX_M or m <= 0 or m > max_m:
        return cfg
    if not _h200_wo_a_swapab_enabled():
        return None
    rows = table.get(_H200_WO_A_EXT_GROUPED_KEY)
    if not rows:
        return None
    tail_m, tail_cfg = rows[-1]
    if (
        tail_m != _H200_WO_A_DEFAULT_MAX_M
        or tail_cfg is None
        or (
            tail_cfg.bt1,
            tail_cfg.bt2,
            tail_cfg.stages,
            tail_cfg.split,
            tail_cfg.maxnreg,
        )
        != _H200_WO_A_VERIFIED_TAIL_SPEC
    ):
        return None
    return tail_cfg


_H200_WO_A_CLIFF_ENV = "SGLANG_OPT_H200_WO_A_CLIFF_PROFILE"
_H200_WO_A_ALLOWED_CLIFF_PROFILES = frozenset(
    (
        "off",
        "bw64_occ4",
        "bw64_wide",
        "bw64_wide_tf",
        "bw128_wide",
        "h200_silicon_opt",
        "h200_silicon_opt_48",
    )
)
# Minimum M bound per profile: M < min_m returns None and keeps stock WOA01.
# "h200_silicon_opt_48" starts at M=48 (BS=8), keeping small decode M < 48
# (e.g. BS=1 M=6) on stock; all other profiles only touch M > 192.
_H200_WO_A_CLIFF_MIN_M: Dict[str, int] = {
    "bw64_occ4": 193,
    "bw64_wide": 193,
    "bw64_wide_tf": 193,
    "bw128_wide": 193,
    "h200_silicon_opt": 193,
    "h200_silicon_opt_48": 48,
}
_H200_SM_COUNT = 132
_H200_DEVICE_NAME_PREFIX = "NVIDIA H200"
# Per-device cached check for real NVIDIA H200 (132-SM) hardware so H200-only
# tuning profiles never activate on other GPU SKUs.
_DEVICE_IS_H200_CACHE: Dict[int, bool] = {}

H200_D1_WOA_S3_SMALL_M_ENV = "SGLANG_OPT_H200_D1_WOA_S3_SMALL_M"
_H200_D1_WOA_S3_SMALL_M_MIN = 48
_H200_D1_WOA_S3_SMALL_M_MAX = 240
_H200_D1_WOA_S3_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_H200_D1_WOA_S3_FALSE_VALUES = frozenset(("", "0", "false", "no", "off", "none"))
_H200_D1_WOA_S3_UNSET = object()
_DEVICE_IS_H200_SM90_SXM_CACHE: Dict[int, bool] = {}


class _H200WoACliffConfig(msgspec.Struct, frozen=True):
    # All cliff-fix profiles strictly use split=1 (100% bitwise DeepGEMM).
    block_w: int
    bt1: int
    bt2: int
    stages: int
    maxnreg: int
    token_first: bool = False


# H200 132-SM wo_a (G=8, N_group=1024, K=4096) M > 192 cliff-fix profiles.
# M <= 192 retains WOA01's verified 1-wave entries; M > 192 eliminates the
# M=192->240 +58.3% wave-quantization cliff and cuts 6x redundant weight reads.
_H200_WO_A_CLIFF_TABLES: Dict[
    str, Tuple[Tuple[int, _H200WoACliffConfig], ...]
] = {
    # Zero-kernel-change BW=64 occupancy/tile retune (routes via stock kernel).
    "bw64_occ4": (
        (256, _H200WoACliffConfig(64, 64, 0, 2, 64, False)),
        (288, _H200WoACliffConfig(64, 64, 32, 2, 80, False)),
        (384, _H200WoACliffConfig(64, 64, 32, 2, 112, False)),
        (456, _H200WoACliffConfig(64, 128, 0, 2, 128, False)),
    ),
    # Zero-kernel-change BW=64 wide-BT table (0% pad @ M=240/288, 3x weight reads @ M=336).
    "bw64_wide": (
        (256, _H200WoACliffConfig(64, 64, 16, 2, 80, False)),
        (288, _H200WoACliffConfig(64, 64, 32, 2, 80, False)),
        (384, _H200WoACliffConfig(64, 128, 0, 2, 128, False)),
        (456, _H200WoACliffConfig(64, 128, 0, 2, 128, False)),
    ),
    # Same wide-BT table with token-first grid for L2 weight multicast.
    "bw64_wide_tf": (
        (256, _H200WoACliffConfig(64, 64, 16, 2, 80, True)),
        (288, _H200WoACliffConfig(64, 64, 32, 2, 80, True)),
        (384, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
        (456, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
    ),
    # Independent BW=128 (num_warps=8) sibling with token-first L2 multicast:
    # M=336/384 BT=96 -> 64x4=256 CTAs <= 264 (1.00 full wave, 97% SM util!).
    "bw128_wide": (
        (256, _H200WoACliffConfig(128, 64, 0, 2, 80, True)),
        (288, _H200WoACliffConfig(128, 64, 32, 2, 80, True)),
        (384, _H200WoACliffConfig(128, 64, 32, 2, 80, True)),
        (456, _H200WoACliffConfig(128, 128, 0, 2, 128, True)),
    ),
    # Batch 10 tym-7 H200 silicon-verified winner (M > 192; 100% bitwise DeepGEMM,
    # 9/9 CUDA Graph PASS): M=240 +39.38% (eliminates cliff), M=288 +13.12%,
    # M=336 +3.67%, M=384 +4.29%, M=432 +12.70%, M=456 +13.89%; M <= 192 stock.
    "h200_silicon_opt": (
        (256, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
        (384, _H200WoACliffConfig(64, 64, 0, 2, 80, True)),
        (456, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
    ),
    # Batch 10 tym-7 H200 full-spectrum silicon-verified winner (48 <= M <= 456;
    # adds M=48 +17.38%, M=96 +15.21%, M=192 +5.16%; M < 48 stays stock).
    "h200_silicon_opt_48": (
        (192, _H200WoACliffConfig(64, 64, 0, 2, 80, True)),
        (256, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
        (384, _H200WoACliffConfig(64, 64, 0, 2, 80, True)),
        (456, _H200WoACliffConfig(64, 128, 0, 2, 128, True)),
    ),
}

# Batch 13 Wave A tym-7 H200 silicon-verified 1-WG stages=3 winner for D1
# decode 48 <= M <= 240 (split=1, 100% bitwise DeepGEMM/W73, Mutated Graph PASS):
#   M=48 +31.41%, M=96 +30.31%, M=144 +22.38%, M=192 +15.92% vs stock WOA01;
#   M=240 +11.55% (+0.232 ms/step) vs active W73 h200_silicon_opt stages=2.
# M < 48 stays stock (protects S2 C=1); M > 240 (incl. M >= 288) stays 100% W73.
_H200_D1_WOA_S3_SMALL_M_CFG = _H200WoACliffConfig(64, 128, 0, 3, 128, True)


def parse_h200_d1_woa_s3_small_m_env(raw: Any = _H200_D1_WOA_S3_UNSET) -> bool:
    """Fail-fast parser for ``SGLANG_OPT_H200_D1_WOA_S3_SMALL_M`` (default OFF)."""
    val = (
        os.environ.get(H200_D1_WOA_S3_SMALL_M_ENV)
        if raw is _H200_D1_WOA_S3_UNSET
        else raw
    )
    if val is None:
        return False
    norm = str(val).strip().lower()
    if norm in _H200_D1_WOA_S3_FALSE_VALUES:
        return False
    if norm in _H200_D1_WOA_S3_TRUE_VALUES:
        return True
    raise ValueError(
        f"Invalid {H200_D1_WOA_S3_SMALL_M_ENV}={val!r}; expected one of "
        "'0', '1', 'false', 'true', 'off', 'on', 'no', 'yes'."
    )


def _is_h200_132sm_sm90_sxm_device(device: torch.device) -> bool:
    """True iff ``device`` is a real NVIDIA H200 (132-SM, non-NVL, sm_90) GPU."""
    if getattr(device, "type", None) != "cuda":
        return False
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False
    idx = getattr(device, "index", None)
    if idx is None:
        cur_fn = getattr(cuda, "current_device", None)
        if not callable(cur_fn):
            return False
        try:
            idx = int(cur_fn())
        except (RuntimeError, AssertionError):
            return False
    else:
        idx = int(idx)
    cached = _DEVICE_IS_H200_SM90_SXM_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = False
    get_props = getattr(cuda, "get_device_properties", None)
    if callable(get_props):
        try:
            props = get_props(idx)
            name = str(getattr(props, "name", "") or "")
            sm_count = int(getattr(props, "multi_processor_count", 0))
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            ok = (
                sm_count == _H200_SM_COUNT
                and _H200_DEVICE_NAME_PREFIX in name
                and "NVL" not in name.upper()
                and major is not None
                and minor is not None
                and (int(major), int(minor)) == (9, 0)
            )
        except (RuntimeError, AssertionError):
            ok = False
    _DEVICE_IS_H200_SM90_SXM_CACHE[idx] = ok
    return ok


def _is_dsv41_decode_role() -> bool:
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role

    try:
        return dsv41_sm90_role() == "decode"
    except RuntimeError:
        return False


def _is_h200_cuda_device(device: torch.device) -> bool:
    """True iff ``device`` is a real NVIDIA H200 (132-SM) CUDA GPU.

    Prevents H200 cliff-fix profiles from activating on H20-3e (78-SM), H100,
    or other devices even when ``SGLANG_OPT_H200_WO_A_SWAPAB=1`` and
    ``SGLANG_OPT_H200_WO_A_CLIFF_PROFILE`` are set.
    """
    if getattr(device, "type", None) != "cuda":
        return False
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False
    idx = getattr(device, "index", None)
    if idx is None:
        cur_fn = getattr(cuda, "current_device", None)
        if not callable(cur_fn):
            return False
        try:
            idx = int(cur_fn())
        except Exception:
            return False
    else:
        idx = int(idx)
    cached = _DEVICE_IS_H200_CACHE.get(idx)
    if cached is not None:
        return cached
    is_h200 = False
    get_props = getattr(cuda, "get_device_properties", None)
    if callable(get_props):
        try:
            props = get_props(idx)
            name = str(getattr(props, "name", ""))
            sm_count = int(getattr(props, "multi_processor_count", 0))
            is_h200 = (
                sm_count == _H200_SM_COUNT and _H200_DEVICE_NAME_PREFIX in name
            )
        except Exception:
            is_h200 = False
    _DEVICE_IS_H200_CACHE[idx] = is_h200
    return is_h200


def _is_h200_wo_a_cliff_eligible(device: torch.device, table: SwapABTable) -> bool:
    """Double-lock eligibility: real 132-SM H200 CUDA device AND WOA01 H200 table."""
    return (
        _is_h200_cuda_device(device)
        and table.get(_H200_WO_A_EXT_GROUPED_KEY) == _H200_WO_A_GROUPED_ENTRIES
    )


def _h200_wo_a_cliff_profile(override: Optional[str] = None) -> str:
    """Validated H200 grouped wo_a cliff-fix profile (default ``'off'``).

    Reads explicit ``override`` if provided, else ``envs`` registration if
    present (forward-compatible with ``sglang.srt.environ.Envs``), else env var.
    """
    if override is not None:
        if not isinstance(override, str):
            raise ValueError(
                f"cliff_profile must be a str in verified H200 whitelist "
                f"{sorted(_H200_WO_A_ALLOWED_CLIFF_PROFILES)}, got {override!r}"
            )
        raw = override.strip().lower()
    else:
        raw_val: Optional[str] = None
        try:
            from sglang.srt.environ import envs as _sgl_envs

            env_field = getattr(_sgl_envs, _H200_WO_A_CLIFF_ENV, None)
            if env_field is not None and callable(getattr(env_field, "get", None)):
                raw_val = str(env_field.get() or "")
        except Exception:
            raw_val = None
        if raw_val is None:
            raw_val = os.getenv(_H200_WO_A_CLIFF_ENV, "")
        raw = raw_val.strip().lower()
    if not raw:
        return "off"
    if raw not in _H200_WO_A_ALLOWED_CLIFF_PROFILES:
        raise ValueError(
            f"{_H200_WO_A_CLIFF_ENV} must be in verified H200 whitelist "
            f"{sorted(_H200_WO_A_ALLOWED_CLIFF_PROFILES)}, got {raw!r}"
        )
    return raw


def _lookup_h200_wo_a_cliff_config(
    profile: str, m: int
) -> Optional[_H200WoACliffConfig]:
    if profile == "off":
        return None
    min_m = _H200_WO_A_CLIFF_MIN_M.get(profile)
    if min_m is None or m < min_m:
        return None
    for limit, cfg in _H200_WO_A_CLIFF_TABLES[profile]:
        if m <= limit:
            return cfg
    return None


def block32_swapab_grouped_matmul(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    groups: int,
    table: SwapABTable,
    out: torch.Tensor,
    cliff_profile: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """``out`` [M, N] bf16 from one swap-AB launch, or None to keep the per-group GEMMs.

    Block-diagonal: out[:, g * N / G:][:, :N / G] = q[:, g * K:][:, :K] @
    weight[g * N / G:][:N / G].T with q [M, G * K] e4m3, x_scale its MN-major fp32
    view [M, G * K / 32], weight [N, K] e4m3 and weight_scale [N / 32, K / 32] fp32.
    """
    if torch._dynamo.is_compiling():
        return None
    m = q.shape[0]
    n, k = weight.shape
    group_n = n // groups
    resolved_cliff = "off"
    woa_s3_small_m = False
    if (group_n, k, groups) == _H200_WO_A_EXT_GROUPED_KEY:
        # Always validate fail-fast on grouped wo_a even when m <= 192.
        resolved_cliff = _h200_wo_a_cliff_profile(cliff_profile)
        woa_s3_small_m = parse_h200_d1_woa_s3_small_m_env()
    cfg = _lookup_h200_wo_a_grouped_swapab(table, group_n, k, m, groups)
    if (
        cfg is None
        or q.shape[1] != groups * k
        or not _operands_fit(q, x_scale, weight, weight_scale, out)
    ):
        return None
    if (
        woa_s3_small_m
        and _H200_D1_WOA_S3_SMALL_M_MIN <= m <= _H200_D1_WOA_S3_SMALL_M_MAX
        and _h200_wo_a_swapab_enabled()
        and _is_h200_wo_a_cliff_eligible(q.device, table)
        and _is_h200_132sm_sm90_sxm_device(q.device)
        and _is_dsv41_decode_role()
        and n % _H200_D1_WOA_S3_SMALL_M_CFG.block_w == 0
        and group_n % _H200_D1_WOA_S3_SMALL_M_CFG.block_w == 0
        and k % 128 == 0
    ):
        return block32_swapab_h200_gemm(
            q,
            x_scale,
            weight,
            weight_scale,
            block_w=_H200_D1_WOA_S3_SMALL_M_CFG.block_w,
            bt1=_H200_D1_WOA_S3_SMALL_M_CFG.bt1,
            bt2=_H200_D1_WOA_S3_SMALL_M_CFG.bt2,
            stages=_H200_D1_WOA_S3_SMALL_M_CFG.stages,
            maxnreg=_H200_D1_WOA_S3_SMALL_M_CFG.maxnreg,
            out=out,
            group_n=group_n,
            token_first=_H200_D1_WOA_S3_SMALL_M_CFG.token_first,
        )
    if (
        resolved_cliff != "off"
        and _h200_wo_a_swapab_enabled()
        and _is_h200_wo_a_cliff_eligible(q.device, table)
    ):
        cliff_cfg = _lookup_h200_wo_a_cliff_config(resolved_cliff, m)
        if cliff_cfg is not None:
            if cliff_cfg.block_w == 64 and not cliff_cfg.token_first:
                return block32_swapab_gemm(
                    q,
                    x_scale,
                    weight,
                    weight_scale,
                    bt1=cliff_cfg.bt1,
                    bt2=cliff_cfg.bt2,
                    stages=cliff_cfg.stages,
                    split=1,
                    maxnreg=cliff_cfg.maxnreg,
                    counters=None,
                    out=out,
                    group_n=group_n,
                )
            if (
                n % cliff_cfg.block_w == 0
                and group_n % cliff_cfg.block_w == 0
                and k % 128 == 0
            ):
                return block32_swapab_h200_gemm(
                    q,
                    x_scale,
                    weight,
                    weight_scale,
                    block_w=cliff_cfg.block_w,
                    bt1=cliff_cfg.bt1,
                    bt2=cliff_cfg.bt2,
                    stages=cliff_cfg.stages,
                    maxnreg=cliff_cfg.maxnreg,
                    out=out,
                    group_n=group_n,
                    token_first=cliff_cfg.token_first,
                )
    return block32_swapab_gemm(
        q,
        x_scale,
        weight,
        weight_scale,
        bt1=cfg.bt1,
        bt2=cfg.bt2,
        stages=cfg.stages,
        split=1,
        maxnreg=cfg.maxnreg,
        counters=None,
        out=out,
        group_n=group_n,
    )


def _prequantized_linear(
    *,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    routes: Block32Routes,
) -> torch.Tensor:
    # Only MN-major input scales fit the swap-AB GEMM; DeepGEMM takes either layout.
    input_2d = input.view(-1, input.shape[-1])
    output = block32_swapab_matmul(
        input_2d, input_scale, weight, weight_scale, table=routes.swapab
    )
    if output is None:
        output = w8a8_block_fp8_matmul_deepgemm(
            input_2d,
            weight,
            input_scale,
            weight_scale,
            _BLOCK,
            output_dtype=torch.bfloat16,
        )
    return output


def _triton_linear(
    *,
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    routes: Block32Routes,
) -> torch.Tensor:
    m, k = input_2d.shape
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input_2d, _BLOCK[1], scale_ue8m0=True
    )
    return w8a8_block_fp8_matmul_triton(
        q_input,
        weight,
        x_scale,
        weight_scale,
        _BLOCK,
        output_dtype=input_2d.dtype,
        config=_triton_config(routes=routes, m=m, n=weight.shape[0], k=k),
        fixed_order_split_k=True,
    )


def block32_routed_linear(
    *,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    routes: Block32Routes,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A DeepGEMM-servable bf16 block32 linear with ue8m0 activation scales.

    ``out`` (2D bf16 input only): a [M, N] row-major view, e.g. a column slice of a
    wider buffer, that receives the result; DeepGEMM and swap-AB write it directly.
    """
    n, k = weight.shape
    output_shape = [*input.shape[:-1], n]
    if input_scale is not None:
        assert out is None and input.dtype == torch.float8_e4m3fn
        output = _prequantized_linear(
            input=input,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=input_scale,
            routes=routes,
        )
    else:
        assert out is None or input.dim() == 2
        input_2d = input.view(-1, k).contiguous()
        if _prefers_triton(routes=routes, m=input_2d.shape[0], n=n, k=k):
            output = _triton_linear(
                input_2d=input_2d,
                weight=weight,
                weight_scale=weight_scale,
                routes=routes,
            )
            if out is not None:
                out.copy_(output)
                output = out
        else:
            q_input, x_scale = block32_act_quant_ue8m0_mn_major(input_2d)
            output = block32_swapab_matmul(
                q_input, x_scale, weight, weight_scale, table=routes.swapab, out=out
            )
            if output is None:
                output = w8a8_block_fp8_matmul_deepgemm(
                    q_input,
                    weight,
                    x_scale,
                    weight_scale,
                    _BLOCK,
                    output_dtype=input.dtype,
                    out=out,
                )
    if bias is not None:
        output += bias
    return output if out is not None else output.view(*output_shape)
