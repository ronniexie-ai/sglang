"""DeepSeek-V4.1 interleave CP prefill collectives on SM90 (``dsv41_sm90_on("cp")``).

* Attention: the SWA KV all-gather and the low-ratio compressor's projection
  gather start on the copy engines before q_b and finish after it. The
  compressor projects this rank's rows and gathers the projections, not the
  hidden rows.
* MoE (``CpMoeSymmTransport``): the input rows travel over symmetric memory
  while the TP-sharded shared expert runs on the shards that have landed; the
  router may run on the CP-local rows, its top-k riding the same gather, and
  then each rank sends its rows already quantized for both experts; one launch
  writes the deferred humming weighted sum plus the shared output of every
  owner's rows into its slot, summed there in fp32 (one rounding).
* Input embedding and engram lookup: the owner of each row writes it to the CP
  rank that holds the token instead of an all-reduce of zero-filled rows.

Every gather and owner write is bitwise the NCCL collective it replaces; the
reduce-scatter is not (one fp32 rounding instead of one per ring hop). The router
runs at CP-local row counts only where its GEMM gives the gathered logits
(``_LOCAL_ROUTER_ROWS``). The compressor projects CP-local rows at any count; on
H20-3e that is bitwise the gathered projection except at 1024 rows per rank.
"""

import functools
import logging
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

from sglang.kernels.ops.communication.cp_prefill_symm import embed_owner_scatter
from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
    block32_act_quant_ue8m0_mn_major,
)
from sglang.srt.environ import envs
from sglang.srt.layers.launch_slim import (
    get_active_launch_slim as _get_active_launch_slim,
)
from sglang.srt.layers.communication.cp_prefill_symm import (
    CpPendingGather,
    CpPrefillSymm,
    cp_group_is_tp_group,
    get_cp_owner_scatter,
    get_cp_prefill_symm,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import (
    InterleaveCPStrategy,
    interleave_gather_layout,
    interleave_global_order,
)
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
from sglang.srt.layers.layer_boundary.layout import TokenAxis
from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.humming import HummingDeferredMulSum

# CP-local slot rows from which the KV and compressor gathers use copy engines;
# measured on H20-3e, where shorter chunks keep NCCL.
_ATTN_SYMM_MIN_ROWS = 1024
# CP-local rows from which the MoE takes symmetric memory. H20-3e CP4 layer GPU
# time: -546 us at 4096 rows, -281 at 2048, -136 at 1024, where the extra
# launches cost more than that unless the host runs ahead.
_MOE_SYMM_MIN_ROWS = 2048


def _moe_symm_min_rows() -> int:
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_moe_symm_min_rows
    raw = os.getenv("SGLANG_DSV4_MOE_SYMM_MIN_ROWS")
    if raw is None or not raw.strip():
        return _MOE_SYMM_MIN_ROWS
    return max(1, int(raw))
# (CP-local rows, CP size) -> rows to route them as: the 384 x 5120 router GEMM
# gives these the logits of the gathered CP * rows GEMM bit for bit, with cuBLAS
# and DeepGEMM, on the devices below (test_dsv41_cp_local_router_gemm.py). 1024
# rows under CP8 do not, so they route as 2048 repeated rows; other shapes route
# the gathered rows.
_LOCAL_ROUTER_ROWS = {
    (1024, 8): 2048,
    (2048, 4): 2048,
    (2048, 8): 2048,
    (4096, 4): 4096,
}
_LOCAL_ROUTER_DEVICES = ("NVIDIA H20", "NVIDIA H20-3e")
# int32 side-payload columns behind the top-k for the fp8 gather's humming scales
# (one per row with per-row fp8; arbitrary room for a few groups).
_MAX_SCALE_COLS = 4
_LOCAL_ROUTER_WEIGHT_SHAPE = (384, 5120)
_H200_DEVICE_NAME = "NVIDIA H200"
_H200_LOCAL_ROUTER_ROWS = {
    **_LOCAL_ROUTER_ROWS,
    (4096, 8): 4096,
}
_H200_LOCAL_ROUTER_6K_KEY = (6144, 8)
_H200_LOCAL_ROUTER_PAD_BUCKET_CAP = 6144
_LOGGED_H200_CP_MOE_STARTUP = False
_LOGGED_LOCAL_ROUTER_FALLBACK_SHAPES: set[Tuple[int, int]] = set()
_LOGGED_LOCAL_ROUTER_PAD_SHAPES: set[Tuple[int, int]] = set()
_FORCE_MOE_ROW_TRANSPORT: bool = False


@contextmanager
def force_moe_row_transport_scope():
    """Force ``bind_cp_moe_symm_transport`` to return ``None`` outside graph
    capture so exact-bucket startup warmup exercises the EXACT in-graph
    ``MoeRowTransport`` (PyNccl AG/RS + StandardDispatcher + moe_fused_mul_sum)
    path before CUDA graph capture."""
    global _FORCE_MOE_ROW_TRANSPORT
    prev = _FORCE_MOE_ROW_TRANSPORT
    _FORCE_MOE_ROW_TRANSPORT = True
    try:
        yield
    finally:
        _FORCE_MOE_ROW_TRANSPORT = prev


@functools.cache
def _cached_cuda_device_name() -> str:
    return torch.cuda.get_device_name()


def _cp_moe_env_flag(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _h200_cp_local_router_enabled() -> bool:
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_local_router
    return _cp_moe_env_flag("SGLANG_OPT_H200_CP_LOCAL_ROUTER")


def _h200_cp_local_router_6k_route_rows() -> Optional[int]:
    """Optional H200 CP8 6K (48K chunk = 6144 rows/rank) local-router switch.

    Default OFF (``0``): (6144, 8) falls back cleanly to global post-gather
    router with an explicit rank-0 startup/fallback log to surface inactive mode.
    Set ``SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K=1`` (or ``6144``) to route 6144
    rows locally, or ``12288`` (2x repeat) if required for cuBLAS parity.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_local_router_6k
    raw = os.getenv("SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return None
    if raw in ("1", "true", "yes", "on"):
        return 6144
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K={raw!r}: expected 0, 1, 6144, or a multiple of 6144 <= 24576"
        ) from exc
    if val <= 0 or val % 6144 != 0 or val > 24576:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K={val}: must be a positive multiple of 6144 <= 24576"
        )
    return val


def _h200_local_router_row_table() -> Dict[Tuple[int, int], int]:
    """Effective H200 (local_rows, cp_size) -> route_rows mapping."""
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_local_router_table
    table = dict(_H200_LOCAL_ROUTER_ROWS)
    route_rows_6k = _h200_cp_local_router_6k_route_rows()
    if route_rows_6k is not None:
        table[_H200_LOCAL_ROUTER_6K_KEY] = route_rows_6k
    return table


def _h200_cp_moe_overlap_quant_enabled() -> bool:
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_overlap_quant
    return _cp_moe_env_flag("SGLANG_OPT_H200_CP_MOE_OVERLAP_QUANT")


def _cp_moe_nonneg_int_env(name: str, default: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {name}={raw!r}: expected non-negative integer"
        ) from exc
    if val < 0:
        raise ValueError(f"Invalid {name}={val}: expected non-negative integer")
    return val


def _h200_cp_moe_single_shot_max_rows() -> int:
    """Opt-in CP-local row ceiling for single-shot MoE shared_experts + quant.

    Default ``0`` (OFF): keeps landed-shard overlap runs at every row count.
    On H200 for S4H / S3 small-to-mid extends (e.g. ``1024..3584`` rows/rank,
    including real S4H C=1 ``1619..2046`` when paired with
    ``SGLANG_DSV4_MOE_SYMM_MIN_ROWS=1024``, S3 C=1 ``2072..2103``, and S4H
    2-request batches ``3261..3330``), the 5-6 slice overlap loop launches
    35-42 micro-kernels/layer and causes >100 ms of Python launch stall while
    PtoP takes only 8-14 ms total. Setting e.g. ``2560`` or ``3584`` finishes
    the symmetric gather first and runs ``shared_experts`` once on all gathered
    rows (leaving Humming to run ``_quant_tensor_kernel`` once), with 0 MiB
    extra HBM and 100% bitwise parity.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_single_shot_max_rows
    return _cp_moe_nonneg_int_env("SGLANG_OPT_H200_CP_MOE_SINGLE_SHOT_MAX_ROWS", 0)


def _h200_cp_moe_overlap_quant_min_rows() -> int:
    """Opt-in CP-local row floor for ``SGLANG_OPT_H200_CP_MOE_OVERLAP_QUANT``.

    Default ``0`` (apply overlap quant at all row counts when enabled).
    Setting ``4096`` restricts per-shard overlap quant to 32K/48K chunks where
    PtoP DMA outweighs Python launch overhead.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_overlap_quant_min_rows
    return _cp_moe_nonneg_int_env("SGLANG_OPT_H200_CP_MOE_OVERLAP_QUANT_MIN_ROWS", 0)


def _h200_cp_local_router_pad_buckets() -> Tuple[int, ...]:
    """Opt-in sorted verified H200 CP8 local-router pad buckets for non-exact
    chunked-prefill row counts (e.g., S4H ``6066..6143``, S4 Ch3 ``4053..4211``,
    S3 ``6113..6143``, S4H C=1 ``1619..2046``).

    Default empty (OFF): only exact ``_h200_local_router_row_table()`` keys run
    local router. Setting e.g. ``SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS=2048,4096,6144``
    zero-pads any unlisted CP8 row count ``rows`` up to the smallest bucket
    ``B >= rows`` (each ``B`` must be a multiple of 128 in ``[128, 6144]``),
    runs ``mlp.gate`` at the verified M-tile shape ``B``, slices ``logits[:rows]``
    before ``topk`` (zero dummy IDs / wasted topk), and must be enabled only
    after 1-GPU H200 routing parity verification.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_local_router_pad_buckets
    raw = os.getenv("SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return ()
    buckets = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS={raw!r}: "
                f"expected comma-separated multiples of 128 in [128, {_H200_LOCAL_ROUTER_PAD_BUCKET_CAP}]"
            ) from exc
        if val <= 0 or val % 128 != 0 or val > _H200_LOCAL_ROUTER_PAD_BUCKET_CAP:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_CP_LOCAL_ROUTER_PAD_BUCKETS={raw!r}: "
                f"bucket {val} must be a multiple of 128 in [128, {_H200_LOCAL_ROUTER_PAD_BUCKET_CAP}]"
            )
        buckets.add(val)
    return tuple(sorted(buckets))


def _select_h200_local_router_pad_bucket(
    rows: int, cp_size: int, buckets: Tuple[int, ...]
) -> Optional[int]:
    if cp_size != 8 or not buckets or rows <= 0:
        return None
    for b in buckets:
        if rows <= b:
            return b
    return None


def _h200_cp_moe_prefer_bf16_gather_enabled() -> bool:
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_prefer_bf16_gather
    return _cp_moe_env_flag("SGLANG_OPT_H200_CP_MOE_PREFER_BF16_GATHER")


_LOGGED_CP_TP1_INACTIVE = False


def _cp_moe_strict_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false/yes/no/on/off")


def _h200_cp_tp1_local_shared_enabled() -> bool:
    """Opt-in Wave 8 CP8 TP1 local shared_experts switch (default OFF).

    When paired with ``SGLANG_SHARED_EXPERT_TP1=1``, each CP rank computes the
    replicated shared expert ONCE on its own CP-local rows (overlapped with the
    Copy-Engine PtoP gather under ``CpMoeSymmTransport``, and before
    ``attn_cp_interleave_gather`` under ``MoeTransport`` / ``PrefillGraph``),
    drops ``shared`` from ``moe_fused_mul_sum_scatter`` (``shared=None``), and
    fuses ``+ local_shared`` directly into ``sum_slots``.
    """
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_tp1_local_shared
    return _cp_moe_strict_bool_env("SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED", False)


def _h200_cp_tp1_fp8_gather_enabled() -> bool:
    """When ``SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED=1`` is active, gather a single
    per-row FP8 activation copy (5,120 B/row payload = -50.0% activation bytes
    vs BF16, excluding the compact int32 side packet) whenever local router hits
    (default ON; set ``=0`` for BF16-gather ablation)."""
    snap = _get_active_launch_slim()
    if snap is not None:
        return snap.cp_tp1_fp8_gather
    return _cp_moe_strict_bool_env(
        "SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED_FP8_GATHER", True
    )


def _log_cp_tp1_inactive_once(mlp) -> None:
    global _LOGGED_CP_TP1_INACTIVE
    if _LOGGED_CP_TP1_INACTIVE:
        return
    _LOGGED_CP_TP1_INACTIVE = True
    if not _is_cp_rank0():
        return
    logger.warning(
        "[CP-MOE01] SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED=1 is set but inactive "
        "(shared_experts=%s, _shared_expert_tp1=%s, num_fused_shared=%s, "
        "a2a=%s, sbo=%s, is_humming=%s); set SGLANG_SHARED_EXPERT_TP1=1 to activate.",
        mlp.shared_experts is not None,
        getattr(mlp, "_shared_expert_tp1", False),
        getattr(mlp, "num_fused_shared_experts", 0),
        getattr(mlp, "_enable_a2a_moe", False),
        getattr(mlp, "_fuse_shared_experts_inside_sbo", False),
        get_moe_runner_backend().is_humming(),
    )


def cp_tp1_local_shared_active(mlp) -> bool:
    """Whether CP8 TP1 local shared_experts mode is enabled and valid for ``mlp``."""
    if not _h200_cp_tp1_local_shared_enabled():
        return False
    # Main switch is ON: validate the FP8 sub-switch fail-closed upfront.
    _h200_cp_tp1_fp8_gather_enabled()
    if getattr(torch.version, "hip", None) is not None:
        return False
    if (
        mlp.shared_experts is None
        or getattr(mlp, "num_fused_shared_experts", 0) != 0
        or not getattr(mlp, "_shared_expert_tp1", False)
        or getattr(mlp, "_fuse_shared_experts_inside_sbo", False)
        or getattr(mlp, "_enable_a2a_moe", False)
        or getattr(mlp, "reduce_results", False)
        or getattr(mlp, "mega_shared_l1_weights", None) is not None
        or not get_moe_runner_backend().is_humming()
    ):
        _log_cp_tp1_inactive_once(mlp)
        return False
    return True


def _is_cp_rank0() -> bool:
    try:
        return int(get_parallel().attn_cp_rank) == 0
    except Exception:
        return True


def _log_h200_cp_moe_startup_once(device_name: str, supported: bool) -> None:
    global _LOGGED_H200_CP_MOE_STARTUP
    if _LOGGED_H200_CP_MOE_STARTUP or device_name != _H200_DEVICE_NAME:
        return
    local_env = _h200_cp_local_router_enabled()
    route_6k = _h200_cp_local_router_6k_route_rows()
    pad_buckets = _h200_cp_local_router_pad_buckets()
    prefer_bf16 = _h200_cp_moe_prefer_bf16_gather_enabled()
    overlap_q = _h200_cp_moe_overlap_quant_enabled()
    overlap_q_min_rows = _h200_cp_moe_overlap_quant_min_rows()
    single_shot_max_rows = _h200_cp_moe_single_shot_max_rows()
    balanced = _cp_moe_env_flag("SGLANG_OPT_H200_CP_BALANCED_RUNS")
    tp1_local_shared = _h200_cp_tp1_local_shared_enabled()
    tp1_fp8_gather_str = (
        str(int(_h200_cp_tp1_fp8_gather_enabled()))
        if tp1_local_shared
        else "inactive"
    )
    if not (
        local_env
        or route_6k is not None
        or pad_buckets
        or prefer_bf16
        or overlap_q
        or overlap_q_min_rows > 0
        or single_shot_max_rows > 0
        or balanced
        or tp1_local_shared
    ):
        return
    _LOGGED_H200_CP_MOE_STARTUP = True
    if not _is_cp_rank0():
        return
    active_table = sorted(_h200_local_router_row_table().items()) if local_env else []
    logger.info(
        "[CP-MOE01] H200 CP-MoE startup contract: local_router_supported=%s "
        "(SGLANG_OPT_H200_CP_LOCAL_ROUTER=%d, SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K=%s, "
        "pad_buckets=%s), prefer_bf16_gather=%d, overlap_quant=%d (min_rows=%d), "
        "single_shot_max_rows=%d, moe_symm_min_rows=%d, balanced_runs=%d, "
        "tp1_local_shared=%d (fp8_gather=%s), "
        "active_local_router_table=%s; any unlisted (local_rows, cp_size) shape "
        "outside active_local_router_table/pad_buckets deterministically falls back "
        "to global post-gather router.",
        supported,
        int(local_env),
        route_6k if route_6k is not None else "disabled",
        list(pad_buckets) if (local_env and pad_buckets) else "disabled",
        int(prefer_bf16),
        int(overlap_q),
        overlap_q_min_rows,
        single_shot_max_rows,
        _moe_symm_min_rows(),
        int(balanced),
        int(tp1_local_shared),
        tp1_fp8_gather_str,
        active_table,
    )


def _log_local_router_pad_once(rows: int, bucket: int) -> None:
    key = (rows, bucket)
    if key in _LOGGED_LOCAL_ROUTER_PAD_SHAPES:
        return
    _LOGGED_LOCAL_ROUTER_PAD_SHAPES.add(key)
    if not _is_cp_rank0():
        return
    if len(_LOGGED_LOCAL_ROUTER_PAD_SHAPES) <= 8:
        logger.info(
            "[CP-MOE01] CP padded local router engaged: local_rows=%d -> bucket=%d (+%d zero pad rows)",
            rows,
            bucket,
            bucket - rows,
        )


def _log_local_router_fallback_once(
    rows: int, cp_size: int, row_table: Dict[Tuple[int, int], int]
) -> None:
    key = (rows, cp_size)
    if key in _LOGGED_LOCAL_ROUTER_FALLBACK_SHAPES:
        return
    _LOGGED_LOCAL_ROUTER_FALLBACK_SHAPES.add(key)
    if not _is_cp_rank0():
        return
    hint = (
        " (48K chunk detected: set SGLANG_OPT_H200_CP_LOCAL_ROUTER_6K=1 after 6K routing parity check to enable)"
        if key == _H200_LOCAL_ROUTER_6K_KEY
        else ""
    )
    logger.info(
        "[CP-MOE01] CP local router fallback -> global post-gather router for unlisted shape "
        "(local_rows=%d, cp_size=%d); active_local_router_table=%s%s",
        rows,
        cp_size,
        sorted(row_table.items()),
        hint,
    )


def _interleave_plan(
    *,
    local_rows: int,
    forward_batch,
    user: str,
    width: int,
) -> Optional[Tuple[CpPrefillSymm, int, int]]:
    """(buffers, rows sent, rows per slot) of a symmetric interleave CP all-gather
    of ``local_rows``-row parts, or None for the NCCL path."""
    if (
        not isinstance(get_cp_strategy(), InterleaveCPStrategy)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    parallel = get_parallel()
    send_rows, slot_rows = interleave_gather_layout(
        forward_batch.attn_cp_metadata,
        cp_rank=parallel.attn_cp_rank,
        cp_size=parallel.attn_cp_size,
        local_rows=local_rows,
    )
    # slot_rows is the largest rank's row count, so every rank agrees here.
    if slot_rows < _ATTN_SYMM_MIN_ROWS:
        return None
    comm = get_cp_prefill_symm(parallel.attn_cp_group, user=user, width=width)
    return None if comm is None else (comm, send_rows, slot_rows)


def _start_interleave_gather(
    plan: Tuple[CpPrefillSymm, int, int], parts: List[torch.Tensor], forward_batch
) -> Optional[Callable[[], Tuple[torch.Tensor, ...]]]:
    """Start the planned gather of ``parts`` (this rank's rows); the returned call
    gives each part's rows of every rank in global token order."""
    comm, send_rows, slot_rows = plan
    parts = [part[:send_rows] for part in parts]
    # Shapes and dtypes only, so every rank takes the same branch.
    if not comm.fits(parts, rows=slot_rows):
        return None
    pending = comm.start_gather(parts, rows=slot_rows)
    metadata = forward_batch.attn_cp_metadata
    cp_size = get_parallel().attn_cp_size

    def _finish() -> Tuple[torch.Tensor, ...]:
        return tuple(
            interleave_global_order(
                part, metadata, cp_size=cp_size, physical_rank_len=slot_rows
            )
            for part in pending.finish_parts()
        )

    _finish._cp_symm_stream = getattr(pending, "_stream", None)
    return _finish


def _start_interleave_gather_rank_major(
    plan: Tuple[CpPrefillSymm, int, int],
    part: torch.Tensor,
    forward_batch,
    *,
    clamp_total: bool = False,
) -> Optional[Callable[[], Any]]:
    """Zero-copy variant of ``_start_interleave_gather`` returning a
    ``RankMajorGathered`` descriptor instead of running ``interleave_global_order``."""
    from sglang.kernels.ops.attention.dsv4.w14_p_zero_copy_rope import (
        RankMajorGathered,
    )

    comm, send_rows, slot_rows = plan
    part_send = part[:send_rows]
    if not comm.fits([part_send], rows=slot_rows):
        return None
    metadata = forward_batch.attn_cp_metadata
    cp_size = get_parallel().attn_cp_size
    total_seq_lens = int(metadata.total_seq_lens)
    raw_gidx = metadata.gather_index
    if raw_gidx is not None:
        if (
            not isinstance(raw_gidx, torch.Tensor)
            or not raw_gidx.is_cuda
            or raw_gidx.ndim != 1
            or raw_gidx.dtype not in (torch.int32, torch.int64)
            or not raw_gidx.is_contiguous()
        ):
            return None
        gidx_len = int(raw_gidx.shape[0])
        total_tokens = min(total_seq_lens, gidx_len) if clamp_total else gidx_len
        if total_tokens < 0:
            return None
        eff_gidx = raw_gidx[:total_tokens] if total_tokens < gidx_len else raw_gidx
    else:
        if total_seq_lens < 0 or total_seq_lens > cp_size * slot_rows:
            return None
        total_tokens = total_seq_lens
        eff_gidx = None

    pending = comm.start_gather([part_send], rows=slot_rows)

    def _finish() -> RankMajorGathered:
        gathered_part = pending.finish_parts()[0]
        return RankMajorGathered(
            gathered=gathered_part,
            total_tokens=total_tokens,
            cp_size=cp_size,
            physical_rank_len=slot_rows,
            gather_index=eff_gidx,
        )

    _finish._cp_symm_stream = getattr(pending, "_stream", None)
    return _finish


def start_cp_kv_gather(
    *, kv: torch.Tensor, forward_batch
) -> Optional[Callable[[], Any]]:
    """Start the CP all-gather of this rank's SWA KV rows on the copy engines; the
    returned call finishes it, bitwise cp_materialize_global_token_order. None:
    take that path instead."""
    from sglang.kernels.ops.attention.dsv4.w14_p_zero_copy_rope import (
        can_use_w14_p_zero_copy_for_device,
    )

    plan = _interleave_plan(
        local_rows=kv.shape[0],
        forward_batch=forward_batch,
        user="kv",
        width=kv.shape[1],
    )
    if plan is None:
        return None
    if (
        kv.is_cuda
        and kv.dtype == torch.bfloat16
        and kv.ndim == 2
        and kv.shape[1] == 512
        and can_use_w14_p_zero_copy_for_device(kv.device)
    ):
        finish_rm = _start_interleave_gather_rank_major(
            plan, kv, forward_batch, clamp_total=False
        )
        if finish_rm is not None:
            return finish_rm
    finish = _start_interleave_gather(plan, [kv], forward_batch)
    if finish is None:
        return None

    def _finish_kv():
        return finish()[0]

    _finish_kv._cp_symm_stream = getattr(finish, "_cp_symm_stream", None)
    return _finish_kv


def start_cp_compressor_gather(
    *, compressor, x: torch.Tensor, forward_batch
) -> Callable[[], Tuple[Optional[Any], ...]]:
    """Project this rank's rows for the low-ratio compressor and start their CP
    all-gather; the returned call gives the projections of every CP row in global
    token order (``forward_low_ratio_sources(cp_projected=...)``)."""
    from sglang.kernels.ops.attention.dsv4.w14_p_zero_copy_rope import (
        can_use_w14_p_zero_copy_for_device,
    )

    total = int(forward_batch.attn_cp_metadata.total_seq_lens)
    if getattr(compressor, "use_fused_gate", False):
        fused = compressor.project_fused(x)
        plan = _interleave_plan(
            local_rows=x.shape[0],
            forward_batch=forward_batch,
            user="compressor",
            # Ratio-2 fused [local, 2D] fp32 has 2 * (2D) = 4D bf16 columns,
            # matching the shared compressor symmetric buffer width.
            width=2 * fused.shape[1],
        )
        if (
            plan is not None
            and fused.is_cuda
            and fused.dtype == torch.float32
            and fused.ndim == 2
            and fused.shape[1] == 1024
            and getattr(compressor, "use_fused_compress", False)
            and can_use_w14_p_zero_copy_for_device(fused.device)
        ):
            finish_rm = _start_interleave_gather_rank_major(
                plan, fused, forward_batch, clamp_total=True
            )
            if finish_rm is not None:

                def _finish_rm_tuple():
                    return (finish_rm(),)

                _finish_rm_tuple._cp_symm_stream = getattr(
                    finish_rm, "_cp_symm_stream", None
                )
                return _finish_rm_tuple
        finish = (
            _start_interleave_gather(plan, [fused], forward_batch)
            if plan is not None
            else None
        )
        symm_stream = getattr(finish, "_cp_symm_stream", None)
        if finish is None:

            def finish() -> Tuple[torch.Tensor, ...]:
                return (
                    cp_materialize_global_token_order(
                        fused.contiguous(), forward_batch, torch.cuda.current_stream()
                    ),
                )

        def _finish_fused_tuple():
            return (finish()[0][:total],)

        _finish_fused_tuple._cp_symm_stream = symm_stream
        return _finish_fused_tuple

    projected = compressor.project(x)
    parts = [value for value in projected if value is not None]
    plan = _interleave_plan(
        local_rows=x.shape[0],
        forward_batch=forward_batch,
        user="compressor",
        # The widest row, ratio 2's fp32 kv and score, in bf16 columns; ratio 1
        # shares these buffers.
        width=4 * parts[0].shape[1],
    )
    finish = (
        _start_interleave_gather(plan, parts, forward_batch)
        if plan is not None
        else None
    )
    symm_stream = getattr(finish, "_cp_symm_stream", None)
    if finish is None:

        def finish() -> Tuple[torch.Tensor, ...]:
            return tuple(
                cp_materialize_global_token_order(
                    part.contiguous(), forward_batch, torch.cuda.current_stream()
                )
                for part in parts
            )

    def finish_projected() -> Tuple[Optional[torch.Tensor], ...]:
        gathered = iter(finish())
        return tuple(
            next(gathered)[:total] if value is not None else None for value in projected
        )

    finish_projected._cp_symm_stream = symm_stream
    return finish_projected


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------


def cp_moe_symm_supported(mlp) -> bool:
    """Whether ``mlp`` splits into what CpMoeSymmTransport runs: routed experts
    on the Humming runner and a separate shared expert (either TP-sharded across
    gathered shards, or TP1-replicated locally when
    ``SGLANG_OPT_H200_CP_TP1_LOCAL_SHARED=1`` is active)."""
    return (
        mlp.shared_experts is not None
        and mlp.num_fused_shared_experts == 0
        and (not mlp._shared_expert_tp1 or cp_tp1_local_shared_active(mlp))
        and not mlp._fuse_shared_experts_inside_sbo
        and not mlp._enable_a2a_moe
        and not mlp.reduce_results
        and get_moe_runner_backend().is_humming()
        and not envs.SGLANG_OPT_MOE_QUANT_ONCE.get()
    )


def cp_local_router_supported(mlp) -> bool:
    """Whether ``mlp`` may route a CP rank's own rows and take their gathered
    top-k: a Humming runner reads only the ids and weights, and nothing else
    observes the rows routed together (EPLB, recorders, expert simulation)."""
    gate = mlp.gate
    device_name = _cached_cuda_device_name()
    device_ok = device_name in _LOCAL_ROUTER_DEVICES or (
        _h200_cp_local_router_enabled() and device_name == _H200_DEVICE_NAME
    )
    supported = (
        get_moe_runner_backend().is_humming()
        and device_ok
        and gate.weight.dtype == torch.bfloat16
        and tuple(gate.weight.shape) == _LOCAL_ROUTER_WEIGHT_SHAPE
        and envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() in ("cublas", "deep_gemm")
        and not get_exec().deterministic.enable_deterministic_inference
        and not get_exec().moe.enable_eplb
        and get_exec().moe.expert_distribution_recorder_mode is None
        and not get_exec().features.enable_return_routed_experts
        and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    )
    _log_h200_cp_moe_startup_once(device_name, supported)
    return supported


def _pack_topk(topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """[rows, 2 * topk] int32: the ids, then the fp32 weights' bits."""
    return torch.cat([topk_ids, topk_weights.view(torch.int32)], dim=1)


def _unpack_topk(packed: torch.Tensor, topk: int) -> StandardTopKOutput:
    return StandardTopKOutput(
        packed[:, topk : 2 * topk].contiguous().view(torch.float32),
        packed[:, :topk].contiguous(),
        None,
    )


def _routes_by_token_id(mlp) -> bool:
    # Hash routing, and the VL bias that image-token rows take, read each row's id.
    return mlp.is_hash or mlp.gate.e_score_correction_bias_vl is not None


def _route_local_rows(
    mlp,
    hidden_states: torch.Tensor,
    input_ids_global,
    *,
    route_rows: int,
    allow_zero_pad: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(top-k ids, weights) of this rank's CP rows, routed as ``route_rows`` rows
    (repeated when ``route_rows % rows == 0``, or zero-padded to a verified M-tile
    bucket when ``allow_zero_pad=True``), or None when dtypes cannot ride side."""
    rows = hidden_states.shape[0]
    parallel = get_parallel()
    local_ids = None
    if _routes_by_token_id(mlp):
        # Rank-major like the gathered rows: this rank's ids are one block.
        if input_ids_global.shape[0] != rows * parallel.attn_cp_size:
            return None
        local_ids = input_ids_global.tensor_split(parallel.attn_cp_size)[
            parallel.attn_cp_rank
        ]
    route_states = hidden_states
    if route_rows != rows:
        if route_rows < rows:
            return None
        if not allow_zero_pad:
            if route_rows % rows != 0:
                return None
            repeats = route_rows // rows
            route_states = hidden_states.repeat(repeats, 1)
            if local_ids is not None:
                local_ids = local_ids.repeat(repeats)
        else:
            padded = hidden_states.new_zeros((route_rows, hidden_states.shape[1]))
            padded[:rows].copy_(hidden_states)
            route_states = padded
    logits = mlp.gate(route_states)
    if allow_zero_pad and route_rows != rows:
        # Slice logits to real rows BEFORE topk so topk never observes padded rows
        # and VL/hash local_ids stay exact length `rows`.
        logits = logits[:rows]
        topk_states = hidden_states
    else:
        topk_states = route_states
    # The top-k the gathered rows take in DeepseekV2MoE.forward_normal.
    if mlp.gate.e_score_correction_bias_vl is not None:
        topk = vision_topk(mlp, logits, local_ids)
    else:
        kwargs = {"input_ids": local_ids} if mlp.is_hash else {}
        topk = mlp.topk(topk_states, logits, **kwargs)
    ids, weights = topk.topk_ids[:rows], topk.topk_weights[:rows]
    if ids.dtype != torch.int32 or weights.dtype != torch.float32:
        return None
    return ids, weights


def shared_on_landed_shards(
    shared_fn: Callable[[torch.Tensor], torch.Tensor], pending: CpPendingGather
) -> List[torch.Tensor]:
    """``shared_fn`` (the TP-sharded shared expert) of every shard's rows, one call
    per block of landed shards; entry p holds shard p's rows. Bitwise one call on
    all the rows only where its GEMMs give a row the same bits at every row count."""
    rows = pending.rows
    shared: List[Optional[torch.Tensor]] = [None] * pending.world_size
    for lo, hi in pending.runs():
        out = shared_fn(pending.rows_of(lo, hi))
        for p in range(lo, hi):
            shared[p] = out[(p - lo) * rows : (p - lo + 1) * rows]
    return shared


def _shared_and_humming_quant_on_landed_shards(
    mlp, pending: CpPendingGather
) -> Tuple[List[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Run both ``mlp._forward_shared_experts`` and row-local Humming w13 input
    quantization on each landed shard block during the BF16 PtoP gather.

    Bitwise identical to running Humming's ``_quant_tensor_kernel`` once on all
    ``W * rows`` rows after ``pending.finish()``, while absorbing the quant work
    into the exposed copy-engine shadow without increasing NVLink DMA bytes."""
    from sglang.srt.layers.moe.moe_runner.humming import (
        can_humming_quant_input_rows,
        humming_quant_input_rows,
    )

    rows = pending.rows
    world = pending.world_size
    total_rows = world * rows
    shared: List[Optional[torch.Tensor]] = [None] * world
    q_full: Optional[torch.Tensor] = None
    scale_full: Optional[torch.Tensor] = None
    quant_possible = True
    covered_shards = 0

    for lo, hi in pending.runs():
        # pending.rows_of(lo, hi) calls _wait_shards(lo, hi), issuing
        # current_stream.wait_event(events[p]) for every remote shard p != rank
        # before either shared_experts or humming_quant_input_rows reads `block`.
        block = pending.rows_of(lo, hi)
        out = mlp._forward_shared_experts(block)
        for p in range(lo, hi):
            assert shared[p] is None, f"Duplicate landed shard {p} in pending.runs()"
            shared[p] = out[(p - lo) * rows : (p - lo + 1) * rows]
            covered_shards += 1
        if quant_possible:
            row_slice = slice(lo * rows, hi * rows)
            if q_full is None:
                if not can_humming_quant_input_rows(mlp.experts, block):
                    quant_possible = False
                    continue
                q_full = torch.empty(
                    (total_rows, block.shape[1]),
                    dtype=torch.float8_e4m3fn,
                    device=block.device,
                )
            quant = humming_quant_input_rows(
                mlp.experts, block, quanted_input=q_full[row_slice]
            )
            if quant is None:
                quant_possible = False
                q_full = scale_full = None
            else:
                _, s_block = quant
                if scale_full is None:
                    scale_full = torch.empty(
                        (total_rows, s_block.shape[1]),
                        dtype=s_block.dtype,
                        device=block.device,
                    )
                scale_full[row_slice].copy_(s_block)

    assert covered_shards == world and all(
        s is not None for s in shared
    ), f"Incomplete shard coverage: {covered_shards}/{world}"
    pre_quant = (
        (q_full, scale_full)
        if quant_possible and q_full is not None and scale_full is not None
        else None
    )
    return shared, pre_quant


def _humming_quant_on_landed_shards(
    mlp, pending: CpPendingGather
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run row-local Humming w13 FP8 input quantization on each landed BF16
    shard block (used by the TP1 local-shared BF16-gather fallback path when
    ``use_overlap_quant`` is active)."""
    from sglang.srt.layers.moe.moe_runner.humming import (
        can_humming_quant_input_rows,
        humming_quant_input_rows,
    )

    rows = pending.rows
    world = pending.world_size
    total_rows = world * rows
    q_full: Optional[torch.Tensor] = None
    scale_full: Optional[torch.Tensor] = None
    covered_shards = 0

    for lo, hi in pending.runs():
        block = pending.rows_of(lo, hi)
        covered_shards += hi - lo
        row_slice = slice(lo * rows, hi * rows)
        if q_full is None:
            if not can_humming_quant_input_rows(mlp.experts, block):
                return None
            q_full = torch.empty(
                (total_rows, block.shape[1]),
                dtype=torch.float8_e4m3fn,
                device=block.device,
            )
        quant = humming_quant_input_rows(
            mlp.experts, block, quanted_input=q_full[row_slice]
        )
        if quant is None:
            return None
        _, s_block = quant
        if scale_full is None:
            scale_full = torch.empty(
                (total_rows, s_block.shape[1]),
                dtype=s_block.dtype,
                device=block.device,
            )
        scale_full[row_slice].copy_(s_block)

    assert covered_shards == world, f"Incomplete shard coverage: {covered_shards}/{world}"
    if q_full is None or scale_full is None:
        return None
    return q_full, scale_full


def _start_tp1_fp8_gather(
    comm: CpPrefillSymm,
    mlp,
    hidden_states: torch.Tensor,
    topk: Tuple[torch.Tensor, torch.Tensor],
) -> Optional[Tuple[CpPendingGather, int]]:
    """Single-copy FP8 PtoP gather for TP1 local shared_experts mode.

    Because the replicated shared expert runs locally on ``hidden_states`` and
    the router already ran locally, Humming w13 is the SOLE consumer of the
    gathered rows. Gathering only ``q`` (5,120 B/row activation payload = -50.0%
    vs BF16, excluding the compact int32 side packet) with per-row FP32 scales
    riding ``side`` behind ``_pack_topk`` eliminates 7/8 of Humming quantization
    work and halves activation DMA while preserving row-local FP8 routed inputs
    (full FFN numerics differ from TP8 because shared_experts runs at TP1 K=2304
    and is added after routed slot reduction; validate on H200 silicon).
    """
    from sglang.kernels.ops.attention.dsv4.w14_p_zero_copy_rope import (
        can_use_w14_p_inplace_fp8_gather,
        log_inplace_fp8_gather_once,
        tensors_device_disjoint,
    )
    from sglang.srt.layers.moe.moe_runner.humming import humming_quant_input_rows
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
        is_in_tc_piecewise_cuda_graph,
    )

    if is_in_tc_piecewise_cuda_graph():
        return None
    rows = hidden_states.shape[0]
    own_fp8_view: Optional[torch.Tensor] = None
    if (
        hidden_states.is_cuda
        and hidden_states.ndim == 2
        and comm._side_flat is not None
        and rows * comm.world_size <= comm.max_rows
        and can_use_w14_p_inplace_fp8_gather(hidden_states.device)
    ):
        cand_view = comm.own_fp8_gather_slot(rows, hidden_states.shape[1])
        if cand_view is not None and tensors_device_disjoint(hidden_states, cand_view):
            own_fp8_view = cand_view

    if own_fp8_view is not None:
        quant = humming_quant_input_rows(
            mlp.experts, hidden_states, quanted_input=own_fp8_view
        )
    else:
        quant = humming_quant_input_rows(mlp.experts, hidden_states)
    if quant is None:
        return None
    q, scale = quant
    if (
        q.dtype != torch.float8_e4m3fn
        or scale.dtype != torch.float32
        or q.shape[0] != rows
        or scale.shape[0] != rows
        or scale.shape[1] <= 0
        or scale.shape[1] > _MAX_SCALE_COLS
    ):
        return None
    if not q.is_contiguous():
        q = q.contiguous()
    scale_cols = scale.shape[1]
    scale_i32 = scale.contiguous().view(torch.int32)
    if _get_active_launch_slim() is not None:
        side = torch.cat([topk[0], topk[1].view(torch.int32), scale_i32], dim=1)
    else:
        side = torch.cat([_pack_topk(*topk), scale_i32], dim=1)
    if not (comm.fits(q) and comm.fits_side(side, rows)):
        return None
    in_place_hit = (
        own_fp8_view is not None
        and q.is_contiguous()
        and q.dtype == torch.float8_e4m3fn
        and q.shape == own_fp8_view.shape
        and q.stride() == own_fp8_view.stride()
        and int(q.data_ptr()) == int(own_fp8_view.data_ptr())
    )
    if in_place_hit:
        log_inplace_fp8_gather_once(rows, hidden_states.shape[1])
    return comm.start_gather(q, side=side, skip_own_copy=in_place_hit), scale_cols


def _finish_pending_gather_on_error(
    comm: CpPrefillSymm,
    pending: CpPendingGather,
    primary_exc: Optional[BaseException],
) -> None:
    """Join an in-flight CpPendingGather copy stream on abnormal exit.

    When ``primary_exc`` is active, secondary join failures are logged (with a
    raw ``current_stream.wait_stream(copy_stream)`` fallback) without replacing
    the top-level primary exception. When no primary exception is active, join
    failures propagate unmodified.
    """
    try:
        pending.finish()
        return
    except BaseException as finish_exc:
        if primary_exc is None:
            raise
        logger.error(
            "[CP-MOE01] pending.finish() failed during %s cleanup: %s",
            type(primary_exc).__name__,
            finish_exc,
        )
    copy_stream = getattr(pending, "_stream", None)
    if copy_stream is None:
        copy_stream = getattr(comm, "_stream", None)
    if copy_stream is not None:
        try:
            torch.cuda.current_stream().wait_stream(copy_stream)
        except BaseException as wait_exc:
            logger.error(
                "[CP-MOE01] Fallback current_stream.wait_stream(copy_stream) "
                "also failed during %s cleanup (comm context may be unrecoverable): %s",
                type(primary_exc).__name__,
                wait_exc,
            )


def reduce_scatter_with_shared(
    comm: CpPrefillSymm,
    *,
    routed: torch.Tensor,
    shared: Optional[List[torch.Tensor]],
    rows: int,
    deferred: Optional["HummingDeferredMulSum"] = None,
    local_shared: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """This rank's ``rows`` rows of the TP sum of ``routed + shared`` ([W * rows,
    hidden] partials on every rank): the MoE's ``routed += shared`` (one bf16
    rounding) is written straight into each owner's slot, then summed there.

    With ``deferred`` (the humming run left its weighted sum unwritten, ``routed``
    is not read) one launch computes every owner's rows and writes them there.
    In TP1 local-shared mode, ``shared`` is ``None`` (skipping the 503 MB/layer
    shared read in scatter while keeping the scatter output write unchanged) and
    ``local_shared`` ([rows, hidden]) is fused into ``sum_slots`` in the same launch."""
    if shared is not None and local_shared is not None:
        raise ValueError(
            "reduce_scatter_with_shared cannot take both TP8 shared shards and TP1 local_shared"
        )
    if deferred is not None:

        def write_all(outs: List[torch.Tensor]) -> None:
            deferred.write_all_rows_with_shared_add(
                rows=rows, rank=comm.rank, outputs=outs, shared=shared
            )

        return comm.reduce_scatter(
            rows, write_all=write_all, add_tensor=local_shared
        )

    if shared is None:

        def write_rows(p: int, out: torch.Tensor) -> None:
            out.copy_(routed[p * rows : (p + 1) * rows])

    else:

        def write_rows(p: int, out: torch.Tensor) -> None:
            torch.add(routed[p * rows : (p + 1) * rows], shared[p], out=out)

    return comm.reduce_scatter(rows, write_rows, add_tensor=local_shared)


def _fp8_gather_cols(hidden: int) -> int:
    # bf16 columns of an fp8-gathered row: two fp8 copies of it (the humming w13
    # input, the shared gate_up input) and its fp32 per-32-column scales.
    return hidden + hidden // 32 * 2


def _tp1_or_fp8_gather_cols(mlp, hidden: int) -> int:
    # Under TP1 local shared_experts, gather only needs 1-copy FP8 (hidden/2)
    # or BF16 fallback (hidden) — never the 2-copy TP8 planar layout.
    return hidden if cp_tp1_local_shared_active(mlp) else _fp8_gather_cols(hidden)


def _shared_gate_up_takes_prequant(mlp, rows: int) -> bool:
    """Whether the TP-sharded shared expert's gate_up GEMM, run on blocks of ``rows``
    and ``2 * rows`` gathered rows, takes their block32 ue8m0 quant (row-major
    scales) to the GEMM its bf16 input would take: the SM90 block32 routes put
    neither row count on the swap-AB or Triton GEMM, so both are DeepGEMM."""
    from sglang.kernels.ops.gemm.fp8_block32_swapab import lookup_swapab
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
        _dsv41_block32_routes,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        _deepgemm_block_fp8_supported,
    )

    gate_up = mlp.shared_experts.gate_up_proj
    method = gate_up.quant_method
    if not (
        isinstance(method, Fp8LinearMethod)
        and isinstance(method.quant_config, Fp8Config)
        and method.block_quant
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and list(method.weight_block_size) == [32, 32]
        and method.quant_config.scale_fmt == "ue8m0"
    ):
        return False
    routes = _dsv41_block32_routes(weight_block_size=[32, 32], act_scale_ue8m0=True)
    n, k = gate_up.weight.shape
    return (
        routes is not None
        and _deepgemm_block_fp8_supported((n, k), [32, 32], torch.bfloat16)
        and all(
            m > routes.triton_max_m and lookup_swapab(routes.swapab, n, k, m) is None
            for m in (rows, 2 * rows)
        )
    )


def _start_fp8_gather(
    comm: CpPrefillSymm,
    mlp,
    hidden_states: torch.Tensor,
    topk: Tuple[torch.Tensor, torch.Tensor],
) -> Optional[Tuple[CpPendingGather, int]]:
    """Gather this rank's rows already quantized for both consumers instead of the
    bf16 rows they would each quantize again on every rank: the humming w13 input
    (fp8, per-row scales riding the side payload behind the top-k) and the shared
    gate_up input (block32 fp8 + scales), about the bf16 bytes. Both quants are
    row-local, so the consumers' results are bitwise. None: not this layer."""
    rows = hidden_states.shape[0]
    if not _shared_gate_up_takes_prequant(mlp, rows):
        return None
    from sglang.srt.layers.moe.moe_runner.humming import humming_quant_input_rows

    quant = humming_quant_input_rows(mlp.experts, hidden_states)
    if quant is None:
        return None
    q, scale = quant
    q_shared, scale_shared = block32_act_quant_ue8m0_mn_major(hidden_states)
    if _get_active_launch_slim() is not None:
        side = torch.cat(
            [topk[0], topk[1].view(torch.int32), scale.view(torch.int32)], dim=1
        )
    else:
        side = torch.cat([_pack_topk(*topk), scale.view(torch.int32)], dim=1)
    parts = [q, q_shared, scale_shared.contiguous()]
    if not (comm.fits(parts) and comm.fits_side(side, rows)):
        return None
    return comm.start_gather_planar(parts, side=side), scale.shape[1]


def _shared_on_landed_planes(mlp, pending: CpPendingGather) -> List[torch.Tensor]:
    """shared_on_landed_shards of an fp8 gather: the shared expert takes each
    block's gathered block32 quant as its gate_up input."""
    rows = pending.rows
    shared: List[Optional[torch.Tensor]] = [None] * pending.world_size
    for lo, hi in pending.runs():
        _, q, scale = pending.planes_of(lo, hi)
        out = mlp._forward_shared_experts(q, pre_quant_input=(q, scale))
        for p in range(lo, hi):
            shared[p] = out[(p - lo) * rows : (p - lo + 1) * rows]
    return shared


class CpMoeSymmTransport(ComputeTransport):
    """The CP rows of one V4.1 MoE invocation over symmetric memory, in place of
    MoeTransport's NCCL all-gather and all-reduce; same source rows and sum."""

    def __init__(
        self,
        *,
        layer,
        hidden_states: torch.Tensor,
        forward_batch,
        call,
        rows,
        comm: CpPrefillSymm,
        local_router: bool,
    ):
        mlp = layer.mlp
        self.rows = rows
        self.source_rows = hidden_states.shape[0]
        self.input_ids, self.input_ids_global = call.input_ids, call.input_ids_global
        # The shared expert runs here, on the shards as they land.
        self.do_shared_local = True
        self.return_moe_output = False
        self.sum_in_return = True
        self._comm = comm
        self._batch = forward_batch
        self._deferred: Optional[HummingDeferredMulSum] = None
        # (fp8 gathered rows, their humming scales) of an fp8 gather, else None.
        self._pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._shared: Optional[List[torch.Tensor]] = None
        self._shared_local: Optional[torch.Tensor] = None
        self._shared_is_tp1_local = cp_tp1_local_shared_active(mlp)
        top_k = mlp.config.num_experts_per_tok
        topk = self._route_local_rows(
            mlp=mlp, hidden_states=hidden_states, local_router=local_router
        )
        single_shot_max_rows = _h200_cp_moe_single_shot_max_rows()
        use_single_shot = (
            single_shot_max_rows > 0 and self.source_rows <= single_shot_max_rows
        )
        if self._shared_is_tp1_local:
            self._init_tp1_local_shared(
                comm=comm,
                mlp=mlp,
                hidden_states=hidden_states,
                topk=topk,
                top_k=top_k,
                use_single_shot=use_single_shot,
            )
            self._gathered_rows = _every_row_routed(forward_batch, self.input.shape[0])
            return
        fp8 = (
            _start_fp8_gather(comm, mlp, hidden_states, topk)
            if topk is not None and not _h200_cp_moe_prefer_bf16_gather_enabled()
            else None
        )
        if fp8 is not None:
            pending, scale_cols = fp8
            slim_on = _get_active_launch_slim() is not None
            if use_single_shot:
                if slim_on:
                    (q, q_shared, scale_shared), side = pending.finish_parts_and_side()
                else:
                    q, q_shared, scale_shared = pending.finish_parts()
                shared_full = mlp._forward_shared_experts(
                    q_shared, pre_quant_input=(q_shared, scale_shared)
                )
                self._shared = [
                    shared_full[p * self.source_rows : (p + 1) * self.source_rows]
                    for p in range(pending.world_size)
                ]
                if not slim_on:
                    side = pending.finish_side()
            else:
                self._shared = _shared_on_landed_planes(mlp, pending)
                if slim_on:
                    parts, side = pending.finish_parts_and_side()
                    q = parts[0]
                else:
                    q = pending.finish_parts()[0]
                    side = pending.finish_side()
            scale = side[:, 2 * top_k : 2 * top_k + scale_cols].contiguous()
            self._pre_quant = (q, scale.view(torch.float32))
            self.input = q
            self.topk_output = _unpack_topk(side, top_k)
        else:
            side = _pack_topk(*topk) if topk is not None else None
            if side is not None and not comm.fits_side(side, self.source_rows):
                side = None
            pending = comm.start_gather(hidden_states, side=side)
            if use_single_shot:
                # Single-shot S4H/S3 fast path: wait once for all peer shards,
                # run shared_experts once on all W*rows rows (5 kernels instead
                # of 27-30), and leave Humming to run _quant_tensor_kernel once
                # on its own workspace buffer (0 extra allocs/copies, 100% bitwise).
                gathered = pending.finish()
                shared_full = mlp._forward_shared_experts(gathered)
                self._shared = [
                    shared_full[p * self.source_rows : (p + 1) * self.source_rows]
                    for p in range(pending.world_size)
                ]
                self.input = gathered
                self.topk_output = (
                    _unpack_topk(pending.finish_side(), top_k)
                    if side is not None
                    else None
                )
            else:
                use_overlap_quant = (
                    _h200_cp_moe_overlap_quant_enabled()
                    and self.source_rows >= _h200_cp_moe_overlap_quant_min_rows()
                )
                if use_overlap_quant:
                    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
                        is_in_tc_piecewise_cuda_graph,
                    )

                    # Piecewise TC graph's MoE custom op drops pre_quant_input, which
                    # would feed raw FP8 hidden_states without scales.
                    if is_in_tc_piecewise_cuda_graph():
                        use_overlap_quant = False
                if use_overlap_quant:
                    self._shared, pre_quant = (
                        _shared_and_humming_quant_on_landed_shards(mlp, pending)
                    )
                    gathered = pending.finish()
                    self.topk_output = (
                        _unpack_topk(pending.finish_side(), top_k)
                        if side is not None
                        else None
                    )
                    if pre_quant is not None:
                        self._pre_quant = pre_quant
                        self.input = (
                            pre_quant[0] if self.topk_output is not None else gathered
                        )
                    else:
                        self.input = gathered
                else:
                    self._shared = shared_on_landed_shards(
                        mlp._forward_shared_experts, pending
                    )
                    self.input = pending.finish()
                    self.topk_output = (
                        _unpack_topk(pending.finish_side(), top_k)
                        if side is not None
                        else None
                    )
        self._gathered_rows = _every_row_routed(forward_batch, self.input.shape[0])

    def _init_tp1_local_shared(
        self,
        *,
        comm: CpPrefillSymm,
        mlp,
        hidden_states: torch.Tensor,
        topk: Optional[Tuple[torch.Tensor, torch.Tensor]],
        top_k: int,
        use_single_shot: bool,
    ) -> None:
        """TP1 local shared_experts + Copy-Engine PtoP gather overlap path.

        When local router hits and FP8 gather is enabled (default), gathers a
        single per-row FP8 activation copy (5,120 B/row payload = -50.0% vs BF16,
        plus compact int32 side packet) and runs TP1 ``shared_experts`` ONCE on
        CP-local rows while the copy engine pulls peer shards (0 SM contention).
        Falls back cleanly to BF16 gather + overlapped TP1 local shared_experts
        when local router misses or FP8 gather is OFF.

        All post-``start_gather`` work runs inside a unified
        ``try / except BaseException / finally`` state machine so any failure
        (including ``KeyboardInterrupt``) joins the copy stream without masking
        the primary exception, while normal-path ``finish`` failures propagate
        unmodified.
        """
        use_fp8_gather = _h200_cp_tp1_fp8_gather_enabled()
        tp1_fp8 = (
            _start_tp1_fp8_gather(comm, mlp, hidden_states, topk)
            if topk is not None and use_fp8_gather
            else None
        )
        if tp1_fp8 is not None:
            pending, scale_cols = tp1_fp8
            gather_finished = False
            primary_exc: Optional[BaseException] = None
            try:
                self._shared_local = mlp._forward_shared_experts(hidden_states)
                if _get_active_launch_slim() is not None:
                    parts, side = pending.finish_parts_and_side()
                    q = parts[0]
                    gather_finished = True
                else:
                    q = pending.finish_parts()[0]
                    gather_finished = True
                    side = pending.finish_side()
                scale = side[:, 2 * top_k : 2 * top_k + scale_cols].contiguous()
                self._pre_quant = (q, scale.view(torch.float32))
                self.input = q
                self.topk_output = _unpack_topk(side, top_k)
                return
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                if not gather_finished:
                    _finish_pending_gather_on_error(comm, pending, primary_exc)

        side = _pack_topk(*topk) if topk is not None else None
        if side is not None and not comm.fits_side(side, self.source_rows):
            side = None
        pending = comm.start_gather(hidden_states, side=side)
        gather_finished = False
        primary_exc = None
        try:
            self._shared_local = mlp._forward_shared_experts(hidden_states)
            if use_single_shot:
                self.input = pending.finish()
                gather_finished = True
                self.topk_output = (
                    _unpack_topk(pending.finish_side(), top_k)
                    if side is not None
                    else None
                )
                return

            use_overlap_quant = (
                _h200_cp_moe_overlap_quant_enabled()
                and self.source_rows >= _h200_cp_moe_overlap_quant_min_rows()
            )
            if use_overlap_quant:
                from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
                    is_in_tc_piecewise_cuda_graph,
                )

                if is_in_tc_piecewise_cuda_graph():
                    use_overlap_quant = False
            if use_overlap_quant:
                pre_quant = _humming_quant_on_landed_shards(mlp, pending)
                gathered = pending.finish()
                gather_finished = True
                self.topk_output = (
                    _unpack_topk(pending.finish_side(), top_k)
                    if side is not None
                    else None
                )
                if pre_quant is not None:
                    self._pre_quant = pre_quant
                    self.input = (
                        pre_quant[0] if self.topk_output is not None else gathered
                    )
                else:
                    self.input = gathered
            else:
                self.input = pending.finish()
                gather_finished = True
                self.topk_output = (
                    _unpack_topk(pending.finish_side(), top_k)
                    if side is not None
                    else None
                )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if not gather_finished:
                _finish_pending_gather_on_error(comm, pending, primary_exc)

    def _route_local_rows(
        self, *, mlp, hidden_states: torch.Tensor, local_router: bool
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        rows = hidden_states.shape[0]
        cp_size = get_parallel().attn_cp_size
        is_h200_local = (
            _h200_cp_local_router_enabled()
            and _cached_cuda_device_name() == _H200_DEVICE_NAME
        )
        row_table = (
            _h200_local_router_row_table() if is_h200_local else _LOCAL_ROUTER_ROWS
        )
        route_rows = row_table.get((rows, cp_size))
        allow_zero_pad = False
        if local_router and route_rows is None and is_h200_local:
            pad_buckets = _h200_cp_local_router_pad_buckets()
            pad_bucket = _select_h200_local_router_pad_bucket(
                rows, cp_size, pad_buckets
            )
            if pad_bucket is not None:
                route_rows = pad_bucket
                allow_zero_pad = pad_bucket != rows
                if allow_zero_pad:
                    _log_local_router_pad_once(rows, pad_bucket)
        if local_router and route_rows is None:
            _log_local_router_fallback_once(rows, cp_size, row_table)
        ids_ok = not _routes_by_token_id(mlp) or (
            self.input_ids_global is not None
            and self.input_ids_global.shape[0] == rows * cp_size
        )
        if not (
            local_router
            and route_rows is not None
            and rows > mlp.gate.tiny_router_gemm_max_tokens
            and ids_ok
        ):
            return None
        return _route_local_rows(
            mlp,
            hidden_states,
            self.input_ids_global,
            route_rows=route_rows,
            allow_zero_pad=allow_zero_pad,
        )

    def run_experts(self, mlp) -> torch.Tensor:
        """The routed experts' rows of the gathered input, scaled, not TP-summed
        and without the shared expert's output. An indexed humming run leaves its
        weighted sum to return_output (the returned rows are then unwritten)."""
        from sglang.srt.layers.moe.moe_runner.humming import (
            humming_deferred_mul_sum_context,
        )

        # The MoE's own deferral is for the shared add it skips here, so the
        # humming run sees this context, also through mlp().
        with humming_deferred_mul_sum_context() as deferred:
            if self.topk_output is not None:
                routed = mlp.experts(
                    self.input, self.topk_output, pre_quant_input=self._pre_quant
                )
            elif self._pre_quant is not None:
                # BF16 gathered input was already quantized shard-by-shard during
                # PtoP gather; route on BF16 self.input and hand pre-quantized FP8
                # directly to mlp.experts so Humming skips _quant_tensor_kernel.
                logits = mlp.gate(self.input)
                if mlp.gate.e_score_correction_bias_vl is not None:
                    topk_output = vision_topk(mlp, logits, self.input_ids_global)
                else:
                    kwargs = (
                        {"input_ids": self.input_ids_global}
                        if getattr(mlp, "is_hash", False)
                        else {}
                    )
                    topk_output = mlp.topk(self.input, logits, **kwargs)
                routed = mlp.experts(
                    self._pre_quant[0], topk_output, pre_quant_input=self._pre_quant
                )
            else:
                routed = mlp(
                    self.input,
                    self._batch,
                    input_ids=self.input_ids,
                    input_ids_global=self.input_ids_global,
                    skip_shared_experts=True,
                    leave_output_sum=True,
                ).routed
        if deferred.mul_sum_kwargs is not None:
            self._deferred = deferred
        return routed

    @contextmanager
    def scope(self):
        with (
            get_forward().scoped(mlp_reduce_scatter=True, defer_moe_finalize=False),
            self._gathered_rows,
        ):
            yield

    def prepare_output(self, routed: torch.Tensor) -> torch.Tensor:
        self.input = self._pre_quant = None
        return routed

    def return_output(self, routed: torch.Tensor) -> torch.Tensor:
        value = reduce_scatter_with_shared(
            self._comm,
            routed=routed,
            shared=self._shared,
            rows=self.source_rows,
            deferred=self._deferred,
            local_shared=self._shared_local,
        )
        self._shared = self._shared_local = self._deferred = None
        return value

    def release(self):
        self.input = self._shared = self._shared_local = self.topk_output = None
        self._deferred = self._pre_quant = None


def bind_cp_moe_symm_transport(
    layer, hidden_states: torch.Tensor, forward_batch, call, rows
) -> Optional[CpMoeSymmTransport]:
    """The symmetric-memory transport for this invocation, or None for
    MoeTransport. Every input of the decision is rank-uniform under CP."""
    parallel = get_parallel()
    if (
        TokenAxis.ATTN_CP not in rows.source.sharded
        or not get_moe_a2a_backend().is_none()
        or parallel.attn_dp_size != 1
        or parallel.attn_tp_size != 1
        or parallel.tp_size != parallel.attn_cp_size
        or hidden_states.dim() != 2
        or hidden_states.shape[0] < _moe_symm_min_rows()
        or _FORCE_MOE_ROW_TRANSPORT
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    comm = get_cp_prefill_symm(
        parallel.attn_cp_group,
        user="moe",
        width=hidden_states.shape[1],
        with_reduce=True,
        side_cols=2 * layer.mlp.config.num_experts_per_tok + _MAX_SCALE_COLS,
        gather_cols=_tp1_or_fp8_gather_cols(layer.mlp, hidden_states.shape[1]),
    )
    if comm is None or not comm.fits(hidden_states):
        return None
    return CpMoeSymmTransport(
        layer=layer,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        call=call,
        rows=rows,
        comm=comm,
        local_router=layer.cp_local_router,
    )


# ---------------------------------------------------------------------------
# Owner-scattered lookups
# ---------------------------------------------------------------------------


def cp_shard_input_embeds(
    embed, input_ids: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """This CP rank's interleaved rows of the vocab-parallel embedding of the
    chunk, each written by its id's vocab-shard owner: the rows the full-chunk
    all-reduce and shard would give. None: take that path."""
    if not isinstance(embed, VocabParallelEmbedding):
        return None
    metadata = forward_batch.attn_cp_metadata
    parallel = get_parallel()
    cp, num_tokens = parallel.attn_cp_size, input_ids.shape[0]
    shard = embed.shard_indices
    if (
        not isinstance(get_cp_strategy(), InterleaveCPStrategy)
        or not cp_group_is_tp_group()
        or embed.tp_size != cp
        or embed.weight.dtype != torch.bfloat16
        or not embed.weight.is_contiguous()
        or shard.added_vocab_end_index != shard.added_vocab_start_index
        or num_tokens % cp != 0
        or int(metadata.total_seq_lens) != num_tokens
        or metadata.per_rank_logical_token not in (None, metadata.per_rank_actual_token)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    comm = get_cp_owner_scatter(
        parallel.attn_cp_group, user="embed", width=embed.embedding_dim
    )
    rows = num_tokens // cp
    if comm is None or rows > comm.max_rows:
        return None
    embed_owner_scatter(
        input_ids,
        embed.weight,
        comm.dst_table,
        shard.org_vocab_start_index,
        shard.org_vocab_end_index,
    )
    return comm.finish(rows)
