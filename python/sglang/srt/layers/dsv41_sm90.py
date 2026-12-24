"""DeepSeek-V4.1 SM90 optimizations: one switch and the subsystems it turns on.

``SGLANG_OPT_DSV41_SM90`` turns on the H20-tuned DeepSeek-V4.1 paths. While it is
off, or for another model or another architecture, the set is empty and every
caller keeps the upstream path. ``SGLANG_OPT_DSV41_SM90_DISABLE`` drops subsystems
by name (triage, ablations); ``SGLANG_OPT_DSV41_SM90_LOSSY`` opts into the paths
whose outputs are not bitwise to the ones they replace. Callers ask
``dsv41_sm90_on(<subsystem>)`` once at construction and keep the answer.
"""

import logging

import msgspec

from sglang.srt.environ import envs
from sglang.srt.layers.launch_slim import configure_launch_slim
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_flags,
    publish_role,
)
from sglang.srt.utils.common import is_sm90_supported

logger = logging.getLogger(__name__)

# One name per ported subsystem, as the DISABLE list spells them.
SUBSYSTEMS = (
    "startup",
    "moe",
    "fp8_gemm",
    "indexer",
    "cp",
    "mhc",
    "attn_proj",
    "prefill_graph",
    "mix_decode",
    "decode",
    "lm_head",
    "runtime",
    "pd",
    "epd",
)

# Not bitwise to the path they replace; on only when the LOSSY list names them.
LOSSY_OPTIONS = ("fp8_lm_head_target",)

ROLES = ("mix", "prefill", "decode", "encoder")

_MODEL_TYPE = "deepseek_v41"


class Dsv41Sm90Selection(msgspec.Struct, frozen=True):
    subsystems: frozenset[str] = frozenset()
    lossy: frozenset[str] = frozenset()
    role: str = ""
    # Why the set is empty although the switch is on; "" otherwise.
    off_reason: str = ""


def _parse_names(*, names, allowed, env_name: str) -> frozenset[str]:
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ValueError(
            f"{env_name}: unknown name(s) {unknown}; expected a subset of {list(allowed)}"
        )
    return frozenset(names)


def _role(*, disaggregation_mode: str, encoder_only: bool) -> str:
    if encoder_only:
        return "encoder"
    if disaggregation_mode in ("prefill", "decode"):
        return disaggregation_mode
    return "mix"


def resolve_dsv41_sm90(
    *,
    enabled: bool,
    model_type: str,
    sm90: bool,
    disable: tuple,
    lossy: tuple,
    disaggregation_mode: str,
    encoder_only: bool,
) -> Dsv41Sm90Selection:
    if not enabled:
        return Dsv41Sm90Selection()
    disabled = _parse_names(
        names=disable, allowed=SUBSYSTEMS, env_name="SGLANG_OPT_DSV41_SM90_DISABLE"
    )
    lossy_on = _parse_names(
        names=lossy, allowed=LOSSY_OPTIONS, env_name="SGLANG_OPT_DSV41_SM90_LOSSY"
    )
    if model_type != _MODEL_TYPE:
        return Dsv41Sm90Selection(off_reason=f"model_type {model_type!r}")
    if not sm90:
        return Dsv41Sm90Selection(off_reason="not an SM90 device")
    return Dsv41Sm90Selection(
        subsystems=frozenset(SUBSYSTEMS) - disabled,
        lossy=lossy_on,
        role=_role(disaggregation_mode=disaggregation_mode, encoder_only=encoder_only),
    )


def resolve_dsv41_sm90_from_env(
    *, model_config, disaggregation_mode: str, encoder_only: bool
) -> Dsv41Sm90Selection:
    """The selection the switch envs give this model and device. Server-arg
    resolution asks it before any worker has materialized the flags."""
    from sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer_fp8_lut import (
        D1_INDEXER_CAND_LUT_ENV,
        D1_INDEXER_FP8_LUT_ENV,
        D1_INDEXER_GROUPED_0SPILL_ENV,
        parse_d1_indexer_cand_lut_mode,
        parse_d1_indexer_fp8_lut_mode,
        parse_d1_indexer_grouped_0spill,
    )
    import os

    # Validate Wave 9 & Wave 12 D1 indexer switches eagerly (fail-fast on typos,
    # reading raw env strings so EnvBool cannot silently coerce invalid tokens).
    parse_d1_indexer_fp8_lut_mode(os.environ.get(D1_INDEXER_FP8_LUT_ENV))
    parse_d1_indexer_cand_lut_mode(os.environ.get(D1_INDEXER_CAND_LUT_ENV))
    parse_d1_indexer_grouped_0spill(os.environ.get(D1_INDEXER_GROUPED_0SPILL_ENV))
    enabled = envs.SGLANG_OPT_DSV41_SM90.get()
    if not enabled:
        return Dsv41Sm90Selection()
    return resolve_dsv41_sm90(
        enabled=enabled,
        model_type=model_config.hf_config.model_type,
        sm90=is_sm90_supported(),
        disable=envs.SGLANG_OPT_DSV41_SM90_DISABLE.get(),
        lossy=envs.SGLANG_OPT_DSV41_SM90_LOSSY.get(),
        disaggregation_mode=disaggregation_mode,
        encoder_only=encoder_only,
    )


def _should_prewarm_d1_indexer_lut() -> bool:
    """Return True iff this process is an active CUDA scheduler bound to its GPU.

    Non-GPU control-plane processes (``launch_server`` / ``Engine`` parent,
    ``data_parallel_controller``, multi-tokenizer HTTP workers, ``detokenizer``,
    ``encoder``) call ``initialize_dsv41_sm90()`` to materialize CPU flags
    without owning a GPU.  Even when ``torch.cuda.is_initialized()`` is already
    ``True``, allocating the 2 KiB LUT on default ``cuda:0`` in those processes
    creates a ~534 MiB CUDA primary context per process on GPU 0 (~5.22 GiB
    across 10 processes on 8-GPU TP8/DP8 decode).

    Fail closed unless:
      1. ``publish_role() == "scheduler"`` (short-circuits before reading
         ``get_device()`` to respect strict role-namespace policies).
      2. ``get_device().device == "cuda"`` with a concrete non-negative int
         ``gpu_id`` (excludes ``ranks=None``, bools, and non-CUDA backends).
      3. ``torch.cuda.is_initialized()`` is True and
         ``torch.cuda.current_device() == gpu_id`` (guarantees
         ``bootstrap.init_parallel_runtime()`` already called ``set_device`` so
         ranks 1..7 cannot accidentally allocate on ``cuda:0``).
    """
    if publish_role() != "scheduler":
        return False
    dev_cfg = get_device()
    if getattr(dev_cfg, "device", None) != "cuda":
        return False
    gpu_id = getattr(dev_cfg, "gpu_id", None)
    if isinstance(gpu_id, bool) or not isinstance(gpu_id, int) or gpu_id < 0:
        return False
    try:
        import torch
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    is_init = getattr(cuda, "is_initialized", None)
    if not callable(is_init) or not is_init():
        return False
    cur_dev_fn = getattr(cuda, "current_device", None)
    if not callable(cur_dev_fn):
        return False
    try:
        cur_dev = cur_dev_fn()
    except (RuntimeError, TypeError, ValueError):
        return False
    if isinstance(cur_dev, bool) or not isinstance(cur_dev, int):
        return False
    return cur_dev == gpu_id


def initialize_dsv41_sm90(*, model_config) -> None:
    """Materialize ``flags.dsv41_sm90``; runs once per worker at layer-runtime init."""
    from sglang.kernels.ops.attention.dsv4.sm90_fp4_indexer_fp8_lut import (
        D1_INDEXER_CAND_LUT_ENV,
        D1_INDEXER_FP8_LUT_ENV,
        D1_INDEXER_GROUPED_0SPILL_ENV,
        parse_d1_indexer_cand_lut_mode,
        parse_d1_indexer_fp8_lut_mode,
        parse_d1_indexer_grouped_0spill,
        prewarm_fp4_to_fp8_pos_lut,
    )
    import os

    lut_mode = parse_d1_indexer_fp8_lut_mode(os.environ.get(D1_INDEXER_FP8_LUT_ENV))
    cand_lut_mode = parse_d1_indexer_cand_lut_mode(
        os.environ.get(D1_INDEXER_CAND_LUT_ENV)
    )
    grouped_0spill = parse_d1_indexer_grouped_0spill(
        os.environ.get(D1_INDEXER_GROUPED_0SPILL_ENV)
    )
    disagg = get_disagg()
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disagg.disaggregation_mode,
        encoder_only=disagg.encoder_only,
    )
    flags = get_flags().dsv41_sm90
    flags.subsystems = selection.subsystems
    flags.lossy = selection.lossy
    flags.role = selection.role
    slim_snap = configure_launch_slim(
        model_type=model_config.hf_config.model_type,
        role=selection.role,
        sm90_active=bool(selection.subsystems),
    )
    if slim_snap is not None:
        logger.info(
            "[W17-LAUNCH-SLIM] Enabled for H200 prefill worker "
            "(gen=%d, role=%s, device=%s).",
            slim_snap.generation,
            selection.role,
            slim_snap.device_name,
        )
    if selection.off_reason:
        logger.warning(
            "SGLANG_OPT_DSV41_SM90 is set but stays off: %s", selection.off_reason
        )
    elif selection.subsystems:
        logger.info(
            "DeepSeek-V4.1 SM90 optimizations on: role=%s, disabled=%s, lossy=%s",
            selection.role,
            sorted(set(SUBSYSTEMS) - selection.subsystems),
            sorted(selection.lossy),
        )
    can_prewarm_lut: bool | None = None

    def _maybe_prewarm_lut() -> bool:
        nonlocal can_prewarm_lut
        if can_prewarm_lut is None:
            can_prewarm_lut = _should_prewarm_d1_indexer_lut()
        if not can_prewarm_lut:
            return False
        return prewarm_fp4_to_fp8_pos_lut() is not None

    if lut_mode != "off":
        if "indexer" in selection.subsystems and is_sm90_supported():
            prewarmed = _maybe_prewarm_lut()
            mode_desc = (
                "dbuf1 32 KiB SMEM maxnreg=128 approximate K=128 chained FP8 WGMMA"
                if lut_mode == "k128"
                else "dbuf2 40 KiB SMEM maxnreg=168 exact 4x K=32 FP32 WGMMA"
            )
            logger.info(
                "%s=%s enabled for SM90 grouped decode indexer (%s; "
                "grouped_0spill=%s; cand_lut=%s; lut_prewarmed=%s).",
                D1_INDEXER_FP8_LUT_ENV,
                lut_mode,
                mode_desc,
                grouped_0spill,
                cand_lut_mode,
                prewarmed,
            )
        else:
            logger.warning(
                "%s=%s is set but inactive for serving (requires SM90 with "
                "dsv41_sm90 'indexer' subsystem enabled).",
                D1_INDEXER_FP8_LUT_ENV,
                lut_mode,
            )
    if cand_lut_mode != "off" or grouped_0spill:
        if (
            "indexer" in selection.subsystems
            and selection.role == "decode"
            and is_sm90_supported()
        ):
            prewarmed = _maybe_prewarm_lut()
            if grouped_0spill and lut_mode != "k128":
                logger.warning(
                    "%s=1 requires %s=k128 (current: %s); grouped 0-spill stays inactive.",
                    D1_INDEXER_GROUPED_0SPILL_ENV,
                    D1_INDEXER_FP8_LUT_ENV,
                    lut_mode,
                )
            logger.info(
                "Wave 12 H200 D1 FP32 indexer opt-in configured: %s=%s, %s=%s "
                "(requires H200 132-SM non-NVL, decode non-CP, non-deterministic; "
                "lut_prewarmed=%s).",
                D1_INDEXER_CAND_LUT_ENV,
                cand_lut_mode,
                D1_INDEXER_GROUPED_0SPILL_ENV,
                grouped_0spill,
                prewarmed,
            )
        else:
            logger.warning(
                "Wave 12 H200 D1 indexer switches (%s=%s, %s=%s) are set but "
                "inactive (requires SM90 decode role with dsv41_sm90 'indexer' "
                "subsystem enabled; current role=%r).",
                D1_INDEXER_CAND_LUT_ENV,
                cand_lut_mode,
                D1_INDEXER_GROUPED_0SPILL_ENV,
                grouped_0spill,
                selection.role,
            )


def dsv41_sm90_on(subsystem: str) -> bool:
    assert subsystem in SUBSYSTEMS, subsystem
    return subsystem in get_flags().dsv41_sm90.subsystems


def dsv41_sm90_lossy(option: str) -> bool:
    assert option in LOSSY_OPTIONS, option
    return option in get_flags().dsv41_sm90.lossy


def dsv41_sm90_role() -> str:
    return get_flags().dsv41_sm90.role
