"""Header overlay for humming's JIT GEMM kernels on the DeepSeek-V4.1 SM90 path.

humming JIT-compiles its kernels from the CUDA headers in ``humming/include``. The directory
``humming_overlay_headers/<name>`` holds modified copies of a few of those headers for one
humming-kernels release; installing an overlay puts it in front of humming's include path, so
``#include <humming/...>`` resolves to the copy when one exists, and adds the overlay's content
hash to humming's JIT cache key, so overlay and stock kernels never share a cache entry.

Every overlay keeps the GEMM math: outputs are bitwise identical to stock 0.1.12.
  * v0_1_12_bm32 (every role but prefill):
    - datatype/dequant_fused.cuh: MXFP4 -> FP8 fused-e8m0 dequant with fewer ALU-pipe
      instructions (single selector mask, raw prmt, IDP4A scale extraction; as in 0.1.15).
    - kernel/humming.cuh: for block_m <= 32, main loop with compile-time stage ids and the
      next-stage wait one warp iteration later (as in 0.1.15).
    - mma/wgmma.cuh + kernel/humming.cuh: an indexed-MoE m-block of block_m 16 / 32 issues the
      narrowest of m64n8 / n16 / n24 / n32 k32 covering its valid rows, so 17..32-row experts
      take one m-block (one weight pass) without padding the tensor work.
  * v0_1_12_ntail (prefill) is bm32 plus:
    - the same per-block narrow wgmma for block_m 48 / 64 tiles with one warpgroup along M and
      one wgmma per k32 slab (warp N 16): a prefill expert's last m-block issues m64n{8g} for
      its g valid 8-row groups (about a tenth of the routed prefill MoE tensor work is padding);
    - K-tail skip: when K is padded past the last k32 slab (TP8 w2: K 288 -> 320), that
      all-padding slab's wgmma is not issued (its activations are zero-filled, its weights zero).
    It reads the bm32 overlay's tile tables after its own (TABLE_ALIASES).
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

OVERLAY_ROOT = os.path.join(os.path.dirname(__file__), "humming_overlay_headers")
# humming-kernels version -> overlay directory per role (copies of that release's headers).
OVERLAY_DIRS = {"0.1.12": {"prefill": "v0_1_12_ntail", "default": "v0_1_12_bm32"}}
# Opt-in H200 prefill overlay (SGLANG_OPT_H200_HUMMING_H06_TIER1=1): v0_1_12_ntail
# plus WGMMA/transform_b overlap strictly for BlockShape::M >= 128 and H200 Tier-1
# cliff/BM128 prefill tables (decode bm32 & draft untouched).
H200_H06_TIER1_OVERLAY_DIRS = {"0.1.12": "v0_1_12_h200_bm128"}
# Overlays whose kernels differ from another overlay's only in speed read that overlay's tile
# tables after their own (walked as a chain; the tail is the base overlay for role variants).
TABLE_ALIASES = {
    "v0_1_12_ntail": "v0_1_12_bm32",
    "v0_1_12_h200_bm128": "v0_1_12_ntail",
}

_installed: Optional[str] = None
_install_attempted = False


def _h200_humming_h06_tier1_enabled() -> bool:
    """Opt-in switch for H200 prefill MoE H06 Tier-1 surgical overlay & tables.

    Defaults to off ("0") for 100% B9 parity; set
    ``SGLANG_OPT_H200_HUMMING_H06_TIER1=1`` on H200 prefill to enable.
    """
    return os.getenv("SGLANG_OPT_H200_HUMMING_H06_TIER1", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _is_h200_device(device_name: Optional[str] = None) -> bool:
    if device_name is not None:
        return device_name == "NVIDIA H200"
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name() == "NVIDIA H200"
    except Exception:
        pass
    return False


def installed_overlay() -> Optional[str]:
    """The installed overlay's directory name under OVERLAY_ROOT, None for stock headers."""
    return _installed


def installed_overlay_tables() -> tuple[str, ...]:
    """Overlay names in the tile-table file names for the installed overlay, its own first."""
    if _installed is None:
        return ()
    out: list[str] = []
    cur: Optional[str] = _installed
    while cur is not None and cur not in out:
        out.append(cur)
        cur = TABLE_ALIASES.get(cur)
    return tuple(out)


def overlay_dir_for(
    humming_version: str, role: str, *, device_name: Optional[str] = None
) -> Optional[str]:
    if (
        role == "prefill"
        and humming_version in H200_H06_TIER1_OVERLAY_DIRS
        and _h200_humming_h06_tier1_enabled()
        and _is_h200_device(device_name)
    ):
        return os.path.join(OVERLAY_ROOT, H200_H06_TIER1_OVERLAY_DIRS[humming_version])
    dirs = OVERLAY_DIRS.get(humming_version)
    if dirs is None:
        return None
    return os.path.join(OVERLAY_ROOT, dirs.get(role, dirs["default"]))


def overlay_digest(path: str) -> str:
    md5 = hashlib.md5()
    for filename in sorted(
        glob.glob(os.path.join(path, "**", "*.cuh"), recursive=True)
    ):
        md5.update(os.path.relpath(filename, path).encode())
        with open(filename, "rb") as f:
            md5.update(f.read())
    return md5.hexdigest()


def install_include_overlay(compiler_cls, path: str) -> None:
    """Prepend ``path`` to ``compiler_cls``'s include dirs and key its JIT cache on the overlay."""
    digest = overlay_digest(path)
    base_include_dirs = compiler_cls.include_dirs
    base_header_stamp = compiler_cls.cuh_last_update_time
    compiler_cls.include_dirs = staticmethod(lambda: [path, *base_include_dirs()])
    compiler_cls.cuh_last_update_time = staticmethod(
        lambda: f"{base_header_stamp()}$$sglang-overlay:{digest}"
    )


def install_sm90_overlay(*, role: str) -> None:
    """Install the role's overlay once per process.

    Must run before the first humming kernel of the process is built (the MoE weight
    preparation calls it first); kernels built earlier keep the stock headers."""
    global _installed, _install_attempted
    if _install_attempted:
        return
    _install_attempted = True

    import humming
    from humming.jit.compiler import Compiler

    path = overlay_dir_for(humming.__version__, role)
    if path is None:
        logger.warning(
            f"No humming SM90 header overlay for humming-kernels {humming.__version__} "
            f"(have {sorted(OVERLAY_DIRS)}); stock headers and heuristic tiles"
        )
        return
    install_include_overlay(Compiler, path)
    _installed = os.path.basename(path)
    logger.info(f"humming header overlay installed: {path}")
