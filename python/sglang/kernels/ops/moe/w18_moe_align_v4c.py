"""Opt-in Wave 18 H200 SM90 P-side V4C Stateless 3-Kernel MoE Token Alignment.

Batch 18c H200 silicon-verified (``v4c_3kern_reread``):
  - 0 B stack / 0 B spill across 12/12 compiled kernels (``__launch_bounds__(1024, 1)``
    on ``w18_scan_experts_kernel``).
  - 12/12 oracle PASS, 3/3 Humming E2E bitwise 0.0 diff PASS, mutated CUDA Graph +
    100x determinism PASS.
  - Track P cold-L2 gains (20 HEAD layers):
      * P-48K dual 128/64: 75.024 -> 42.120 us (-43.86%, +0.6512 ms cons / +0.6581 ms med;
        S4 +1.95 ms, S5 +14.33 ms).
      * P-32K dual 128/64: 62.664 -> 37.768 us (-39.73%, +0.4931 ms cons / +0.4979 ms med).
      * P-8K dual 160/64:  38.736 -> 29.128 us (-24.80%, +0.1824 ms cons / +0.1922 ms med).
      * P-4K single 64:    30.832 -> 20.064 us (-34.92%, +0.1834 ms cons / +0.2147 ms med).
  - Track D (D1 Decode) regressed on BS<=40 (-0.08..-0.22 ms) -> STRICTLY P-ONLY!

Design invariants:
  1. Single opt-in master switch ``SGLANG_H200_W18_P_MOE_ALIGN_V4C`` (default OFF ->
     100% stock path, zero W18 dispatch calls, zero W18 JIT compile, zero workspace).
  2. Strict fail-fast boolean parsing (accepts ONLY 0/1/true/false/yes/no/on/off)
     performed ONLY inside startup TP-group consensus AFTER raw-env ``all_gather_object``
     (zero collective hang on single-rank typo; zero uncoordinated pre-startup
     bypass; never freezes a configured multi-rank job as a singleton before
     ``torch.distributed`` is initialized).
  3. Strictly scoped to exact startup-verified & fully-warmed NVIDIA H200 (132-SM,
     non-NVL, sm_90) device index(es) on Prefill (``dsv41_sm90_role() == "prefill"``)
     with ``M >= 4096``, ``1 <= num_experts <= 1023``, ``1 <= top_k <= 64``,
     contiguous ``int32``/``int64`` ``topk_ids``, and valid ``block_size``. Any
     out-of-contract role/device/dtype/shape falls back cleanly to stock alignment.
  4. Zero partial warmup publication: ``_WARMED_DEVICES`` and ``_AUTHORIZED_DEVICES``
     are published ONLY AFTER all 4 JIT wrappers (``int32/int64 x dual/single``)
     and ``torch.cuda.synchronize(device)`` succeed cleanly outside capture.
  5. Cross-device capture & thread-safe workspace lifecycle:
       - All capture checks, allocations, and launches execute under the tensor's
         target CUDA device scope (preventing cross-device capture from binding to
         an eager scratch buffer).
       - Capturing: transient ``torch.empty`` from PyTorch's CUDA Graph memory pool
         (0 lock, 0 ``cudaMalloc`` on replay, 0 eager cache retention).
       - Eager: atomically bounded per-``(dev_idx, stream_ptr)`` persistent ``uint8``
         cache (max 8 streams/device under ``_EAGER_WS_LOCK``, release-before-grow,
         excess threads return transient buffers cleanly).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from typing import Any, Iterator, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
    is_h200_132sm_sm90_device,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

H200_W18_P_MOE_ALIGN_V4C_ENV = "SGLANG_H200_W18_P_MOE_ALIGN_V4C"

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

# Silicon-verified P-side winning regime and kernel safety bounds (must stay in
# lockstep with w18_moe_align_v4c.cuh).
W18_P_MIN_TOKENS = 4096
W18_P_MIN_EXPERTS = 1
W18_P_MAX_EXPERTS = 1023  # num_buckets = num_experts + 1 <= 1024
W18_P_MIN_TOPK = 1
W18_P_MAX_TOPK = 64
W18_P_MIN_BLOCK_SIZE = 1
W18_P_MAX_BLOCK_SIZE = 4096
W18_P_MAX_PADDED_LIMIT = 0x7FFFFFF0

_HIST_WARPS = 8
_MAX_HIST_CTAS = 64
_MIN_ELEMS_PER_HIST_CTA = 1024
_ALIGN_BUCKETS = 16
_MAX_UINT16_CHUNK = 65535
_REGION_ALIGN_BYTES = 128
_MAX_CACHED_STREAMS_PER_DEV = 8

_CUDA_WRAPPERS = (
    ("align_dual_i32", "W18MoeAlignV4cDualKernel<int32_t>::run"),
    ("align_dual_i64", "W18MoeAlignV4cDualKernel<int64_t>::run"),
    ("align_single_i32", "W18MoeAlignV4cSingleKernel<int32_t>::run"),
    ("align_single_i64", "W18MoeAlignV4cSingleKernel<int64_t>::run"),
)

_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_EAGER_WS_LOCK = threading.Lock()
_EAGER_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}
_LOGGED_ACTIVATION: bool = False


def parse_w18_p_moe_align_v4c_env(env_name: str, raw: Optional[str]) -> bool:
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


def get_w18_p_moe_align_v4c_dual_hooks() -> tuple[Any, Any]:
    """Return ``(can_use_dual, run_dual)`` hooks for ``moe_align`` dispatch."""
    return (can_use_w18_p_moe_align_v4c_dual, align_block_size_dual_w18_p_v4c)


def get_w18_p_moe_align_v4c_hooks() -> tuple[Any, Any, Any, Any]:
    """Return ``(can_use_dual, run_dual, can_use_single, run_single)`` hooks for Humming."""
    return (
        can_use_w18_p_moe_align_v4c_dual,
        align_block_size_dual_w18_p_v4c,
        can_use_w18_p_moe_align_v4c_single,
        align_block_size_single_w18_p_v4c,
    )


def _publish_w18_hooks(active: bool) -> None:
    """Atomically install or clear hot-path dispatch hooks in ``moe_align`` and ``humming``."""
    dual_hooks = get_w18_p_moe_align_v4c_dual_hooks() if active else None
    humming_hooks = get_w18_p_moe_align_v4c_hooks() if active else None

    ma_mod = sys.modules.get("sglang.kernels.ops.moe.moe_align")
    if ma_mod is not None:
        setter = getattr(ma_mod, "_set_w18_v4c_dual_hooks", None)
        if callable(setter):
            setter(dual_hooks)

    hum_mod = sys.modules.get("sglang.srt.layers.moe.moe_runner.humming")
    if hum_mod is not None:
        setter = getattr(hum_mod, "_set_w18_p_moe_align_v4c_hooks", None)
        if callable(setter):
            setter(humming_hooks)


def reset_w18_p_moe_align_v4c_state() -> None:
    """Reset frozen startup consensus, device auth/warm sets, caches, hooks, and logs."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _LOGGED_ACTIVATION
    _publish_w18_hooks(False)
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    with _EAGER_WS_LOCK:
        _EAGER_WORKSPACES.clear()
    _LOGGED_ACTIVATION = False


def get_frozen_w18_p_moe_align_v4c_enabled() -> Optional[bool]:
    return _FROZEN_ENABLED


def get_authorized_w18_p_moe_align_v4c_devices() -> frozenset[int]:
    return frozenset(_AUTHORIZED_DEVICES)


def w18_p_moe_align_v4c_enabled() -> bool:
    """True iff startup TP-group consensus froze W18 P MoE Align V4C as enabled.

    Never parses ``os.environ`` locally prior to startup consensus (preventing
    pre-startup rank-local typo divergence or uncoordinated activation).
    """
    return _FROZEN_ENABLED is True


def _align_up(value: int, align: int) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def w18_v4c_compute_num_hist_ctas(numel: int) -> int:
    """Exact mirror of C++ ``w18_moe_align_v4c::compute_num_hist_ctas``."""
    if numel < 0 or numel > W18_P_MAX_PADDED_LIMIT:
        raise ValueError(f"Invalid numel={numel} for W18 V4C align")
    if numel == 0:
        return 0
    ctas = (numel - 1) // _MIN_ELEMS_PER_HIST_CTA + 1
    ctas = max(1, min(_MAX_HIST_CTAS, ctas))
    min_ctas_u16 = (numel - 1) // _MAX_UINT16_CHUNK + 1
    if ctas < min_ctas_u16:
        ctas = min_ctas_u16
    return ctas


def w18_v4c_max_padded_and_blocks(
    numel: int, num_buckets: int, block_size: int
) -> tuple[int, int]:
    """Output tensor lengths matching stock ``moe_align_block_size`` / ``MOE02_v3``."""
    if numel < 0 or num_buckets < 1 or num_buckets > W18_P_MAX_EXPERTS + 1 or block_size <= 0:
        raise ValueError(
            f"Invalid alignment dims: numel={numel}, num_buckets={num_buckets}, block_size={block_size}"
        )
    if numel == 0:
        return 0, 0
    if numel < num_buckets:
        max_padded = numel * block_size
    else:
        max_padded = numel + num_buckets * (block_size - 1)
    max_padded = ((max_padded + 3) // 4) * 4
    max_blocks = (max_padded + block_size - 1) // block_size
    return max_padded, max_blocks


def w18_v4c_workspace_bytes(numel: int, num_buckets: int, *, dual: bool) -> int:
    """Exact packed uint8 workspace byte size matching ``W18V4cWorkspaceLayout::compute``."""
    if numel < 0 or numel > W18_P_MAX_PADDED_LIMIT:
        raise ValueError(f"Invalid numel={numel} for W18 V4C workspace")
    if num_buckets < 1 or num_buckets > W18_P_MAX_EXPERTS + 1:
        raise ValueError(f"Invalid num_buckets={num_buckets} for W18 V4C workspace")
    if numel == 0:
        return 0
    b_pad = _align_up(num_buckets, _ALIGN_BUCKETS)
    num_hist_ctas = w18_v4c_compute_num_hist_ctas(numel)
    partial_elems = num_hist_ctas * b_pad

    cur = _align_up(partial_elems * 4, _REGION_ALIGN_BYTES)  # partial_hist (int32)
    cur = _align_up(cur + partial_elems * _HIST_WARPS * 2, _REGION_ALIGN_BYTES)  # warp_off (u16)
    cur = _align_up(cur + b_pad * 4, _REGION_ALIGN_BYTES)  # bucket_counts (int32)
    cs_bytes = (num_buckets + 1) * 4
    cur = _align_up(cur + cs_bytes, _REGION_ALIGN_BYTES)  # cumsum_1 (int32)
    if dual:
        cur = _align_up(cur + cs_bytes, _REGION_ALIGN_BYTES)  # cumsum_2 (int32)
    return cur


def _device_index_of(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


@contextlib.contextmanager
def _scoped_cuda_device(dev_idx: int) -> Iterator[None]:
    """Ensure host thread's active CUDA device equals ``dev_idx`` (zero cost when matched)."""
    cur = int(torch.cuda.current_device())
    if cur == dev_idx:
        yield
        return
    with torch.cuda.device(dev_idx):
        yield


def _is_stream_capturing_on_device(device: torch.device) -> bool:
    """Query CUDA graph capture state on ``device``'s actual current stream."""
    dev_idx = _device_index_of(device)
    with _scoped_cuda_device(dev_idx):
        return bool(torch.cuda.is_current_stream_capturing())


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_comp = getattr(compiler, "is_compiling", None)
    if callable(is_comp):
        return bool(is_comp())
    return False


def _can_use_w18_p_moe_align_v4c_common(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size_1: int,
    block_size_2: Optional[int],
) -> bool:
    if _FROZEN_ENABLED is not True:
        return False
    if _FROZEN_ROLE != "prefill":
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if isinstance(topk_ids, FakeTensor) or _is_torch_compiling():
        return False
    if (
        not isinstance(topk_ids, torch.Tensor)
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_ids.ndim != 2
    ):
        return False

    dev = topk_ids.device
    dev_idx = _device_index_of(dev)
    # Require the EXACT device index to have passed startup H200 verification AND
    # complete 4-wrapper warmup + synchronize. Never authorize other devices implicitly.
    if dev_idx not in _AUTHORIZED_DEVICES or dev_idx not in _WARMED_DEVICES:
        return False

    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or isinstance(block_size_1, bool)
        or not isinstance(block_size_1, int)
        or (
            block_size_2 is not None
            and (isinstance(block_size_2, bool) or not isinstance(block_size_2, int))
        )
    ):
        return False
    num_experts = int(num_experts)
    block_size_1 = int(block_size_1)
    if block_size_2 is not None:
        block_size_2 = int(block_size_2)
    num_tokens = int(topk_ids.shape[0])
    top_k = int(topk_ids.shape[1])
    if (
        num_tokens < W18_P_MIN_TOKENS
        or top_k < W18_P_MIN_TOPK
        or top_k > W18_P_MAX_TOPK
        or num_experts < W18_P_MIN_EXPERTS
        or num_experts > W18_P_MAX_EXPERTS
        or block_size_1 < W18_P_MIN_BLOCK_SIZE
        or block_size_1 > W18_P_MAX_BLOCK_SIZE
    ):
        return False
    if block_size_2 is not None and (
        block_size_2 < W18_P_MIN_BLOCK_SIZE or block_size_2 > W18_P_MAX_BLOCK_SIZE
    ):
        return False

    numel = num_tokens * top_k
    if numel <= 0 or numel > W18_P_MAX_PADDED_LIMIT:
        return False

    num_buckets = num_experts + 1
    max_p1, max_b1 = w18_v4c_max_padded_and_blocks(numel, num_buckets, block_size_1)
    if max_p1 > W18_P_MAX_PADDED_LIMIT or max_b1 > W18_P_MAX_PADDED_LIMIT:
        return False
    if block_size_2 is not None:
        max_p2, max_b2 = w18_v4c_max_padded_and_blocks(numel, num_buckets, block_size_2)
        if max_p2 > W18_P_MAX_PADDED_LIMIT or max_b2 > W18_P_MAX_PADDED_LIMIT:
            return False

    return True


def can_use_w18_p_moe_align_v4c_dual(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size_1: int,
    block_size_2: int,
) -> bool:
    """True iff Wave 18 P-only V4C dual-block align is eligible for this call."""
    return _can_use_w18_p_moe_align_v4c_common(
        topk_ids, num_experts, block_size_1, block_size_2
    )


def can_use_w18_p_moe_align_v4c_single(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
) -> bool:
    """True iff Wave 18 P-only V4C single-block align is eligible for this call."""
    return _can_use_w18_p_moe_align_v4c_common(
        topk_ids, num_experts, block_size, None
    )


@cache_once
def _load_w18_p_moe_align_v4c_module():
    """Compile/load the single SHA-256 cached sm_90a CUDA module via ``load_jit``."""
    return load_jit(
        "w18_p_moe_align_v4c",
        cuda_files=["moe/w18_moe_align_v4c.cuh"],
        cuda_wrappers=list(_CUDA_WRAPPERS),
    )


def _get_v4c_workspace(device: torch.device, ws_bytes: int) -> torch.Tensor:
    """Return a 16B-aligned uint8 scratch workspace of at least ``ws_bytes`` bytes.

    Must execute with ``device`` as the active CUDA device (enforced via
    ``_scoped_cuda_device``) so capture queries and pool allocations always match
    the tensor's actual device and stream:
      - Inside CUDA Graph capture on ``device``: returns a fresh transient
        ``torch.empty`` from the graph memory pool (0 lock, 0 eager cache access).
      - Outside capture (eager): reuses a thread-safe bounded per-``(dev_idx,
        stream_ptr)`` buffer (atomic cap <= 8 streams/device, release-before-grow,
        excess concurrent allocations returned as transient buffers).
    """
    dev_idx = _device_index_of(device)
    with _scoped_cuda_device(dev_idx):
        if ws_bytes <= 0:
            return torch.empty((0,), dtype=torch.uint8, device=device)

        if torch.cuda.is_current_stream_capturing():
            return torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        key = (dev_idx, stream_ptr)
        can_cache = False
        need_grow = False
        with _EAGER_WS_LOCK:
            buf = _EAGER_WORKSPACES.get(key)
            if buf is not None and int(buf.numel()) >= ws_bytes:
                return buf
            if buf is not None:
                # Release old buffer BEFORE allocating replacement to minimize peak HBM.
                _EAGER_WORKSPACES.pop(key, None)
                del buf
                need_grow = True
                can_cache = True
            else:
                dev_entries = sum(1 for d, _ in _EAGER_WORKSPACES if d == dev_idx)
                can_cache = dev_entries < _MAX_CACHED_STREAMS_PER_DEV

        # Allocate outside _EAGER_WS_LOCK so host threads don't serialize CUDA allocs.
        new_buf = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
        if not can_cache and not need_grow:
            return new_buf

        with _EAGER_WS_LOCK:
            existing = _EAGER_WORKSPACES.get(key)
            if existing is not None:
                if int(existing.numel()) >= ws_bytes:
                    # Another thread concurrently cached an equal-or-larger buffer;
                    # keep it and return our allocation as a safe transient buffer.
                    return new_buf
                _EAGER_WORKSPACES[key] = new_buf
                return new_buf
            dev_entries = sum(1 for d, _ in _EAGER_WORKSPACES if d == dev_idx)
            if dev_entries < _MAX_CACHED_STREAMS_PER_DEV:
                _EAGER_WORKSPACES[key] = new_buf
        return new_buf


def _clear_eager_workspaces_for_device(dev_idx: int) -> None:
    with _EAGER_WS_LOCK:
        stale_keys = [k for k in _EAGER_WORKSPACES if k[0] == dev_idx]
        for k in stale_keys:
            _EAGER_WORKSPACES.pop(k, None)


def _log_activation_once(
    mode: str,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    block_size_1: int,
    block_size_2: Optional[int],
) -> None:
    global _LOGGED_ACTIVATION
    if _LOGGED_ACTIVATION:
        return
    _LOGGED_ACTIVATION = True
    try:
        tp_rank = int(get_parallel().tp_rank)
    except RuntimeError:
        tp_rank = -1
    if tp_rank == 0:
        logger.info(
            "[W18-P-MOE-ALIGN-V4C] Active stateless 3-kernel V4C align "
            "(first hit: mode=%s, M=%d, top_k=%d, E=%d, bm1=%d, bm2=%s).",
            mode,
            num_tokens,
            top_k,
            num_experts,
            block_size_1,
            block_size_2,
        )


def align_block_size_dual_w18_p_v4c(
    topk_ids: torch.Tensor,
    block_size_1: int,
    block_size_2: int,
    num_experts: int,
    ignore_invalid_expert: bool = True,
    *,
    pad_sorted_token_ids: bool = True,
    _log_activation: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """High-level drop-in replacement for ``align_block_size_dual`` using V4C."""
    assert topk_ids.is_contiguous(), "align_block_size_dual_w18_p_v4c requires contiguous topk_ids"
    numel = int(topk_ids.numel())
    num_buckets = int(num_experts) + 1
    bs1 = int(block_size_1)
    bs2 = int(block_size_2)
    device = topk_ids.device
    dev_idx = _device_index_of(device)

    max_padded_1, max_blocks_1 = w18_v4c_max_padded_and_blocks(numel, num_buckets, bs1)
    max_padded_2, max_blocks_2 = w18_v4c_max_padded_and_blocks(numel, num_buckets, bs2)
    ws_bytes = w18_v4c_workspace_bytes(numel, num_buckets, dual=True)

    module = _load_w18_p_moe_align_v4c_module()
    if topk_ids.dtype == torch.int32:
        fn = module.align_dual_i32
    elif topk_ids.dtype == torch.int64:
        fn = module.align_dual_i64
    else:
        raise ValueError(f"Unsupported topk_ids dtype={topk_ids.dtype}; expected int32 or int64")

    with _scoped_cuda_device(dev_idx):
        sorted_ids_1 = torch.empty((max_padded_1,), dtype=torch.int32, device=device)
        expert_ids_1 = torch.empty((max_blocks_1,), dtype=torch.int32, device=device)
        num_tokens_post_pad_1 = torch.empty((1,), dtype=torch.int32, device=device)

        sorted_ids_2 = torch.empty((max_padded_2,), dtype=torch.int32, device=device)
        expert_ids_2 = torch.empty((max_blocks_2,), dtype=torch.int32, device=device)
        num_tokens_post_pad_2 = torch.empty((1,), dtype=torch.int32, device=device)

        workspace = _get_v4c_workspace(device, ws_bytes)

        fn(
            topk_ids,
            num_buckets,
            bs1,
            bs2,
            sorted_ids_1,
            expert_ids_1,
            num_tokens_post_pad_1,
            sorted_ids_2,
            expert_ids_2,
            num_tokens_post_pad_2,
            workspace,
            bool(pad_sorted_token_ids),
            bool(ignore_invalid_expert),
        )

    if _log_activation:
        m = int(topk_ids.shape[0]) if topk_ids.ndim == 2 else numel
        k = int(topk_ids.shape[1]) if topk_ids.ndim == 2 else 1
        _log_activation_once("dual", m, k, int(num_experts), bs1, bs2)

    return (
        (sorted_ids_1, expert_ids_1, num_tokens_post_pad_1),
        (sorted_ids_2, expert_ids_2, num_tokens_post_pad_2),
    )


def align_block_size_single_w18_p_v4c(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = True,
    *,
    pad_sorted_token_ids: bool = True,
    _log_activation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-level drop-in replacement for single-block ``moe_align_block_size`` using V4C."""
    assert topk_ids.is_contiguous(), "align_block_size_single_w18_p_v4c requires contiguous topk_ids"
    numel = int(topk_ids.numel())
    num_buckets = int(num_experts) + 1
    bs1 = int(block_size)
    device = topk_ids.device
    dev_idx = _device_index_of(device)

    max_padded_1, max_blocks_1 = w18_v4c_max_padded_and_blocks(numel, num_buckets, bs1)
    ws_bytes = w18_v4c_workspace_bytes(numel, num_buckets, dual=False)

    module = _load_w18_p_moe_align_v4c_module()
    if topk_ids.dtype == torch.int32:
        fn = module.align_single_i32
    elif topk_ids.dtype == torch.int64:
        fn = module.align_single_i64
    else:
        raise ValueError(f"Unsupported topk_ids dtype={topk_ids.dtype}; expected int32 or int64")

    with _scoped_cuda_device(dev_idx):
        sorted_ids_1 = torch.empty((max_padded_1,), dtype=torch.int32, device=device)
        expert_ids_1 = torch.empty((max_blocks_1,), dtype=torch.int32, device=device)
        num_tokens_post_pad_1 = torch.empty((1,), dtype=torch.int32, device=device)

        workspace = _get_v4c_workspace(device, ws_bytes)

        fn(
            topk_ids,
            num_buckets,
            bs1,
            sorted_ids_1,
            expert_ids_1,
            num_tokens_post_pad_1,
            workspace,
            bool(pad_sorted_token_ids),
            bool(ignore_invalid_expert),
        )

    if _log_activation:
        m = int(topk_ids.shape[0]) if topk_ids.ndim == 2 else numel
        k = int(topk_ids.shape[1]) if topk_ids.ndim == 2 else 1
        _log_activation_once("single", m, k, int(num_experts), bs1, None)

    return sorted_ids_1, expert_ids_1, num_tokens_post_pad_1


@torch.no_grad()
def precompile_w18_p_moe_align_v4c(device: torch.device) -> bool:
    """Compile the single shared CUDA JIT module and warm all 4 wrappers at startup.

    Publishes ``dev_idx`` to ``_WARMED_DEVICES`` ONLY AFTER all 4 wrappers
    (``align_dual_i32``, ``align_single_i32``, ``align_dual_i64``, ``align_single_i64``)
    AND ``torch.cuda.synchronize(device)`` succeed cleanly on ``device``.
    """
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not is_h200_132sm_sm90_device(device):
        return False
    dev_idx = _device_index_of(device)
    if dev_idx in _WARMED_DEVICES:
        return True

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "precompile_w18_p_moe_align_v4c must be called outside CUDA graph capture"
            )
        try:
            for dt in (torch.int32, torch.int64):
                dummy = torch.zeros((8, 6), device=device, dtype=dt)
                align_block_size_dual_w18_p_v4c(
                    dummy, 128, 64, 32, ignore_invalid_expert=True, _log_activation=False
                )
                align_block_size_single_w18_p_v4c(
                    dummy, 64, 32, ignore_invalid_expert=True, _log_activation=False
                )
            torch.cuda.synchronize(device)
        finally:
            _clear_eager_workspaces_for_device(dev_idx)

    _WARMED_DEVICES.add(dev_idx)
    return True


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


def _configured_multi_rank_world(model: Any) -> int:
    """Detect whether a multi-rank TP/distributed job is configured prior to dist init."""
    try:
        parallel = get_parallel()
    except RuntimeError:
        parallel = None
    if parallel is not None:
        for attr in ("tp_size", "world_size"):
            val = getattr(parallel, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
        pg = getattr(parallel, "tp_group", None)
        if pg is not None:
            w = getattr(pg, "world_size", None)
            if isinstance(w, int) and not isinstance(w, bool) and w > 1:
                return w

    if model is not None:
        for obj in (
            model,
            getattr(model, "config", None),
            getattr(model, "model_config", None),
            getattr(model, "server_args", None),
        ):
            if obj is None:
                continue
            for attr in ("tp_size", "tensor_parallel_size", "world_size"):
                val = getattr(obj, attr, None)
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


def coordinate_and_precompile_w18_p_moe_align_v4c(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Startup fail-closed TP-group raw-env + role + HW consensus & precompile.

    1. Idempotent once frozen.
    2. Resolves the full TP group fail-closed (never silently skips multi-rank
       consensus under ``dist_world > 1``, and never freezes a known multi-rank
       configuration as a singleton prior to ``torch.distributed`` init).
    3. Exchanges ``(raw_env, role, hw_ok)`` via a single ``all_gather_object``
       BEFORE parsing (zero collective hang on single-rank typo).
    4. Strictly Prefill-only (``role == "prefill"``) and homogeneous H200 132-SM
       SM90 CUDA. Publishes readiness (``_AUTHORIZED_DEVICES``, ``_FROZEN_ENABLED``,
       and hot-path hooks) ONLY AFTER all 4 warmups + ``synchronize`` succeed on
       the exact verified device index.
    """
    global _FROZEN_ENABLED, _FROZEN_ROLE

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_W18_P_MOE_ALIGN_V4C_ENV)
    local_role = str(dsv41_sm90_role())
    dev = _resolve_model_cuda_device(model)
    local_hw_ok = bool(dev is not None and is_h200_132sm_sm90_device(dev))
    local_payload = (local_raw, local_role, local_hw_ok)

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
                    reset_w18_p_moe_align_v4c_state()
                    raise RuntimeError(
                        "W18 P MoE align V4C startup consensus requires initialized "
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
                        reset_w18_p_moe_align_v4c_state()
                        raise RuntimeError(
                            "W18 P MoE align V4C startup consensus cannot skip tp_group "
                            f"(tp_size={tp_size_attr!r}, dist_world={dist_world})"
                        )
                else:
                    cand_world = int(getattr(cand_group, "world_size", 1))
                    if tp_size_attr is not None and cand_world != int(tp_size_attr):
                        reset_w18_p_moe_align_v4c_state()
                        raise RuntimeError(
                            f"W18 P MoE align V4C tp_group world_size={cand_world} "
                            f"does not match parallel.tp_size={tp_size_attr}"
                        )
                    if cand_world > 1:
                        tp_group = cand_group
                        expected_world = cand_world
                    elif dist_world > 1 and (
                        tp_size_attr is None or int(tp_size_attr) > 1
                    ):
                        reset_w18_p_moe_align_v4c_state()
                        raise RuntimeError(
                            "W18 P MoE align V4C startup consensus got single-rank "
                            f"tp_group under distributed world_size={dist_world}"
                        )
        else:
            configured_world = _configured_multi_rank_world(model)
            if configured_world > 1:
                reset_w18_p_moe_align_v4c_state()
                raise RuntimeError(
                    "W18 P MoE align V4C startup consensus cannot freeze as singleton "
                    f"before torch.distributed is initialized (configured world_size={configured_world})"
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
        reset_w18_p_moe_align_v4c_state()
        raise RuntimeError(
            f"W18 P MoE align V4C consensus gathered {len(gathered)} payloads, "
            f"expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    try:
        for r, item in enumerate(gathered):
            raw_val, role_val, hw_val = item
            parsed_flags.append(
                parse_w18_p_moe_align_v4c_env(
                    f"{H200_W18_P_MOE_ALIGN_V4C_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
    except ValueError:
        reset_w18_p_moe_align_v4c_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w18_p_moe_align_v4c_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_W18_P_MOE_ALIGN_V4C_ENV}: {parsed_flags!r}"
        )

    enabled = bool(parsed_flags[0])
    if not enabled:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w18_hooks(False)
        return False

    if len(set(roles)) != 1:
        reset_w18_p_moe_align_v4c_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_W18_P_MOE_ALIGN_V4C_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w18_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W18-P-MOE-ALIGN-V4C] %s=1 disabled on role=%s "
                "(strictly prefill-only; D1 decode regresses).",
                H200_W18_P_MOE_ALIGN_V4C_ENV,
                agreed_role,
            )
        return False

    if not all(hw_flags) or dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w18_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W18-P-MOE-ALIGN-V4C] %s=1 disabled: non-H200 or heterogeneous "
                "devices across ranks (%r).",
                H200_W18_P_MOE_ALIGN_V4C_ENV,
                hw_flags,
            )
        return False

    dev_idx = _device_index_of(dev)
    try:
        warmed = precompile_w18_p_moe_align_v4c(dev)
    except Exception:
        reset_w18_p_moe_align_v4c_state()
        raise
    if not warmed:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w18_hooks(False)
        return False

    # Publish readiness strictly AFTER all 4 wrappers and synchronize succeed on dev_idx.
    _AUTHORIZED_DEVICES.clear()
    _AUTHORIZED_DEVICES.add(dev_idx)
    _FROZEN_ROLE = agreed_role
    _FROZEN_ENABLED = True
    _publish_w18_hooks(True)
    if tp_rank == 0:
        logger.info(
            "[W18-P-MOE-ALIGN-V4C] Precompiled & warmed stateless 3-kernel V4C "
            "align module on %s (dev_idx=%d, world_size=%d, min_M=%d, prefill-only).",
            dev,
            dev_idx,
            expected_world,
            W18_P_MIN_TOKENS,
        )
    return True
