from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_moe_align_module(
    dtype: torch.dtype,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
) -> Module:
    if map_invalid_experts_to_sentinel and dtype not in (torch.int32, torch.int64):
        raise ValueError("Checked alignment requires int32 or int64 expert IDs")
    args = make_cpp_args(
        dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
    )
    return load_jit(
        "moe_align_block_size",
        *args,
        cuda_files=["moe/moe_align_kernel.cu"],
        cuda_wrappers=[
            ("moe_align_block_size", f"MoeAlignBlockSizeKernel<{args}>::run"),
        ],
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
    pad_sorted_token_ids: bool = False,
    *,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
) -> None:
    """Align +1-offset buckets, optionally publishing a padded-token/block pair.

    ``write_inactive_prefix_count`` requires an aligned int32[2] count output.
    ``pad_expert_ids`` fills unused expert-map capacity with -1.
    IDs must be in ``[-1, num_experts - 2]`` unless
    ``map_invalid_experts_to_sentinel`` maps other signed IDs into bucket zero.
    """
    module = _jit_moe_align_module(
        topk_ids.dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
    )
    module.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )


_DUAL_ALIGN_MAX_BUCKETS = 1024
_DUAL_ALIGN_MIN_ELEMS_PER_CTA = 256
_DUAL_ALIGN_MAX_HIST_CTAS = 256
_DUAL_ALIGN_WARMED_KEYS: set[tuple[int, torch.dtype]] = set()
_W18_V4C_DUAL_HOOKS: Optional[tuple[Any, Any]] = None


def _set_w18_v4c_dual_hooks(hooks: Optional[tuple[Any, Any]]) -> None:
    global _W18_V4C_DUAL_HOOKS
    _W18_V4C_DUAL_HOOKS = hooks


_w18_align_mod = sys.modules.get("sglang.kernels.ops.moe.w18_moe_align_v4c")
if _w18_align_mod is not None and _w18_align_mod.w18_p_moe_align_v4c_enabled():
    _set_w18_v4c_dual_hooks(_w18_align_mod.get_w18_p_moe_align_v4c_dual_hooks())


@functools.cache
def _dual_align_sm70_supported(dev_idx: int) -> bool:
    major, _ = torch.cuda.get_device_capability(dev_idx)
    return major >= 7


def moe_align_dual_workspace_numel(numel: int, num_buckets: int) -> int:
    """Required int32 element count for the deterministic dual-align workspace."""
    if numel <= 0:
        num_hist_ctas = 0
    else:
        num_hist_ctas = min(
            _DUAL_ALIGN_MAX_HIST_CTAS,
            (numel + _DUAL_ALIGN_MIN_ELEMS_PER_CTA - 1) // _DUAL_ALIGN_MIN_ELEMS_PER_CTA,
        )
    return (num_hist_ctas + 2) * num_buckets


@cache_once
def _jit_moe_align_dual_module(dtype: torch.dtype) -> Module:
    if dtype not in (torch.int32, torch.int64):
        raise ValueError(f"moe_align_block_size_dual requires int32 or int64, got {dtype}")
    args = make_cpp_args(dtype)
    return load_jit(
        "moe_align_block_size_dual_v3_det",
        *args,
        cuda_files=["moe/moe_align_dual_kernel.cuh"],
        cuda_wrappers=[
            ("moe_align_block_size_dual", f"MoeAlignBlockSizeDualKernel<{args}>::run"),
        ],
    )


def can_use_moe_align_block_size_dual(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size_1: int,
    block_size_2: int,
) -> bool:
    """Whether the deterministic zero-atomic CUDA JIT dual-block alignment kernel
    can handle this call safely (SM70+, no ROCm, no FakeTensor, zero JIT
    compilation during CUDA graph capture)."""
    w18_hooks = _W18_V4C_DUAL_HOOKS
    if w18_hooks is not None and w18_hooks[0](
        topk_ids, num_experts, block_size_1, block_size_2
    ):
        return True
    if (
        getattr(torch.version, "hip", None) is not None
        or isinstance(topk_ids, FakeTensor)
        or not (
            topk_ids.is_cuda
            and topk_ids.is_contiguous()
            and topk_ids.dtype in (torch.int32, torch.int64)
            and num_experts > 0
            and num_experts + 1 <= _DUAL_ALIGN_MAX_BUCKETS
            and block_size_1 > 0
            and block_size_2 > 0
        )
    ):
        return False
    numel = topk_ids.numel()
    num_buckets = num_experts + 1
    max_p1, _ = _max_padded_and_blocks(numel, num_buckets, block_size_1)
    max_p2, _ = _max_padded_and_blocks(numel, num_buckets, block_size_2)
    if max_p1 > 0x7FFFFFFF or max_p2 > 0x7FFFFFFF:
        return False
    dev = topk_ids.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _dual_align_sm70_supported(dev_idx):
        return False
    if (dev_idx, topk_ids.dtype) not in _DUAL_ALIGN_WARMED_KEYS and (
        torch.cuda.is_current_stream_capturing()
    ):
        return False
    return True


def moe_align_block_size_dual(
    topk_ids: torch.Tensor,
    num_buckets: int,
    block_size_1: int,
    block_size_2: int,
    sorted_ids_1: torch.Tensor,
    expert_ids_1: torch.Tensor,
    num_tokens_post_pad_1: torch.Tensor,
    sorted_ids_2: torch.Tensor,
    expert_ids_2: torch.Tensor,
    num_tokens_post_pad_2: torch.Tensor,
    workspace: torch.Tensor,
    pad_sorted_token_ids: bool = True,
    ignore_invalid_expert: bool = True,
) -> None:
    """Low-level fixed-buffer deterministic dual-block MoE alignment (zero atomic,
    strictly ascending intra-bucket order, zero host sync, CUDA Graph safe).

    ``num_buckets`` uses the +1 sentinel convention (``actual_num_experts + 1``), matching
    ``sgl_moe_align_block_size``.
    """
    module = _jit_moe_align_dual_module(topk_ids.dtype)
    module.moe_align_block_size_dual(
        topk_ids,
        int(num_buckets),
        int(block_size_1),
        int(block_size_2),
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
    if not torch.cuda.is_current_stream_capturing():
        dev = topk_ids.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        _DUAL_ALIGN_WARMED_KEYS.add((dev_idx, topk_ids.dtype))


def _max_padded_and_blocks(numel: int, num_buckets: int, block_size: int) -> tuple[int, int]:
    if numel < num_buckets:
        max_padded = numel * block_size
    else:
        max_padded = numel + num_buckets * (block_size - 1)
    max_padded = (max_padded + 3) // 4 * 4
    max_blocks = (max_padded + block_size - 1) // block_size
    return max_padded, max_blocks


def align_block_size_dual(
    topk_ids: torch.Tensor,
    block_size_1: int,
    block_size_2: int,
    num_experts: int,
    ignore_invalid_expert: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """High-level drop-in deterministic dual-block replacement for two
    ``moe_align_block_size`` calls.

    Allocates fixed-shape output and workspace tensors using static input dimensions only
    (zero ``.item()``, zero host-device sync, 100% CUDA Graph safe, strictly ascending
    intra-bucket token order).
    """
    assert topk_ids.is_contiguous(), "align_block_size_dual requires contiguous topk_ids"
    w18_hooks = _W18_V4C_DUAL_HOOKS
    if w18_hooks is not None and w18_hooks[0](
        topk_ids, num_experts, block_size_1, block_size_2
    ):
        return w18_hooks[1](
            topk_ids=topk_ids,
            block_size_1=block_size_1,
            block_size_2=block_size_2,
            num_experts=num_experts,
            ignore_invalid_expert=ignore_invalid_expert,
        )
    numel = topk_ids.numel()
    num_buckets = num_experts + 1
    device = topk_ids.device

    max_padded_1, max_blocks_1 = _max_padded_and_blocks(numel, num_buckets, block_size_1)
    max_padded_2, max_blocks_2 = _max_padded_and_blocks(numel, num_buckets, block_size_2)

    sorted_ids_1 = torch.empty((max_padded_1,), dtype=torch.int32, device=device)
    expert_ids_1 = torch.empty((max_blocks_1,), dtype=torch.int32, device=device)
    num_tokens_post_pad_1 = torch.empty((1,), dtype=torch.int32, device=device)

    sorted_ids_2 = torch.empty((max_padded_2,), dtype=torch.int32, device=device)
    expert_ids_2 = torch.empty((max_blocks_2,), dtype=torch.int32, device=device)
    num_tokens_post_pad_2 = torch.empty((1,), dtype=torch.int32, device=device)

    ws_numel = moe_align_dual_workspace_numel(numel, num_buckets)
    workspace = torch.empty((ws_numel,), dtype=torch.int32, device=device)

    moe_align_block_size_dual(
        topk_ids,
        num_buckets,
        block_size_1,
        block_size_2,
        sorted_ids_1,
        expert_ids_1,
        num_tokens_post_pad_1,
        sorted_ids_2,
        expert_ids_2,
        num_tokens_post_pad_2,
        workspace,
        pad_sorted_token_ids=True,
        ignore_invalid_expert=ignore_invalid_expert,
    )
    return (
        (sorted_ids_1, expert_ids_1, num_tokens_post_pad_1),
        (sorted_ids_2, expert_ids_2, num_tokens_post_pad_2),
    )
