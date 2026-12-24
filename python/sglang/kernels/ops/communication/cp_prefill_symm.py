"""Kernels of the DeepSeek-V4.1 CP prefill collectives over NVLink symmetric memory.

The buffers and the barriers belong to ``sglang.srt.layers.communication.cp_prefill_symm``;
these kernels only read or write rows of them:

* ``sum_slots``: the reduce half of the CP MoE reduce-scatter, an fp32 sum of the
  ranks' slots in rank order with one rounding.
* ``embed_owner_scatter``: each token's vocab-shard owner writes its embedding row
  into the row of the CP rank that holds the token.
* ``engram_owner_scatter``: the same owner write for an engram hash-table lookup.

Both scatters write ``x + 0.0``, so -0 lands as +0, as the sum of the owner's row
with the other ranks' zero rows does: their output is bitwise the all-reduce or
reduce-scatter of the zero-filled sharded lookup.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.dsv4_fast_triton_launch import (
    FastTritonKernelCache,
    device_index_of,
    fast_launch_active,
    int_spec,
    is_current_stream_capturing,
    ptr_spec,
)

_SUM_BLOCK = 2048
_SUM_SLOTS_FAST_CACHE = FastTritonKernelCache("_sum_slots_kernel")
_SUM_SLOTS_ADD_FAST_CACHE = FastTritonKernelCache("_sum_slots_add_kernel")
_EMBED_BLOCK_H = 1024
# e8m0 has no zero: the exponent byte 0 encodes 2**-127.
_E8M0_ZERO = 2.0**-127


@triton.jit
def _sum_slots_kernel(
    src_ptr, out_ptr, numel, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(1, WORLD):
        acc += tl.load(src_ptr + s * numel + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sum_slots_add_kernel(
    src_ptr, add_ptr, out_ptr, numel, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(1, WORLD):
        acc += tl.load(src_ptr + s * numel + offs, mask=mask, other=0.0).to(tl.float32)
    # Round the TP-summed routed output to the output dtype first, then add the
    # replicated local tensor in fp32 and round once: matches
    # ``sum_slots(slots) + add_tensor`` without an extra global-memory write/read
    # round-trip (note: full FFN numerics differ from TP8 pre-reduction addition
    # because BF16 RNE rounding order changes).
    routed = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    add_val = tl.load(add_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (routed + add_val).to(out_ptr.dtype.element_ty), mask=mask)


def sum_slots(
    slots: torch.Tensor, add_tensor: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``[W, rows, hidden]`` -> ``[rows, hidden]``: the fp32 sum of the W slots in
    slot order, rounded once to the slots' dtype. When ``add_tensor`` (``[rows,
    hidden]``, same dtype/device) is provided, fuses ``+ add_tensor`` in the same
    kernel (matching ``sum_slots(slots) + add_tensor``)."""
    world, rows, hidden = slots.shape
    assert slots.is_contiguous()
    if add_tensor is not None:
        assert add_tensor.shape == (rows, hidden)
        assert add_tensor.dtype == slots.dtype
        assert add_tensor.device == slots.device
        if not add_tensor.is_contiguous():
            add_tensor = add_tensor.contiguous()
    out = torch.empty((rows, hidden), dtype=slots.dtype, device=slots.device)
    numel = rows * hidden
    if numel:
        if fast_launch_active():
            dev = device_index_of(slots)
            if dev >= 0:
                grid = ((numel + _SUM_BLOCK - 1) // _SUM_BLOCK,)
                if add_tensor is not None:
                    params = (slots, add_tensor, out, numel, world, _SUM_BLOCK)
                    key = (
                        dev,
                        ptr_spec(slots, dev),
                        ptr_spec(add_tensor, dev),
                        ptr_spec(out, dev),
                        int_spec(numel),
                        world,
                        _SUM_BLOCK,
                        4,
                    )
                    if not _SUM_SLOTS_ADD_FAST_CACHE.try_launch(grid, dev, key, params):
                        capturing = is_current_stream_capturing()
                        compiled = _sum_slots_add_kernel[grid](
                            slots,
                            add_tensor,
                            out,
                            numel,
                            WORLD=world,
                            BLOCK=_SUM_BLOCK,
                            num_warps=4,
                        )
                        _SUM_SLOTS_ADD_FAST_CACHE.record(
                            _sum_slots_add_kernel, dev, key, params, compiled, capturing
                        )
                else:
                    params = (slots, out, numel, world, _SUM_BLOCK)
                    key = (
                        dev,
                        ptr_spec(slots, dev),
                        ptr_spec(out, dev),
                        int_spec(numel),
                        world,
                        _SUM_BLOCK,
                        4,
                    )
                    if not _SUM_SLOTS_FAST_CACHE.try_launch(grid, dev, key, params):
                        capturing = is_current_stream_capturing()
                        compiled = _sum_slots_kernel[grid](
                            slots,
                            out,
                            numel,
                            WORLD=world,
                            BLOCK=_SUM_BLOCK,
                            num_warps=4,
                        )
                        _SUM_SLOTS_FAST_CACHE.record(
                            _sum_slots_kernel, dev, key, params, compiled, capturing
                        )
                return out
        if add_tensor is not None:
            _sum_slots_add_kernel[(triton.cdiv(numel, _SUM_BLOCK),)](
                slots, add_tensor, out, numel, WORLD=world, BLOCK=_SUM_BLOCK, num_warps=4
            )
        else:
            _sum_slots_kernel[(triton.cdiv(numel, _SUM_BLOCK),)](
                slots, out, numel, WORLD=world, BLOCK=_SUM_BLOCK, num_warps=4
            )
    return out


@triton.jit(do_not_specialize=["rows"])
def _w10_sum_slots_add_pad0_kernel(
    slots_ptr,
    shared_ptr,
    valid_n_ptr,
    out_ptr,
    rows,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_VALID_N: tl.constexpr,
    SINGLE_ROUND_SHARED: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    numel = tl.cast(rows, tl.int64) * HIDDEN
    mask = offs < numel
    if HAS_VALID_N:
        row_idx = offs // HIDDEN
        valid_n = tl.load(valid_n_ptr).to(tl.int64)
        live = mask & (row_idx < valid_n)
    else:
        live = mask

    # Deterministic rank 0..WORLD-1 FP32 accumulation (ZERO atomicAdd).
    acc = tl.load(slots_ptr + offs, mask=live, other=0.0).to(tl.float32)
    for s in tl.static_range(1, WORLD):
        acc += tl.load(slots_ptr + s * numel + offs, mask=live, other=0.0).to(
            tl.float32
        )

    sh = tl.load(shared_ptr + offs, mask=live, other=0.0).to(tl.float32)
    if SINGLE_ROUND_SHARED:
        val = (acc + sh).to(out_ptr.dtype.element_ty)
    else:
        routed = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
        val = (routed + sh).to(out_ptr.dtype.element_ty)

    if HAS_VALID_N:
        # Bitwise select: pad rows >= valid_n get exact +0.0 (never NaN * 0).
        zero = tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty)
        out = tl.where(row_idx < valid_n, val, zero)
    else:
        out = val
    tl.store(out_ptr + offs, out, mask=mask)


def w10_sum_slots_add_pad0(
    slots: torch.Tensor,
    shared: torch.Tensor,
    out: torch.Tensor,
    valid_n: Optional[torch.Tensor] = None,
    *,
    single_round_shared: bool = True,
) -> torch.Tensor:
    """Fused deterministic rank-order FP32 sum of ``slots`` ([W, rows, hidden]) +
    ``shared`` ([rows, hidden]) + optional dynamic device-scalar ``valid_n``
    predicated pad0 zeroing into ``out`` ([rows, hidden]).

    Zero ``atomicAdd``: accumulates slots ``0..W-1`` in strict rank order in
    FP32, folds ``shared`` in FP32 with a single BF16 round when
    ``single_round_shared=True``, and writes exact ``+0.0`` (``0x0000``) via
    bitwise select for rows ``>= valid_n`` without reading poisoned pad rows.
    """
    if slots.ndim != 3:
        raise ValueError(f"Expected 3-D slots [W, rows, hidden], got {tuple(slots.shape)}")
    world, rows, hidden = slots.shape
    if world <= 0 or hidden <= 0:
        raise ValueError(f"Invalid slots shape {tuple(slots.shape)}")
    if not slots.is_contiguous():
        raise ValueError("slots must be contiguous")
    if slots.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 slots, got {slots.dtype}")
    if shared.shape != (rows, hidden) or shared.dtype != slots.dtype or shared.device != slots.device:
        raise ValueError(
            f"shared shape/dtype/device mismatch: got {(tuple(shared.shape), shared.dtype, shared.device)} "
            f"vs expected {((rows, hidden), slots.dtype, slots.device)}"
        )
    if not shared.is_contiguous():
        shared = shared.contiguous()
    if out.shape != (rows, hidden) or out.dtype != slots.dtype or out.device != slots.device or not out.is_contiguous():
        raise ValueError(
            f"out must be contiguous {(rows, hidden)} {slots.dtype} on {slots.device}"
        )
    if rows > 0:
        slots_lo = int(slots.data_ptr())
        slots_hi = slots_lo + slots.numel() * slots.element_size()
        out_lo = int(out.data_ptr())
        out_hi = out_lo + out.numel() * out.element_size()
        if out_lo < slots_hi and slots_lo < out_hi:
            raise ValueError("out must not alias slots")
    if valid_n is not None:
        if valid_n.numel() != 1:
            raise ValueError(f"valid_n must be a scalar tensor, got shape {tuple(valid_n.shape)}")
        if valid_n.device != slots.device:
            raise ValueError(f"valid_n device {valid_n.device} != slots device {slots.device}")
        if valid_n.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"valid_n dtype must be int32 or int64, got {valid_n.dtype}")
    numel = rows * hidden
    if numel == 0:
        return out
    if slots.is_cuda:
        valid_ptr = valid_n if valid_n is not None else slots
        _w10_sum_slots_add_pad0_kernel[(triton.cdiv(numel, _SUM_BLOCK),)](
            slots,
            shared,
            valid_ptr,
            out,
            rows,
            WORLD=world,
            HIDDEN=hidden,
            BLOCK=_SUM_BLOCK,
            HAS_VALID_N=valid_n is not None,
            SINGLE_ROUND_SHARED=single_round_shared,
            num_warps=4,
        )
        return out

    # Pure-CPU deterministic reference fallback (for CPU unit tests & verification).
    if valid_n is not None:
        vn = int(valid_n.reshape(()).item())
        keep = (torch.arange(rows, device=slots.device, dtype=torch.int64) < vn).unsqueeze(1)
        zero_f32 = torch.zeros((rows, hidden), dtype=torch.float32, device=slots.device)
        acc = torch.where(keep, slots[0].to(torch.float32), zero_f32)
        for s in range(1, world):
            acc = acc + torch.where(keep, slots[s].to(torch.float32), zero_f32)
        sh = torch.where(keep, shared.to(torch.float32), zero_f32)
        if single_round_shared:
            val = (acc + sh).to(out.dtype)
        else:
            routed = acc.to(out.dtype).to(torch.float32)
            val = (routed + sh).to(out.dtype)
        out.copy_(torch.where(keep, val, out.new_zeros(())))
    else:
        acc = slots[0].to(torch.float32)
        for s in range(1, world):
            acc = acc + slots[s].to(torch.float32)
        sh = shared.to(torch.float32)
        if single_round_shared:
            val = (acc + sh).to(out.dtype)
        else:
            routed = acc.to(out.dtype).to(torch.float32)
            val = (routed + sh).to(out.dtype)
        out.copy_(val)
    return out


def prewarm_w10_sum_slots_add_pad0(
    *,
    device: torch.device,
    world: int = 8,
    hidden: int = 5120,
    single_round_shared: bool = True,
) -> None:
    """Eagerly compile Triton ``_w10_sum_slots_add_pad0_kernel`` variants before
    CUDA graph capture (pad-mask OFF, int32 valid_n, and int64 valid_n)."""
    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError("prewarm_w10_sum_slots_add_pad0 requires a CUDA device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prewarm_w10_sum_slots_add_pad0 must be called outside CUDA graph capture"
        )
    rows = 16
    slots = torch.zeros((world, rows, hidden), dtype=torch.bfloat16, device=device)
    shared = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    w10_sum_slots_add_pad0(
        slots, shared, out, valid_n=None, single_round_shared=single_round_shared
    )
    for vn_dtype in (torch.int32, torch.int64):
        vn = torch.tensor(rows, dtype=vn_dtype, device=device)
        w10_sum_slots_add_pad0(
            slots, shared, out, valid_n=vn, single_round_shared=single_round_shared
        )


@triton.jit
def _embed_owner_scatter_kernel(
    ids_ptr,
    weight_ptr,
    dst_table_ptr,
    vocab_start,
    vocab_end,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    tok = tl.load(ids_ptr + t).to(tl.int64)
    if (tok >= vocab_start) & (tok < vocab_end):
        dest = t % WORLD
        row = (t // WORLD).to(tl.int64)
        base = tl.load(dst_table_ptr + dest).to(tl.pointer_type(tl.bfloat16))
        src = weight_ptr + (tok - vocab_start) * HIDDEN
        for h in tl.static_range(0, HIDDEN, BLOCK_H):
            offs = h + tl.arange(0, BLOCK_H)
            mask = offs < HIDDEN
            v = tl.load(src + offs, mask=mask).to(tl.float32) + 0.0
            tl.store(base + row * HIDDEN + offs, v.to(tl.bfloat16), mask=mask)


def embed_owner_scatter(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    dst_table: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> None:
    """Write row ``weight[id - vocab_start]`` of every token whose id is in
    ``[vocab_start, vocab_end)`` to row ``t // W`` of buffer ``t % W``.

    ``input_ids``: [T] int; ``weight``: [vocab_end - vocab_start, hidden] bf16,
    contiguous; ``dst_table``: [W] int64 addresses of [T // W, hidden] bf16
    buffers (this rank's and its peers'). Tokens of other shards write nothing.
    """
    assert weight.dtype == torch.bfloat16 and weight.is_contiguous()
    t = input_ids.shape[0]
    if t:
        _embed_owner_scatter_kernel[(t,)](
            input_ids,
            weight,
            dst_table,
            vocab_start,
            vocab_end,
            WORLD=dst_table.shape[0],
            HIDDEN=weight.shape[1],
            BLOCK_H=_EMBED_BLOCK_H,
            num_warps=4,
        )


@triton.jit
def _engram_owner_scatter_kernel(
    w_ptr,
    s_ptr,
    sorted_ids_ptr,
    src_pos_ptr,
    dst_table_ptr,
    owned_pos_ptr,
    row_lo,
    num_programs,
    ROWS,
    COLS: tl.constexpr,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    # Flat position p of the [W * ROWS, COLS] ids goes to rank (p // COLS) // ROWS,
    # row (p // COLS) % ROWS, column p % COLS.
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    offs = tl.arange(0, DIM)
    lo = tl.load(owned_pos_ptr)
    hi = tl.load(owned_pos_ptr + 1)
    for pos in range(lo + tl.program_id(0), hi, num_programs):
        local = tl.load(sorted_ids_ptr + pos).to(tl.int64) - row_lo
        src = tl.load(src_pos_ptr + pos).to(tl.int64)
        g = src // COLS
        base = tl.load(dst_table_ptr + g // ROWS).to(tl.pointer_type(tl.bfloat16))
        vals = tl.load(w + local * DIM + offs).to(tl.float32)
        exps = tl.load(s + local * (DIM // BLK) + offs // BLK).to(tl.int32)
        # 2**(e - 127) from the exponent bits, as engram_gather computes it.
        scale = (exps << 23).to(tl.float32, bitcast=True)
        scale = tl.where(exps == 0, E8M0_ZERO, scale)
        out = vals * scale + 0.0
        dst = base + ((g % ROWS) * COLS + src % COLS) * DIM + offs
        tl.store(dst, out.to(tl.bfloat16))


def engram_owner_scatter(
    weight_ptr: int,
    scale_ptr: int,
    ids: torch.Tensor,
    dst_table: torch.Tensor,
    dim: int,
    block_size: int,
    row_lo: int,
    row_hi: int,
    *,
    rows: int,
    ids_fit_int32: bool,
    num_programs: int,
) -> None:
    """The engram lookup of ``ids`` ([W * rows, cols], every CP rank's ids
    rank-major) for the rows this rank's shard holds, ``[row_lo, row_hi)``, each
    written to its CP rank's buffer (``dst_table``: [W] int64 addresses of
    [rows, cols, dim] bf16 buffers) instead of a zero-filled local tensor.

    ``weight_ptr`` / ``scale_ptr`` address the shard's [row_hi - row_lo, dim] fp8
    e4m3 rows and their e8m0 block scales (device or host memory). The owned ids
    are read in sorted order (host-table translation reach), ``num_programs``
    persistent programs over them (sorted as int32 when ``ids_fit_int32``). Every
    id has one owner, so the W buffers end up holding the reduce-scatter of the
    sharded lookup.
    """
    assert dim > 0 and dim & (dim - 1) == 0 and dim % block_size == 0
    assert ids.dim() == 2 and ids.shape[0] == dst_table.shape[0] * rows
    n = ids.numel()
    if n == 0:
        return
    keys = ids.reshape(-1)
    sorted_ids, src_pos = torch.sort(keys.int() if ids_fit_int32 else keys.long())
    # Filled on the device: an H2D copy here would sync the host.
    bounds = torch.full((2,), row_lo, dtype=sorted_ids.dtype, device=ids.device)
    bounds[1:].fill_(row_hi)
    owned_pos = torch.searchsorted(sorted_ids, bounds)
    num_programs = max(1, min(n, num_programs))
    _engram_owner_scatter_kernel[(num_programs,)](
        weight_ptr,
        scale_ptr,
        sorted_ids,
        src_pos,
        dst_table,
        owned_pos,
        row_lo,
        num_programs,
        rows,
        COLS=ids.shape[1],
        DIM=dim,
        BLK=block_size,
        E8M0_ZERO=_E8M0_ZERO,
        num_warps=4,
    )
