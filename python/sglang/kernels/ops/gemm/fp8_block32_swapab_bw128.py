"""H200-tuned BW=64/128 swap-AB FP8 block-[32, 32] GEMM (split=1, 100% bitwise DeepGEMM).

Independent sibling module for ``fp8_block32_swapab.py`` targeting the H200
132-SM ``wo_a`` (``N=8192, K=4096, G=8, group_n=1024``) ``M=192 -> 240``
wave-quantization cliff (+58.3% regression in W72-D1-NSYS):

- Supports ``block_w in (64, 128)`` with ``num_warps = block_w // 16`` (1 or 2
  consumer warpgroups + 1 TMA producer warp via ``gl.warp_specialize``, matching
  the upstream ``fp8_lm_head_swapab.py`` Hopper ABI).
- With ``block_w=128`` on ``wo_a``, halves weight-tile count ``128 -> 64``,
  halves redundant activation TMA reads, and packs ``M=336`` (``BT=96 = 64+32``)
  into ``64 x 4 = 256 CTAs <= 264 CTAs/wave`` (1.00 full wave at 2 CTAs/SM,
  97.0% SM utilization vs stock 768 CTAs = 2 waves + 6x weight reads).
- Supports ``token_first=True`` (``grid = (T, N_tiles)``, matching
  ``fp8_lm_head_swapab.py``) so all token tiles of a weight tile co-execute in
  lockstep for L2 weight multicast reuse inside H200's 50 MiB L2 cache.
- Strictly ``split == 1``: per-element arithmetic is 100% bitwise identical to
  DeepGEMM ``sm90_fp8_gemm_1d2d`` and stock ``_block32_swapab_kernel``. Every
  warp owns ``BW / num_warps = 16`` contiguous weight rows, so rows ``r`` and
  ``r + 8`` in each WGMMA quad always share a single 32-row weight-scale block
  for both ``BW=64`` and ``BW=128``.
- Zero changes to stock ``fp8_block32_swapab.py`` or ``dsv41_sm90.json``;
  100% CUDA-Graph safe.
"""

from typing import Optional

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sglang.kernels.jit.utils import is_arch_support_pdl

# K per TMA stage: four 32-wide scale groups.
_BK = gl.constexpr(128)
ALLOWED_BLOCK_W = frozenset((64, 128))


@gluon.jit
def _gdc_wait():
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // dummy $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _load_tokens(
    x1_desc,
    x2_desc,
    s1_desc,
    s2_desc,
    x1_smem,
    x2_smem,
    s1_smem,
    s2_smem,
    bar,
    stage,
    kb,
    t0,
    BT1: gl.constexpr,
    BT2: gl.constexpr,
):
    tma.async_copy_global_to_shared(x1_desc, [t0, kb * _BK], bar, x1_smem.index(stage))
    tma.async_copy_global_to_shared(s1_desc, [kb * 4, t0], bar, s1_smem.index(stage))
    if BT2 > 0:
        tma.async_copy_global_to_shared(
            x2_desc, [t0 + BT1, kb * _BK], bar, x2_smem.index(stage)
        )
        tma.async_copy_global_to_shared(
            s2_desc, [kb * 4, t0 + BT1], bar, s2_smem.index(stage)
        )


@gluon.jit
def _producer(
    w_desc,
    x1_desc,
    x2_desc,
    s1_desc,
    s2_desc,
    w_smem,
    x1_smem,
    x2_smem,
    s1_smem,
    s2_smem,
    ready,
    empty,
    w0,
    t0,
    kg0,
    NKB: gl.constexpr,
    BW: gl.constexpr,
    BT1: gl.constexpr,
    BT2: gl.constexpr,
    STAGES: gl.constexpr,
    PDL: gl.constexpr,
):
    NBYTES: gl.constexpr = (BW + BT1 + BT2) * _BK + 16 * (BT1 + BT2)
    j0 = 0
    if PDL:
        for s in gl.static_range(STAGES):
            if s < NKB:
                mbarrier.expect(ready.index(s), NBYTES)
                tma.async_copy_global_to_shared(
                    w_desc, [w0, s * _BK], ready.index(s), w_smem.index(s)
                )
        _gdc_wait()
        for s in gl.static_range(STAGES):
            if s < NKB:
                _load_tokens(
                    x1_desc,
                    x2_desc,
                    s1_desc,
                    s2_desc,
                    x1_smem,
                    x2_smem,
                    s1_smem,
                    s2_smem,
                    ready.index(s),
                    s,
                    kg0 + s,
                    t0,
                    BT1,
                    BT2,
                )
        j0 = STAGES
    for j in range(j0, NKB):
        stage = j % STAGES
        if j >= STAGES:
            mbarrier.wait(empty.index(stage), ((j // STAGES) - 1) & 1)
            fence_async_shared()
        bar = ready.index(stage)
        mbarrier.expect(bar, NBYTES)
        tma.async_copy_global_to_shared(
            w_desc, [w0, j * _BK], bar, w_smem.index(stage)
        )
        _load_tokens(
            x1_desc,
            x2_desc,
            s1_desc,
            s2_desc,
            x1_smem,
            x2_smem,
            s1_smem,
            s2_smem,
            bar,
            stage,
            kg0 + j,
            t0,
            BT1,
            BT2,
        )


@gluon.jit
def _mma(w_t, x_t, sub: gl.constexpr, buf):
    return warpgroup_mma(
        w_t.slice(sub * 32, 32, dim=1),
        x_t.slice(sub * 32, 32, dim=1).permute((1, 0)),
        buf,
        use_acc=False,
        is_async=True,
    )


@gluon.jit
def _load_sa(s_t, sub: gl.constexpr, col_l: gl.constexpr):
    return gl.max(s_t.slice(sub, 1, dim=0).load(col_l.parent), axis=0)


@gluon.jit
def _promote(acc, p, sa, sw):
    # Bitwise identical to fp8_block32_swapab._promote. Each warp owns 16 rows
    # (BW / num_warps == 16 for both BW=64/w4 and BW=128/w8), so rows r and
    # r + 8 always share one 32-row weight-scale block.
    return gl.inline_asm_elementwise(
        """
        {
        .reg .f32 s0, s1;
        mul.rn.f32 s0, $8, $12;
        mul.rn.f32 s1, $9, $12;
        fma.rn.f32 $0, s0, $4, $16;
        fma.rn.f32 $1, s1, $5, $17;
        fma.rn.f32 $2, s0, $6, $18;
        fma.rn.f32 $3, s1, $7, $19;
        }
        """,
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        [p, sa[None, :], sw[:, None], acc],
        dtype=gl.float32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _issue_group(w_t, x1_t, x2_t, sub: gl.constexpr, q1, q2, BT2: gl.constexpr):
    q1 = _mma(w_t, x1_t, sub, q1)
    if BT2 > 0:
        q2 = _mma(w_t, x2_t, sub, q2)
    return q1, q2


@gluon.jit
def _wait_group(q1, q2, n: gl.constexpr, BT2: gl.constexpr):
    if BT2 > 0:
        q1, q2 = warpgroup_mma_wait(n * 2, deps=[q1, q2])
    else:
        q1 = warpgroup_mma_wait(n, deps=[q1])
    return q1, q2


@gluon.jit
def _promote_group(
    acc1,
    acc2,
    q1,
    q2,
    s1_t,
    s2_t,
    sub: gl.constexpr,
    sw,
    BT2: gl.constexpr,
    col1_l: gl.constexpr,
    col2_l: gl.constexpr,
):
    acc1 = _promote(acc1, q1, _load_sa(s1_t, sub, col1_l), sw)
    if BT2 > 0:
        sw2 = gl.convert_layout(sw, gl.SliceLayout(1, col2_l.parent))
        acc2 = _promote(acc2, q2, _load_sa(s2_t, sub, col2_l), sw2)
    return acc1, acc2


@gluon.jit
def _block(
    acc1,
    acc2,
    a1,
    a2,
    b1,
    b2,
    w_t,
    x1_t,
    x2_t,
    s1_t,
    s2_t,
    sw0,
    sw1,
    sw2,
    sw3,
    NSUB: gl.constexpr,
    BT2: gl.constexpr,
    col1_l: gl.constexpr,
    col2_l: gl.constexpr,
):
    a1, a2 = _issue_group(w_t, x1_t, x2_t, 0, a1, a2, BT2)
    if NSUB > 1:
        b1, b2 = _issue_group(w_t, x1_t, x2_t, 1, b1, b2, BT2)
        a1, a2 = _wait_group(a1, a2, 1, BT2)
    else:
        a1, a2 = _wait_group(a1, a2, 0, BT2)
    acc1, acc2 = _promote_group(
        acc1, acc2, a1, a2, s1_t, s2_t, 0, sw0, BT2, col1_l, col2_l
    )
    if NSUB > 2:
        a1, a2 = _issue_group(w_t, x1_t, x2_t, 2, a1, a2, BT2)
        b1, b2 = _wait_group(b1, b2, 1, BT2)
        acc1, acc2 = _promote_group(
            acc1, acc2, b1, b2, s1_t, s2_t, 1, sw1, BT2, col1_l, col2_l
        )
        if NSUB > 3:
            b1, b2 = _issue_group(w_t, x1_t, x2_t, 3, b1, b2, BT2)
            a1, a2 = _wait_group(a1, a2, 1, BT2)
            acc1, acc2 = _promote_group(
                acc1, acc2, a1, a2, s1_t, s2_t, 2, sw2, BT2, col1_l, col2_l
            )
            b1, b2 = _wait_group(b1, b2, 0, BT2)
            acc1, acc2 = _promote_group(
                acc1, acc2, b1, b2, s1_t, s2_t, 3, sw3, BT2, col1_l, col2_l
            )
        else:
            a1, a2 = _wait_group(a1, a2, 0, BT2)
            acc1, acc2 = _promote_group(
                acc1, acc2, a1, a2, s1_t, s2_t, 2, sw2, BT2, col1_l, col2_l
            )
    elif NSUB > 1:
        b1, b2 = _wait_group(b1, b2, 0, BT2)
        acc1, acc2 = _promote_group(
            acc1, acc2, b1, b2, s1_t, s2_t, 1, sw1, BT2, col1_l, col2_l
        )
    return acc1, acc2, a1, a2, b1, b2


@gluon.jit
def _ld_sw(sw_ptr, sw_offs, g, KG: gl.constexpr):
    return gl.load(sw_ptr + sw_offs + gl.minimum(g, KG - 1))


@gluon.jit
def _consumer(
    w_smem,
    x1_smem,
    x2_smem,
    s1_smem,
    s2_smem,
    ready,
    empty,
    sw_ptr,
    sw_offs,
    NKB: gl.constexpr,
    KG: gl.constexpr,
    BW: gl.constexpr,
    BT1: gl.constexpr,
    BT2: gl.constexpr,
    STAGES: gl.constexpr,
    TAIL: gl.constexpr,
    mma1_l: gl.constexpr,
    mma2_l: gl.constexpr,
):
    col1_l: gl.constexpr = gl.SliceLayout(0, mma1_l)
    col2_l: gl.constexpr = gl.SliceLayout(0, mma2_l)
    BT2S: gl.constexpr = BT2 if BT2 > 0 else 8
    N_FULL: gl.constexpr = NKB - (1 if TAIL > 0 else 0)
    G_LAST: gl.constexpr = NKB * 4 - 4
    G1: gl.constexpr = 1 if 1 < KG else KG - 1
    G2: gl.constexpr = 2 if 2 < KG else KG - 1
    G3: gl.constexpr = 3 if 3 < KG else KG - 1
    acc1 = gl.zeros([BW, BT1], gl.float32, layout=mma1_l)
    a1 = acc1
    b1 = acc1
    acc2 = gl.zeros([BW, BT2S], gl.float32, layout=mma2_l)
    a2 = acc2
    b2 = acc2
    sw0 = gl.load(sw_ptr + sw_offs)
    sw1 = gl.load(sw_ptr + sw_offs + G1)
    sw2 = gl.load(sw_ptr + sw_offs + G2)
    sw3 = gl.load(sw_ptr + sw_offs + G3)
    for j in range(N_FULL):
        stage = j % STAGES
        gn = gl.minimum((j + 1) * 4, G_LAST)
        nw0 = _ld_sw(sw_ptr, sw_offs, gn, KG)
        nw1 = _ld_sw(sw_ptr, sw_offs, gn + 1, KG)
        nw2 = _ld_sw(sw_ptr, sw_offs, gn + 2, KG)
        nw3 = _ld_sw(sw_ptr, sw_offs, gn + 3, KG)
        mbarrier.wait(ready.index(stage), (j // STAGES) & 1)
        acc1, acc2, a1, a2, b1, b2 = _block(
            acc1,
            acc2,
            a1,
            a2,
            b1,
            b2,
            w_smem.index(stage),
            x1_smem.index(stage),
            x2_smem.index(stage),
            s1_smem.index(stage),
            s2_smem.index(stage),
            sw0,
            sw1,
            sw2,
            sw3,
            4,
            BT2,
            col1_l,
            col2_l,
        )
        gl.barrier()
        mbarrier.arrive(empty.index(stage), count=1)
        sw0 = nw0
        sw1 = nw1
        sw2 = nw2
        sw3 = nw3
    if TAIL > 0:
        j = NKB - 1
        stage = j % STAGES
        mbarrier.wait(ready.index(stage), (j // STAGES) & 1)
        acc1, acc2, a1, a2, b1, b2 = _block(
            acc1,
            acc2,
            a1,
            a2,
            b1,
            b2,
            w_smem.index(stage),
            x1_smem.index(stage),
            x2_smem.index(stage),
            s1_smem.index(stage),
            s2_smem.index(stage),
            sw0,
            sw1,
            sw2,
            sw3,
            TAIL,
            BT2,
            col1_l,
            col2_l,
        )
    return acc1, acc2


@gluon.jit
def _tma_store_tile(
    acc1,
    acc2,
    o1_smem,
    o2_smem,
    o1_desc,
    o2_desc,
    t0,
    w0,
    BT1: gl.constexpr,
    BT2: gl.constexpr,
):
    o1_smem.store(gl.permute(acc1.to(gl.bfloat16), (1, 0)))
    if BT2 > 0:
        o2_smem.store(gl.permute(acc2.to(gl.bfloat16), (1, 0)))
    fence_async_shared()
    gl.barrier()
    tma.async_copy_shared_to_global(o1_desc, [t0, w0], o1_smem)
    if BT2 > 0:
        tma.async_copy_shared_to_global(o2_desc, [t0 + BT1, w0], o2_smem)
    tma.store_wait(0)


@gluon.jit
def _block32_swapab_h200_kernel(
    w_desc,
    x1_desc,
    x2_desc,
    s1_desc,
    s2_desc,
    o1_desc,
    o2_desc,
    sw_ptr,
    N,
    KG: gl.constexpr,
    BW: gl.constexpr,
    BT1: gl.constexpr,
    BT2: gl.constexpr,
    STAGES: gl.constexpr,
    PRODUCER_REGS: gl.constexpr,
    PDL: gl.constexpr,
    GROUP_N: gl.constexpr,
    TOKEN_FIRST: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Split=1 swap-AB FP8 block32 GEMM supporting BW=64/128 and L2-aware grid order."""
    NKB: gl.constexpr = (KG + 3) // 4
    TAIL: gl.constexpr = KG % 4
    mma1_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BT1, 32]
    )
    if BT2 > 0:
        mma2_l: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BT2, 32]
        )
    else:
        mma2_l: gl.constexpr = mma1_l

    if TOKEN_FIRST:
        pid_t = gl.program_id(0)
        pid_w = gl.program_id(1)
    else:
        pid_w = gl.program_id(0)
        pid_t = gl.program_id(1)
    w0 = pid_w * BW
    t0 = pid_t * (BT1 + BT2)
    if GROUP_N > 0:
        kg0 = (w0 // GROUP_N) * NKB
    else:
        kg0 = 0

    w_smem = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BW, _BK], w_desc.layout)
    x1_smem = gl.allocate_shared_memory(
        gl.float8e4nv, [STAGES, BT1, _BK], x1_desc.layout
    )
    s1_smem = gl.allocate_shared_memory(gl.float32, [STAGES, 4, BT1], s1_desc.layout)
    o1_smem = gl.allocate_shared_memory(gl.bfloat16, [BT1, BW], o1_desc.layout)
    if BT2 > 0:
        x2_smem = gl.allocate_shared_memory(
            gl.float8e4nv, [STAGES, BT2, _BK], x2_desc.layout
        )
        s2_smem = gl.allocate_shared_memory(
            gl.float32, [STAGES, 4, BT2], s2_desc.layout
        )
        o2_smem = gl.allocate_shared_memory(gl.bfloat16, [BT2, BW], o2_desc.layout)
    else:
        x2_smem = x1_smem
        s2_smem = s1_smem
        o2_smem = o1_smem
    ready = mbarrier.allocate_mbarrier(batch=STAGES)
    empty = mbarrier.allocate_mbarrier(batch=STAGES)
    for s in gl.static_range(STAGES):
        mbarrier.init(ready.index(s), count=1)
        mbarrier.init(empty.index(s), count=1)

    offs_w = w0 + gl.arange(0, BW, layout=gl.SliceLayout(1, mma1_l))
    sw_offs = gl.minimum(offs_w, N - 1) // 32 * KG

    acc1, acc2 = gl.warp_specialize(
        [
            (
                _consumer,
                (
                    w_smem,
                    x1_smem,
                    x2_smem,
                    s1_smem,
                    s2_smem,
                    ready,
                    empty,
                    sw_ptr,
                    sw_offs,
                    NKB,
                    KG,
                    BW,
                    BT1,
                    BT2,
                    STAGES,
                    TAIL,
                    mma1_l,
                    mma2_l,
                ),
            ),
            (
                _producer,
                (
                    w_desc,
                    x1_desc,
                    x2_desc,
                    s1_desc,
                    s2_desc,
                    w_smem,
                    x1_smem,
                    x2_smem,
                    s1_smem,
                    s2_smem,
                    ready,
                    empty,
                    w0,
                    t0,
                    kg0,
                    NKB,
                    BW,
                    BT1,
                    BT2,
                    STAGES,
                    PDL,
                ),
            ),
        ],
        [1],
        [PRODUCER_REGS],
    )
    _tma_store_tile(acc1, acc2, o1_smem, o2_smem, o1_desc, o2_desc, t0, w0, BT1, BT2)


_layouts = {}


def _smem_layout(rows: int, cols: int, dtype) -> gl.NVMMASharedLayout:
    key = (rows, cols, dtype)
    if key not in _layouts:
        _layouts[key] = gl.NVMMASharedLayout.get_default_for([rows, cols], dtype)
    return _layouts[key]


_SCALE_LAYOUT = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)


def _validate_tile_dim(bt: int, *, allow_zero: bool = False) -> None:
    if allow_zero and bt == 0:
        return
    if bt < 8 or bt > 128 or (bt & (bt - 1)) != 0:
        raise ValueError(f"token tile dim must be a power of 2 in [8, 128], got {bt!r}")


def block32_swapab_h200_gemm(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_w: int = 128,
    bt1: int,
    bt2: int,
    stages: int,
    maxnreg: int,
    out: Optional[torch.Tensor] = None,
    group_n: int = 0,
    token_first: bool = False,
) -> torch.Tensor:
    """Split=1 swap-AB FP8 block32 GEMM with ``block_w in {64, 128}`` and L2-aware grid."""
    if block_w not in ALLOWED_BLOCK_W:
        raise ValueError(
            f"block_w must be in {sorted(ALLOWED_BLOCK_W)}, got {block_w!r}"
        )
    _validate_tile_dim(bt1, allow_zero=False)
    _validate_tile_dim(bt2, allow_zero=True)
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got {stages!r}")
    if maxnreg < 32 or maxnreg > 255:
        raise ValueError(f"maxnreg must be in [32, 255], got {maxnreg!r}")

    m = q.shape[0]
    n, k = weight.shape
    if group_n:
        assert n % group_n == 0 and group_n % block_w == 0 and k % 128 == 0
        assert q.shape[1] == n // group_n * k
    else:
        assert q.shape[1] == k
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=q.device)
    x_scale_t = x_scale.t()
    w_desc = TensorDescriptor.from_tensor(
        weight, [block_w, 128], _smem_layout(block_w, 128, gl.float8e4nv)
    )
    x1_desc = TensorDescriptor.from_tensor(
        q, [bt1, 128], _smem_layout(bt1, 128, gl.float8e4nv)
    )
    s1_desc = TensorDescriptor.from_tensor(x_scale_t, [4, bt1], _SCALE_LAYOUT)
    o1_desc = TensorDescriptor.from_tensor(
        out, [bt1, block_w], _smem_layout(bt1, block_w, gl.bfloat16)
    )
    if bt2 > 0:
        x2_desc = TensorDescriptor.from_tensor(
            q, [bt2, 128], _smem_layout(bt2, 128, gl.float8e4nv)
        )
        s2_desc = TensorDescriptor.from_tensor(x_scale_t, [4, bt2], _SCALE_LAYOUT)
        o2_desc = TensorDescriptor.from_tensor(
            out, [bt2, block_w], _smem_layout(bt2, block_w, gl.bfloat16)
        )
    else:
        x2_desc, s2_desc, o2_desc = x1_desc, s1_desc, o1_desc

    w_tiles = triton.cdiv(n, block_w)
    t_tiles = triton.cdiv(m, bt1 + bt2)
    grid = (t_tiles, w_tiles) if token_first else (w_tiles, t_tiles)
    pdl = is_arch_support_pdl()
    _block32_swapab_h200_kernel[grid](
        w_desc,
        x1_desc,
        x2_desc,
        s1_desc,
        s2_desc,
        o1_desc,
        o2_desc,
        weight_scale,
        n,
        KG=k // 32,
        BW=block_w,
        BT1=bt1,
        BT2=bt2,
        STAGES=stages,
        PRODUCER_REGS=24,
        PDL=pdl,
        GROUP_N=group_n,
        TOKEN_FIRST=token_first,
        num_warps=block_w // 16,
        maxnreg=maxnreg,
        launch_pdl=pdl,
    )
    return out


def block32_swapab_bw128_gemm(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bt1: int,
    bt2: int,
    stages: int,
    maxnreg: int,
    out: Optional[torch.Tensor] = None,
    group_n: int = 0,
    token_first: bool = True,
) -> torch.Tensor:
    """Convenience wrapper launching ``block32_swapab_h200_gemm`` with ``block_w=128``."""
    return block32_swapab_h200_gemm(
        q,
        x_scale,
        weight,
        weight_scale,
        block_w=128,
        bt1=bt1,
        bt2=bt2,
        stages=stages,
        maxnreg=maxnreg,
        out=out,
        group_n=group_n,
        token_first=token_first,
    )
