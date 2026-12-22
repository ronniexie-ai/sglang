import triton
import triton.language as tl

@triton.jit
def native_fp8_head8_waited_tail_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    o_ptr,
    sm_scale,
    topk,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    Q_HEADS_STRIDE: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDX64: tl.constexpr,
):
    t = tl.program_id(0)
    # Token offsets in int64: at h=128 the q offset t*H*D_QK passes 2^31 from
    # t=29128 and the output offset from t=32768, wrapping to another token.
    t64 = t.to(tl.int64)
    D_TAIL: tl.constexpr = D_QK - D_V

    h = tl.arange(0, BLOCK_H)
    hmask = h < H
    dv = tl.arange(0, D_V)
    dt = tl.arange(0, D_TAIL)

    qb = q_ptr + t64 * Q_HEADS_STRIDE * D_QK
    q_main = tl.load(
        qb + h[None, :] * D_QK + dv[:, None], mask=hmask[None, :], other=0.0
    )
    q_tail = tl.load(
        qb + h[None, :] * D_QK + (D_V + dt)[:, None], mask=hmask[None, :], other=0.0
    )

    m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([D_V, BLOCK_H], tl.float32)

    n = tl.arange(0, BLOCK_N)
    k_len = tl.load(len_ptr + t)
    for k0 in tl.range(0, k_len, BLOCK_N):
        idx = tl.load(idx_ptr + t64 * topk + k0 + n, mask=(k0 + n) < k_len, other=-1)
        valid = idx >= 0
        if IDX64:
            row = tl.where(valid, idx, 0).to(tl.int64)
        else:
            row = tl.where(valid, idx, 0)
        kb = kv_ptr + row[:, None] * D_QK
        kv_main = tl.load(kb + dv[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(kb + (D_V + dt)[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(kv_main, q_main, max_num_imprecise_acc=512)
        # Materialize tail result before adding main accumulator. The identity
        # inline op prevents dot+acc folding that emits FADD before WGMMA wait.
        qk_tail = tl.dot(kv_tail, q_tail, max_num_imprecise_acc=64)
        qk_tail = tl.inline_asm_elementwise(
            "mov.b32 $0, $1;", constraints="=f,f", args=[qk_tail],
            dtype=tl.float32, is_pure=False, pack=1)
        qk = (qk + qk_tail) * sm_scale
        qk = tl.where(valid[:, None], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[None, :])
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha[None, :] + tl.dot(tl.trans(kv_main), p.to(tl.float8e4nv), max_num_imprecise_acc=64)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc * (1.0 / l_safe[None, :])
    tl.store(
        o_ptr + t64 * H * D_V + h[None, :] * D_V + dv[:, None],
        acc.to(o_ptr.dtype.element_ty),
        mask=hmask[None, :],
    )
