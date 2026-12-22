"""GPU-only whole-batch selection; original/compact metadata remain read-only."""
import triton
import triton.language as tl


@triton.jit
def _select(OriginalIndices, CompactIndices, CompactMeta, CompactSplits,
            OriginalMeta, OriginalSplits, SelectedMeta, SelectedSplits,
            Contexts, ReqIds, Flag,
            REQUESTS:tl.constexpr, CTX_BLOCK:tl.constexpr,
            ROWS:tl.constexpr, META_WORDS:tl.constexpr,
            META_BLOCK:tl.constexpr, SPLIT_BLOCK:tl.constexpr):
    row=tl.program_id(0)
    r=tl.arange(0,CTX_BLOCK)
    req=tl.load(ReqIds+r,r<REQUESTS,other=0)
    ctx=tl.load(Contexts+r,r<REQUESTS,other=0)
    active=req>0
    enabled=(tl.sum(active.to(tl.int32),0)>0)&(tl.sum((active&(ctx<2048)).to(tl.int32),0)==0)&(tl.sum((req<0).to(tl.int32),0)==0)
    # Per-program uniform condition. In the fast path no second index copy.
    if not enabled:
        pos=tl.arange(0,2048)
        value=tl.load(OriginalIndices+row*2048+pos)
        tl.store(CompactIndices+row*2048+pos,value)
    if row==0:
        m=tl.arange(0,META_BLOCK)
        original=tl.load(OriginalMeta+m,m<META_WORDS,other=0)
        compact=tl.load(CompactMeta+m,m<META_WORDS,other=0)
        tl.store(SelectedMeta+m,tl.where(enabled,compact,original),m<META_WORDS)
        s=tl.arange(0,SPLIT_BLOCK)
        original_s=tl.load(OriginalSplits+s,s<ROWS+1,other=0)
        compact_s=tl.load(CompactSplits+s,s<ROWS+1,other=0)
        tl.store(SelectedSplits+s,tl.where(enabled,compact_s,original_s),s<ROWS+1)
        tl.store(Flag,enabled.to(tl.int32))


def select_full_topk(original_indices,compact_indices,compact_meta,compact_splits,
                     original_meta,original_splits,selected_meta,selected_splits,
                     contexts,req_ids,flag):
    rows=original_indices.shape[0]
    requests=contexts.numel()
    assert requests==req_ids.numel() and requests>0
    assert original_indices.shape==compact_indices.shape
    assert original_meta.shape==compact_meta.shape==selected_meta.shape
    assert original_splits.shape==compact_splits.shape==selected_splits.shape==(rows+1,)
    _select[(rows,)](original_indices,compact_indices,compact_meta,compact_splits,
        original_meta,original_splits,selected_meta,selected_splits,contexts,req_ids,flag,
        REQUESTS=requests,CTX_BLOCK=triton.next_power_of_2(requests),ROWS=rows,
        META_WORDS=original_meta.numel(),META_BLOCK=triton.next_power_of_2(original_meta.numel()),
        SPLIT_BLOCK=triton.next_power_of_2(rows+1),num_warps=4)
