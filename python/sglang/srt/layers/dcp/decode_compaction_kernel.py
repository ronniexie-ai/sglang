"""Stable full-capacity compaction and dynamic native FlashMLA metadata."""
import triton
import triton.language as tl

@triton.jit
def compact_and_update(Indices, Compact, Metadata, Counts,
                       SPLITS:tl.constexpr, PAIRED:tl.constexpr, TOPK:tl.constexpr=2048):
    row=tl.program_id(0)
    pos=tl.arange(0,TOPK)
    val=tl.load(Indices+row*TOPK+pos)
    valid=val>=0
    count=tl.sum(valid.to(tl.int32),0)
    prefix=tl.cumsum(valid.to(tl.int32),0)-1
    blocks=tl.maximum(SPLITS,(count+63)//64)
    suffix=(row<2*PAIRED)&(row%2==0)
    offset=tl.where(suffix,(TOPK//64-blocks)*64,0)
    tl.store(Compact+row*TOPK+pos,-1)
    # All lanes finish padding before stable scatter targets other lanes' slots.
    tl.debug_barrier()
    tl.store(Compact+row*TOPK+offset+prefix,val,valid)
    tl.store(Counts+row,count)
    if SPLITS>1:
        for split in tl.static_range(SPLITS):
            base=(row*SPLITS+split)*8
            tl.store(Metadata+base+2,split*blocks//SPLITS)
            tl.store(Metadata+base+3,(split+1)*blocks//SPLITS)
    else:
        if row<2*PAIRED:
            base=(row//2)*8
            if row%2==0:tl.store(Metadata+base+2,TOPK//64-blocks)
            else:tl.store(Metadata+base+3,blocks)
        else:tl.store(Metadata+(row-PAIRED)*8+3,blocks)

def compact(indices, out, metadata, counts, plan):
    compact_and_update[(plan['rows'],)](indices,out,metadata,counts,
                                      SPLITS=plan['splits'],PAIRED=plan['paired'],
                                      num_warps=4)
