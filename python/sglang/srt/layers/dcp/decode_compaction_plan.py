"""Pure-Python schedule geometry. No tensor/GPU imports."""
TOPK=2048
TILE=64

def make_plan(rows, parts):
    assert 0 < rows <= 2*parts
    splits=min(4,parts//rows) if rows<=parts else 1
    paired=max(0,rows-parts)
    meta=[[rows,rows,0,0,0,0,0,0] for _ in range(parts)]
    if rows<=parts:
        for r in range(rows):
            for j in range(splits):
                meta[r*splits+j]=[r,r,0,0,j,int(splits>1),int(splits>1),0]
    else:
        for j in range(paired):meta[j]=[2*j,2*j+1,0,0,0,0,0,0]
        for r in range(2*paired,rows):meta[r-paired]=[r,r,0,0,0,0,0,0]
    return dict(rows=rows,parts=parts,splits=splits,paired=paired,metadata=meta,
                num_splits=[r*splits for r in range(rows+1)])

def row_geometry(plan, row, count):
    assert 0<=count<=TOPK
    s=plan['splits']; paired=plan['paired']; n=max(s,(count+TILE-1)//TILE)
    suffix=row<2*paired and row%2==0
    offset=(TOPK//TILE-n)*TILE if suffix else 0
    if s>1:
        writes=[(row*s+j,2,j*n//s) for j in range(s)]
        writes += [(row*s+j,3,(j+1)*n//s) for j in range(s)]
    elif row<2*paired:
        writes=[(row//2,2,TOPK//TILE-n)] if suffix else [(row//2,3,n)]
    else:writes=[(row-paired,3,n)]
    return offset,n,writes
