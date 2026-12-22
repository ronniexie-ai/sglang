"""Validate the installed scheduler's actual tensors before custom metadata use.

Stdlib only. Reads the first seven fields according to the proposed native ABI;
the eighth is alignment padding and is intentionally not interpreted.
"""

def validate_baseline_metadata(metadata, num_splits, rows, parts, topk=2048):
    def require(ok,message):
        if not ok:raise ValueError('Installed FlashMLA scheduler ABI gate: '+message)
    require(topk==2048,'this screen only proves full2048 rows')
    tiles=topk//64
    require(len(metadata)==parts,'partition count')
    require(all(isinstance(m,list) and len(m)==8 for m in metadata),'8 int32 fields per part')
    require(all(isinstance(v,int) for m in metadata for v in m),'integer metadata')
    require(len(num_splits)==rows+1 and all(isinstance(v,int) for v in num_splits),'split prefix shape/type')
    require(num_splits[0]==0,'split prefix must start0')
    require(all(1<=num_splits[r+1]-num_splits[r]<=parts for r in range(rows)),'positive bounded split count per row')
    require(num_splits[-1]<=rows+parts,'split total fits native scratch allocation')
    writers=[[] for _ in range(rows)];inactive=[]
    for part,m in enumerate(metadata):
        begin,end,start,stop,first_split,first_flag,last_flag=m[:7]
        require(begin>=0,f'part{part} negative begin request')
        if begin>=rows:
            inactive.append(part)
            continue # Native returns before reading any other field in this part.
        require(begin<=end<rows,f'part{part} request range')
        require(0<=start<tiles and 0<stop<=tiles,f'part{part} boundary blocks')
        require(first_split>=0,f'part{part} negative split ordinal')
        require(first_flag in (0,1) and last_flag in (0,1),f'part{part} split flags')
        require(begin!=end or first_flag==last_flag,f'part{part} single-row flags must agree')
        for row in range(begin,end+1):
            lo=start if row==begin else 0
            hi=stop if row==end else tiles
            require(lo<hi,f'part{part}/row{row} empty or reversed range')
            no_split=(not first_flag) if row==begin else ((not last_flag) if row==end else True)
            ordinal=first_split if row==begin else 0
            writers[row].append({'part':part,'lo':lo,'hi':hi,'no_split':no_split,'ordinal':ordinal,
                                 'scratch_idx':num_splits[row]+ordinal})
    all_scratch=set();max_splits=0
    for row,entries in enumerate(writers):
        expected=num_splits[row+1]-num_splits[row];max_splits=max(max_splits,expected)
        require(len(entries)==expected,f'row{row} writer count disagrees with num_splits')
        ordered=sorted(entries,key=lambda e:e['lo']);next_block=0
        for entry in ordered:
            require(entry['lo']==next_block,f'row{row} block gap/overlap')
            next_block=entry['hi']
        require(next_block==tiles,f'row{row} incomplete0..32 coverage')
        require(sorted(e['ordinal'] for e in entries)==list(range(expected)),f'row{row} missing/duplicate split ordinal')
        require(all(e['no_split']==(expected==1) for e in entries),f'row{row} split flags disagree with writer count')
        for ordinal,entry in enumerate(ordered):
            require(entry['ordinal']==ordinal,f'row{row} split ordinal does not follow block order')
            idx=entry['scratch_idx']
            require(num_splits[row]<=idx<num_splits[row+1],f'row{row} scratch index outside row slice')
            require(idx not in all_scratch,f'row{row} duplicate scratch slot')
            all_scratch.add(idx)
    require(all_scratch==set(range(num_splits[-1])),'scratch slot gaps')
    return {'passed':True,'rows':rows,'parts':parts,'active_parts':parts-len(inactive),
            'inactive_parts':len(inactive),'total_logical_writer_slots':num_splits[-1],
            'max_splits_per_row':max_splits,'coverage':'every row exactly0..32 blocks',
            'writer_offsets':'unique complete per-row native num_splits ranges; direct single-writer rows included logically',
            'ignored':'alignment padding for all parts; trailing fields of inactive parts because native returns first',
            'scope':'behavioral consistency of observed installed scheduler tensors with proposed field ABI; not binary/source identity'}
