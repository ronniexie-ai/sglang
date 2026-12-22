"""Default-off full-capacity stable DCP sparse-decode compaction.

Normal execution writes only private index/schedule workspaces. The optional
bounded eager shadow computes both paths against the same live Q/KV/indices,
returns the original output, and never runs inside a CUDA graph.
"""
import json
import logging
import time
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_exec
from sglang.srt.layers.dcp.decode_compaction_plan import make_plan
from sglang.srt.layers.dcp.decode_compaction_abi import validate_baseline_metadata
from sglang.srt.layers.dcp.decode_compaction_kernel import compact
from sglang.srt.layers.dcp.decode_compaction_selector import select_full_topk

logger=logging.getLogger(__name__)
GATE={'atol':.002,'rtol':.02,'normalized_rmse_limit':.005,'lse_abs_limit':.0002}


def initialize(backend, model_runner):
    enabled=envs.SGLANG_ENABLE_DCP_DECODE_COMPACTION.get()
    shadow=envs.SGLANG_DCP_DECODE_COMPACTION_SHADOW.get()
    if not (enabled or shadow) or model_runner.is_draft_worker:
        return None
    if enabled and shadow:
        raise ValueError('C28 production and diagnostic shadow must not be enabled together')
    args=model_runner.server_args
    if shadow and not args.disable_cuda_graph:
        raise ValueError('C28 shadow requires --disable-cuda-graph; graph-captured Python would omit real validation')
    parallel=get_parallel()
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    pool_contract=type(model_runner.req_to_token_pool) is ReqToTokenPool
    supported=(pool_contract and backend.dcp_size==8 and parallel.tp_size==8 and parallel.pp_size==1
        and parallel.nnodes==1 and backend.dsa_decode_impl=='flashmla_kv'
        and backend.flashmla_kv_format=='V32' and backend.dsa_kv_cache_store_fp8
        and backend.physical_page_size==64 and backend.kv_cache_dim==656
        and backend.dsa_index_topk==2048 and backend.num_dcp_q_heads==64
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_exec().overlap.enable_single_batch_overlap
        and not getattr(args,'enable_prefill_two_batch_overlap',False)
        and not getattr(args,'enable_pdmux',False)
        and parallel.dcp_comm_backend=='a2a')
    if not supported:
        logger.warning('C28 decode compaction unavailable for this target configuration; native fallback')
        return None
    device=torch.device(backend.device)
    if device.index is None:device=torch.device('cuda',torch.cuda.current_device())
    props=torch.cuda.get_device_properties(device)
    if (props.major,props.minor)!=(9,0) or 'H20' not in props.name:
        logger.warning('C28 decode compaction unavailable on %s; native fallback',props.name)
        return None
    max_bs=int(model_runner.max_running_requests)
    block=int(backend.speculative_num_draft_tokens or 1)
    rows=sorted(set(range(1,max_bs+1))|{b*block for b in range(1,max_bs+1)})
    rows=[r for r in rows if 0<r<=2*props.multi_processor_count]
    if not rows:
        return None
    state=DecodeCompactionState(device,props.multi_processor_count,rows,enabled,shadow,backend.dcp_rank,block)
    # Runtime ABI checks use the actual installed scheduler, before graph capture.
    # Only small metadata tensors are copied to CPU; this is not model inference.
    from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata
    abi=[]
    for r in sorted(set([min(rows),max(rows)])):
        lens=torch.full((r,),2048,dtype=torch.int32,device=device)
        meta,splits=get_mla_metadata(cache_seqlens=lens,num_q_tokens_per_head_k=64,
            num_heads_k=1,num_heads_q=64,is_fp8_kvcache=True,topk=2048)
        if tuple(meta.shape)!=(state.parts,8):
            raise RuntimeError('C28 installed FlashMLA scheduler shape changed')
        abi.append(validate_baseline_metadata(meta.cpu().tolist(),splits.cpu().tolist(),r,state.parts))
    state.abi=abi
    state.prepare_stream()
    return state


class DecodeCompactionState:
    def __init__(self,device,parts,rows,enabled,shadow,rank,verify_width):
        self.device=device;self.parts=parts;self.rows=tuple(rows)
        self.enabled=enabled;self.shadow=shadow;self.rank=rank;self.verify_width=verify_width
        self.workspaces={};self.engaged=set();self.warned=set();self.abi=[]
        self.done={};self.armed=False
        self.layers=tuple(int(x) for x in envs.SGLANG_DCP_DECODE_COMPACTION_SHADOW_LAYERS.get().split(','))
        self.shadow_dir=None
        if shadow:
            value=envs.SGLANG_DCP_DECODE_COMPACTION_SHADOW_DIR.get()
            if not value:raise ValueError('C28 shadow needs SGLANG_DCP_DECODE_COMPACTION_SHADOW_DIR')
            self.shadow_dir=Path(value);self.shadow_dir.mkdir(parents=True,exist_ok=True)
            for layer in self.layers:self.done[layer]=set()

    def prepare_stream(self):
        sid=torch.cuda.current_stream(self.device).cuda_stream
        if sid in self.workspaces:return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('C28 prepare_stream cannot allocate during CUDA graph capture')
        work={};total=0
        for rows in self.rows:
            plan=make_plan(rows,self.parts)
            indices=torch.empty((rows,1,2048),device=self.device,dtype=torch.int32)
            meta=torch.tensor(plan['metadata'],device=self.device,dtype=torch.int32)
            splits=torch.tensor(plan['num_splits'],device=self.device,dtype=torch.int32)
            counts=torch.empty((rows,),device=self.device,dtype=torch.int32)
            selected_meta=torch.empty_like(meta);selected_splits=torch.empty_like(splits)
            flag=torch.empty((1,),device=self.device,dtype=torch.int32)
            work[rows]=(plan,indices,meta,splits,counts,selected_meta,selected_splits,flag)
            total+=sum(t.numel()*t.element_size() for t in (indices,meta,splits,counts,selected_meta,selected_splits,flag))
        self.workspaces[sid]=work
        logger.info('C28 decode compaction prepared rank=%d rows=%s parts=%d bytes=%d shadow=%s enabled=%s stream=%d selector=full_topk_gpu_v2 threshold=2048 pool=ReqToTokenPool_slot0',
            self.rank,list(self.rows),self.parts,total,self.shadow,self.enabled,sid)

    def eligible(self,q,kv,indices,meta,splits,forward_batch):
        mode=forward_batch.forward_mode
        width=self.verify_width if mode.is_target_verify() else 1
        contexts=forward_batch.seq_lens;requests=forward_batch.req_pool_indices
        routing_ok=(contexts is not None and requests is not None
            and contexts.dtype==requests.dtype==torch.int64
            and contexts.is_contiguous() and requests.is_contiguous()
            and contexts.device==requests.device==self.device
            and q.shape[0]%width==0
            and contexts.shape==requests.shape==(q.shape[0]//width,))
        return (routing_ok and (mode.is_decode() or mode.is_target_verify())
            and q.dtype==torch.bfloat16 and tuple(q.shape[1:])==(1,64,576)
            and q.is_contiguous() and q.device==self.device
            and kv.dtype in (torch.uint8,torch.int8,torch.float8_e4m3fn)
            and kv.ndim==4 and tuple(kv.shape[1:])==(64,1,656)
            and kv.stride()==(64*656,656,656,1)
            and indices.dtype==torch.int32 and indices.is_contiguous()
            and tuple(indices.shape)==(q.shape[0],1,2048)
            and tuple(meta.shape)==(self.parts,8) and meta.dtype==torch.int32
            and meta.is_contiguous() and splits.dtype==torch.int32 and splits.is_contiguous()
            and splits.shape==(q.shape[0]+1,) and q.shape[0] in self.rows)

    def workspace(self,rows):
        sid=torch.cuda.current_stream(self.device).cuda_stream
        if sid not in self.workspaces:
            if torch.cuda.is_current_stream_capturing():
                if sid not in self.warned:
                    logger.warning('C28 capture stream unprepared rank=%d rows=%d; native fallback',self.rank,rows)
                    self.warned.add(sid)
                return None
            self.prepare_stream()
        return self.workspaces[sid].get(rows)

    def apply(self,indices,original_meta,original_splits,forward_batch,workspace):
        plan,out,meta,splits,counts,selected_meta,selected_splits,flag=workspace
        compact(indices,out,meta,counts,plan)
        # Dynamic GPU choice on replay. Never overwrite the compact plan's
        # fixed fields with original metadata; a later long batch reuses them.
        select_full_topk(indices,out,meta,splits,original_meta,original_splits,
            selected_meta,selected_splits,forward_batch.seq_lens,
            forward_batch.req_pool_indices,flag)
        return out,selected_meta,selected_splits

    def run(self,native,q,kv,indices,meta,splits,forward_batch,layer_id,metadata,sm_scale):
        if not self.eligible(q,kv,indices,meta,splits,forward_batch):
            key=('guard',tuple(q.shape),str(forward_batch.forward_mode))
            if key not in self.warned:
                logger.warning('C28 guard fallback rank=%d qshape=%s mode=%s',self.rank,tuple(q.shape),forward_batch.forward_mode)
                self.warned.add(key)
            return native(indices,meta,splits)
        workspace=self.workspace(q.shape[0])
        if workspace is None:return native(indices,meta,splits)
        if self.enabled:
            key=(q.shape[0],torch.cuda.is_current_stream_capturing(),forward_batch.seq_lens.numel())
            if key not in self.engaged:
                logger.info('C28 decode compaction engaged rank=%d rows=%d capturing=%s requests=%d selector=full_topk_gpu_v2 threshold=2048',self.rank,*key)
                self.engaged.add(key)
            return native(*self.apply(indices,meta,splits,forward_batch,workspace))
        baseline=native(indices,meta,splits)
        categories=self.shadow_categories(forward_batch,layer_id,q.shape[0],metadata)
        if categories:
            candidate=native(*self.apply(indices,meta,splits,forward_batch,workspace))
            self.check_shadow(q,kv,indices,workspace,baseline,candidate,layer_id,categories,sm_scale,meta,splits,forward_batch)
        return baseline

    def shadow_categories(self,forward_batch,layer_id,rows,metadata):
        if not self.shadow or layer_id not in self.done or not forward_batch.forward_mode.is_target_verify():return []
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('C28 eager shadow unexpectedly reached graph capture')
        # Re-read the arm file: removing it after the diagnostic panel disarms
        # outstanding categories without a restart or environment mutation.
        if not (self.shadow_dir/'ARMED').is_file():return []
        done=self.done[layer_id]
        if len(done)==3:return []
        categories=[]
        if rows<=16 and 'small' not in done:categories.append('small')
        if rows>=80 and 'large' not in done:categories.append('large')
        # Only the diagnostic eager path inspects actual context on CPU.
        if 'long' not in done and int(forward_batch.seq_lens.max().item())>=131072:
            categories.append('long')
        return categories

    @staticmethod
    def output_gate(actual,reference):
        a=actual.float();b=reference.float();diff=(a-b).abs()
        finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        bad=int((diff>GATE['atol']+GATE['rtol']*b.abs()).sum())
        nr=float(torch.sqrt(diff.square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
        return {'passed':finite and bad==0 and nr<=GATE['normalized_rmse_limit'],
                'finite':finite,'elementwise_outside':bad,'normalized_rmse':nr,'max_abs':float(diff.max())}

    def check_shadow(self,q,kv,indices,workspace,baseline,candidate,layer_id,categories,sm_scale,original_meta,original_splits,forward_batch):
        from sglang.srt.layers.dcp.comm import dcp_a2a_lse_reduce
        start=time.monotonic();original_o,original_lse=baseline;candidate_o,candidate_lse=candidate
        plan,packed,compact_meta,compact_splits,counts,meta,splits,selector_flag=workspace
        parallel=get_parallel();group=parallel.dcp_group
        # Eligibility and categories depend only on replicated layer/batch metadata.
        # All ranks execute both diagnostic collectives BEFORE a local numeric failure can raise.
        original_merged=dcp_a2a_lse_reduce(original_o[:,0].contiguous(),original_lse[:,:,0].contiguous(),group,is_lse_base_on_e=True)
        candidate_merged=dcp_a2a_lse_reduce(candidate_o[:,0].contiguous(),candidate_lse[:,:,0].contiguous(),group,is_lse_base_on_e=True)
        local_gate=self.output_gate(candidate_o,original_o)
        merged_gate=self.output_gate(candidate_merged,original_merged)
        has_keys=(counts>0)
        finite_lse=bool(torch.isfinite(original_lse[has_keys]).all() and torch.isfinite(candidate_lse[has_keys]).all())
        lse_diff=float((original_lse[has_keys]-candidate_lse[has_keys]).abs().max()) if bool(has_keys.any()) else 0.
        empty=~has_keys
        empty_ok=bool((original_o[empty]==0).all() and (candidate_o[empty]==0).all()
            and torch.isposinf(original_lse[empty]).all() and torch.isposinf(candidate_lse[empty]).all())
        lse_gate={'passed':finite_lse and empty_ok and lse_diff<=GATE['lse_abs_limit'],
                  'finite_nonempty':finite_lse,'max_abs_nonempty':lse_diff,'empty_original_sentinels':empty_ok}
        passed=local_gate['passed'] and merged_gate['passed'] and lse_gate['passed']
        consensus=torch.tensor([int(passed)],device=q.device,dtype=torch.int32)
        dist.all_reduce(consensus,op=dist.ReduceOp.MIN,group=group.device_group)
        all_passed=bool(consensus.item())
        # Diagnostic eager shadow only; production run never reads this flag on CPU.
        selector_active=bool(selector_flag.item())
        record={'selector_full_topk':selector_active,'selector_version':'full_topk_gpu_v2','rank':self.rank,'layer':layer_id,'rows':q.shape[0],'categories':categories,
                'gate':GATE,'sm_scale':float(sm_scale),'q_dtype':str(q.dtype),'kv_dtype':str(kv.dtype),
                'forward_mode':str(forward_batch.forward_mode),'logical_context_lengths':forward_batch.seq_lens.cpu().tolist(),
                'q_shape':list(q.shape),'kv_shape':list(kv.shape),'kv_stride':list(kv.stride()),
                'local_output':local_gate,'LSE':lse_gate,'merged_output':merged_gate,
                'local_passed':passed,'all_ranks_passed':all_passed,'valid_counts':counts.cpu().tolist(),
                'candidate_schedule':meta.cpu().tolist(),'candidate_num_splits':splits.cpu().tolist(),
                'original_returned':True,'graph_disabled':True,'elapsed_s':time.monotonic()-start,
                'scope':'same live Q/KV/index values; original native output continues model; finite sampled evidence only'}
        name=f'rank{self.rank}_layer{layer_id}_'+ '-'.join(categories)
        # Preserve a bounded real replay sample on failure, and one long layer10 sample on success.
        if not all_passed or (layer_id==10 and 'long' in categories):
            valid_ids=torch.unique(indices[indices>=0]).long()
            record['capture_selected_rows']=int(valid_ids.numel())
            capture_start=time.monotonic()
            payload={'selector_full_topk':selector_active,'req_pool_indices':forward_batch.req_pool_indices.cpu(),'sm_scale':float(sm_scale),'original_metadata':original_meta.cpu(),'original_num_splits':original_splits.cpu(),
                'logical_context_lengths':forward_batch.seq_lens.cpu(),'q_dtype':str(q.dtype),'kv_dtype':str(kv.dtype),'q':q.cpu(),'original_indices':indices.cpu(),'selected_ids':valid_ids.cpu(),
                'selected_kv_bytes':kv.view(-1,656).index_select(0,valid_ids).view(torch.uint8).cpu(),
                'original_o':original_o.cpu(),'candidate_o':candidate_o.cpu(),
                'original_lse':original_lse.cpu(),'candidate_lse':candidate_lse.cpu(),
                'original_merged':original_merged.cpu(),'candidate_merged':candidate_merged.cpu(),
                'metadata':meta.cpu(),'num_splits':splits.cpu()}
            torch.save(payload,self.shadow_dir/(name+'.pt'))
            record['capture_file']=name+'.pt'
            record['capture_s']=time.monotonic()-capture_start
            record['capture_file_bytes']=(self.shadow_dir/(name+'.pt')).stat().st_size
            record['capture_scope']='selected raw656B token rows only; exact original address mapping; numerical replay, not original locality timing'
        record['elapsed_s']=time.monotonic()-start
        (self.shadow_dir/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        logger.info('C28 shadow rank=%d layer=%d rows=%d categories=%s passed=%s local_nrmse=%.9g merged_nrmse=%.9g',
            self.rank,layer_id,q.shape[0],categories,all_passed,local_gate['normalized_rmse'],merged_gate['normalized_rmse'])
        if not all_passed:
            # Do not let a fast rank's exception terminate peers still writing
            # failure evidence. This barrier is outside all success/perf paths.
            dist.barrier(group=group.cpu_group)
            raise RuntimeError('C28 real attention numerical gate failed; every rank completed diagnostics before abort')
        self.done[layer_id].update(categories)
