"""DeepSeek hyper-connection reads, updates and operand row transport."""

from functools import partial
import weakref

import msgspec
import torch

from sglang.kernels.ops.dsv4_fast_triton_launch import (
    cached_validated_env,
    fast_launch_active,
)
from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx
from sglang.srt.layers.layer_boundary.contracts import BatchVariant, ReadoutFusion
from sglang.srt.layers.layer_boundary.factories import declare_attn, declare_ffn
from sglang.srt.layers.layer_boundary.facts import ReadFacts, UpdateFacts
from sglang.srt.layers.layer_boundary.layout import (
    Layout,
    SumGroup,
    TokenAxis,
    _sum_group,
)
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual import PendingUpdateRead
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.row_transport import (
    ComputeTransport,
    RowTransport,
    TransportRows,
)
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    post_experts_output_is_complete,
)
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    can_fuse_all_reduce,
)
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common.moe_transport import (
    MoeFinalize,
    MoeRowTransport,
)
from sglang.srt.models.deepseek_v2 import MoEOutput
from sglang.srt.models.deepseek_v4_cp_prefill import cp_tp1_local_shared_active
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported

_is_gfx95_supported = is_gfx95_supported()


def _load_d1_fused_rmsnorm_block32_enabled() -> bool:
    from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
        h200_d1_fused_rmsnorm_block32_quant_enabled,
    )

    return bool(h200_d1_fused_rmsnorm_block32_quant_enabled())


def _load_w13_d1_cuda_boundary_master_and_helpers():
    from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
        W10DeferredSlotsOutput,
        W13BoundaryPlan,
        can_use_w13_d1_norm,
        get_frozen_w13_boundary_config,
        is_h200_d1_cuda_boundary_batch_eligible,
        w13_d1_cuda_boundary_fusion_enabled,
    )

    frozen = get_frozen_w13_boundary_config()
    master = (
        bool(frozen.master_enabled)
        if frozen is not None
        else bool(w13_d1_cuda_boundary_fusion_enabled())
    )
    return (
        master,
        W10DeferredSlotsOutput,
        W13BoundaryPlan,
        can_use_w13_d1_norm,
        is_h200_d1_cuda_boundary_batch_eligible,
    )


def _load_w13_d1_cuda_boundary_ffn_enabled() -> bool:
    from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
        get_frozen_w13_boundary_config,
        w13_d1_cuda_boundary_ffn_enabled,
    )

    frozen = get_frozen_w13_boundary_config()
    if frozen is not None:
        return bool(frozen.master_enabled and frozen.ffn_enabled)
    return bool(w13_d1_cuda_boundary_ffn_enabled())


def _load_w13_d1_cuda_boundary_attn_enabled() -> bool:
    from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
        get_frozen_w13_boundary_config,
        w13_d1_cuda_boundary_attn_enabled,
    )

    frozen = get_frozen_w13_boundary_config()
    if frozen is not None:
        return bool(frozen.master_enabled and frozen.attn_enabled)
    return bool(w13_d1_cuda_boundary_attn_enabled())


class LayerCall(msgspec.Struct, frozen=True):
    input_ids: object = None
    input_ids_global: object = None
    allow_cross_layer_fusion: bool = True
    tbo: bool = False
    tbo_subbatch_index: object = None


class ReadState(msgspec.Struct):
    """The source residual and coefficients of one sublayer invocation."""

    streams: torch.Tensor
    post: object = None
    comb: object = None
    quantized: object = None
    quantized_source_ref: object = None
    stats: object = None
    stats_stream: object = None
    call: object = None


class HcUpdate:
    bind = None
    replay_update = None
    is_plain_add = False
    outlives_layer = True
    quantized_sum = False

    def __init__(self, layer, attention, *, applied_at_exit=False):
        self.layer = layer
        self.attention = attention
        self.applied_at_exit = applied_at_exit
        self.writes_stream = False

    def slice_residual_attn_tp(self, residual):
        raise NotImplementedError("mHC coefficients remain on their source rows")

    def gather_residual_attn_tp(self, residual):
        raise NotImplementedError("mHC coefficients remain on their source rows")

    def post(self, output, state, *, next=None, w13_boundary=None):
        if not self.layer.boundary_pre_from_prev:
            from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
                W10DeferredSlotsOutput,
            )

            if isinstance(output, W10DeferredSlotsOutput):
                output = output.complete()
            return self.layer.hc_post(output, state.streams, state.post, state.comb)
        hc = self.layer.attn_hc if self.attention else self.layer.ffn_hc
        if self.attention:
            return mhc.run_attn_post(
                hc,
                output,
                state.streams,
                stats_stream=state.stats_stream,
                next=next,
                world_size=self.layer.self_attn.attn_tp_size,
                precomputed=state.stats,
                w13_boundary=w13_boundary,
            )
        return mhc.run_moe_post(
            hc,
            output,
            state.streams,
            stats_stream=state.stats_stream,
            next=next if state.call.allow_cross_layer_fusion else None,
            world_size=self.layer.mlp.tp_size,
            precomputed=state.stats,
            w13_boundary=w13_boundary,
        )

    def update(self, output, state):
        return self.post(output, state)


class HcRead:
    is_plain_norm = False
    reads_before_dp_gather = True
    reads_after_attn_tp_gather = True
    gathering_reads = ()

    def __init__(self, layer, attention):
        self.layer = layer
        self.attention = attention
        self.completing_fusions = tuple(
            ReadoutFusion(
                group,
                self._complete_read,
                reads=True,
                carried=True,
                accepts_update=lambda update: isinstance(update, HcUpdate),
            )
            for group in (SumGroup.ATTN_TP, SumGroup.MOE_OUTPUT)
        )

    def bind(self, batch, call):
        return HcReadCall(self, batch, call)

    @staticmethod
    def init_residual(hidden_states):
        return hidden_states

    def _complete_read(self, output, state, batch, norm, *, update, read_context=None):
        if not self.layer.boundary_pre_from_prev:
            return None
        from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
            W10DeferredSlotsOutput,
        )

        if isinstance(output, MoeFinalize):
            if output.pieces is None:
                return None
            output = output.pieces
        elif isinstance(output, UnreducedOutput):
            if not update.attention:
                return None
            output = mhc.AttnOutput(output.partial)
        elif isinstance(output, W10DeferredSlotsOutput):
            if update.attention:
                return None
        else:
            return None
        call = read_context if read_context is not None else state.call
        read = self.bind(batch, call)
        w13_boundary = read._w13_boundary_plan(
            state.streams, update, output, producer_call=state.call
        )
        return read._after_post(
            update.post(
                output, state, next=read.next_boundary, w13_boundary=w13_boundary
            ),
            norm,
        )


class HcReadCall(HcRead):
    def __init__(self, spec, batch, call):
        self.spec = spec
        self.layer = spec.layer
        self.attention = spec.attention
        self.batch = batch
        self.call = call
        self.completing_fusions = tuple(
            msgspec.structs.replace(
                f, run=partial(spec._complete_read, read_context=call)
            )
            for f in spec.completing_fusions
        )

    def bind(self, batch, call=None):
        if batch is not self.batch or (call is not None and call is not self.call):
            raise ValueError("an invocation read cannot bind another call")
        return self

    @property
    def next_boundary(self):
        if not self.layer.boundary_mhc_fusions or (
            self.attention and self.layer.engram is not None
        ):
            return None
        hc = self.layer.attn_hc if self.attention else self.layer.ffn_hc
        return mhc.make_boundary(
            self.layer.input_layernorm
            if self.attention
            else self.layer.post_attention_layernorm,
            accepts_mxfp8=self.attention
            and self.layer.self_attn.accepts_mxfp8_swizzled_input(),
            hc=hc,
            accepts_mxfp8_deepgemm=self.attention
            and self.layer.self_attn.accepts_deepgemm_mxfp8_input(),
            mega_moe_input=(
                None
                if self.attention
                else mhc.mega_moe_input_of(self.layer, self.batch)
            ),
        )

    def _after_post(self, residual, norm):
        return self.read(residual, norm)

    def _can_consume_d1_block32_prequant(self, streams) -> bool:
        """True iff this boundary's downstream linear safely consumes block-32 ue8m0 prequant."""
        from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
            is_h200_132sm_sm90_device,
            is_h200_d1_decode_forward_batch,
            linear_accepts_h200_block32_ue8m0_prequant,
        )

        if getattr(self.call, "tbo", False):
            return False
        if not is_h200_d1_decode_forward_batch(self.batch):
            return False
        num_rows = int(streams.shape[0])
        if num_rows <= 0 or not is_h200_132sm_sm90_device(streams.device):
            return False
        layer = self.layer
        if self.attention:
            attn = layer.self_attn
            if attn.accepts_mxfp8_swizzled_input():
                return False
            if getattr(attn, "head_a2a", False):
                return False
            # DSpark draft attention short-circuits on IDLE ranks without running projections.
            if (
                getattr(self.batch, "forward_mode", None) is not None
                and self.batch.forward_mode.is_idle()
                and not getattr(attn, "fuse_wqa_wkv", False)
                and getattr(attn, "compress_ratio", None) == 0
                and getattr(attn, "indexer", None) is None
            ):
                return False
            if getattr(attn, "fuse_wqa_wkv", False):
                return linear_accepts_h200_block32_ue8m0_prequant(
                    getattr(attn, "wqkv_a", None), m=num_rows, expected_k=5120
                )
            return linear_accepts_h200_block32_ue8m0_prequant(
                getattr(attn, "wq_a", None), m=num_rows, expected_k=5120
            ) and linear_accepts_h200_block32_ue8m0_prequant(
                getattr(attn, "wkv", None), m=num_rows, expected_k=5120
            )
        # FFN boundary (post_attention_layernorm): emit dual (y_bf16, Block32PreQuant)
        # ONLY when shared_experts will execute on local_hidden (same M_loc rows).
        # Skip when W9 Hybrid routes M < fp8_ag_min_rows to TP8 on gathered global_hidden.
        mlp = getattr(layer, "mlp", None)
        shared = getattr(mlp, "shared_experts", None) if mlp is not None else None
        if (
            mlp is None
            or shared is None
            or not get_moe_a2a_backend().is_none()
            or get_parallel().attn_dp_size <= 1
        ):
            return False
        from sglang.srt.models.deepseek_common.moe_transport import (
            shared_expert_runs_locally,
            will_use_d1_hybrid_tp8_shared,
        )

        if not shared_expert_runs_locally(mlp):
            return False
        if will_use_d1_hybrid_tp8_shared(mlp, num_rows, self.batch):
            return False
        if getattr(shared, "_enable_nvfp4_gemm_swiglu_fusion", False) or getattr(
            shared, "use_fused_clamp_act_mul", False
        ):
            return False
        return linear_accepts_h200_block32_ue8m0_prequant(
            getattr(shared, "gate_up_proj", None), m=num_rows, expected_k=5120
        )

    def _should_fuse_d1_block32_norm_quant(self, streams) -> bool:
        """True iff this boundary read may fuse RMSNorm + block-32 ue8m0 quant (#50)."""
        if fast_launch_active():
            if not cached_validated_env(
                "boundary_d1_fused_rmsnorm_block32",
                _load_d1_fused_rmsnorm_block32_enabled,
            ):
                return False
            return self._can_consume_d1_block32_prequant(streams)

        from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
            h200_d1_fused_rmsnorm_block32_quant_enabled,
        )

        if not h200_d1_fused_rmsnorm_block32_quant_enabled():
            return False
        return self._can_consume_d1_block32_prequant(streams)

    def _w13_boundary_plan(self, streams, update, output, *, producer_call=None):
        """Return a Wave 13 1-pass CUDA boundary fusion plan for this seam, or None."""
        is_ffn_exit = not update.attention
        if fast_launch_active():
            (
                w13_master,
                W10DeferredSlotsOutput,
                W13BoundaryPlan,
                can_use_w13_d1_norm,
                is_h200_d1_cuda_boundary_batch_eligible,
            ) = cached_validated_env(
                "boundary_w13_d1_cuda_master_and_helpers",
                _load_w13_d1_cuda_boundary_master_and_helpers,
            )
            if not w13_master:
                return None
            if self.attention != is_ffn_exit:
                return None
            if is_ffn_exit:
                if not cached_validated_env(
                    "boundary_w13_d1_cuda_ffn",
                    _load_w13_d1_cuda_boundary_ffn_enabled,
                ):
                    return None
            else:
                if not cached_validated_env(
                    "boundary_w13_d1_cuda_attn",
                    _load_w13_d1_cuda_boundary_attn_enabled,
                ):
                    return None
        else:
            from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
                W10DeferredSlotsOutput,
                W13BoundaryPlan,
                can_use_w13_d1_norm,
                is_h200_d1_cuda_boundary_batch_eligible,
                w13_d1_cuda_boundary_attn_enabled,
                w13_d1_cuda_boundary_ffn_enabled,
                w13_d1_cuda_boundary_fusion_enabled,
            )

            if not w13_d1_cuda_boundary_fusion_enabled():
                return None
            if self.attention != is_ffn_exit:
                return None
            if is_ffn_exit:
                if not w13_d1_cuda_boundary_ffn_enabled():
                    return None
            else:
                if not w13_d1_cuda_boundary_attn_enabled():
                    return None
        if getattr(self.call, "tbo", False) or getattr(producer_call, "tbo", False):
            return None
        layer = self.layer
        if (
            not layer.boundary_pre_from_prev
            or layer.hc_cfg.sm90 is None
            or not update.layer.boundary_pre_from_prev
            or update.layer.hc_cfg.sm90 is None
        ):
            return None
        if not is_ffn_exit and update.layer is not layer:
            return None
        # Never cross an Engram seam (L0->L1, L13->L14): Engram rewrites R before Attn.
        if self.attention and layer.engram is not None:
            return None
        if is_ffn_exit:
            allow_cross = (
                True
                if producer_call is None
                else bool(getattr(producer_call, "allow_cross_layer_fusion", False))
            )
            if not allow_cross:
                # Allow consecutive DSpark draft stages (S0->S1, S1->S2) only.
                prev_stage = getattr(update.layer, "stage_id", None)
                next_stage = getattr(layer, "stage_id", None)
                if prev_stage is None or next_stage != prev_stage + 1:
                    return None
        if self.attention and (
            (
                callable(getattr(layer.self_attn, "accepts_mxfp8_swizzled_input", None))
                and layer.self_attn.accepts_mxfp8_swizzled_input()
            )
            or (
                callable(getattr(layer.self_attn, "accepts_deepgemm_mxfp8_input", None))
                and layer.self_attn.accepts_deepgemm_mxfp8_input()
            )
        ):
            return None
        if not self.attention and mhc.mega_moe_input_of(layer, self.batch) is not None:
            return None
        if not isinstance(output, (torch.Tensor, W10DeferredSlotsOutput)):
            return None
        if not is_h200_d1_cuda_boundary_batch_eligible(self.batch, streams):
            return None
        norm = (
            layer.input_layernorm
            if self.attention
            else layer.post_attention_layernorm
        )
        if not can_use_w13_d1_norm(norm, streams.device):
            return None
        emit_block32 = self._can_consume_d1_block32_prequant(streams)
        return W13BoundaryPlan(
            norm=norm,
            emit_block32=emit_block32,
            is_ffn_exit=is_ffn_exit,
        )

    def read(
        self,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError("mHC read supplies its own projection format")
        layer = self.layer
        if layer.boundary_pre_from_prev:
            if not isinstance(residual, mhc.HcState):
                residual = mhc.HcState(residual)
            streams = residual.residual
            stream = (
                layer.hc_stats_stream
                if mhc.use_stats_stream(layer.hc_cfg, self.batch, streams)
                else None
            )
            mhc.fork_stats_stream(stream)
            use_mxfp8 = self.attention and layer.self_attn.accepts_mxfp8_swizzled_input()
            shortcut_is_block32 = False
            if isinstance(residual.input, mhc.HcQuantized):
                from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
                    Block32PreQuant,
                )

                shortcut_is_block32 = isinstance(residual.input.pair, Block32PreQuant)
            use_block32 = (
                False
                if use_mxfp8
                else (
                    True
                    if shortcut_is_block32
                    else self._should_fuse_d1_block32_norm_quant(streams)
                )
            )
            quantized = [] if (use_mxfp8 or use_block32) else None
            hc = layer.attn_hc if self.attention else layer.ffn_hc
            x = mhc.combine(hc, residual, quantized, block32_quant=use_block32)
            stats = residual.stats
            residual.release()
            q_out = quantized[0] if quantized else None
            q_src_ref = None
            if q_out is not None and x is not None:
                try:
                    q_src_ref = weakref.ref(x)
                except TypeError:
                    q_src_ref = None
            return x, ReadState(
                streams,
                quantized=q_out,
                quantized_source_ref=q_src_ref,
                stats=stats,
                stats_stream=stream,
                call=self.call,
            )
        fn, scale, base = self._parameters()
        x, post, comb, norm_fused = layer.hc_pre(
            residual,
            fn,
            scale,
            base,
            norm=norm if layer.boundary_mhc_fusions else None,
            forward_batch=self.batch,
        )
        quantized = None
        if not norm_fused:
            if self.attention:
                x, quantized = layer._input_norm(
                    x, allow_aiter_quant=_is_gfx95_supported
                )
            else:
                x = norm(x)
        return x, ReadState(residual, post, comb, quantized, call=self.call)

    def _parameters(self):
        layer = self.layer
        if self.attention:
            return layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
        return layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base

    def update_and_read(self, update, value, residual, norm, **kwargs):
        if not isinstance(update, HcUpdate):
            raise TypeError("mHC read requires its producer's update")
        if self.layer.boundary_pre_from_prev:
            w13_boundary = self._w13_boundary_plan(
                residual.streams, update, value, producer_call=residual.call
            )
            return self.read(
                update.post(
                    value,
                    residual,
                    next=self.next_boundary,
                    w13_boundary=w13_boundary,
                ),
                norm,
            )
        layer = self.layer
        if layer.boundary_mhc_fusions and layer.use_fused_mhc_post_pre:
            from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
                apply_mhc_post_pre_boundary,
            )

            fn, scale, base = self._parameters()
            cached = (
                layer._input_layernorm_weight_bf16
                if self.attention
                else layer._post_attention_layernorm_weight_bf16
            )
            fused = apply_mhc_post_pre_boundary(
                value,
                residual.streams,
                residual.post,
                residual.comb,
                fn,
                scale,
                base,
                layer.hc_mult,
                layer.rms_norm_eps,
                layer.hc_eps,
                mhc.MHC_POST_MULT_VALUE,
                layer.hc_sinkhorn_iters,
                cached if cached is not None else norm.weight.data,
                norm.variance_epsilon,
                fn_transpose=not self.attention,
            )
            if fused is not None:
                streams, x, post, comb, norm_fused = fused
                quantized = None
                if not norm_fused:
                    if self.attention:
                        x, quantized = layer._input_norm(
                            x, allow_aiter_quant=_is_gfx95_supported
                        )
                    else:
                        x = norm(x)
                return x, ReadState(streams, post, comb, quantized, call=self.call)
        return self.read(update.update(value, residual), norm)


class FinalRead(PendingUpdateRead):
    bind = None

    @staticmethod
    def _complete(output, residual, batch, norm, *, update):
        if (
            not isinstance(output, MoeFinalize)
            or output.pieces is None
            or not update.layer.boundary_pre_from_prev
        ):
            return None
        return update.post(output.pieces, residual)

    completing_fusions = (
        ReadoutFusion(
            SumGroup.MOE_OUTPUT,
            _complete.__func__,
            reads=True,
            carried=True,
            accepts_update=lambda update: isinstance(update, HcUpdate),
        ),
    )

    @staticmethod
    def accepts_pending_update(update):
        return isinstance(update, HcUpdate)

    @staticmethod
    def init_residual(value):
        return value

    @staticmethod
    def read(value, norm):
        return value

    @staticmethod
    def update_and_read(update, value, residual, norm):
        return update.update(value, residual)


def materialize(hidden_states, batch, *, consume=True, next=None, w13_read=None):
    """Read mHC streams at a PP, head, Engram or capture seam."""
    from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
        W10DeferredSlotsOutput,
    )

    stream = residual_batch.stream_of(batch)
    stream.check(hidden_states)
    pending = stream.pending
    if pending is None:
        return hidden_states
    value = pending.for_boundary()
    if isinstance(value, MoeFinalize) and value.pieces is not None:
        result = pending.update.post(value.pieces, stream.residual, next=next)
    elif isinstance(value, UnreducedOutput):
        result = pending.update.post(
            mhc.AttnOutput(value.partial), stream.residual, next=next
        )
    elif isinstance(value, W10DeferredSlotsOutput):
        w13_boundary = (
            w13_read._w13_boundary_plan(
                stream.residual.streams,
                pending.update,
                value,
                producer_call=stream.residual.call,
            )
            if next is not None and w13_read is not None
            else None
        )
        if w13_boundary is not None:
            result = pending.update.post(
                value,
                stream.residual,
                next=next,
                w13_boundary=w13_boundary,
            )
        else:
            result = pending.update.post(
                pending.complete(), stream.residual, next=next
            )
    else:
        completed = pending.complete()
        w13_boundary = (
            w13_read._w13_boundary_plan(
                stream.residual.streams,
                pending.update,
                completed,
                producer_call=stream.residual.call,
            )
            if next is not None and w13_read is not None
            else None
        )
        result = pending.update.post(
            completed,
            stream.residual,
            next=next,
            w13_boundary=w13_boundary,
        )
    if consume:
        stream.write(result)
    return result


def stages(config, layer_id, *, layer=None):
    from sglang.srt.layers.layer_boundary.layout import token_axis_sizes

    ep = not get_moe_a2a_backend().is_none()
    table_attn, table_ffn, overlapped_ffn = {}, {}, {}
    for variant in (BatchVariant.ORDINARY, BatchVariant.CONTEXT_PARALLEL):
        cp = variant is BatchVariant.CONTEXT_PARALLEL
        source = Layout.sharded_over(
            TokenAxis.ATTN_DP,
            *((TokenAxis.ATTN_CP,) if cp else ()),
            axis_sizes=token_axis_sizes(cp_active=cp),
        )
        compute = Layout.sharded_over(
            *(
                (TokenAxis.ATTN_DP, TokenAxis.ATTN_CP)
                if cp and ep
                else ((TokenAxis.ATTN_DP, TokenAxis.ATTN_TP) if ep else ())
            ),
            axis_sizes=token_axis_sizes(cp_active=cp),
        )
        table_attn[variant] = TransportRows(
            source,
            source,
            source,
            SumGroup.ATTN_TP,
            SumGroup.ATTN_CP if get_parallel().attn_cp_size > 1 else None,
        )
        table_ffn[variant] = TransportRows(
            source, compute, source, None if ep else SumGroup.MOE_OUTPUT
        )
        if not cp:
            overlapped_ffn[variant] = TransportRows(
                source,
                source if ep else compute,
                source,
                None if ep else SumGroup.MOE_OUTPUT,
            )
    if layer is None:
        from sglang.srt.models.deepseek_v4 import (
            _is_fused_mhc_post_pre_enabled_xpu,
            is_cross_layer_mhc_fusion_enabled,
        )

        lagged = config.hc_pre_from_prev_sublayer
        fused = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )
    else:
        lagged = layer.boundary_pre_from_prev
        fused = layer.boundary_mhc_fusions and layer.use_fused_mhc_post_pre
    applied = False if lagged else not fused
    if layer is None:
        read = ReadFacts.of(HcRead(None, True))
        au = UpdateFacts.of(HcUpdate(None, True))
        fu = UpdateFacts.of(HcUpdate(None, False, applied_at_exit=applied))
    else:
        read = HcRead(layer, True)
        au = HcUpdate(layer, True)
        fu = HcUpdate(layer, False, applied_at_exit=applied)
    for variant in (BatchVariant.UNPADDED, BatchVariant.INPUT_SCATTERED):
        table_attn[variant] = table_attn[BatchVariant.ORDINARY]
        table_ffn[variant] = table_ffn[BatchVariant.ORDINARY]
    # TBO keeps source rows until expert dispatch, including an uneven final
    # microbatch. It does not shard these rows across attention TP.
    overlapped_ffn[BatchVariant.UNPADDED] = overlapped_ffn[BatchVariant.ORDINARY]
    return (
        declare_attn(
            read=read,
            update=au,
            gathers_attn_tp_input=False,
            row_transport=RowTransport(
                table_attn,
                layer._bind_attention_transport if layer is not None else None,
            ),
        ),
        declare_ffn(
            sparse=True,
            read=HcRead(layer, False) if layer is not None else read,
            update=fu,
            row_transport=RowTransport(
                table_ffn,
                layer._bind_moe_transport if layer is not None else None,
                overlapped_rows=overlapped_ffn,
            ),
        ),
    )


class AttentionTransport(ComputeTransport):
    def __init__(self, layer, hidden_states, batch, call, rows):
        if rows.source != rows.compute or rows.source != rows.returned:
            raise ValueError("attention transport must preserve its source rows")
        if rows.group is not SumGroup.ATTN_TP or rows.decode_group not in (
            None,
            SumGroup.ATTN_CP,
        ):
            raise ValueError("attention transport does not match its projection groups")
        self.num_rows = hidden_states.shape[0]
        self.rows = rows
        self.input = hidden_states
        self.defers_sum = (
            layer.boundary_mhc_fusions
            and layer.boundary_pre_from_prev
            and layer._can_fuse_attn_mhc
            and can_fuse_all_reduce(hidden_states.shape[0], layer.hc_cfg.hidden)
        )

    def release(self):
        self.input = None

    def prepare_output(self, output):
        self.input = None
        value = output.partial if isinstance(output, mhc.AttnOutput) else output
        if value.shape[0] != self.num_rows:
            raise ValueError("attention output changed its source rows")
        if not isinstance(output, mhc.AttnOutput):
            return output
        ctx = get_cp_decode_attn_tp_ctx()
        group = self.rows.decode_group if ctx.use_decode_attn_tp else self.rows.group
        if group is None:
            raise ValueError("attention output owes no declared transport sum")
        return UnreducedOutput(output.partial, group=_sum_group(group))


class MoeTransport(MoeRowTransport):
    def __init__(self, layer, hidden_states, forward_batch, call, rows):
        self.source_rows = hidden_states.shape[0]
        self.rows = rows
        if (rows.group is None) != (not get_moe_a2a_backend().is_none()):
            raise ValueError("MoE backend does not match its transport output contract")
        cp = TokenAxis.ATTN_CP in rows.source.sharded
        # Under CP>1 TP==CP (PrefillGraph & eager < symm_min_rows) with TP1
        # shared experts opted in, run the replicated shared expert ONCE on this
        # rank's local rows before attn_cp_interleave_gather (avoiding 8x
        # redundant compute on the gathered rows) and add it locally after split.
        cp_shared_local = None
        parallel = get_parallel()
        do_cp_shared_local = (
            cp
            and get_moe_a2a_backend().is_none()
            and parallel.attn_cp_size > 1
            and parallel.attn_dp_size == 1
            and parallel.attn_tp_size == 1
            and parallel.tp_size == parallel.attn_cp_size
            and cp_tp1_local_shared_active(layer.mlp)
        )
        if do_cp_shared_local and hidden_states.shape[0] > 0:
            # When SGLANG_OPT_H200_P_PADDED_HEAD_SYMM_MOE=1 activates inside
            # MoeRowTransport, shared_experts runs asynchronously on alt_stream
            # and fuses into w10_sum_slots_add_pad0; otherwise MoeRowTransport
            # computes it eagerly before attn_cp_interleave_gather as before.
            cp_shared_local = None
        shared_pre_quant = None
        if not cp:
            written = residual_batch.written_residual(forward_batch)
            cand_q = getattr(written, "quantized", None)
            if cand_q is not None:
                from sglang.kernels.ops.quantization.fp8_block32_fused_rmsnorm_quant import (
                    Block32PreQuant,
                )

                src_ref = getattr(written, "quantized_source_ref", None)
                src_matches = src_ref is not None and src_ref() is hidden_states
                if (
                    isinstance(cand_q, Block32PreQuant)
                    and src_matches
                    and cand_q.q.shape == hidden_states.shape
                    and cand_q.q.device == hidden_states.device
                ):
                    shared_pre_quant = cand_q
        super().__init__(
            layer.mlp,
            hidden_states,
            forward_batch,
            call.input_ids,
            call.input_ids_global,
            cp_return_contiguous=layer.config.model_type == "deepseek_v41",
            use_cp=cp,
            moe_gather=not cp
            and TokenAxis.ATTN_DP in rows.source.sharded - rows.compute.sharded,
            attn_scatter=not cp
            and TokenAxis.ATTN_TP in rows.compute.sharded - rows.source.sharded,
            shared_pre_quant=shared_pre_quant,
            do_cp_shared_local=do_cp_shared_local,
        )
        try:
            self._cp_shared_local = (
                None
                if getattr(self, "_use_cp_symm_scatter_rs", False)
                else getattr(self, "_fallback_cp_shared_local", cp_shared_local)
            )
            if do_cp_shared_local:
                self.do_shared_local = True
            self.sum_in_return = self.mlp_reduce_scatter and rows.group is not None
            self.return_moe_output = self.defers_sum = (
                layer.boundary_mhc_fusions
                and layer.boundary_pre_from_prev
                and layer._can_fuse_ffn_mhc
                and can_fuse_all_reduce(self.input.shape[0], layer.hc_cfg.hidden)
                and not self._use_cp
                and not self._use_tp_moe_gather
                and not self._use_tp_attn_a2a_scatter
            )
        except BaseException:
            self.release()
            raise

    def prepare_output(self, hidden_states):
        self.input = None
        if isinstance(hidden_states, MoEOutput):
            if (
                (
                    getattr(self, "_use_d1_scatter_rs", False)
                    or getattr(self, "_use_cp_symm_scatter_rs", False)
                )
                and getattr(self, "_deferred_mul_sum", None) is not None
                and self._deferred_mul_sum.mul_sum_kwargs is not None
                and hidden_states.shared is None
            ):
                # Humming deferred moe_fused_mul_sum: ``routed`` is unwritten and
                # return_output will consume ``_deferred_mul_sum`` directly.
                return hidden_states.routed
            completion = MoeFinalize(hidden_states)
            # Without a declared group, only an a2a combine that already summed
            # the experts finalizes locally; a fallback that did not still owes it.
            summed = self.rows.group is None and post_experts_output_is_complete(
                is_tp_path=False
            )
            return (
                completion.complete(reduce=False)
                if self.mlp_reduce_scatter or summed
                else completion
            )
        if self.rows.group is not None and not self.mlp_reduce_scatter:
            return MoeFinalize(partial=hidden_states)
        return hidden_states

    def return_output(self, hidden_states):
        if self.defers_sum:
            assert self._cp_shared_local is None
            return hidden_states
        value = super().return_output(hidden_states)
        if self._cp_shared_local is not None:
            value = value + self._cp_shared_local[: value.shape[0]]
            self._cp_shared_local = None
        if value.shape[0] != self.source_rows:
            raise ValueError("MoE transport did not return its source rows")
        return value

    def release(self):
        self._cp_shared_local = None
        super().release()
