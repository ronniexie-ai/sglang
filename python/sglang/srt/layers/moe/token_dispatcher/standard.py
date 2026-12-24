from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_dp_valid_num_tokens_gpu,
    get_local_dp_buffer,
    h200_d1_dp8_pad_mask_enabled,
    is_allocation_symmetric,
    is_dp_max_padding,
    mask_dp_pad_moe_topk_ids,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKOutput,
    TopKOutputChecker,
    TopKOutputFormat,
)
from sglang.srt.layers.moe.utils import (
    get_moe_runner_backend,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.srt.utils.common import (
    get_bool_env_var,
    get_device,
    is_hip,
)

_is_hip = is_hip()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip

from sglang.srt.environ import envs as _envs

_MASK_DP_PAD_MOE = _envs.SGLANG_OPT_MASK_DP_PAD_MOE.get()

# Active CP padded HEAD prefill-graph MoE pad-mask state:
# ``(valid_rows_buf, bucket_rows, cp_size)`` when a padded HEAD graph is
# preparing, capturing, or replaying, else ``None``. Keeping this state holder
# here preserves the clean ``models -> layers`` dependency direction with zero
# overhead when OFF. Note: process-global, safe under serial model execution
# (TBO is explicitly excluded by ``cp_head_pad_mask_eligibility_reason``).
_CP_HEAD_PAD_MASK_STATE: Optional[Tuple[torch.Tensor, int, int]] = None
_CP_HEAD_PAD_MASK_WARMED: set[Tuple[int, torch.dtype, int]] = set()
_CP_HEAD_PAD_MASK_BLOCK_M = 64


def set_cp_head_pad_mask_state(
    state: Optional[Tuple[torch.Tensor, int, int]],
) -> Optional[Tuple[torch.Tensor, int, int]]:
    """Install active CP padded HEAD MoE pad-mask state and return prior value."""
    global _CP_HEAD_PAD_MASK_STATE
    prev = _CP_HEAD_PAD_MASK_STATE
    _CP_HEAD_PAD_MASK_STATE = state
    return prev


def get_cp_head_pad_mask_state() -> Optional[Tuple[torch.Tensor, int, int]]:
    return _CP_HEAD_PAD_MASK_STATE


if triton is not None:

    @triton.jit(do_not_specialize=["num_rows", "bucket_rows"])
    def _mask_cp_head_pad_topk_ids_kernel(
        topk_ids_ptr,
        valid_rows_ptr,
        num_rows,
        bucket_rows,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < num_rows
        pos = offs_m % bucket_rows
        valid = tl.load(valid_rows_ptr)
        pad_mask = m_mask & (pos >= valid)
        offs_k = tl.arange(0, BLOCK_K)
        mask = pad_mask[:, None] & (offs_k[None, :] < TOPK)
        tl.store(
            topk_ids_ptr + offs_m[:, None] * TOPK + offs_k[None, :],
            -1,
            mask=mask,
        )


def mask_cp_head_pad_moe_topk_ids(
    topk_ids: torch.Tensor,
    valid_rows_buf: torch.Tensor,
    bucket_rows: int,
    cp_size: int,
) -> bool:
    """Mask CP-HEAD bucket-padded rows' ``topk_ids`` to ``-1`` in place.

    Under rank-major CP gather ``[cp_size * bucket_rows, topk]``, each rank
    ``p`` places its live rows at ``[p * bucket_rows, p * bucket_rows + R)``
    and padded rows at ``[p * bucket_rows + R, (p + 1) * bucket_rows)`` where
    ``R = valid_rows_buf[0]`` is refreshed asynchronously before every replay.
    Setting padded rows' ``topk_ids`` to ``-1`` eliminates the identical-row
    6-expert hotspot and lets ``moe_align_block_size(ignore_invalid_expert=True)``
    skip padded rows completely while ``moe_fused_mul_sum`` zeros the routed sum.
    Returns ``False`` on any layout/dtype/contiguity mismatch so callers fail closed.
    """
    if (
        topk_ids.ndim != 2
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return False
    rows, topk = topk_ids.shape
    if bucket_rows <= 0 or cp_size <= 0 or topk <= 0 or rows != cp_size * bucket_rows:
        return False
    if not topk_ids.is_cuda or triton is None:
        valid = int(valid_rows_buf.reshape(-1)[0].item())
        if valid >= bucket_rows:
            return True
        row_idx = torch.arange(rows, device=topk_ids.device, dtype=torch.int64)
        pad = (row_idx % bucket_rows) >= valid
        topk_ids.masked_fill_(pad.unsqueeze(1), -1)
        return True
    block_k = triton.next_power_of_2(topk)
    grid = (triton.cdiv(rows, _CP_HEAD_PAD_MASK_BLOCK_M),)
    _mask_cp_head_pad_topk_ids_kernel[grid](
        topk_ids,
        valid_rows_buf,
        rows,
        bucket_rows,
        TOPK=topk,
        BLOCK_M=_CP_HEAD_PAD_MASK_BLOCK_M,
        BLOCK_K=block_k,
    )
    return True


def warmup_cp_head_pad_mask_kernel(
    device: torch.device,
    *,
    topks: Tuple[int, ...] = (6,),
    dtypes: Tuple[torch.dtype, ...] = (torch.int32, torch.int64),
) -> None:
    """Pre-compile the CP-HEAD pad-mask Triton kernel outside CUDA graph capture."""
    if triton is None or not torch.cuda.is_available() or device.type != "cuda":
        return
    if torch.cuda.is_current_stream_capturing():
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    valid_buf = torch.tensor([16], dtype=torch.int32, device=device)
    for topk in topks:
        if topk <= 0:
            continue
        for dtype in dtypes:
            key = (dev_idx, dtype, topk)
            if key in _CP_HEAD_PAD_MASK_WARMED:
                continue
            dummy = torch.zeros((16, topk), dtype=dtype, device=device)
            ok = mask_cp_head_pad_moe_topk_ids(
                dummy, valid_buf, bucket_rows=16, cp_size=1
            )
            if not ok:
                raise RuntimeError(
                    f"CP-HEAD pad-mask warmup failed for dtype={dtype}, topk={topk}"
                )
            _CP_HEAD_PAD_MASK_WARMED.add(key)


def cp_head_pad_mask_eligibility_reason(
    *,
    model=None,
    start_layer: Optional[int] = None,
    end_layer: Optional[int] = None,
) -> Optional[str]:
    """Single source of truth for CP-HEAD / CP-TAIL padded-graph MoE pad-mask eligibility.

    Returns ``None`` when the full certified Humming TP==CP>1, EP==1, DP==1,
    non-TBO/EPLB/recorder/return-routed, standard-TopK contract holds; otherwise
    returns a descriptive rejection reason so callers fail closed (disable
    padded buckets across all ranks).
    """
    if _use_aiter:
        return "aiter_moe_runner_unsupported"
    backend = get_moe_runner_backend()
    if backend is None or not backend.is_humming():
        return "moe_runner_backend_not_humming"
    parallel = get_parallel()
    exec_cfg = get_exec()
    if parallel.moe_ep_size != 1:
        return f"moe_ep_size={parallel.moe_ep_size}!=1"
    if parallel.attn_cp_size <= 1:
        return f"attn_cp_size={parallel.attn_cp_size}<=1"
    if parallel.attn_dp_size != 1:
        return f"attn_dp_size={parallel.attn_dp_size}!=1"
    if parallel.attn_tp_size != 1:
        return f"attn_tp_size={parallel.attn_tp_size}!=1"
    if parallel.tp_size != parallel.attn_cp_size:
        return f"tp_size={parallel.tp_size}!=attn_cp_size={parallel.attn_cp_size}"
    if exec_cfg.overlap.enable_two_batch_overlap:
        return "two_batch_overlap_enabled"
    if exec_cfg.features.enable_return_routed_experts:
        return "return_routed_experts_enabled"
    if exec_cfg.moe.expert_distribution_recorder_mode is not None:
        return "expert_distribution_recorder_enabled"
    if exec_cfg.moe.enable_eplb:
        return "eplb_enabled"
    if model is not None:
        layers = getattr(model, "layers", None)
        start = (
            int(start_layer)
            if start_layer is not None
            else int(getattr(model, "start_layer", 0) or 0)
        )
        if end_layer is not None:
            end = int(end_layer)
        else:
            end = getattr(model, "late_layer_start", None)
            if end is None:
                end = int(
                    getattr(model, "end_layer", len(layers) if layers else 0) or 0
                )
        if layers is not None:
            for i in range(start, min(int(end), len(layers))):
                mlp = getattr(layers[i], "mlp", None)
                topk_mod = getattr(mlp, "topk", None)
                topk_cfg = getattr(topk_mod, "topk_config", None)
                if (
                    topk_cfg is not None
                    and getattr(topk_cfg, "output_format", TopKOutputFormat.STANDARD)
                    != TopKOutputFormat.STANDARD
                ):
                    return (
                        f"layer_{i}_topk_format={topk_cfg.output_format!r}!=STANDARD"
                    )
    return None


def _cp_head_pad_mask_eligible() -> bool:
    """Strict safety gate for CP-HEAD TP==CP>1, EP==1 Humming pad-row -1 masking."""
    return cp_head_pad_mask_eligibility_reason() is None


def _d1_tp8_dp8_pad_mask_eligible() -> bool:
    """Strict safety gate for TP==DP>1, EP==1, non-TBO Humming pad-row -1 masking."""
    parallel = get_parallel()
    exec_cfg = get_exec()
    return (
        get_dp_valid_num_tokens_gpu() is not None
        and get_moe_runner_backend().is_humming()
        and parallel.moe_ep_size == 1
        and parallel.attn_dp_size > 1
        and parallel.attn_tp_size == 1
        and parallel.tp_size == parallel.attn_dp_size
        and not exec_cfg.overlap.enable_two_batch_overlap
        and not exec_cfg.features.enable_return_routed_experts
        and exec_cfg.moe.expert_distribution_recorder_mode is None
        and not exec_cfg.moe.enable_eplb
    )

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import TopKOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackendLike


try:
    from flashinfer import (
        nvfp4_block_scale_interleave as nvfp4_block_scale_interleave_flashinfer,
    )

    from sglang.srt.layers.quantization.modelopt_quant import (
        fp4_quantize as fp4_quantize_flashinfer,
    )
except ImportError:
    fp4_quantize_flashinfer = None
    nvfp4_block_scale_interleave_flashinfer = None


class StandardDispatchOutput(NamedTuple):
    """Standard dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_output: TopKOutput
    # Pre-quantized activation for ``hidden_states``, which itself stays bf16:
    # either a (q, scale) pair (per-token-group-128 fp8, q rows padded to a
    # multiple of 4) or an ``Mxfp8RoutedInputPreQuant``.
    hidden_states_pre_quant: Optional[Tuple] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.STANDARD


assert isinstance(StandardDispatchOutput, DispatchOutput)


class StandardCombineInput(NamedTuple):
    """Standard combine input."""

    hidden_states: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.STANDARD


assert isinstance(StandardCombineInput, CombineInput)


def _map_topk_ids_to_local_experts(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map global expert ids while preserving the ``-1`` drop sentinel."""
    return torch.where(
        topk_ids < 0,
        -1,
        local_expert_mapping[topk_ids.clamp_min(0)],
    )


def _keeps_global_expert_ids(backend: Optional[MoeRunnerBackendLike]) -> bool:
    return backend is not None and (
        backend.is_flashinfer_cutlass()
        or backend.is_flashinfer_cutedsl()
        or backend.is_flashinfer_trtllm()
        or backend.is_flashinfer_trtllm_routed()
        or backend.is_hpc_ops()
        or backend.is_flashinfer_megamoe()
        or backend.is_flashinfer_mxfp4()
    )


class StandardDispatcher(BaseDispatcher):
    def __init__(self, moe_runner_config: MoeRunnerConfig):
        super().__init__()
        self.moe_ep_size = get_parallel().moe_ep_size
        backend = moe_runner_config.runner_backend
        self.runner_backend = backend
        self.enable_flashinfer_cutlass_moe = (
            backend is not None and backend.is_flashinfer_cutlass()
        )
        self.enable_flashinfer_mxfp4_moe = (
            backend is not None and backend.is_flashinfer_mxfp4()
        )
        self.enable_flashinfer_trtllm_routed_moe = (
            backend is not None and backend.is_flashinfer_trtllm_routed()
        )
        self.use_aiter_moe_runner = backend is not None and backend.is_aiter()
        self.skip_local_expert_mapping = _keeps_global_expert_ids(backend)
        if (
            self.moe_ep_size > 1
            and (
                _keeps_global_expert_ids(get_moe_runner_backend())
                != self.skip_local_expert_mapping
            )
            and (get_lora().enable_lora or get_lora().lora_paths)
        ):
            raise ValueError(
                "LoRA with expert parallelism requires the layer's MoE runner "
                "to use the requested runner's expert-ID convention."
            )
        self.num_experts = moe_runner_config.num_experts
        self.num_local_experts = moe_runner_config.num_local_experts
        self.num_local_shared_experts = moe_runner_config.num_fused_shared_experts
        self.num_local_routed_experts = (
            self.num_local_experts - self.num_local_shared_experts
        )
        self.moe_ep_rank = get_parallel().moe_ep_rank
        self.local_expert_mapping = None
        self.expert_mask_gpu = None

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> StandardDispatchOutput:

        needs_dp_allgather = should_use_flashinfer_cutlass_moe_fp4_allgather()
        use_fp4_payload = (
            needs_dp_allgather
            and self.enable_flashinfer_cutlass_moe
            and self.quant_config.get("input_global_scale") is not None
        )
        if needs_dp_allgather and not use_fp4_payload:
            if TopKOutputChecker.format_is_bypassed(topk_output):
                topk_output = topk_output.to_standard()
            topk_weights, topk_ids, hidden_states = get_parallel().tp_group.all_gatherv(
                [topk_output.topk_weights, topk_output.topk_ids, hidden_states],
                sizes=get_dp_global_num_tokens(),
            )
            topk_output = StandardTopKOutput(
                topk_weights, topk_ids, topk_output.router_logits
            )
            hidden_states_scale = None
        elif needs_dp_allgather:
            # all-gather fp4 hidden states
            if (
                fp4_quantize_flashinfer is None
                or nvfp4_block_scale_interleave_flashinfer is None
            ):
                raise RuntimeError(
                    "FlashInfer fp4_quantize and nvfp4_block_scale_interleave "
                    "are required for the flashinfer_cutlass FP4 all-gather "
                    "path."
                )
            global_scale = self.quant_config.get("input_global_scale", None)
            assert global_scale is not None, "input_global_scale is not set"
            topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

            # Quantize before comm, swizzle after.
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                if hidden_states.shape[0] > 0:
                    x, x_sf = fp4_quantize_flashinfer(
                        hidden_states, global_scale, is_sf_swizzled_layout=False
                    )
                else:
                    x_col = hidden_states.shape[1]
                    x = torch.zeros(
                        0, x_col // 2, dtype=torch.uint8, device=hidden_states.device
                    )
                    x_sf = torch.zeros(
                        0, x_col // 16, dtype=torch.uint8, device=hidden_states.device
                    )
            topk_weights, topk_ids, x, x_sf = get_parallel().tp_group.all_gatherv(
                [topk_weights, topk_ids, x, x_sf], sizes=get_dp_global_num_tokens()
            )
            # TODO: fuse into cutlass moe
            x_sf = nvfp4_block_scale_interleave_flashinfer(x_sf)

            hidden_states = x
            hidden_states_scale = x_sf
            topk_output = StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=topk_output.router_logits,  # never tested
            )
        else:
            hidden_states = hidden_states
            hidden_states_scale = None

        if (
            self.moe_ep_size > 1
            and not self.skip_local_expert_mapping
            and TopKOutputChecker.format_is_standard(topk_output)
        ):
            if self.local_expert_mapping is None:
                device = get_device()
                self.local_expert_mapping = torch.full(
                    (self.num_experts,), -1, dtype=torch.int32, device=device
                )
                self.local_expert_mapping[
                    self.moe_ep_rank * self.num_local_routed_experts : (
                        self.moe_ep_rank + 1
                    )
                    * self.num_local_routed_experts
                ] = torch.arange(
                    0, self.num_local_routed_experts, dtype=torch.int32, device=device
                )

                if self.num_local_shared_experts > 0:
                    self.local_expert_mapping[-self.num_local_shared_experts :] = (
                        torch.arange(
                            self.num_local_routed_experts,
                            self.num_local_routed_experts
                            + self.num_local_shared_experts,
                            dtype=torch.int32,
                            device="cpu",
                        )
                    )

        if self.local_expert_mapping is not None and not self.skip_local_expert_mapping:
            if _CP_HEAD_PAD_MASK_STATE is not None:
                raise RuntimeError(
                    "CP-HEAD padded graph pad-mask is unsupported with "
                    "local_expert_mapping (EP>1); refusing unmasked dispatch."
                )
            if self.use_aiter_moe_runner and self.expert_mask_gpu is None:
                self.expert_mask_gpu = (
                    (
                        (self.local_expert_mapping >= 0)
                        & (self.local_expert_mapping < self.num_local_experts)
                    )
                    .to(torch.int32)
                    .to(device="cuda")
                )
            elif not self.use_aiter_moe_runner:
                if TopKOutputChecker.format_is_standard(topk_output):
                    topk_ids_local = _map_topk_ids_to_local_experts(
                        topk_output.topk_ids, self.local_expert_mapping
                    )
                    # Drop dp-attention MAX_LEN pad rows from the dispatch:
                    # pad rows carry stale hidden through the router and
                    # their expert outputs are discarded downstream — pure
                    # wasted compute (and a masked-grouped-GEMM workspace
                    # blow-up when they collide on the same top-k). -1 is the
                    # drop sentinel both the triton and deep_gemm runners honor.
                    if _MASK_DP_PAD_MOE and is_dp_max_padding():
                        mask_dp_pad_moe_topk_ids(topk_ids_local)
                    topk_output = topk_output._replace(topk_ids=topk_ids_local)
                elif TopKOutputChecker.format_is_triton_kernels(topk_output):
                    raise NotImplementedError()
        elif (
            h200_d1_dp8_pad_mask_enabled()
            and is_dp_max_padding()
            and not self.use_aiter_moe_runner
            and TopKOutputChecker.format_is_standard(topk_output)
            and _d1_tp8_dp8_pad_mask_eligible()
        ):
            # TP8/EP1 DP8 Humming path (local_expert_mapping is None): mask MAX_LEN
            # pad rows to -1 using the replay-updated per-DP-rank valid counts so
            # moe_align_block_size(ignore_invalid_expert=True) skips padded rows
            # completely and moe_fused_mul_sum writes exact 0.0 (+ shared) without
            # reading uninitialized down_output.
            mask_dp_pad_moe_topk_ids(topk_output.topk_ids)
        elif _CP_HEAD_PAD_MASK_STATE is not None:
            # Fail-closed CP-HEAD bucketed padded CUDA graph pad-mask enforcement:
            # once a padded HEAD graph requests masking, NEVER silently skip
            # masking or publish an unmasked graph.
            reason = cp_head_pad_mask_eligibility_reason()
            if self.use_aiter_moe_runner:
                reason = "use_aiter_moe_runner"
            elif not TopKOutputChecker.format_is_standard(topk_output):
                reason = f"topk_output_not_standard({type(topk_output).__name__})"
            if reason is not None:
                raise RuntimeError(
                    f"CP-HEAD padded graph MoE pad-mask ineligible during dispatch "
                    f"({reason}); refusing unmasked padded execution."
                )
            valid_rows_buf, bucket_rows, cp_size = _CP_HEAD_PAD_MASK_STATE
            if not mask_cp_head_pad_moe_topk_ids(
                topk_output.topk_ids,
                valid_rows_buf,
                bucket_rows,
                cp_size,
            ):
                raise RuntimeError(
                    "CP-HEAD padded graph MoE pad-mask failed layout/dtype/contiguity "
                    f"validation (topk_ids shape={tuple(topk_output.topk_ids.shape)}, "
                    f"dtype={topk_output.topk_ids.dtype}, "
                    f"contiguous={topk_output.topk_ids.is_contiguous()}, "
                    f"expected_rows={cp_size * bucket_rows}); refusing unmasked execution."
                )

        return StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            topk_output=topk_output,
        )

    def combine(self, combine_input: StandardCombineInput) -> torch.Tensor:
        (hidden_states,) = combine_input
        if should_use_flashinfer_cutlass_moe_fp4_allgather():
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            get_parallel().tp_group.reduce_scatterv(
                global_hidden_states,
                output=hidden_states,
                sizes=get_dp_global_num_tokens(),
            )
        return hidden_states
