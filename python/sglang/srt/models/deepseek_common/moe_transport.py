"""MoE operand transport and completion, preserving source residual rows."""

import functools
import logging
import os
import sys
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import (
    _nvlink_dp_comm,
    _tbo_event,
    attn_tp_all_gather,
    attn_tp_all_gather_into_tensor,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_reduce_scatterv_async,
    dp_scatter,
    get_dp_global_num_tokens,
    get_dp_tbo_comm_stream,
    get_dp_valid_num_tokens_gpu,
    get_global_dp_buffer,
    get_global_dp_buffer_len,
    get_local_dp_buffer,
    get_local_dp_buffer_len,
    get_tbo_persistent_buffer,
    h200_d1_dp8_pad_mask_enabled,
    is_dp_gatherv_active,
    use_nvlink_dp_reduce_scatter,
    world_dp_gather_enabled,
)
from sglang.srt.layers.layer_boundary.ops import attn_cp_interleave_reduce_scatter
from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKOutput,
    TopKOutputFormat,
)
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_lora,
    get_parallel,
    get_spec,
)
from sglang.srt.utils import get_bool_env_var, is_hip

logger = logging.getLogger(__name__)
_is_hip = is_hip()
_H200_DEVICE_NAME = "NVIDIA H200"
_H200_SM90_CAPABILITY = (9, 0)
_H200_SM_COUNT = 132
_SUPPORTED_LOCAL_ROUTER_WORLD_SIZE = 8
_SUPPORTED_LOCAL_ROUTER_TOP_K = 6
_SUPPORTED_FP8_AG_TOP_KS = (3, 6)
_D1_SCATTER_RS_WORLD_SIZE = 8
_D1_SCATTER_RS_HIDDEN_SIZE = 5120
_D1_SCATTER_RS_MAX_LOCAL_ROWS = 384
_D1_SCATTER_RS_SUPPORTED_TOP_KS = (3, 6)
_D1_SCATTER_RS_STORE_MODE = "cs"
_D1_SCATTER_RS_GROUP_ROWS = 16
_D1_SCATTER_RS_CHANNEL = 0
_LOGGED_H200_D1_DP8_LOCAL_ROUTER = False
_LOGGED_H200_D1_DP8_FP8_AG = False
_LOGGED_H200_D1_HYBRID_TP8_SHARED = False
_LOGGED_H200_D1_MOE_SCATTER_RS = False
_LOGGED_H200_P_PADDED_HEAD_RS = False
_LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE = False
_W34_PADDED_HEAD_RS_ENV = "SGLANG_OPT_H200_P_PADDED_HEAD_REDUCE_SCATTER"
_W34_PADDED_HEAD_RS_BACKEND_ENV = "SGLANG_OPT_H200_P_PADDED_HEAD_RS_BACKEND"
_W34_PADDED_HEAD_RS_MIN_ROWS_ENV = "SGLANG_OPT_H200_P_PADDED_HEAD_RS_MIN_ROWS"
_W34_PADDED_HEAD_RS_VALID_BACKENDS = frozenset(("auto", "ca_comm", "nccl"))
_W34_PADDED_HEAD_RS_DEFAULT_MIN_ROWS = 256
_W34_PADDED_HEAD_SYMM_MOE_ENV = "SGLANG_OPT_H200_P_PADDED_HEAD_SYMM_MOE"
_W34_PADDED_HEAD_SYMM_MOE_MIN_ROWS_ENV = (
    "SGLANG_OPT_H200_P_PADDED_HEAD_SYMM_MOE_MIN_ROWS"
)
_W34_PADDED_HEAD_SYMM_MOE_DEFAULT_MIN_ROWS = 1024
_W34_PADDED_HEAD_SYMM_MOE_WORLD_SIZE = 8
_W34_PADDED_HEAD_SYMM_MOE_SUPPORTED_TOP_KS = (3, 6)
_W34_PADDED_HEAD_SYMM_REDUCE_CHANNEL = 1
_FWD_TRTLLM_OVERRIDE_ATTR = "flashinfer_trtllm_" "by" "pass"
_W34_PULL_COLLECTIVE_WARMED: set[Tuple[int, torch.dtype, int]] = set()
_W34_SYMM_MOE_PULL_WARMED: set[Tuple[int, torch.dtype, int]] = set()
_W34_SYMM_MOE_SUM_WARMED: set[Tuple[int, int, int]] = set()
_W34_SYMM_MOE_SCATTER_WARMED: set[Tuple[int, int, int, int]] = set()


@dataclass(frozen=True)
class W34SymmPrewarmPlan:
    """Rank-local preparation result for Wave 34 #1 before collective symm init."""

    eligible: bool
    hidden_size: int
    required_specs: Tuple[Tuple[int, int, int], ...]
    missing_specs: Tuple[Tuple[str, int, int, int], ...]
    cache_states: Tuple[Tuple[str, str], ...] = ()
    symm_min_rows: int = 0
    ca_max_pull_size: int = 0


_W34_SYMM_PLAN_INELIGIBLE = W34SymmPrewarmPlan(
    eligible=False,
    hidden_size=0,
    required_specs=(),
    missing_specs=(),
    cache_states=(),
    symm_min_rows=0,
    ca_max_pull_size=0,
)
SHARED_EXPERT_LOCAL = get_bool_env_var("SGLANG_DP_SHARED_EXPERT_LOCAL")

_LORA_WRAPPER_ATTRS = (
    "base_layer",
    "lora_a",
    "lora_b",
    "A_buffer",
    "B_buffer",
    "lora_a_stacked",
    "lora_b_stacked",
    "lora_backend",
    "lora_active",
)


@dataclass(frozen=True)
class _HybridTp8FrozenPolicy:
    """Rank-uniform configuration & commit snapshot frozen during startup."""

    hybrid_enabled: bool
    fp8_ag_enabled: bool
    shared_expert_local: bool
    local_router_enabled: bool
    local_router_min_rows: int
    fp8_ag_min_rows: int
    tp_size: int
    attn_dp_size: int
    attn_tp_size: int
    attn_cp_size: int
    lora_enabled: bool
    device_name: str
    committed: bool


_FROZEN_D1_HYBRID_POLICY: Optional[_HybridTp8FrozenPolicy] = None
_COMMITTED_HYBRID_MOES: List[weakref.ref] = []


@dataclass(frozen=True)
class _D1MoeScatterRsFrozenPolicy:
    """Rank-uniform Wave 10 D1 MoE mul_sum+scatter+sum_slots_add_pad0 snapshot."""

    enabled: bool
    fp8_ag_enabled: bool
    shared_expert_local: bool
    tp_size: int
    attn_dp_size: int
    attn_tp_size: int
    attn_cp_size: int
    lora_enabled: bool
    deterministic: bool
    a2a_none: bool
    device_name: str
    sm_capability: Optional[Tuple[int, int]]
    sm_count: int
    hidden_size: int
    dtype_name: str
    max_local_rows: int
    committed: bool


class D1MoeScatterRsSymm:
    """Dedicated fixed-size NVLink symmetric-memory reduce-scatter workspace for
    Wave 10 D1 MoE (``8 * 384 * 5120 * 2 B = 31,457,280 B = 30.00 MiB/GPU``).

    Constructed via strict two-phase protocol so single-rank allocation failure
    can NEVER deadlock peers on ``rendezvous`` or ``dist.barrier``:
      1. ``allocate_local(...)``: pure local ``_SymmetricMemory.empty_strided_p2p``
         allocation + local alignment check (ZERO collective / ZERO barrier).
      2. After 8/8 TP-group ``all_gather_object`` confirms ``alloc_ok=True``,
         ``finalize_rendezvous()`` performs ``_SymmetricMemory.rendezvous``,
         binds peer buffers, validates 16B alignment, and runs
         ``torch.cuda.synchronize`` (NO ``dist.barrier``; Phase 2
         ``all_gather_object`` provides the synchronized 8-rank post-init fence).

    Buffer-overwrite safety invariant (matches ``CpPrefillSymm``):
      Wave 10 activates ONLY on layers where ``did_fp8_ag=True`` executed TWO
      ``ca_comm.all_gather`` NVLink pull collectives on ``current_stream`` before
      the MoE. Every peer therefore necessarily enters layer ``L+1``'s
      ``ca_comm.all_gather`` barrier AFTER completing layer ``L``'s
      ``_w10_sum_slots_add_pad0_kernel`` read of its local slots, so no peer can
      reach layer ``L+1``'s scatter push while any rank is still reading layer
      ``L``'s slots.
    """

    def __init__(
        self,
        *,
        tp_group: Any,
        hidden_size: int = _D1_SCATTER_RS_HIDDEN_SIZE,
        max_local_rows: int = _D1_SCATTER_RS_MAX_LOCAL_ROWS,
        _symm_tensor: Optional[torch.Tensor] = None,
        _device: Optional[torch.device] = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "D1MoeScatterRsSymm must be pre-allocated outside CUDA graph capture"
            )
        self._cpu_group = getattr(tp_group, "cpu_group", None)
        self.device = (
            _device
            if _device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        self.world_size = int(tp_group.world_size)
        self.rank = int(tp_group.rank_in_group)
        self.hidden_size = int(hidden_size)
        self.max_local_rows = int(max_local_rows)
        self.nbytes = self.world_size * self.max_local_rows * self.hidden_size * 2
        self._symm_tensor: Optional[torch.Tensor] = _symm_tensor
        self._handle: Any = None
        self._bufs: List[torch.Tensor] = []
        if self._symm_tensor is None:
            self._allocate_local_tensor()

    def _allocate_local_tensor(self) -> None:
        """Step 1A: pure local P2P tensor allocation (ZERO collective / ZERO barrier)."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "D1MoeScatterRsSymm must be pre-allocated outside CUDA graph capture"
            )
        if self._cpu_group is None:
            raise RuntimeError("D1MoeScatterRsSymm requires tp_group.cpu_group")
        from torch._C._distributed_c10d import _SymmetricMemory

        if torch.__version__ < "2.11.0":
            import torch.distributed._symmetric_memory as torch_symm_mem

            torch_symm_mem.enable_symm_mem_for_group(self._cpu_group.group_name)
        tensor = _SymmetricMemory.empty_strided_p2p(
            (self.nbytes,),
            [1],
            torch.uint8,
            self.device,
            self._cpu_group.group_name,
        )
        ptr = int(tensor.data_ptr())
        if ptr == 0 or ptr % 16 != 0:
            raise RuntimeError(
                f"D1MoeScatterRsSymm local tensor ptr={ptr:#x} is not 16B-aligned"
            )
        self._symm_tensor = tensor

    @classmethod
    def allocate_local(
        cls,
        *,
        tp_group: Any,
        hidden_size: int = _D1_SCATTER_RS_HIDDEN_SIZE,
        max_local_rows: int = _D1_SCATTER_RS_MAX_LOCAL_ROWS,
    ) -> "D1MoeScatterRsSymm":
        """Step 1A factory: allocates local symmetric tensor only (NO collective)."""
        return cls(
            tp_group=tp_group,
            hidden_size=hidden_size,
            max_local_rows=max_local_rows,
        )

    def finalize_rendezvous(self) -> None:
        """Step 1C: exchange symmetric handles after 8/8 ``alloc_ok`` consensus.

        Intentionally performs NO ``dist.barrier``; Phase 2 ``all_gather_object``
        acts as the 8-rank post-synchronize fence so any failure here triggers
        unanimous rollback without hanging peer ranks.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "D1MoeScatterRsSymm.finalize_rendezvous must run outside CUDA graph capture"
            )
        if self._symm_tensor is None:
            raise RuntimeError("D1MoeScatterRsSymm local tensor is not allocated")
        from torch._C._distributed_c10d import _SymmetricMemory

        self._handle = _SymmetricMemory.rendezvous(self._symm_tensor)
        self._bufs = [
            self._handle.get_buffer(
                r,
                [self.world_size * self.max_local_rows, self.hidden_size],
                torch.bfloat16,
                0,
            )
            for r in range(self.world_size)
        ]
        for r, buf in enumerate(self._bufs):
            if not buf.is_contiguous() or int(buf.data_ptr()) % 16 != 0:
                raise RuntimeError(
                    f"D1MoeScatterRsSymm peer buffer {r} is not contiguous 16B-aligned"
                )
        torch.cuda.synchronize(self.device)

    def release(self) -> None:
        """Drop peer views, rendezvous handle, and local symmetric tensor."""
        self._bufs = []
        self._handle = None
        self._symm_tensor = None

    def peer_slots(self, rows: int) -> List[torch.Tensor]:
        if not self._bufs:
            raise RuntimeError(
                "D1MoeScatterRsSymm has not completed finalize_rendezvous()"
            )
        if rows <= 0 or rows > self.max_local_rows:
            raise ValueError(
                f"rows={rows} outside valid D1MoeScatterRsSymm range [1, {self.max_local_rows}]"
            )
        own = slice(self.rank * rows, (self.rank + 1) * rows)
        return [self._bufs[p][own] for p in range(self.world_size)]

    def local_slots(self, rows: int) -> torch.Tensor:
        if not self._bufs:
            raise RuntimeError(
                "D1MoeScatterRsSymm has not completed finalize_rendezvous()"
            )
        if rows <= 0 or rows > self.max_local_rows:
            raise ValueError(
                f"rows={rows} outside valid D1MoeScatterRsSymm range [1, {self.max_local_rows}]"
            )
        return self._bufs[self.rank][: self.world_size * rows].view(
            self.world_size, rows, self.hidden_size
        )

    def barrier(self) -> None:
        if self._handle is None:
            raise RuntimeError(
                "D1MoeScatterRsSymm has not completed finalize_rendezvous()"
            )
        self._handle.barrier(channel=_D1_SCATTER_RS_CHANNEL)


_FROZEN_D1_MOE_SCATTER_RS_POLICY: Optional[_D1MoeScatterRsFrozenPolicy] = None
_D1_MOE_SCATTER_RS_SYMM: Optional[D1MoeScatterRsSymm] = None


def get_frozen_d1_moe_scatter_rs_policy() -> Optional[_D1MoeScatterRsFrozenPolicy]:
    return _FROZEN_D1_MOE_SCATTER_RS_POLICY


def get_d1_moe_scatter_rs_symm() -> Optional[D1MoeScatterRsSymm]:
    return _D1_MOE_SCATTER_RS_SYMM


def reset_d1_moe_scatter_rs_policy() -> None:
    """Reset process-local frozen Wave 10 scatter-RS policy & symm handle (tests/re-init)."""
    global _FROZEN_D1_MOE_SCATTER_RS_POLICY, _D1_MOE_SCATTER_RS_SYMM, _LOGGED_H200_D1_MOE_SCATTER_RS
    if _D1_MOE_SCATTER_RS_SYMM is not None and hasattr(_D1_MOE_SCATTER_RS_SYMM, "release"):
        _D1_MOE_SCATTER_RS_SYMM.release()
    _FROZEN_D1_MOE_SCATTER_RS_POLICY = None
    _D1_MOE_SCATTER_RS_SYMM = None
    _LOGGED_H200_D1_MOE_SCATTER_RS = False


def disable_d1_moe_scatter_rs_for_model(
    model: Any = None, *, reason: str = "disabled after model load"
) -> None:
    """Uncommit Wave 10 D1 scatter-RS policy and drop symmetric workspace.

    Called from ``ModelRunner.maybe_init_lora_manager`` whenever standard or UNO
    LoRA initializes after ``load_model()`` so all ranks unanimously revert to
    the E027 path before CUDA graph capture.
    """
    global _FROZEN_D1_MOE_SCATTER_RS_POLICY, _D1_MOE_SCATTER_RS_SYMM
    del model
    was_committed = (
        _FROZEN_D1_MOE_SCATTER_RS_POLICY is not None
        and _FROZEN_D1_MOE_SCATTER_RS_POLICY.committed
    )
    if _D1_MOE_SCATTER_RS_SYMM is not None and hasattr(_D1_MOE_SCATTER_RS_SYMM, "release"):
        _D1_MOE_SCATTER_RS_SYMM.release()
    _D1_MOE_SCATTER_RS_SYMM = None
    if _FROZEN_D1_MOE_SCATTER_RS_POLICY is not None:
        prev = _FROZEN_D1_MOE_SCATTER_RS_POLICY
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            enabled=prev.enabled,
            fp8_ag_enabled=prev.fp8_ag_enabled,
            shared_expert_local=prev.shared_expert_local,
            tp_size=prev.tp_size,
            attn_dp_size=prev.attn_dp_size,
            attn_tp_size=prev.attn_tp_size,
            attn_cp_size=prev.attn_cp_size,
            lora_enabled=True,
            deterministic=prev.deterministic,
            a2a_none=prev.a2a_none,
            device_name=prev.device_name,
            sm_capability=prev.sm_capability,
            sm_count=prev.sm_count,
            hidden_size=prev.hidden_size,
            dtype_name=prev.dtype_name,
            max_local_rows=prev.max_local_rows,
            committed=False,
        )
    if was_committed:
        try:
            rank = get_parallel().tp_rank
        except Exception:
            rank = 0
        if rank == 0:
            logger.warning(
                "[W10-D1-MOE-SCATTER-RS] Disabled committed scatter-RS workspace: %s",
                reason,
            )


def get_frozen_d1_hybrid_tp8_policy() -> Optional[_HybridTp8FrozenPolicy]:
    return _FROZEN_D1_HYBRID_POLICY


def reset_d1_hybrid_tp8_policy() -> None:
    """Reset process-local frozen Hybrid TP8 policy (intended for tests/re-init)."""
    global _FROZEN_D1_HYBRID_POLICY, _LOGGED_H200_D1_HYBRID_TP8_SHARED
    _FROZEN_D1_HYBRID_POLICY = None
    _COMMITTED_HYBRID_MOES.clear()
    _LOGGED_H200_D1_HYBRID_TP8_SHARED = False


def _is_lora_globally_enabled() -> bool:
    """True when standard LoRA or UNO LoRA is enabled in runtime_context."""
    try:
        lora = get_lora()
        if bool(getattr(lora, "enable_lora", False)) or bool(
            getattr(lora, "lora_paths", None)
        ):
            return True
    except Exception:
        pass
    try:
        spec = get_spec()
        algo = getattr(spec, "speculative_algorithm", None)
        if algo is not None and callable(getattr(algo, "is_uno", None)) and algo.is_uno():
            return True
    except Exception:
        pass
    return False


def _layer_has_lora_wrapper(layer: Any) -> bool:
    if layer is None:
        return False
    if "lora" in type(layer).__name__.lower():
        return True
    for attr in _LORA_WRAPPER_ATTRS:
        if getattr(layer, attr, None) is not None:
            return True
    return False


def _mlp_has_lora_wrapper(mlp: Any) -> bool:
    if mlp is None:
        return False
    return _layer_has_lora_wrapper(
        getattr(mlp, "gate_up_proj", None)
    ) or _layer_has_lora_wrapper(getattr(mlp, "down_proj", None))


def _rollback_committed_hybrid_moes() -> None:
    for ref in list(_COMMITTED_HYBRID_MOES):
        mod = ref()
        if mod is not None and hasattr(mod, "clear_hybrid_tp8_shared_experts"):
            mod.clear_hybrid_tp8_shared_experts()
    _COMMITTED_HYBRID_MOES.clear()


def disable_d1_hybrid_tp8_shared_for_model(
    model: Any = None, *, reason: str = "disabled after model load"
) -> None:
    """Atomically clear committed TP8 shadow shards and uncommit the frozen policy.

    Called from ``ModelRunner.maybe_init_lora_manager`` whenever standard or UNO
    LoRA initializes after ``load_model()`` so all ranks unanimously drop shadow
    shards before CUDA graph capture.
    """
    global _FROZEN_D1_HYBRID_POLICY
    cleared = 0
    if model is not None and hasattr(model, "modules"):
        for mod in model.modules():
            if hasattr(mod, "clear_hybrid_tp8_shared_experts"):
                if getattr(mod, "_shared_experts_tp8", None) is not None or getattr(
                    mod, "_hybrid_tp8_committed", False
                ):
                    cleared += 1
                mod.clear_hybrid_tp8_shared_experts()
    _rollback_committed_hybrid_moes()
    if _FROZEN_D1_HYBRID_POLICY is not None:
        prev = _FROZEN_D1_HYBRID_POLICY
        _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
            hybrid_enabled=prev.hybrid_enabled,
            fp8_ag_enabled=prev.fp8_ag_enabled,
            shared_expert_local=prev.shared_expert_local,
            local_router_enabled=prev.local_router_enabled,
            local_router_min_rows=prev.local_router_min_rows,
            fp8_ag_min_rows=prev.fp8_ag_min_rows,
            tp_size=prev.tp_size,
            attn_dp_size=prev.attn_dp_size,
            attn_tp_size=prev.attn_tp_size,
            attn_cp_size=prev.attn_cp_size,
            lora_enabled=True,
            device_name=prev.device_name,
            committed=False,
        )
    if cleared > 0:
        try:
            rank = get_parallel().tp_rank
        except Exception:
            rank = 0
        if rank == 0:
            logger.warning(
                "[W9-D1-HYBRID-SHARED] Cleared %d committed TP8 shadow shard(s) "
                "and disabled Hybrid TP8: %s",
                cleared,
                reason,
            )


def _parse_bool_env_str(
    name: str, raw: Optional[str], *, default: bool = False
) -> bool:
    """Strictly parse a boolean env string, raising ``ValueError`` on invalid values."""
    if raw is None:
        return bool(default)
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false")
    norm = raw.strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false")


def _h200_d1_moe_scatter_rs_enabled() -> bool:
    """Opt-in Wave 10 switch: fuse Humming w2 mul_sum + NVLink symm scatter +
    sum_slots + local shared add + dynamic valid_n pad0 on H200 D1 DP8. Default OFF."""
    raw = os.getenv(envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.name)
    default = bool(envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.get()) if raw is None else False
    return _parse_bool_env_str(
        envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.name, raw, default=default
    )


def _parse_w34_bool_env(
    name: str, raw: Optional[str], *, default: bool = False
) -> bool:
    """Strict ASCII boolean env parser (rejects non-ASCII whitespace such as
    NBSP '\\u00a0' and vertical/form-feed whitespace '\\v'/'\\f')."""
    if raw is None:
        return bool(default)
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false")
    norm = raw.strip(" \t\r\n")
    if not norm:
        return False
    if not norm.isascii():
        raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false")
    low = norm.lower()
    if low in ("0", "false", "no", "off"):
        return False
    if low in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"Invalid {name}={raw!r}: expected 0/1/true/false")


def _parse_w34_canonical_int_env(
    name: str, raw: Optional[str], *, default: int, lo: int, hi: int
) -> int:
    """Strict canonical ASCII integer env parser (rejects leading zeros and
    non-ASCII whitespace)."""
    if raw is None:
        return default
    tok = raw.strip(" \t\r\n")
    if not tok:
        return default
    if not (tok.isascii() and tok.isdigit()) or (len(tok) > 1 and tok[0] == "0"):
        raise ValueError(
            f"Invalid {name}={raw!r}: expected canonical integer in [{lo}, {hi}]"
        )
    val = int(tok)
    if val < lo or val > hi:
        raise ValueError(
            f"Invalid {name}={val}: expected integer in [{lo}, {hi}]"
        )
    return val


def _w34_cp8_h200_runtime_eligible(
    *, device: Optional[torch.device] = None
) -> Optional[Tuple[Any, int, int]]:
    """Shared 3P H200 CP8 eligibility lock for Wave 34 #1, #1A, and prewarm.

    Enforces H200 SM90 (132 SMs), non-HIP CUDA, non-piecewise-TC,
    non-deterministic, non-LoRA, a2a-none, and exact 3P CP8 topology
    (``tp_size == attn_cp_size == 8``, ``attn_dp_size == 1``,
    ``attn_tp_size == 1``, ``tp_rank == attn_cp_rank``,
    ``attn_cp_group is tp_group``) with zero side effects.
    """
    if _is_hip or not torch.cuda.is_available():
        return None
    if device is not None and device.type != "cuda":
        return None
    if not _is_h200_sm90_fingerprint(*_get_cuda_device_fingerprint()):
        return None
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )

    if is_in_tc_piecewise_cuda_graph():
        return None
    if (
        get_exec().deterministic.enable_deterministic_inference
        or _is_lora_globally_enabled()
        or not get_moe_a2a_backend().is_none()
    ):
        return None
    parallel = get_parallel()
    world_size = int(getattr(parallel, "tp_size", 1))
    cp_rank = int(getattr(parallel, "attn_cp_rank", -1))
    tp_group = getattr(parallel, "tp_group", None)
    if (
        world_size != _W34_PADDED_HEAD_SYMM_MOE_WORLD_SIZE
        or int(getattr(parallel, "attn_cp_size", 1)) != world_size
        or int(getattr(parallel, "attn_dp_size", 1)) != 1
        or int(getattr(parallel, "attn_tp_size", 1)) != 1
        or int(getattr(parallel, "tp_rank", -2)) != cp_rank
        or tp_group is None
        or getattr(parallel, "attn_cp_group", None) is not tp_group
    ):
        return None
    return parallel, world_size, cp_rank


def _w34_moe_has_lora_wrapper(moe: Any) -> bool:
    if moe is None:
        return False
    return (
        _layer_has_lora_wrapper(moe)
        or _mlp_has_lora_wrapper(getattr(moe, "shared_experts", None))
        or _layer_has_lora_wrapper(getattr(moe, "gate", None))
        or _layer_has_lora_wrapper(getattr(moe, "experts", None))
    )


def _w34_symm_moe_global_mode_excluded() -> bool:
    return bool(
        getattr(get_forward(), _FWD_TRTLLM_OVERRIDE_ATTR, False)
        or get_exec().moe.enable_eplb
        or get_exec().moe.expert_distribution_recorder_mode is not None
        or get_exec().features.enable_return_routed_experts
        or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    )


def _cp_prefill_symm_cache_key(
    group: Any,
    *,
    user: str,
    width: int,
    side_cols: int,
    gather_cols: int,
) -> str:
    return (
        f"cp_prefill_symm:{group.unique_name}:{user}:{width}:{side_cols}:{gather_cols}"
    )


def _lookup_cp_prefill_symm_readonly(
    group: Any,
    *,
    user: str,
    width: int,
    side_cols: int,
    gather_cols: int,
) -> Optional[Any]:
    """Read-only lookup in ``get_resources().buffers``; never writes to cache
    and never invokes collective symmetric-memory construction."""
    from sglang.srt.runtime_context import get_resources

    buffers = getattr(get_resources(), "buffers", None)
    if not isinstance(buffers, dict):
        return None
    key = _cp_prefill_symm_cache_key(
        group,
        user=user,
        width=width,
        side_cols=side_cols,
        gather_cols=gather_cols,
    )
    return buffers.get(key)


def _h200_p_padded_head_rs_enabled() -> bool:
    """Opt-in Wave 34 (#1A) switch: replace PADDED_HEAD CP8 all_reduce + slice
    with contiguous reduce_scatter (CustomAllReduceV2 pull when input bytes
    fit ``max_pull_size`` in both eager and capture, else group
    ``reduce_scatter_tensor`` for ``auto``/``nccl`` or stock retain for
    ``ca_comm``). Strictly OFF by default; superseded by #1 when both are ON."""
    return _parse_w34_bool_env(
        _W34_PADDED_HEAD_RS_ENV, os.getenv(_W34_PADDED_HEAD_RS_ENV), default=False
    )


def _h200_p_padded_head_rs_backend() -> str:
    raw = os.getenv(_W34_PADDED_HEAD_RS_BACKEND_ENV)
    if raw is None:
        return "auto"
    norm = raw.strip(" \t\r\n").lower()
    if not norm:
        return "auto"
    if not norm.isascii() or norm not in _W34_PADDED_HEAD_RS_VALID_BACKENDS:
        raise ValueError(
            f"Invalid {_W34_PADDED_HEAD_RS_BACKEND_ENV}={raw!r}: "
            f"expected one of {sorted(_W34_PADDED_HEAD_RS_VALID_BACKENDS)}"
        )
    return norm


def _h200_p_padded_head_rs_min_rows() -> int:
    return _parse_w34_canonical_int_env(
        _W34_PADDED_HEAD_RS_MIN_ROWS_ENV,
        os.getenv(_W34_PADDED_HEAD_RS_MIN_ROWS_ENV),
        default=_W34_PADDED_HEAD_RS_DEFAULT_MIN_ROWS,
        lo=1,
        hi=6144,
    )


def reset_w34_padded_head_rs_state() -> None:
    """Reset one-shot log and JIT warm tracking for Wave 34 #1A (tests)."""
    global _LOGGED_H200_P_PADDED_HEAD_RS
    _LOGGED_H200_P_PADDED_HEAD_RS = False
    _W34_PULL_COLLECTIVE_WARMED.clear()


def prewarm_w34_padded_head_rs_if_enabled(
    *, device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> bool:
    """Pre-compile the CustomAllReduceV2 pull_collective JIT module outside
    CUDA graph capture when ``SGLANG_OPT_H200_P_PADDED_HEAD_REDUCE_SCATTER=1``.

    Purely local (zero collectives). No-op (returns ``False``) when the flag is
    OFF, on non-H200/HIP, non-CP8/D1, LoRA, deterministic, piecewise-TC, inside
    capture, or when backend is ``nccl``.
    """
    if not _h200_p_padded_head_rs_enabled():
        return False
    backend = _h200_p_padded_head_rs_backend()
    _h200_p_padded_head_rs_min_rows()
    if backend == "nccl" or torch.cuda.is_current_stream_capturing():
        return False
    ctx = _w34_cp8_h200_runtime_eligible(device=device)
    if ctx is None:
        return False
    parallel, cp_size, _ = ctx
    from sglang.kernels.ops.communication.all_reduce import get_pull_collective_module
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    ca_comm = getattr(parallel.tp_group, "ca_comm", None)
    if not (
        isinstance(ca_comm, CustomAllReduceV2)
        and not ca_comm.disabled
        and ca_comm.pull_enabled
        and int(getattr(ca_comm, "max_pull_size", 0) or 0) > 0
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    warm_key = (dev_idx, dtype, cp_size)
    if warm_key not in _W34_PULL_COLLECTIVE_WARMED:
        get_pull_collective_module(dtype, cp_size)
        _W34_PULL_COLLECTIVE_WARMED.add(warm_key)
    return True


def _try_p_padded_head_cp_reduce_scatter(
    hidden_states: torch.Tensor,
    *,
    layer_lora_excluded: bool = False,
) -> Optional[torch.Tensor]:
    """Wave 34 #1A: Replace full ``tp_group.all_reduce(8*B) + slice`` on 3P
    H200 CP8 ``cp_return_contiguous=True`` MoE outputs with a direct contiguous
    ``reduce_scatter``.

    Enforces identical eager-vs-capture dispatch by gating
    ``CustomAllReduceV2.reduce_scatter`` on ``in_bytes <= ca_comm.max_pull_size``
    in BOTH eager and capture modes. Matches stock rank-ordered ``2shot_pull``
    accumulation when stock uses rank-ordered pull; does not claim
    unconditional bitwise identity against NCCL/multicast/push all-reduce.
    Returns a contiguous ``[B, H]`` tensor on hit, or ``None`` to retain stock
    all_reduce + slice.
    """
    global _LOGGED_H200_P_PADDED_HEAD_RS
    if not _h200_p_padded_head_rs_enabled():
        return None
    backend = _h200_p_padded_head_rs_backend()
    min_rows = _h200_p_padded_head_rs_min_rows()
    if layer_lora_excluded or not hidden_states.is_cuda or hidden_states.ndim != 2:
        return None
    ctx = _w34_cp8_h200_runtime_eligible(device=hidden_states.device)
    if ctx is None:
        return None
    parallel, cp_size, _ = ctx
    total_rows, hidden_dim = hidden_states.shape
    if total_rows <= 0 or total_rows % cp_size != 0:
        return None
    local_rows = total_rows // cp_size
    if local_rows < min_rows:
        return None
    hidden_in = (
        hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    )
    in_bytes = hidden_in.numel() * hidden_in.element_size()

    used_backend: Optional[str] = None
    local_out: Optional[torch.Tensor] = None
    if backend in ("auto", "ca_comm"):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        ca_comm = getattr(parallel.tp_group, "ca_comm", None)
        max_pull_size = int(getattr(ca_comm, "max_pull_size", 0) or 0)
        dev_idx = (
            hidden_in.device.index
            if hidden_in.device.index is not None
            else torch.cuda.current_device()
        )
        warm_key = (dev_idx, hidden_in.dtype, cp_size)
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            isinstance(ca_comm, CustomAllReduceV2)
            and not ca_comm.disabled
            and ca_comm.pull_enabled
            and max_pull_size > 0
            and in_bytes <= max_pull_size
            and int(hidden_in.data_ptr()) % 16 == 0
            and (not capturing or warm_key in _W34_PULL_COLLECTIVE_WARMED)
        ):
            cand_out = hidden_in.new_empty((local_rows, hidden_dim))
            if int(cand_out.data_ptr()) % 16 == 0 and ca_comm.can_reduce_scatter(
                hidden_in, cand_out
            ):
                ca_comm.reduce_scatter(hidden_in, cand_out)
                if not capturing:
                    _W34_PULL_COLLECTIVE_WARMED.add(warm_key)
                local_out = cand_out
                used_backend = "ca_comm"
        if used_backend is None:
            if backend == "ca_comm":
                return None
            local_out = hidden_in.new_empty((local_rows, hidden_dim))
            parallel.attn_cp_group.reduce_scatter_tensor(local_out, hidden_in)
            used_backend = "nccl"
    else:
        local_out = hidden_in.new_empty((local_rows, hidden_dim))
        parallel.attn_cp_group.reduce_scatter_tensor(local_out, hidden_in)
        used_backend = "nccl"

    if not _LOGGED_H200_P_PADDED_HEAD_RS:
        _LOGGED_H200_P_PADDED_HEAD_RS = True
        if int(getattr(parallel, "tp_rank", 0)) == 0:
            logger.info(
                "[W34-P-PADDED-HEAD-RS] Active (backend=%s, requested=%s, "
                "cp_size=%d, local_rows=%d, hidden=%d, min_rows=%d).",
                used_backend,
                backend,
                cp_size,
                local_rows,
                hidden_dim,
                min_rows,
            )
    return local_out


def _h200_p_padded_head_symm_moe_enabled() -> bool:
    """Opt-in Wave 34 (#1) switch: CUDA-Graph-safe FP8 wire-format NVLink AG +
    overlapped alt_stream local router/head-pad-mask/TP1 shared_experts +
    deferred W15 scatter into pre-allocated CpPrefillSymm(user='moe') +
    device-side symm.barrier(1) + w10_sum_slots_add_pad0 on 3P CP8 PADDED_HEAD.
    Strictly OFF by default; zero effect on D1 or eager 48K."""
    return _parse_w34_bool_env(
        _W34_PADDED_HEAD_SYMM_MOE_ENV,
        os.getenv(_W34_PADDED_HEAD_SYMM_MOE_ENV),
        default=False,
    )


def _h200_p_padded_head_symm_moe_min_rows() -> int:
    return _parse_w34_canonical_int_env(
        _W34_PADDED_HEAD_SYMM_MOE_MIN_ROWS_ENV,
        os.getenv(_W34_PADDED_HEAD_SYMM_MOE_MIN_ROWS_ENV),
        default=_W34_PADDED_HEAD_SYMM_MOE_DEFAULT_MIN_ROWS,
        lo=128,
        hi=6144,
    )


def reset_w34_padded_head_symm_moe_state() -> None:
    """Reset one-shot log and JIT/Triton warm tracking for Wave 34 #1 (tests)."""
    global _LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE
    _LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE = False
    _W34_SYMM_MOE_PULL_WARMED.clear()
    _W34_SYMM_MOE_SUM_WARMED.clear()
    _W34_SYMM_MOE_SCATTER_WARMED.clear()


def _derive_w34_symm_required_specs(
    *,
    hidden_size: int,
    topks: Tuple[int, ...],
    model: Optional[Any],
    start_layer: int,
    end_layer: int,
    max_scale_cols: int,
) -> Tuple[Tuple[int, int, int], ...]:
    """Derive sorted ``(top_k, side_cols, gather_cols)`` specs strictly from
    eligible MoE layers (when ``model`` is provided) or supported ``topks``
    (never synthesizing ``(6,)`` on an empty supported intersection)."""
    from sglang.srt.models.deepseek_v4_cp_prefill import (
        _tp1_or_fp8_gather_cols,
        cp_tp1_local_shared_active,
    )

    spec_set: set[Tuple[int, int, int]] = set()
    if model is not None:
        layers = getattr(model, "layers", None)
        if layers is None:
            return ()
        hi = min(int(end_layer), len(layers))
        lo = max(0, int(start_layer))
        for idx in range(lo, hi):
            mlp = getattr(layers[idx], "mlp", None)
            if mlp is None:
                continue
            k_raw = getattr(mlp, "top_k", None)
            if k_raw is None:
                continue
            k = int(k_raw)
            if k not in _W34_PADDED_HEAD_SYMM_MOE_SUPPORTED_TOP_KS:
                continue
            if (
                not cp_tp1_local_shared_active(mlp)
                or bool(getattr(mlp, "_enable_a2a_moe", False))
                or int(getattr(mlp, "moe_ep_size", 1)) != 1
                or int(getattr(mlp, "num_fused_shared_experts", 0)) != 0
                or _w34_moe_has_lora_wrapper(mlp)
            ):
                continue
            gate = getattr(mlp, "gate", None)
            topk_mod = getattr(mlp, "topk", None)
            if (
                gate is None
                or topk_mod is None
                or getattr(getattr(gate, "weight", None), "dtype", None)
                != torch.bfloat16
                or not hasattr(topk_mod, "topk_config")
                or topk_mod.topk_config.output_format != TopKOutputFormat.STANDARD
            ):
                continue
            g_cols = int(_tp1_or_fp8_gather_cols(mlp, hidden_size))
            spec_set.add((k, 2 * k + max_scale_cols, g_cols))
    else:
        for k_raw in topks:
            k = int(k_raw)
            if k in _W34_PADDED_HEAD_SYMM_MOE_SUPPORTED_TOP_KS:
                spec_set.add((k, 2 * k + max_scale_cols, hidden_size))
    return tuple(sorted(spec_set))


def prewarm_w34_padded_head_symm_moe_local(
    *,
    device: torch.device,
    hidden_size: int,
    topks: Tuple[int, ...] = (6,),
    model: Optional[Any] = None,
    start_layer: int = 0,
    end_layer: int = 0,
) -> W34SymmPrewarmPlan:
    """Phase 1 (100% rank-local, ZERO collectives, ZERO cache writes): validate
    eligibility, derive required ``CpPrefillSymm(user="moe")`` keys strictly
    from eligible layers/top-k intersection, compile local JIT/Triton kernels,
    and inspect ``get_resources().buffers`` read-only.

    Callers MUST synchronize rank success and plan consensus BEFORE invoking
    ``finalize_w34_padded_head_symm_moe_collective`` so a single-rank local
    failure never leaves peers blocked in ``get_cp_prefill_symm`` rendezvous.
    """
    if not _h200_p_padded_head_symm_moe_enabled():
        return _W34_SYMM_PLAN_INELIGIBLE
    symm_min_rows = _h200_p_padded_head_symm_moe_min_rows()
    if torch.cuda.is_current_stream_capturing():
        return _W34_SYMM_PLAN_INELIGIBLE
    ctx = _w34_cp8_h200_runtime_eligible(device=device)
    if ctx is None or _w34_symm_moe_global_mode_excluded():
        return _W34_SYMM_PLAN_INELIGIBLE
    parallel, world_size, _ = ctx
    if hidden_size <= 0 or hidden_size % 16 != 0:
        return _W34_SYMM_PLAN_INELIGIBLE

    from sglang.srt.models.deepseek_v4_cp_prefill import (
        _MAX_SCALE_COLS,
        _h200_cp_tp1_local_shared_enabled,
    )

    # #1 only activates under TP1 local shared_experts; guard prewarm so we
    # never allocate a mismatched CpPrefillSymm gather_cols key when OFF.
    if not (
        envs.SGLANG_SHARED_EXPERT_TP1.get() and _h200_cp_tp1_local_shared_enabled()
    ):
        return _W34_SYMM_PLAN_INELIGIBLE

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    ca_comm = getattr(parallel.tp_group, "ca_comm", None)
    ca_max_pull_size = int(getattr(ca_comm, "max_pull_size", 0) or 0)
    if not (
        isinstance(ca_comm, CustomAllReduceV2)
        and not ca_comm.disabled
        and ca_comm.pull_enabled
        and ca_max_pull_size > 0
    ):
        return _W34_SYMM_PLAN_INELIGIBLE

    required_specs = _derive_w34_symm_required_specs(
        hidden_size=hidden_size,
        topks=topks,
        model=model,
        start_layer=start_layer,
        end_layer=end_layer,
        max_scale_cols=_MAX_SCALE_COLS,
    )
    if not required_specs:
        return _W34_SYMM_PLAN_INELIGIBLE

    from sglang.kernels.ops.communication.all_reduce import get_pull_collective_module
    from sglang.kernels.ops.communication.cp_prefill_symm import (
        prewarm_w10_sum_slots_add_pad0,
    )
    from sglang.kernels.ops.moe.moe_fused_mul_sum import (
        _moe_scatter_cuda_enabled,
        _resolve_scatter_cuda_store_mode,
        _resolve_v4_effective_store_mode,
        is_h200_scatter_v4_device_eligible,
        prewarm_moe_scatter_cuda,
        prewarm_moe_scatter_cuda_v4,
        w15_moe_scatter_v4_enabled,
    )

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pull_key = (dev_idx, torch.bfloat16, world_size)
    if pull_key not in _W34_SYMM_MOE_PULL_WARMED:
        get_pull_collective_module(torch.bfloat16, world_size)
        _W34_SYMM_MOE_PULL_WARMED.add(pull_key)
    sum_key = (dev_idx, world_size, hidden_size)
    if sum_key not in _W34_SYMM_MOE_SUM_WARMED:
        prewarm_w10_sum_slots_add_pad0(
            device=device,
            world=world_size,
            hidden=hidden_size,
            single_round_shared=False,
        )
        _W34_SYMM_MOE_SUM_WARMED.add(sum_key)

    valid_topks = tuple(sorted({k for k, _, _ in required_specs}))
    # Pre-compile W15 CUDA / legacy CUDA scatter outside graph capture when active
    # (Triton fallback warms during the eager pass in _prepare_padded_head_bucket_eager).
    if _moe_scatter_cuda_enabled():
        if w15_moe_scatter_v4_enabled() and is_h200_scatter_v4_device_eligible(device):
            v4_mode = _resolve_v4_effective_store_mode(None, force_cuda=False)
            prewarm_moe_scatter_cuda_v4(
                device=device,
                id_dtypes=(torch.int32,),
                world=world_size,
                has_shared=False,
                store_mode=v4_mode,
            )
            for k in valid_topks:
                _W34_SYMM_MOE_SCATTER_WARMED.add((dev_idx, world_size, hidden_size, k))
        else:
            legacy_mode = _resolve_scatter_cuda_store_mode(None)
            prewarm_moe_scatter_cuda(
                device=device,
                id_dtypes=(torch.int32,),
                world=world_size,
                has_shared=False,
                store_mode=legacy_mode,
            )
            for k in valid_topks:
                _W34_SYMM_MOE_SCATTER_WARMED.add((dev_idx, world_size, hidden_size, k))

    from sglang.srt.runtime_context import get_resources

    buffers = getattr(get_resources(), "buffers", None)
    missing_list: List[Tuple[str, int, int, int]] = []
    cache_state_list: List[Tuple[str, str]] = []
    for k, side_cols, gather_cols in required_specs:
        cache_key = _cp_prefill_symm_cache_key(
            parallel.attn_cp_group,
            user="moe",
            width=hidden_size,
            side_cols=side_cols,
            gather_cols=gather_cols,
        )
        if not isinstance(buffers, dict) or cache_key not in buffers:
            cache_state_list.append((cache_key, "missing"))
            missing_list.append((cache_key, k, side_cols, gather_cols))
        elif buffers[cache_key] is None:
            cache_state_list.append((cache_key, "none"))
        else:
            cached = buffers[cache_key]
            c_max = int(getattr(cached, "max_rows", -1) or -1)
            r_bufs = getattr(cached, "_reduce_bufs", None)
            bufs_ok = (
                r_bufs is not None
                and len(r_bufs) == world_size
                and all(
                    r_buf.is_contiguous()
                    and r_buf.dtype == torch.bfloat16
                    and int(r_buf.data_ptr()) % 16 == 0
                    for r_buf in r_bufs
                )
            )
            c_ok = bufs_ok and getattr(cached, "_handle", None) is not None
            cache_state_list.append((cache_key, f"valid:{int(c_ok)}:{c_max}"))

    return W34SymmPrewarmPlan(
        eligible=True,
        hidden_size=hidden_size,
        required_specs=required_specs,
        missing_specs=tuple(missing_list),
        cache_states=tuple(cache_state_list),
        symm_min_rows=symm_min_rows,
        ca_max_pull_size=ca_max_pull_size,
    )


def compute_w34_padded_head_dispatch_signature(
    *,
    device: torch.device,
    bucket_rows: int,
    hidden_size: int,
    dtype: torch.dtype,
    symm_plan: Optional[W34SymmPrewarmPlan],
) -> Tuple[Any, ...]:
    """Compute a purely local, hashable effective collective-dispatch signature
    for ``bucket_rows`` covering BOTH Wave 34 #1 and #1A settings and pull caps.

    Executes zero collectives and zero cache mutations. Comparing this tuple
    across all TP/CP ranks before entering the padded-HEAD eager body catches
    single-rank env skew (``MIN_ROWS``, ``#1A`` enable/backend/min-rows,
    ``ca_comm.max_pull_size``, or eligibility) before any rank executes a data
    collective.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    symm_enabled = _h200_p_padded_head_symm_moe_enabled()
    symm_min_rows = _h200_p_padded_head_symm_moe_min_rows() if symm_enabled else 0
    symm_elig = bool(symm_enabled and symm_plan is not None and symm_plan.eligible)
    symm_rows_ok = bool(symm_elig and bucket_rows >= symm_min_rows)

    parallel = get_parallel()
    ca_comm = getattr(getattr(parallel, "tp_group", None), "ca_comm", None)
    ca_pull_cap = 0
    if (
        isinstance(ca_comm, CustomAllReduceV2)
        and not ca_comm.disabled
        and ca_comm.pull_enabled
    ):
        raw_cap = int(getattr(ca_comm, "max_pull_size", 0) or 0)
        if raw_cap > 0:
            ca_pull_cap = raw_cap

    symm_pull_ok = False
    if symm_rows_ok and ca_pull_cap > 0 and hidden_size > 0 and symm_plan is not None:
        q_bytes = bucket_rows * hidden_size
        symm_pull_ok = (
            q_bytes <= ca_pull_cap
            and q_bytes % 16 == 0
            and all(
                (bucket_rows * (((1 + 2 * k + 3) // 4) * 4) * 4) <= ca_pull_cap
                and (bucket_rows * (((1 + 2 * k + 3) // 4) * 4) * 4) % 16 == 0
                for k, _, _ in symm_plan.required_specs
            )
        )

    rs_enabled = _h200_p_padded_head_rs_enabled()
    rs_backend = _h200_p_padded_head_rs_backend() if rs_enabled else ""
    rs_min_rows = _h200_p_padded_head_rs_min_rows() if rs_enabled else 0
    rs_runtime_elig = (
        _w34_cp8_h200_runtime_eligible(device=device) is not None
        if rs_enabled
        else False
    )
    itemsize = int(getattr(dtype, "itemsize", 0) or 0)
    if itemsize <= 0:
        itemsize = int(torch.empty((), dtype=dtype).element_size())
    rs_in_bytes = (
        _W34_PADDED_HEAD_SYMM_MOE_WORLD_SIZE * bucket_rows * hidden_size * itemsize
        if (bucket_rows > 0 and hidden_size > 0 and itemsize > 0)
        else 0
    )
    if not (rs_enabled and rs_runtime_elig and bucket_rows >= rs_min_rows and rs_in_bytes > 0):
        rs_mode = "off"
    elif rs_backend == "nccl":
        rs_mode = "nccl"
    elif ca_pull_cap > 0 and rs_in_bytes <= ca_pull_cap:
        rs_mode = "ca_comm"
    elif rs_backend == "ca_comm":
        rs_mode = "stock"
    else:
        rs_mode = "nccl"

    return (
        int(bucket_rows),
        int(hidden_size),
        str(dtype),
        bool(symm_enabled),
        int(symm_min_rows),
        bool(symm_elig),
        bool(symm_rows_ok),
        bool(symm_pull_ok),
        int(ca_pull_cap),
        bool(rs_enabled),
        str(rs_backend),
        int(rs_min_rows),
        bool(rs_runtime_elig),
        str(rs_mode),
    )


def finalize_w34_padded_head_symm_moe_collective(
    plan: Optional[W34SymmPrewarmPlan],
    *,
    dispatch_signature: Optional[Tuple[Any, ...]] = None,
    gather_fn: Optional[Any] = None,
) -> bool:
    """Phase 2 (collective consensus + ordered symmetric buffer creation).

    Gathers ``(eligible, hidden_size, required_specs, missing_specs,
    cache_states, symm_min_rows, ca_max_pull_size, dispatch_signature)`` across
    all TP/CP ranks before any cache miss enters ``get_cp_prefill_symm``.
    Returns ``True`` when all ranks agree (either unanimously ineligible,
    unanimously warm, or after unanimously building identical ordered missing
    keys — ``+0.00 MiB`` relative to an existing/eager-48K-required
    allocation). Returns ``False`` on ALL ranks without entering rendezvous if
    ranks disagree on eligibility, effective bucket dispatch (#1/#1A settings
    or pull caps), required keys, or warm/none/cold cache state.
    """
    eff_plan = plan if plan is not None else _W34_SYMM_PLAN_INELIGIBLE
    payload = (
        bool(eff_plan.eligible),
        int(eff_plan.hidden_size),
        tuple(eff_plan.required_specs),
        tuple(eff_plan.missing_specs),
        tuple(eff_plan.cache_states),
        int(eff_plan.symm_min_rows),
        int(eff_plan.ca_max_pull_size),
        dispatch_signature,
    )
    parallel = get_parallel()
    tp_size = int(getattr(parallel, "tp_size", 1) or 1)
    tp_group = getattr(parallel, "tp_group", None)
    if gather_fn is not None:
        gathered = list(gather_fn(payload))
    elif tp_size > 1:
        cpu_group = getattr(tp_group, "cpu_group", None)
        if cpu_group is None:
            logger.error(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Missing tp_group.cpu_group for "
                "cross-rank symm prewarm consensus (tp_size=%d); skipping "
                "collective init.",
                tp_size,
            )
            return False
        world_size = int(getattr(tp_group, "world_size", tp_size) or tp_size)
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, payload, group=cpu_group)
    else:
        gathered = [payload]

    if not gathered or len(set(gathered)) != 1:
        logger.error(
            "[W34-P-PADDED-HEAD-SYMM-MOE] Asymmetric symm/dispatch prewarm "
            "state across ranks (%d distinct plans); aborting collective symm "
            "init without entering rendezvous.",
            len(set(gathered)),
        )
        return False

    if not eff_plan.eligible or not eff_plan.missing_specs:
        return True

    from sglang.srt.layers.communication.cp_prefill_symm import get_cp_prefill_symm

    cp_group = getattr(parallel, "attn_cp_group", None)
    if cp_group is None:
        return False
    for _, _k, side_cols, gather_cols in eff_plan.missing_specs:
        get_cp_prefill_symm(
            cp_group,
            user="moe",
            width=eff_plan.hidden_size,
            with_reduce=True,
            side_cols=side_cols,
            gather_cols=gather_cols,
        )
    return True


def prewarm_w34_padded_head_symm_moe_if_enabled(
    *,
    device: torch.device,
    hidden_size: int,
    topks: Tuple[int, ...] = (6,),
    model: Optional[Any] = None,
    start_layer: int = 0,
    end_layer: int = 0,
) -> bool:
    """Two-phase standalone wrapper for Wave 34 #1 prewarm.

    Executes ALL fallible checks (env parsing, topology/mode/TP1 eligibility,
    layer spec derivation, local JIT compile, and read-only cache inspection)
    inside a guarded local phase BEFORE any collective. On a multi-rank TP
    group (``tp_size > 1``), ALWAYS votes ``(local_ok, requested, eligible)``
    via a single CPU ``MIN`` all-reduce on ``[ok, req, elig, -req, -elig]``
    before any rank returns or raises, so single-rank env skew, TP1 exclusion,
    empty spec sets, or local exceptions never strand peers in a collective.

    Returns ``True`` iff #1 is enabled, eligible, and all ranks unanimously
    completed prewarm; returns ``False`` when OFF, ineligible, or aborted on
    rank disagreement/failure (never leaving healthy peers blocked in
    ``get_cp_prefill_symm`` rendezvous).
    """
    local_ok = True
    local_exc: Optional[Exception] = None
    requested = False
    plan: W34SymmPrewarmPlan = _W34_SYMM_PLAN_INELIGIBLE
    try:
        requested = _h200_p_padded_head_symm_moe_enabled()
        if requested:
            plan = prewarm_w34_padded_head_symm_moe_local(
                device=device,
                hidden_size=hidden_size,
                topks=topks,
                model=model,
                start_layer=start_layer,
                end_layer=end_layer,
            )
    except Exception as exc:  # noqa: BLE001 - coordinate failure before collectives
        local_ok = False
        local_exc = exc

    parallel = get_parallel()
    tp_size = int(getattr(parallel, "tp_size", 1) or 1)
    tp_group = getattr(parallel, "tp_group", None)
    cpu_group = getattr(tp_group, "cpu_group", None)
    if tp_size > 1:
        if cpu_group is None:
            if local_exc is not None:
                raise local_exc
            return False
        req_i = 1 if requested else 0
        elig_i = 1 if plan.eligible else 0
        vote = torch.tensor(
            [1 if local_ok else 0, req_i, elig_i, -req_i, -elig_i],
            dtype=torch.int32,
        )
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
        v_ok, min_req, min_elig, neg_max_req, neg_max_elig = (
            int(v) for v in vote.tolist()
        )
        max_req, max_elig = -neg_max_req, -neg_max_elig
        if not v_ok:
            if local_exc is not None:
                raise local_exc
            return False
        if (
            min_req != max_req
            or min_elig != max_elig
            or not min_req
            or not min_elig
        ):
            if min_req != max_req or min_elig != max_elig:
                logger.error(
                    "[W34-P-PADDED-HEAD-SYMM-MOE] Rank skew in standalone "
                    "prewarm vote (req=%d/%d elig=%d/%d); aborting collective "
                    "init without entering rendezvous.",
                    min_req,
                    max_req,
                    min_elig,
                    max_elig,
                )
            return False
    else:
        if not local_ok:
            assert local_exc is not None
            raise local_exc
        if not requested or not plan.eligible:
            return False

    consensus_ok = finalize_w34_padded_head_symm_moe_collective(plan)
    return bool(consensus_ok and plan.eligible)


def _resolve_cp_local_token_ids(
    input_ids: Optional[torch.Tensor],
    input_ids_global: Optional[torch.Tensor],
    *,
    local_rows: int,
    world_size: int,
    rank: int,
) -> Optional[torch.Tensor]:
    if input_ids is not None and input_ids.shape[0] == local_rows:
        return input_ids
    if (
        input_ids_global is not None
        and input_ids_global.shape[0] == world_size * local_rows
    ):
        return input_ids_global.tensor_split(world_size)[rank]
    return None


def _try_p_cp8_padded_head_symm_moe(
    *,
    moe: Any,
    local_hidden: torch.Tensor,
    forward_batch: Any,
    input_ids: Optional[torch.Tensor],
    input_ids_global: Optional[torch.Tensor],
    do_cp_shared_local: bool,
    cp_return_contiguous: bool,
) -> Tuple[
    bool,
    Optional[torch.Tensor],
    Optional[Tuple[torch.Tensor, torch.Tensor]],
    Optional[TopKOutput],
    Optional[torch.Tensor],
    Optional[torch.cuda.Event],
    Optional[torch.cuda.Stream],
    Optional[Any],
    Optional[torch.Tensor],
]:
    """Wave 34 #1: CUDA-Graph-safe CP8 PADDED_HEAD FP8 NVLink AG + overlapped
    ``alt_stream`` local router/head-pad-mask/TP1 ``shared_experts`` + deferred
    W15 scatter into pre-allocated ``CpPrefillSymm(user="moe")._reduce_bufs``.

    Strictly 3P CP8 ``cp_return_contiguous=True`` only (``attn_cp_size == tp_size
    == 8``, ``attn_dp_size == 1``, ``attn_tp_size == 1``) and opt-in via
    ``SGLANG_OPT_H200_P_PADDED_HEAD_SYMM_MOE=1``. All fail-closed guards execute
    strictly BEFORE ``alt_stream`` fork, ``ca_comm`` calls, or modifying state.
    """
    global _LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE
    _FAIL = (False, None, None, None, None, None, None, None, None)
    if (
        not cp_return_contiguous
        or not do_cp_shared_local
        or not _h200_p_padded_head_symm_moe_enabled()
    ):
        return _FAIL
    min_rows = _h200_p_padded_head_symm_moe_min_rows()
    if not local_hidden.is_cuda:
        return _FAIL
    ctx = _w34_cp8_h200_runtime_eligible(device=local_hidden.device)
    if ctx is None or _w34_symm_moe_global_mode_excluded():
        return _FAIL
    parallel, world_size, cp_rank = ctx
    if (
        forward_batch is None
        or bool(getattr(moe, "_enable_a2a_moe", False))
        or int(getattr(moe, "moe_ep_size", 1)) != 1
        or int(getattr(moe, "num_fused_shared_experts", 0)) != 0
        or _w34_moe_has_lora_wrapper(moe)
    ):
        return _FAIL
    if (
        local_hidden.ndim != 2
        or local_hidden.dtype != torch.bfloat16
        or not local_hidden.is_contiguous()
    ):
        return _FAIL
    local_rows, hidden_dim = local_hidden.shape
    if local_rows < min_rows or hidden_dim <= 0 or hidden_dim % 16 != 0:
        return _FAIL
    gate = getattr(moe, "gate", None)
    topk_mod = getattr(moe, "topk", None)
    if (
        gate is None
        or topk_mod is None
        or gate.weight.dtype != torch.bfloat16
        or local_rows <= gate.tiny_router_gemm_max_tokens
        or not hasattr(topk_mod, "topk_config")
        or topk_mod.topk_config.output_format != TopKOutputFormat.STANDARD
    ):
        return _FAIL
    top_k = int(getattr(moe, "top_k", 0) or 0)
    if top_k not in _W34_PADDED_HEAD_SYMM_MOE_SUPPORTED_TOP_KS:
        return _FAIL
    use_vision_topk = gate.e_score_correction_bias_vl is not None
    is_hash = bool(getattr(moe, "is_hash", False))
    local_ids = None
    if use_vision_topk or is_hash:
        local_ids = _resolve_cp_local_token_ids(
            input_ids,
            input_ids_global,
            local_rows=local_rows,
            world_size=world_size,
            rank=cp_rank,
        )
        if local_ids is None:
            return _FAIL

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.moe.moe_runner.humming import (
        can_humming_async_pre_quant_indexed,
        humming_quant_input_rows,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        get_cp_head_pad_mask_state,
        mask_cp_head_pad_moe_topk_ids,
    )
    from sglang.srt.models.deepseek_v4_cp_prefill import (
        _MAX_SCALE_COLS,
        _tp1_or_fp8_gather_cols,
    )

    if not can_humming_async_pre_quant_indexed(moe.experts, local_hidden):
        return _FAIL

    ca_comm = getattr(parallel.tp_group, "ca_comm", None)
    if not (
        isinstance(ca_comm, CustomAllReduceV2)
        and not ca_comm.disabled
        and ca_comm.pull_enabled
    ):
        return _FAIL

    # Enforce identical max_pull_size cap across BOTH eager warmup and graph
    # capture BEFORE running quant, cache lookup, or allocating tensors.
    side_cols = ((1 + 2 * top_k + 3) // 4) * 4
    q_local_bytes = local_rows * hidden_dim
    side_local_bytes = local_rows * side_cols * 4
    max_pull_size = int(getattr(ca_comm, "max_pull_size", 0) or 0)
    if (
        max_pull_size <= 0
        or q_local_bytes > max_pull_size
        or side_local_bytes > max_pull_size
        or q_local_bytes % 16 != 0
        or side_local_bytes % 16 != 0
    ):
        return _FAIL

    dev_idx = (
        local_hidden.device.index
        if local_hidden.device.index is not None
        else torch.cuda.current_device()
    )
    capturing = torch.cuda.is_current_stream_capturing()
    pull_key = (dev_idx, torch.bfloat16, world_size)
    sum_key = (dev_idx, world_size, hidden_dim)
    scatter_key = (dev_idx, world_size, hidden_dim, top_k)
    if capturing and (
        pull_key not in _W34_SYMM_MOE_PULL_WARMED
        or sum_key not in _W34_SYMM_MOE_SUM_WARMED
        or scatter_key not in _W34_SYMM_MOE_SCATTER_WARMED
    ):
        return _FAIL

    # Validate head_pad_state layout consistency BEFORE read-only symm lookup
    # or any tensor allocations (strict zero side effects on decline).
    pad_state = get_cp_head_pad_mask_state()
    local_valid_buf: Optional[torch.Tensor] = None
    if pad_state is not None:
        valid_buf, bucket_rows, pad_cp_size = pad_state
        if (
            bucket_rows != local_rows
            or pad_cp_size != world_size
            or not isinstance(valid_buf, torch.Tensor)
            or valid_buf.numel() != 1
            or valid_buf.device != local_hidden.device
            or valid_buf.dtype not in (torch.int32, torch.int64)
        ):
            return _FAIL
        local_valid_buf = valid_buf

    # Strictly read-only lookup in get_resources().buffers (NEVER mutates cache
    # or enters collective allocation on a decline; creation belongs to prewarm
    # or eager CpMoeSymmTransport).
    comm = _lookup_cp_prefill_symm_readonly(
        parallel.attn_cp_group,
        user="moe",
        width=hidden_dim,
        side_cols=2 * top_k + _MAX_SCALE_COLS,
        gather_cols=_tp1_or_fp8_gather_cols(moe, hidden_dim),
    )
    global_rows = world_size * local_rows
    if (
        comm is None
        or comm._reduce_bufs is None
        or comm._handle is None
        or comm.world_size != world_size
        or comm.rank != cp_rank
        or comm.width != hidden_dim
        or global_rows > comm.max_rows
    ):
        return _FAIL
    for r_buf in comm._reduce_bufs:
        if (
            not r_buf.is_contiguous()
            or r_buf.dtype != torch.bfloat16
            or int(r_buf.data_ptr()) % 16 != 0
        ):
            return _FAIL

    # Step 1 (main stream): row-local FP8 quant on local_rows only (8x smaller, bitwise).
    quant_pair = humming_quant_input_rows(moe.experts, local_hidden)
    if quant_pair is None:
        return _FAIL
    q_local, scale_local = quant_pair
    if (
        q_local.dtype != torch.float8_e4m3fn
        or not q_local.is_contiguous()
        or q_local.shape != (local_rows, hidden_dim)
        or scale_local.dtype != torch.float32
        or not scale_local.is_contiguous()
        or scale_local.shape != (local_rows, 1)
    ):
        return _FAIL

    # Allocate contiguous FP8 q_global (50% wire & HBM vs BF16 gathered_hidden).
    q_global = torch.empty(
        (global_rows, hidden_dim),
        dtype=torch.float8_e4m3fn,
        device=local_hidden.device,
    )
    q_local_bf16 = q_local.view(torch.bfloat16).view(local_rows, hidden_dim // 2)
    q_global_bf16 = q_global.view(torch.bfloat16).view(global_rows, hidden_dim // 2)

    # 16B-aligned side packet: [scale (1), ids (top_k), weights (top_k), zero pad].
    local_side = torch.zeros(
        (local_rows, side_cols), dtype=torch.int32, device=local_hidden.device
    )
    global_side = torch.empty(
        (global_rows, side_cols), dtype=torch.int32, device=local_hidden.device
    )
    local_side_bf16 = local_side.view(torch.bfloat16)
    global_side_bf16 = global_side.view(torch.bfloat16)

    if not (
        int(q_local_bf16.data_ptr()) % 16 == 0
        and int(q_global_bf16.data_ptr()) % 16 == 0
        and int(local_side_bf16.data_ptr()) % 16 == 0
        and int(global_side_bf16.data_ptr()) % 16 == 0
        and ca_comm.can_all_gather(q_local_bf16, q_global_bf16)
        and ca_comm.can_all_gather(local_side_bf16, global_side_bf16)
    ):
        return _FAIL

    current_stream = torch.cuda.current_stream()
    raw_alt = getattr(moe, "alt_stream", None)
    alt_stream = raw_alt if (raw_alt is not None and raw_alt != current_stream) else None

    if not _LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE:
        _LOGGED_H200_P_CP8_PADDED_HEAD_SYMM_MOE = True
        if cp_rank == 0:
            logger.info(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Active "
                "(cp_size=%d, local_rows=%d, min_rows=%d, hidden=%d, top_k=%d, "
                "wire_bytes_per_row=%d vs bf16=%d, capturing=%s, pad_mask=%s, "
                "alt_stream=%s, symm_reused_max_rows=%d).",
                world_size,
                local_rows,
                min_rows,
                hidden_dim,
                top_k,
                hidden_dim + side_cols * 4,
                hidden_dim * 2,
                capturing,
                local_valid_buf is not None,
                alt_stream is not None,
                comm.max_rows,
            )

    alt_forked = False
    router_ready_ev: Optional[torch.cuda.Event] = None
    shared_ready_ev: Optional[torch.cuda.Event] = None
    shared_local: Optional[torch.Tensor] = None

    try:
        if alt_stream is not None:
            alt_stream.wait_stream(current_stream)
            alt_forked = True
            local_hidden.record_stream(alt_stream)
            scale_local.record_stream(alt_stream)
            local_side.record_stream(alt_stream)
            if local_ids is not None:
                local_ids.record_stream(alt_stream)
            if local_valid_buf is not None:
                local_valid_buf.record_stream(alt_stream)
        # Main stream issues FP8 AG FIRST (zero CUDA Graph stream explosion).
        # Because ca_comm.all_gather executes a 2-phase 8-rank device barrier
        # after the prior layer's w10_sum_slots_add_pad0 grid completion, all
        # peers have finished reading CpPrefillSymm._reduce_bufs before this
        # layer later writes into _reduce_bufs (invariant to attention type).
        ca_comm.all_gather(q_local_bf16, q_global_bf16)
        if not capturing:
            _W34_SYMM_MOE_PULL_WARMED.add(pull_key)

        stream_ctx = (
            torch.cuda.stream(alt_stream) if alt_stream is not None else nullcontext()
        )
        with stream_ctx:
            local_logits = gate(local_hidden)
            if use_vision_topk:
                local_topk = vision_topk(moe, local_logits, local_ids)
            else:
                topk_kwargs = {"input_ids": local_ids} if is_hash else {}
                local_topk = topk_mod(local_hidden, local_logits, **topk_kwargs)
            ids_i32 = local_topk.topk_ids
            if ids_i32.dtype != torch.int32 or not ids_i32.is_contiguous():
                ids_i32 = ids_i32.to(torch.int32).contiguous()
            if local_valid_buf is not None:
                if not mask_cp_head_pad_moe_topk_ids(
                    ids_i32, local_valid_buf, bucket_rows=local_rows, cp_size=1
                ):
                    raise RuntimeError(
                        "[W34-P-PADDED-HEAD-SYMM-MOE] Local CP-HEAD pad-mask "
                        f"failed for shape={tuple(ids_i32.shape)}, dtype={ids_i32.dtype}"
                    )
            w_f32 = local_topk.topk_weights
            if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
                w_f32 = w_f32.to(torch.float32).contiguous()
            local_side[:, 0].copy_(scale_local[:, 0].view(torch.int32))
            local_side[:, 1 : 1 + top_k].copy_(ids_i32)
            local_side[:, 1 + top_k : 1 + 2 * top_k].copy_(w_f32.view(torch.int32))
            if alt_stream is not None:
                local_side.record_stream(current_stream)
                router_ready_ev = alt_stream.record_event()
            shared_local = moe._forward_shared_experts(local_hidden)
            if alt_stream is not None:
                shared_local.record_stream(current_stream)
                shared_ready_ev = alt_stream.record_event()

        # Wait ONLY for router_ready_ev so shared_local keeps overlapping side AG,
        # Humming align/w13/w2, W15 scatter, and symm.barrier(1)!
        if router_ready_ev is not None:
            current_stream.wait_event(router_ready_ev)
        ca_comm.all_gather(local_side_bf16, global_side_bf16)
        g_scale = global_side[:, :1].contiguous().view(torch.float32)
        g_ids = global_side[:, 1 : 1 + top_k].contiguous()
        g_weights = (
            global_side[:, 1 + top_k : 1 + 2 * top_k].contiguous().view(torch.float32)
        )
        topk_out = StandardTopKOutput(
            topk_weights=g_weights,
            topk_ids=g_ids,
            router_logits=None,
        )
        return (
            True,
            q_global,
            (q_global, g_scale),
            topk_out,
            shared_local,
            shared_ready_ev,
            alt_stream if alt_forked else None,
            comm,
            local_valid_buf,
        )
    except BaseException:
        if alt_forked:
            try:
                current_stream.wait_stream(alt_stream)
            except BaseException:
                pass
        raise


def _get_cuda_device_fingerprint() -> Tuple[str, Optional[Tuple[int, int]], int]:
    """Return ``(device_name, (major, minor), sm_count)`` for SM90 H200 triple-lock."""
    if _is_hip or not torch.cuda.is_available():
        return ("non-cuda", None, 0)
    try:
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        name = str(getattr(props, "name", "") or "")
        major = getattr(props, "major", None)
        minor = getattr(props, "minor", None)
        sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
        if major is None or minor is None:
            return (name or "unknown", None, sm_count)
        return (name, (int(major), int(minor)), sm_count)
    except Exception:
        return ("unknown", None, 0)


def _is_h200_sm90_fingerprint(
    device_name: str,
    sm_capability: Optional[Tuple[int, int]],
    sm_count: int,
) -> bool:
    return (
        device_name == _H200_DEVICE_NAME
        and sm_capability == _H200_SM90_CAPABILITY
        and sm_count == _H200_SM_COUNT
    )


def _infer_model_dtype_name(
    model: Any, moe_layers: Sequence[Tuple[str, Any]]
) -> str:
    for _, mod in moe_layers:
        w = getattr(getattr(mod, "gate", None), "weight", None)
        if isinstance(w, torch.Tensor):
            return str(w.dtype)
    cfg = getattr(model, "config", None)
    for attr in ("torch_dtype", "dtype"):
        val = getattr(cfg, attr, None)
        if val is not None:
            s = str(val)
            return s if s.startswith("torch.") else f"torch.{s}"
    return "unknown"


def _layer_uses_humming_indexed(mod: Any) -> bool:
    if bool(getattr(mod, "_enable_a2a_moe", False)):
        return False
    if int(getattr(mod, "moe_ep_size", 1)) != 1:
        return False
    experts = getattr(mod, "experts", None)
    if experts is None:
        return False
    n_local = getattr(experts, "num_local_experts", None)
    n_global = getattr(experts, "num_experts", None)
    if n_local is not None and n_global is not None and int(n_local) != int(n_global):
        return False
    try:
        from sglang.srt.layers.moe.moe_runner.humming import (
            HummingGemmType,
            get_standard_humming_moe_gemm_type,
        )
        from sglang.srt.layers.quantization.humming import HummingMoEMethod
        from sglang.srt.layers.quantization.mxfp4_humming_moe import (
            Mxfp4HummingMoEMethod,
        )

        qm = getattr(experts, "quant_method", None)
        if not isinstance(qm, (HummingMoEMethod, Mxfp4HummingMoEMethod)):
            return False
        return get_standard_humming_moe_gemm_type() == HummingGemmType.INDEXED
    except Exception:
        return False


def _check_same_node_symm_ok(tp_group: Any) -> bool:
    if tp_group is None:
        return False
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        return False
    try:
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        return bool(all(in_the_same_node_as(cpu_group, source_rank=0)))
    except Exception:
        return False


def _allocate_local_d1_moe_scatter_rs_symm(
    tp_group: Any,
    *,
    hidden_size: int = _D1_SCATTER_RS_HIDDEN_SIZE,
    max_local_rows: int = _D1_SCATTER_RS_MAX_LOCAL_ROWS,
) -> D1MoeScatterRsSymm:
    """Step 1A helper: local-only P2P tensor allocation (ZERO collective / barrier)."""
    return D1MoeScatterRsSymm.allocate_local(
        tp_group=tp_group,
        hidden_size=hidden_size,
        max_local_rows=max_local_rows,
    )


def _prewarm_d1_moe_scatter_rs_kernels(
    *,
    device: torch.device,
    hidden_size: int = _D1_SCATTER_RS_HIDDEN_SIZE,
) -> None:
    from sglang.kernels.ops.communication.cp_prefill_symm import (
        prewarm_w10_sum_slots_add_pad0,
    )
    from sglang.kernels.ops.moe.moe_fused_mul_sum import prewarm_moe_scatter_cuda

    prewarm_moe_scatter_cuda(
        device=device,
        id_dtypes=(torch.int32,),
        world=_D1_SCATTER_RS_WORLD_SIZE,
        has_shared=False,
        store_mode=_D1_SCATTER_RS_STORE_MODE,
    )
    prewarm_w10_sum_slots_add_pad0(
        device=device,
        world=_D1_SCATTER_RS_WORLD_SIZE,
        hidden=hidden_size,
        single_round_shared=True,
    )


def _release_symm_if_present(symm: Optional[Any]) -> None:
    if symm is not None and hasattr(symm, "release"):
        try:
            symm.release()
        except BaseException:
            pass


def coordinate_d1_moe_scatter_rs_startup(
    model: Any, moe_layers: Sequence[Tuple[str, Any]]
) -> _D1MoeScatterRsFrozenPolicy:
    """Startup TP-group consensus + deadlock-free two-stage symmetric-memory
    pre-allocation + kernel prewarm for Wave 10 D1 MoE scatter-RS.

    Protocol-safety guarantees:
      1. Uniform pre-parse env consensus: raw env strings are
         gathered across all TP ranks in Phase 0 BEFORE parsing; all 8/8 ranks
         then parse in identical rank order so any single-rank invalid env
         deterministically raises ``ValueError`` across all 8/8 ranks with zero
         collective hang.
      2. Phase 0 TP-group config/hardware/layer consensus: any cross-rank
         divergence raises ``RuntimeError`` across all 8/8 ranks.
      3. Strict H200 + SM90 ``(9, 0)`` + 132-SM triple-lock, ``world_size==8``,
         ``attn_dp_size==8``, ``hidden_size==5120``, ``bfloat16``,
         ``top_k in (3, 6)``, Humming INDEXED, non-deterministic, non-LoRA,
         same-node NVLink symmetric memory.
      4. Deadlock-free two-stage symm allocation & BaseException broadcast:
           - Phase 1A performs ONLY local P2P tensor allocation (NO rendezvous,
             NO ``dist.barrier``).
           - Phase 1B exchanges ``alloc_ok`` across all 8 ranks (even when a
             rank caught ``MemoryError`` / ``KeyboardInterrupt``); if ANY rank
             failed, all 8 ranks release local buffers and roll back WITHOUT
             ever touching ``rendezvous`` or ``dist.barrier``.
           - Phase 1C (only after 8/8 ``alloc_ok``) executes
             ``finalize_rendezvous()`` (NO ``dist.barrier``) + kernel prewarm.
           - Phase 2 exchanges ``ok`` across all 8 ranks (acting as the
             post-synchronize 8-rank fence and handling any Phase 1C
             ``BaseException`` without hanging peers) before unanimous commit or
             rollback, then re-raises any captured fatal ``BaseException`` /
             ``MemoryError`` on the originating rank.
    """
    global _FROZEN_D1_MOE_SCATTER_RS_POLICY, _D1_MOE_SCATTER_RS_SYMM

    # Collect raw env values without raising before Phase 0 consensus so all
    # ranks enter all_gather_object symmetrically.
    raw_w10_env = os.getenv(envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.name)
    raw_w10_default = (
        bool(envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.get())
        if raw_w10_env is None
        else False
    )
    raw_fp8_ag_env = os.getenv("SGLANG_OPT_H200_D1_DP8_FP8_AG")
    looks_enabled = (
        raw_w10_env is not None
        and raw_w10_env.strip().lower() not in ("", "0", "false", "no", "off")
    ) or (raw_w10_env is None and raw_w10_default)

    shared_expert_local = bool(SHARED_EXPERT_LOCAL)
    lora_enabled = _is_lora_globally_enabled()
    deterministic = bool(get_exec().deterministic.enable_deterministic_inference)
    a2a_none = bool(get_moe_a2a_backend().is_none())

    parallel = get_parallel()
    tp_size = int(getattr(parallel, "tp_size", 1))
    tp_rank = int(getattr(parallel, "tp_rank", 0))
    attn_dp_size = int(getattr(parallel, "attn_dp_size", 1))
    attn_tp_size = int(getattr(parallel, "attn_tp_size", 1))
    attn_cp_size = int(getattr(parallel, "attn_cp_size", 1))
    device_name, sm_capability, sm_count = _get_cuda_device_fingerprint()

    model_cfg = getattr(model, "config", None)
    hidden_size = int(getattr(model_cfg, "hidden_size", 0) or 0)
    dtype_name = _infer_model_dtype_name(model, moe_layers)
    layer_names = tuple(name for name, _ in moe_layers)
    layer_top_ks = tuple(int(getattr(mod, "top_k", 0) or 0) for _, mod in moe_layers)
    uses_humming = (
        all(_layer_uses_humming_indexed(mod) for _, mod in moe_layers)
        if moe_layers
        else False
    )
    layer_has_lora = any(
        _mlp_has_lora_wrapper(getattr(mod, "shared_experts", None))
        or _layer_has_lora_wrapper(getattr(mod, "gate", None))
        for _, mod in moe_layers
    )

    local_cfg = {
        "model_cls": type(model).__name__,
        "raw_w10_env": raw_w10_env,
        "raw_w10_default": raw_w10_default,
        "raw_fp8_ag_env": raw_fp8_ag_env,
        "shared_expert_local": shared_expert_local,
        "tp_size": tp_size,
        "attn_dp_size": attn_dp_size,
        "attn_tp_size": attn_tp_size,
        "attn_cp_size": attn_cp_size,
        "lora_enabled": lora_enabled,
        "deterministic": deterministic,
        "a2a_none": a2a_none,
        "device_name": device_name,
        "sm_capability": sm_capability,
        "sm_count": sm_count,
        "hidden_size": hidden_size,
        "dtype_name": dtype_name,
        "layer_names": layer_names,
        "layer_top_ks": layer_top_ks,
        "uses_humming": uses_humming,
        "layer_has_lora": layer_has_lora,
    }

    # Phase 0: Cross-rank startup configuration & hardware consensus.
    all_cfgs = _tp_all_gather_object(
        parallel,
        local_cfg,
        require_collective=looks_enabled,
    )

    # Deterministic post-Phase-0 env validation across all ranks in identical order.
    parsed_enabled_list: List[bool] = []
    parsed_fp8_ag_list: List[bool] = []
    try:
        for r_idx, cfg in enumerate(all_cfgs):
            r_w10 = _parse_bool_env_str(
                f"{envs.SGLANG_OPT_H200_D1_MOE_SCATTER_RS.name}[rank={r_idx}]",
                cfg.get("raw_w10_env"),
                default=bool(cfg.get("raw_w10_default", False)),
            )
            r_fp8 = _parse_bool_env_str(
                f"SGLANG_OPT_H200_D1_DP8_FP8_AG[rank={r_idx}]",
                cfg.get("raw_fp8_ag_env"),
                default=False,
            )
            parsed_enabled_list.append(r_w10)
            parsed_fp8_ag_list.append(r_fp8)
    except ValueError:
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = None
        raise

    enabled = parsed_enabled_list[0]
    fp8_ag_enabled = parsed_fp8_ag_list[0]

    # Compare parsed env booleans + every structural/hardware field across all ranks.
    _RAW_ENV_KEYS = ("raw_w10_env", "raw_w10_default", "raw_fp8_ag_env")
    mismatches: List[str] = []
    if any(v != parsed_enabled_list[0] for v in parsed_enabled_list[1:]):
        mismatches.append(f"enabled={parsed_enabled_list!r}")
    if any(v != parsed_fp8_ag_list[0] for v in parsed_fp8_ag_list[1:]):
        mismatches.append(f"fp8_ag_enabled={parsed_fp8_ag_list!r}")
    ref_cfg = all_cfgs[0]
    for key in ref_cfg:
        if key in _RAW_ENV_KEYS:
            continue
        vals = [cfg.get(key) for cfg in all_cfgs]
        if any(v != vals[0] for v in vals[1:]):
            mismatches.append(f"{key}={vals!r}")
    if mismatches:
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = None
        raise RuntimeError(
            "[W10-D1-MOE-SCATTER-RS] Cross-rank startup configuration mismatch across "
            f"TP group (refusing startup to prevent collective divergence): "
            + "; ".join(mismatches)
        )

    policy_fields = dict(
        enabled=enabled,
        fp8_ag_enabled=fp8_ag_enabled,
        shared_expert_local=shared_expert_local,
        tp_size=tp_size,
        attn_dp_size=attn_dp_size,
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        lora_enabled=lora_enabled or layer_has_lora,
        deterministic=deterministic,
        a2a_none=a2a_none,
        device_name=device_name,
        sm_capability=sm_capability,
        sm_count=sm_count,
        hidden_size=hidden_size,
        dtype_name=dtype_name,
        max_local_rows=_D1_SCATTER_RS_MAX_LOCAL_ROWS,
    )

    # Cross-model consistency between Target and Draft in the same process.
    if _FROZEN_D1_MOE_SCATTER_RS_POLICY is not None:
        prev = _FROZEN_D1_MOE_SCATTER_RS_POLICY
        drift = [
            f"{k}: prev={getattr(prev, k)!r} vs curr={v!r}"
            for k, v in policy_fields.items()
            if getattr(prev, k) != v
        ]
        if drift:
            _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
            _D1_MOE_SCATTER_RS_SYMM = None
            _FROZEN_D1_MOE_SCATTER_RS_POLICY = None
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] Cross-model policy drift between Target and "
                f"{type(model).__name__}: " + "; ".join(drift)
            )

    if not enabled:
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    if (
        _FROZEN_D1_MOE_SCATTER_RS_POLICY is not None
        and not _FROZEN_D1_MOE_SCATTER_RS_POLICY.committed
    ):
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    if not moe_layers:
        keep_prev = (
            _FROZEN_D1_MOE_SCATTER_RS_POLICY is not None
            and _FROZEN_D1_MOE_SCATTER_RS_POLICY.committed
            and not policy_fields["lora_enabled"]
            and _D1_MOE_SCATTER_RS_SYMM is not None
        )
        if not keep_prev:
            _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
            _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=keep_prev
        )
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    # Unanimous eligibility checks (all ranks agreed on every field in Phase 0).
    skip_reasons: List[str] = []
    if not fp8_ag_enabled:
        skip_reasons.append("SGLANG_OPT_H200_D1_DP8_FP8_AG is off")
    if not shared_expert_local:
        skip_reasons.append("SGLANG_DP_SHARED_EXPERT_LOCAL is off")
    if policy_fields["lora_enabled"]:
        skip_reasons.append("LoRA/UNO is enabled")
    if deterministic:
        skip_reasons.append("deterministic inference is enabled")
    if not a2a_none:
        skip_reasons.append("moe_a2a_backend is not none")
    if (
        tp_size != _D1_SCATTER_RS_WORLD_SIZE
        or attn_dp_size != _D1_SCATTER_RS_WORLD_SIZE
        or attn_tp_size != 1
        or attn_cp_size != 1
    ):
        skip_reasons.append(
            f"topology tp={tp_size},dp={attn_dp_size},attn_tp={attn_tp_size},cp={attn_cp_size} "
            f"!= (8,8,1,1)"
        )
    if not _is_h200_sm90_fingerprint(device_name, sm_capability, sm_count):
        skip_reasons.append(
            f"device={device_name!r},cap={sm_capability!r},sm={sm_count} != H200 SM90 132SM"
        )
    if hidden_size != _D1_SCATTER_RS_HIDDEN_SIZE:
        skip_reasons.append(f"hidden_size={hidden_size} != {_D1_SCATTER_RS_HIDDEN_SIZE}")
    if dtype_name != "torch.bfloat16":
        skip_reasons.append(f"dtype={dtype_name!r} != 'torch.bfloat16'")
    if any(k not in _D1_SCATTER_RS_SUPPORTED_TOP_KS for k in layer_top_ks):
        skip_reasons.append(f"unsupported layer top_k in {sorted(set(layer_top_ks))}")
    if not uses_humming:
        skip_reasons.append("not all MoE layers use Humming INDEXED (EP=1)")

    if skip_reasons:
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        if tp_rank == 0:
            logger.warning(
                "[W10-D1-MOE-SCATTER-RS] Unanimously inactive for %s: %s",
                type(model).__name__,
                "; ".join(skip_reasons),
            )
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    # Phase 0.5: Unanimous collective same-node check before local allocation.
    tp_group = getattr(parallel, "tp_group", None)
    if not _check_same_node_symm_ok(tp_group):
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        if tp_rank == 0:
            logger.warning(
                "[W10-D1-MOE-SCATTER-RS] Unanimously inactive for %s: "
                "tp_group ranks are not on the same NVLink node.",
                type(model).__name__,
            )
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    # Phase 1A: Local-only symmetric tensor allocation (ZERO collective /
    # ZERO rendezvous / ZERO dist.barrier). Reuse existing Target workspace for Draft.
    staged_symm: Optional[D1MoeScatterRsSymm] = _D1_MOE_SCATTER_RS_SYMM
    reused_existing = staged_symm is not None
    local_alloc_ok = True
    alloc_err: Optional[str] = None
    alloc_exc_name: Optional[str] = None
    alloc_fatal_exc: Optional[BaseException] = None
    if not reused_existing:
        try:
            staged_symm = _allocate_local_d1_moe_scatter_rs_symm(
                tp_group,
                hidden_size=hidden_size,
                max_local_rows=_D1_SCATTER_RS_MAX_LOCAL_ROWS,
            )
        except BaseException as exc:
            local_alloc_ok = False
            alloc_exc_name = type(exc).__name__
            alloc_err = f"{alloc_exc_name}: {exc}"
            _release_symm_if_present(staged_symm)
            staged_symm = None
            if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
                alloc_fatal_exc = exc

    # Phase 1B: Unanimous allocation consensus BEFORE any rendezvous
    # or barrier. Even on BaseException/KeyboardInterrupt/MemoryError, best-effort
    # broadcast alloc_ok=False so peer ranks roll back cleanly without hanging.
    alloc_status = {
        "rank": tp_rank,
        "alloc_ok": local_alloc_ok,
        "err": alloc_err,
        "exc": alloc_exc_name,
    }
    try:
        all_alloc = _tp_all_gather_object(
            parallel, alloc_status, require_collective=True
        )
    except BaseException:
        if not reused_existing:
            _release_symm_if_present(staged_symm)
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        if alloc_fatal_exc is not None:
            raise alloc_fatal_exc
        raise

    unanimous_alloc = (
        all(bool(st.get("alloc_ok")) for st in all_alloc) and staged_symm is not None
    )
    if not unanimous_alloc:
        _release_symm_if_present(staged_symm)
        if _D1_MOE_SCATTER_RS_SYMM is not staged_symm:
            _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        if tp_rank == 0:
            reasons = [
                f"rank{st.get('rank')}:{st.get('err')}"
                for st in all_alloc
                if not st.get("alloc_ok")
            ]
            logger.warning(
                "[W10-D1-MOE-SCATTER-RS] Unanimous rollback before symm rendezvous "
                "for %s (failed ranks: %s).",
                type(model).__name__,
                ", ".join(reasons) if reasons else "local allocation failed",
            )
        if alloc_fatal_exc is not None:
            raise alloc_fatal_exc
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    # Phase 1C: All 8/8 allocated locally -> rendezvous peer buffers + prewarm
    # kernels (NO dist.barrier here; Phase 2 all_gather_object synchronizes ranks).
    local_ok = True
    first_skip_reason: Optional[str] = None
    stage_exc_name: Optional[str] = None
    stage_fatal_exc: Optional[BaseException] = None
    if not reused_existing:
        try:
            staged_symm.finalize_rendezvous()
            _prewarm_d1_moe_scatter_rs_kernels(
                device=staged_symm.device,
                hidden_size=hidden_size,
            )
        except BaseException as exc:
            local_ok = False
            stage_exc_name = type(exc).__name__
            first_skip_reason = f"{stage_exc_name}: {exc}"
            if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
                stage_fatal_exc = exc

    # Phase 2: Unanimous TP-group commit or rollback (also acts as the
    # post-synchronize 8-rank barrier). Best-effort broadcast ok=False on
    # BaseException/KeyboardInterrupt/MemoryError before re-raising.
    local_status = {
        "rank": tp_rank,
        "ok": local_ok,
        "skip_reason": first_skip_reason,
        "exc": stage_exc_name,
    }
    try:
        all_status = _tp_all_gather_object(
            parallel, local_status, require_collective=True
        )
    except BaseException:
        _release_symm_if_present(staged_symm)
        if _D1_MOE_SCATTER_RS_SYMM is not staged_symm:
            _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
        _D1_MOE_SCATTER_RS_SYMM = None
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=False
        )
        if stage_fatal_exc is not None:
            raise stage_fatal_exc
        raise

    unanimous_ok = (
        all(bool(st.get("ok")) for st in all_status) and staged_symm is not None
    )

    if unanimous_ok:
        _D1_MOE_SCATTER_RS_SYMM = staged_symm
        _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
            **policy_fields, committed=True
        )
        if tp_rank == 0:
            logger.info(
                "[W10-D1-MOE-SCATTER-RS] Committed across %d TP ranks for %s "
                "(%d MoE layers, top_k=%s, symm=%.2f MiB/GPU, max_local_rows=%d, "
                "store_mode=%s, group_rows=%d, reused_symm=%s).",
                tp_size,
                type(model).__name__,
                len(moe_layers),
                sorted(set(layer_top_ks)),
                staged_symm.nbytes / (1024 * 1024),
                _D1_SCATTER_RS_MAX_LOCAL_ROWS,
                _D1_SCATTER_RS_STORE_MODE,
                _D1_SCATTER_RS_GROUP_ROWS,
                reused_existing,
            )
        return _FROZEN_D1_MOE_SCATTER_RS_POLICY

    _release_symm_if_present(staged_symm)
    if _D1_MOE_SCATTER_RS_SYMM is not staged_symm:
        _release_symm_if_present(_D1_MOE_SCATTER_RS_SYMM)
    _D1_MOE_SCATTER_RS_SYMM = None
    _FROZEN_D1_MOE_SCATTER_RS_POLICY = _D1MoeScatterRsFrozenPolicy(
        **policy_fields, committed=False
    )
    if tp_rank == 0:
        reasons = [
            f"rank{st.get('rank')}:{st.get('skip_reason')}"
            for st in all_status
            if not st.get("ok")
        ]
        logger.warning(
            "[W10-D1-MOE-SCATTER-RS] Unanimous rollback to E027 RS path for %s "
            "(failed ranks: %s).",
            type(model).__name__,
            ", ".join(reasons) if reasons else "staging failed",
        )
    if stage_fatal_exc is not None:
        raise stage_fatal_exc
    return _FROZEN_D1_MOE_SCATTER_RS_POLICY


def _resolve_d1_moe_scatter_rs_symm(
    *,
    moe: Any,
    local_hidden: torch.Tensor,
    shared_local: Optional[torch.Tensor],
    forward_batch: Any,
    use_cp: bool,
    use_reduce_scatter: bool,
    use_reduce_scatterv: bool,
    use_tp_attn_a2a_scatter: bool,
) -> Optional[D1MoeScatterRsSymm]:
    """Rank-uniform lockstep runtime gate for Wave 10 D1 MoE scatter-RS.

    Returns the startup-allocated ``D1MoeScatterRsSymm`` iff the frozen startup
    policy is unanimously committed and this layer/batch satisfies every
    in-envelope constraint (``did_fp8_ag=True`` caller, ``0 < M_loc <= 384``,
    ``hidden=5120``, ``bfloat16``, ``top_k in (3, 6)``, H200 SM90). Otherwise
    returns ``None`` across all 8 ranks in lockstep.
    """
    global _LOGGED_H200_D1_MOE_SCATTER_RS
    policy = _FROZEN_D1_MOE_SCATTER_RS_POLICY
    if policy is None:
        # Always fail-fast on invalid env even if startup consensus was skipped.
        _h200_d1_moe_scatter_rs_enabled()
        return None
    if not policy.enabled or not policy.committed:
        return None
    symm = _D1_MOE_SCATTER_RS_SYMM
    if symm is None:
        return None
    if not _is_h200_sm90_fingerprint(
        policy.device_name, policy.sm_capability, policy.sm_count
    ):
        return None
    if (
        _is_hip
        or use_cp
        or not use_reduce_scatter
        or use_reduce_scatterv
        or should_use_dp_reduce_scatterv()
        or use_tp_attn_a2a_scatter
        or shared_local is None
        or forward_batch is None
        or forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
        or get_exec().deterministic.enable_deterministic_inference
        or _is_lora_globally_enabled()
        or bool(getattr(moe, "_enable_a2a_moe", False))
        or int(getattr(moe, "moe_ep_size", 1)) != 1
        or _mlp_has_lora_wrapper(getattr(moe, "shared_experts", None))
        or _layer_has_lora_wrapper(getattr(moe, "gate", None))
    ):
        return None
    if (
        local_hidden.ndim != 2
        or local_hidden.dtype != torch.bfloat16
        or local_hidden.device != symm.device
    ):
        return None
    local_rows, hidden_dim = local_hidden.shape
    if (
        local_rows <= 0
        or local_rows > policy.max_local_rows
        or local_rows > symm.max_local_rows
        or hidden_dim != _D1_SCATTER_RS_HIDDEN_SIZE
        or hidden_dim != symm.hidden_size
    ):
        return None
    if (
        shared_local.ndim != 2
        or shared_local.shape[0] < local_rows
        or shared_local.shape[1] != hidden_dim
        or shared_local.dtype != torch.bfloat16
        or shared_local.device != symm.device
    ):
        return None
    top_k = int(getattr(moe, "top_k", 0) or 0)
    if top_k not in _D1_SCATTER_RS_SUPPORTED_TOP_KS:
        return None
    parallel = get_parallel()
    if (
        parallel.tp_size != _D1_SCATTER_RS_WORLD_SIZE
        or parallel.tp_size != symm.world_size
        or parallel.attn_dp_size != _D1_SCATTER_RS_WORLD_SIZE
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.tp_rank != symm.rank
    ):
        return None
    if not _LOGGED_H200_D1_MOE_SCATTER_RS:
        _LOGGED_H200_D1_MOE_SCATTER_RS = True
        if parallel.tp_rank == 0:
            logger.info(
                "[W10-D1-MOE-SCATTER-RS] Active on H200 D1 DP8 "
                "(local_rows=%d, max_local_rows=%d, hidden=%d, top_k=%d, "
                "store_mode=%s, group_rows=%d).",
                local_rows,
                symm.max_local_rows,
                hidden_dim,
                top_k,
                _D1_SCATTER_RS_STORE_MODE,
                _D1_SCATTER_RS_GROUP_ROWS,
            )
    return symm


def _h200_d1_dp8_fp8_ag_enabled() -> bool:
    """Opt-in Wave 8 Phase-2 switch: TP1 local shared_experts + local router +
    single-copy per-row FP8 NVLink AllGather (-49.4% wire bytes). Default OFF."""
    raw = os.getenv("SGLANG_OPT_H200_D1_DP8_FP8_AG", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_D1_DP8_FP8_AG={raw!r}: expected 0/1/true/false"
    )


def _h200_d1_hybrid_tp8_shared_enabled() -> bool:
    """Opt-in Wave 9 switch: Hybrid TP8 (< fp8_ag_min_rows) / TP1+FP8_AG
    (>= fp8_ag_min_rows) shared_experts routing on H200 D1 DP8. Default OFF."""
    raw = os.getenv(envs.SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED.name)
    if raw is None or raw.strip() == "":
        return bool(envs.SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED.get())
    norm = raw.strip().lower()
    if norm in ("0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED={raw!r}: expected 0/1/true/false"
    )


@functools.cache
def _cached_cuda_device_name() -> str:
    return torch.cuda.get_device_name()


def _h200_d1_dp8_local_router_min_rows() -> int:
    val = int(envs.SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER_MIN_ROWS.get())
    if val < 0:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER_MIN_ROWS={val}: "
            "expected non-negative integer"
        )
    return val


def _h200_d1_dp8_fp8_ag_min_rows() -> int:
    """Minimum DP-local row threshold for W8 FP8_AG (and upper bound for W9 Hybrid TP8).

    Always validates ``SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS`` fail-fast with
    ``ValueError`` when explicitly set to a negative or non-integer value.
    When ``SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED=0`` (default OFF), unconditionally
    returns ``_h200_d1_dp8_local_router_min_rows()`` so E026 behavior is 100%
    unchanged even if the new env var is set in the environment.
    When ``SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED=1``, returns the validated
    ``SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS`` value (default 64).
    """
    raw = os.getenv(envs.SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS.name)
    parsed_explicit: Optional[int] = None
    if raw is not None and raw.strip() != "":
        try:
            parsed_explicit = int(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS={raw!r}: "
                "expected non-negative integer"
            ) from exc
        if parsed_explicit < 0:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS={parsed_explicit}: "
                "expected non-negative integer"
            )
    if not _h200_d1_hybrid_tp8_shared_enabled():
        return _h200_d1_dp8_local_router_min_rows()
    if parsed_explicit is not None:
        return parsed_explicit
    val = int(envs.SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS.get())
    if val < 0:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS={val}: "
            "expected non-negative integer"
        )
    return val


def _tp_all_gather_object(
    parallel: Any, payload: Any, *, require_collective: bool
) -> List[Any]:
    tp_size = int(getattr(parallel, "tp_size", 1))
    if tp_size <= 1:
        return [payload]
    tp_group = getattr(parallel, "tp_group", None)
    if tp_group is None:
        if require_collective:
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] tp_size > 1 requires an initialized "
                "parallel.tp_group for cross-rank consensus."
            )
        return [payload]
    gather_fn = getattr(tp_group, "all_gather_object", None)
    if callable(gather_fn):
        gathered = gather_fn(payload)
    else:
        cpu_group = getattr(tp_group, "cpu_group", None)
        dist_mod = getattr(torch, "distributed", None)
        dist_ready = (
            dist_mod is not None
            and callable(getattr(dist_mod, "is_initialized", None))
            and dist_mod.is_initialized()
        )
        if cpu_group is not None and dist_ready:
            gathered = [None] * tp_size
            dist_mod.all_gather_object(gathered, payload, group=cpu_group)
        elif require_collective:
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] tp_group lacks all_gather_object / "
                "cpu_group for cross-rank startup consensus."
            )
        else:
            return [payload]
    if not isinstance(gathered, list) or len(gathered) != tp_size:
        raise RuntimeError(
            f"[W9-D1-HYBRID-SHARED] Expected {tp_size} TP consensus payloads, "
            f"got {type(gathered).__name__} len="
            f"{len(gathered) if isinstance(gathered, list) else 'N/A'}."
        )
    return gathered


def coordinate_d1_hybrid_tp8_startup(
    model: Any, moe_layers: Sequence[Tuple[str, Any]]
) -> _HybridTp8FrozenPolicy:
    """Startup TP-group consensus + two-phase atomic commit for W9 Hybrid TP8.

    Guarantees:
      1. Validates all env knobs fail-fast, exchanges full policy & layer
         manifests across all TP ranks via ``tp_group.all_gather_object``, rejects
         any cross-rank divergence with ``RuntimeError`` (all ranks refuse startup),
         and freezes an immutable ``_HybridTp8FrozenPolicy`` snapshot.
      2. Stages TP8 shadow shards in a local dictionary first (zero mutation of
         live modules until unanimous TP-group build consensus); any
         ``BaseException`` (``RuntimeError``/``MemoryError``/``KeyboardInterrupt``)
         or partial-rank failure rolls back cleanly across all layers & ranks
         (including joint Target+Draft rollback).
      3. Checks global LoRA / UNO LoRA config and wrapper presence before
         staging so LoRA-enabled deployments stay unanimously on pure TP1.
    """
    global _FROZEN_D1_HYBRID_POLICY

    hybrid_enabled = _h200_d1_hybrid_tp8_shared_enabled()
    fp8_ag_enabled = _h200_d1_dp8_fp8_ag_enabled()
    local_router_enabled = bool(envs.SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER.get())
    local_router_min_rows = _h200_d1_dp8_local_router_min_rows()
    fp8_ag_min_rows = _h200_d1_dp8_fp8_ag_min_rows()
    lora_enabled = _is_lora_globally_enabled()
    shared_expert_local = bool(SHARED_EXPERT_LOCAL)

    parallel = get_parallel()
    tp_size = int(getattr(parallel, "tp_size", 1))
    tp_rank = int(getattr(parallel, "tp_rank", 0))
    attn_dp_size = int(getattr(parallel, "attn_dp_size", 1))
    attn_tp_size = int(getattr(parallel, "attn_tp_size", 1))
    attn_cp_size = int(getattr(parallel, "attn_cp_size", 1))
    device_name = (
        _cached_cuda_device_name()
        if (not _is_hip and torch.cuda.is_available())
        else "non-cuda"
    )
    layer_names = tuple(name for name, _ in moe_layers)

    local_cfg = {
        "model_cls": type(model).__name__,
        "hybrid_enabled": hybrid_enabled,
        "fp8_ag_enabled": fp8_ag_enabled,
        "shared_expert_local": shared_expert_local,
        "local_router_enabled": local_router_enabled,
        "local_router_min_rows": local_router_min_rows,
        "fp8_ag_min_rows": fp8_ag_min_rows,
        "tp_size": tp_size,
        "attn_dp_size": attn_dp_size,
        "attn_tp_size": attn_tp_size,
        "attn_cp_size": attn_cp_size,
        "lora_enabled": lora_enabled,
        "device_name": device_name,
        "layer_names": layer_names,
    }

    # Phase 0: Cross-rank configuration consensus (ALWAYS runs when tp_group is
    # available so a single rank with HYBRID=0 vs HYBRID=1 cannot hang or diverge).
    all_cfgs = _tp_all_gather_object(
        parallel,
        local_cfg,
        require_collective=(hybrid_enabled or fp8_ag_enabled),
    )
    ref_cfg = all_cfgs[0]
    mismatches: List[str] = []
    for key in ref_cfg:
        vals = [cfg.get(key) for cfg in all_cfgs]
        if any(v != vals[0] for v in vals[1:]):
            mismatches.append(f"{key}={vals!r}")
    if mismatches:
        for _, mod in moe_layers:
            mod.clear_hybrid_tp8_shared_experts()
        _rollback_committed_hybrid_moes()
        _FROZEN_D1_HYBRID_POLICY = None
        raise RuntimeError(
            "[W9-D1-HYBRID-SHARED] Cross-rank startup configuration mismatch across "
            f"TP group (refusing startup to prevent collective divergence): "
            + "; ".join(mismatches)
        )

    policy_fields = dict(
        hybrid_enabled=hybrid_enabled,
        fp8_ag_enabled=fp8_ag_enabled,
        shared_expert_local=shared_expert_local,
        local_router_enabled=local_router_enabled,
        local_router_min_rows=local_router_min_rows,
        fp8_ag_min_rows=fp8_ag_min_rows,
        tp_size=tp_size,
        attn_dp_size=attn_dp_size,
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        lora_enabled=lora_enabled,
        device_name=device_name,
    )

    # Cross-model policy consistency (Target vs Draft in same process)
    if _FROZEN_D1_HYBRID_POLICY is not None:
        prev = _FROZEN_D1_HYBRID_POLICY
        drift = [
            f"{k}: prev={getattr(prev, k)!r} vs curr={v!r}"
            for k, v in policy_fields.items()
            if getattr(prev, k) != v
        ]
        if drift:
            for _, mod in moe_layers:
                mod.clear_hybrid_tp8_shared_experts()
            _rollback_committed_hybrid_moes()
            _FROZEN_D1_HYBRID_POLICY = None
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] Cross-model policy drift between Target and "
                f"{type(model).__name__}: " + "; ".join(drift)
            )

    if not hybrid_enabled or lora_enabled or not moe_layers:
        for _, mod in moe_layers:
            mod.clear_hybrid_tp8_shared_experts()
        if lora_enabled:
            _rollback_committed_hybrid_moes()
            if hybrid_enabled and tp_rank == 0:
                logger.warning(
                    "[W9-D1-HYBRID-SHARED] Disabled for %s: LoRA/UNO is enabled.",
                    type(model).__name__,
                )
        keep_prev_committed = (
            _FROZEN_D1_HYBRID_POLICY is not None
            and _FROZEN_D1_HYBRID_POLICY.committed
            and hybrid_enabled
            and not lora_enabled
            and not moe_layers
        )
        _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
            **policy_fields, committed=keep_prev_committed
        )
        return _FROZEN_D1_HYBRID_POLICY

    # Phase 1: Transactional local staging (zero module mutation until Phase 2 commit).
    staged: Dict[str, Tuple[Any, Any]] = {}
    local_ok = True
    first_skip_reason: Optional[str] = None
    try:
        for name, mod in moe_layers:
            view, reason = mod.stage_hybrid_tp8_shared_experts()
            if view is None:
                local_ok = False
                if first_skip_reason is None:
                    first_skip_reason = f"{name}: {reason}"
                break
            staged[name] = (mod, view)
    except BaseException:
        staged.clear()
        for _, mod in moe_layers:
            mod.clear_hybrid_tp8_shared_experts()
        _rollback_committed_hybrid_moes()
        _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
            **policy_fields, committed=False
        )
        raise

    # Phase 2: TP-group build consensus + unanimous atomic commit or rollback.
    local_status = {
        "rank": tp_rank,
        "ok": local_ok,
        "built_count": len(staged),
        "expected_count": len(moe_layers),
        "layer_names": tuple(staged.keys()) if local_ok else (),
        "skip_reason": first_skip_reason,
    }
    all_status = _tp_all_gather_object(
        parallel, local_status, require_collective=True
    )
    unanimous_ok = all(
        bool(st.get("ok"))
        and st.get("built_count") == len(moe_layers)
        and st.get("layer_names") == layer_names
        for st in all_status
    )

    if unanimous_ok:
        total_bytes = 0
        try:
            for _, (mod, view) in staged.items():
                mod.commit_hybrid_tp8_shared_experts(view)
                _COMMITTED_HYBRID_MOES.append(weakref.ref(mod))
                total_bytes += view.nbytes
            _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
                **policy_fields, committed=True
            )
        except BaseException:
            staged.clear()
            for _, mod in moe_layers:
                mod.clear_hybrid_tp8_shared_experts()
            _rollback_committed_hybrid_moes()
            _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
                **policy_fields, committed=False
            )
            raise
        if tp_rank == 0:
            logger.info(
                "[W9-D1-HYBRID-SHARED] Committed TP8 shadow shards across %d TP ranks "
                "for %s (%d/%d MoE layers, +%.2f MiB payload/GPU; fp8_ag_min_rows=%d, "
                "local_router_min_rows=%d).",
                tp_size,
                type(model).__name__,
                len(staged),
                len(moe_layers),
                total_bytes / (1024 * 1024),
                fp8_ag_min_rows,
                local_router_min_rows,
            )
        return _FROZEN_D1_HYBRID_POLICY

    # Unanimous rollback across all TP ranks + joint Target/Draft rollback.
    staged.clear()
    for _, mod in moe_layers:
        mod.clear_hybrid_tp8_shared_experts()
    _rollback_committed_hybrid_moes()
    _FROZEN_D1_HYBRID_POLICY = _HybridTp8FrozenPolicy(
        **policy_fields, committed=False
    )
    if tp_rank == 0:
        reasons = [
            f"rank{st.get('rank')}:{st.get('skip_reason')}"
            for st in all_status
            if not st.get("ok")
        ]
        logger.warning(
            "[W9-D1-HYBRID-SHARED] Unanimous rollback to pure TP1 for %s "
            "(failed ranks: %s).",
            type(model).__name__,
            ", ".join(reasons) if reasons else "layer manifest mismatch",
        )
    return _FROZEN_D1_HYBRID_POLICY


def will_use_d1_hybrid_tp8_shared(moe, local_rows: int, forward_batch) -> bool:
    """Read-only predicate: True iff ``MoeRowTransport`` will route ``shared_experts``
    onto the TP8 shadow shard over gathered ``global_hidden`` instead of ``local_hidden``.

    Used by ``HcReadCall.read`` (post_attention_layernorm) to avoid producing a
    ``local_hidden`` block-32 pre-quant tuple when ``W9_D1_HYBRID`` takes TP8 for
    ``local_rows < fp8_ag_min_rows``.
    """
    policy = _FROZEN_D1_HYBRID_POLICY
    if policy is not None:
        if not policy.hybrid_enabled or not policy.committed:
            return False
        fp8_ag_min_rows = policy.fp8_ag_min_rows
    else:
        if not _h200_d1_hybrid_tp8_shared_enabled():
            return False
        fp8_ag_min_rows = _h200_d1_dp8_fp8_ag_min_rows()
    if local_rows <= 0 or local_rows >= fp8_ag_min_rows:
        return False
    if _is_hip or forward_batch is None:
        return False
    dp_mode = getattr(forward_batch, "dp_padding_mode", None)
    if dp_mode is None or not dp_mode.is_max_len():
        return False
    parallel = get_parallel()
    world_size = parallel.tp_size
    if (
        world_size <= 1
        or parallel.attn_dp_size != world_size
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or is_dp_gatherv_active()
        or world_dp_gather_enabled()
        or getattr(moe, "_enable_a2a_moe", False)
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or get_forward().flashinfer_trtllm_bypass
    ):
        return False
    return getattr(moe, "_shared_experts_tp8", None) is not None


def _can_use_d1_hybrid_tp8_shared(
    *,
    moe,
    global_hidden: torch.Tensor,
    local_hidden: torch.Tensor,
    forward_batch,
    do_shared_local: bool,
    use_tp_attn_a2a_scatter: bool,
    use_reduce_scatterv: bool,
) -> bool:
    """Rank-uniform lockstep check for Wave 9 Hybrid TP8 shared-expert fallback.

    Reads the startup-frozen ``_FROZEN_D1_HYBRID_POLICY`` when present so runtime
    env drift cannot diverge ranks. Once committed at startup, refuses silent
    single-rank fallback if a shard is unexpectedly missing or wrapped by LoRA
    (raises ``RuntimeError`` instead of corrupting the TP8 shared sum).
    """
    global _LOGGED_H200_D1_HYBRID_TP8_SHARED
    policy = _FROZEN_D1_HYBRID_POLICY
    if policy is not None:
        if not policy.hybrid_enabled or not policy.committed:
            return False
        fp8_ag_min_rows = policy.fp8_ag_min_rows
        local_router_min_rows = policy.local_router_min_rows
    else:
        if not _h200_d1_hybrid_tp8_shared_enabled():
            return False
        fp8_ag_min_rows = _h200_d1_dp8_fp8_ag_min_rows()
        local_router_min_rows = _h200_d1_dp8_local_router_min_rows()

    if (
        not do_shared_local
        or use_tp_attn_a2a_scatter
        or use_reduce_scatterv
        or _is_hip
    ):
        return False
    if (
        not local_hidden.is_cuda
        or not torch.cuda.is_available()
        or _cached_cuda_device_name() != _H200_DEVICE_NAME
    ):
        return False
    parallel = get_parallel()
    world_size = parallel.tp_size
    if (
        world_size <= 1
        or parallel.attn_dp_size != world_size
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or forward_batch is None
        or forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
        or is_dp_gatherv_active()
        or world_dp_gather_enabled()
        or moe._enable_a2a_moe
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or get_forward().flashinfer_trtllm_bypass
    ):
        return False
    if (
        local_hidden.ndim != 2
        or global_hidden.ndim != 2
        or local_hidden.shape[0] <= 0
        or global_hidden.shape[0] != world_size * local_hidden.shape[0]
        or global_hidden.shape[1] != local_hidden.shape[1]
    ):
        return False
    local_rows = local_hidden.shape[0]
    if local_rows >= fp8_ag_min_rows:
        return False

    shard = getattr(moe, "_shared_experts_tp8", None)
    is_committed = bool(getattr(moe, "_hybrid_tp8_committed", False)) or (
        policy is not None and policy.committed
    )
    mlp = getattr(moe, "shared_experts", None)
    lora_active = _is_lora_globally_enabled() or _mlp_has_lora_wrapper(mlp)
    source_mismatch = shard is not None and not shard.source_matches(mlp)

    if is_committed:
        if lora_active or source_mismatch:
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] LoRA enabled or shared_experts linear "
                "wrapped/replaced after TP8 shadow shard commit; refusing to "
                "bypass wrapper or diverge across TP ranks."
            )
        if shard is None:
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] Committed TP8 shadow shard is missing on "
                f"tp_rank={parallel.tp_rank}; refusing silent single-rank "
                "fallback to TP1 to prevent silent accuracy corruption."
            )
        if (
            shard.tp_size != world_size
            or shard.tp_rank != parallel.tp_rank
            or shard.gate_up_proj.weight.device != local_hidden.device
        ):
            raise RuntimeError(
                "[W9-D1-HYBRID-SHARED] Committed TP8 shadow shard topology or "
                f"device mismatch on tp_rank={parallel.tp_rank}."
            )
    else:
        if lora_active or source_mismatch or shard is None:
            return False
        if (
            shard.tp_size != world_size
            or shard.tp_rank != parallel.tp_rank
            or shard.gate_up_proj.weight.device != local_hidden.device
        ):
            return False

    if not _LOGGED_H200_D1_HYBRID_TP8_SHARED:
        _LOGGED_H200_D1_HYBRID_TP8_SHARED = True
        if parallel.tp_rank == 0:
            logger.info(
                "[W9-D1-HYBRID-SHARED] Active on M_loc=%d < fp8_ag_min_rows=%d "
                "(dp_size=%d, local_router_min_rows=%d, committed=%s).",
                local_rows,
                fp8_ag_min_rows,
                world_size,
                local_router_min_rows,
                is_committed,
            )
    return True


def _try_d1_dp8_local_router_gather(
    *,
    moe,
    global_hidden: torch.Tensor,
    local_hidden: torch.Tensor,
    forward_batch,
    input_ids: Optional[torch.Tensor],
) -> Tuple[bool, Optional[TopKOutput]]:
    """Opt-in H200 D1 DP8 MAX_LEN NVLink gather overlapped with local-row router.

    Pinned to ``DP=8`` and ``top_k=6`` (exact ``48 B/row``, 16B-aligned, zero
    uninitialized padding columns). Assumes the DP MAX_LEN runner pads both
    ``local_hidden`` and ``input_ids`` uniformly across ranks. When enabled and
    eligible, this helper:
      1. Forks ``moe.alt_stream`` inside a unified ``try / finally`` before
         ``dp_gather_replicate`` and runs ``moe.gate`` + ``moe.topk`` on this DP
         rank's local rows only (zero collectives -> deadlock-free with
         ``all_gather_pull``), packing ``(topk_ids: int32, topk_weights: float32)``
         into ``local_packed``;
      2. Runs ``dp_gather_replicate(global_hidden, local_hidden, forward_batch)``
         on ``current_stream`` concurrently with local routing;
      3. Joins ``moe.alt_stream`` onto ``current_stream`` (guaranteed in ``finally``
         without masking active exceptions), then runs one compact NVLink
         ``ca_comm.all_gather`` on ``local_packed`` (48 B/row, strictly serialized
         after hidden gather) and unpacks fresh contiguous ``(topk_ids, topk_weights)``
         as ``StandardTopKOutput`` (compatible with ``W72_D1_DP8_PAD_MASK_v2``
         in-place ``-1`` masking).

    Returns ``(did_gather, precomputed_topk)``. When ineligible, returns
    ``(False, None)`` before touching any stream or collective.
    """
    global _LOGGED_H200_D1_DP8_LOCAL_ROUTER
    policy = _FROZEN_D1_HYBRID_POLICY
    if policy is not None:
        if not policy.local_router_enabled:
            return False, None
        min_rows = policy.local_router_min_rows
    else:
        if not envs.SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER.get():
            return False, None
        min_rows = _h200_d1_dp8_local_router_min_rows()
    if (
        _is_hip
        or not local_hidden.is_cuda
        or not torch.cuda.is_available()
        or _cached_cuda_device_name() != _H200_DEVICE_NAME
    ):
        return False, None
    parallel = get_parallel()
    world_size = parallel.tp_size
    if (
        world_size != _SUPPORTED_LOCAL_ROUTER_WORLD_SIZE
        or parallel.attn_dp_size != world_size
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or forward_batch is None
        or forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
        or is_dp_gatherv_active()
        or world_dp_gather_enabled()
        or moe._enable_a2a_moe
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or get_forward().flashinfer_trtllm_bypass
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return False, None
    if (
        local_hidden.dim() != 2
        or global_hidden.dim() != 2
        or local_hidden.dtype != torch.bfloat16
        or global_hidden.dtype != torch.bfloat16
        or not local_hidden.is_contiguous()
        or not global_hidden.is_contiguous()
    ):
        return False, None
    local_rows = local_hidden.shape[0]
    if (
        local_rows <= 0
        or local_rows < min_rows
        or global_hidden.shape[0] != world_size * local_rows
        or global_hidden.shape[1] != local_hidden.shape[1]
    ):
        return False, None
    gate = getattr(moe, "gate", None)
    topk_mod = getattr(moe, "topk", None)
    if (
        gate is None
        or topk_mod is None
        or gate.weight.dtype != torch.bfloat16
        or local_rows <= gate.tiny_router_gemm_max_tokens
        or not hasattr(topk_mod, "topk_config")
        or topk_mod.topk_config.output_format != TopKOutputFormat.STANDARD
    ):
        return False, None
    top_k = int(getattr(moe, "top_k", 0))
    if top_k != _SUPPORTED_LOCAL_ROUTER_TOP_K:
        return False, None
    use_vision_topk = gate.e_score_correction_bias_vl is not None
    is_hash = bool(getattr(moe, "is_hash", False))
    if (use_vision_topk or is_hash) and (
        input_ids is None or input_ids.shape[0] != local_rows
    ):
        return False, None
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None or not ca_comm.can_all_gather(local_hidden, global_hidden):
        return False, None

    # Pack [topk_ids (int32), topk_weights (float32 as int32)] into exact 48 B/row
    # (top_k=6 -> 12 int32 = 48 bytes, 16B-aligned, zero uninitialized padding).
    pack_cols = 2 * top_k
    local_packed = torch.empty(
        (local_rows, pack_cols), dtype=torch.int32, device=local_hidden.device
    )
    global_packed = torch.empty(
        (world_size * local_rows, pack_cols),
        dtype=torch.int32,
        device=local_hidden.device,
    )
    local_packed_bf16 = local_packed.view(torch.bfloat16)
    global_packed_bf16 = global_packed.view(torch.bfloat16)
    if not ca_comm.can_all_gather(local_packed_bf16, global_packed_bf16):
        return False, None

    if not _LOGGED_H200_D1_DP8_LOCAL_ROUTER:
        _LOGGED_H200_D1_DP8_LOCAL_ROUTER = True
        if parallel.tp_rank == 0:
            logger.info(
                "[W73-D1-LOCAL-ROUTER] Enabled SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER=1 "
                "(dp_size=%d, local_rows=%d, min_rows=%d, top_k=%d, pack_bytes_per_row=%d, "
                "overlap_stream=%s).",
                world_size,
                local_rows,
                min_rows,
                top_k,
                pack_cols * 4,
                getattr(moe, "alt_stream", None) is not None,
            )

    current_stream = torch.cuda.current_stream()
    router_stream = getattr(moe, "alt_stream", None)
    router_stream_forked = False

    # Issue main-stream BF16 hidden all_gather_pull FIRST (no stream explosion);
    # local router runs on alt_stream with zero collectives.
    try:
        if router_stream is not None:
            router_stream.wait_stream(current_stream)
            router_stream_forked = True
            local_hidden.record_stream(router_stream)
            local_packed.record_stream(router_stream)
        dp_gather_replicate(global_hidden, local_hidden, forward_batch)
        stream_ctx = (
            torch.cuda.stream(router_stream)
            if router_stream is not None
            else nullcontext()
        )
        with stream_ctx:
            local_logits = gate(local_hidden)
            if use_vision_topk:
                local_topk = vision_topk(moe, local_logits, input_ids)
            else:
                topk_kwargs = {"input_ids": input_ids} if is_hash else {}
                local_topk = topk_mod(local_hidden, local_logits, **topk_kwargs)
            ids_i32 = local_topk.topk_ids
            if ids_i32.dtype != torch.int32:
                ids_i32 = ids_i32.to(torch.int32)
            w_f32 = local_topk.topk_weights
            if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
                w_f32 = w_f32.to(torch.float32).contiguous()
            local_packed[:, :top_k].copy_(ids_i32)
            local_packed[:, top_k : 2 * top_k].copy_(w_f32.view(torch.int32))
            if router_stream is not None:
                local_packed.record_stream(current_stream)
    finally:
        if router_stream_forked:
            if sys.exc_info()[0] is not None:
                try:
                    current_stream.wait_stream(router_stream)
                except Exception:
                    pass
            else:
                current_stream.wait_stream(router_stream)

    # Compact NVLink all_gather of packed top-k strictly serialized after hidden AG.
    ca_comm.all_gather(local_packed_bf16, global_packed_bf16)
    g_ids = global_packed[:, :top_k].contiguous()
    g_weights = global_packed[:, top_k : 2 * top_k].contiguous().view(torch.float32)
    return True, StandardTopKOutput(
        topk_weights=g_weights,
        topk_ids=g_ids,
        router_logits=None,
    )


def _try_d1_dp8_tp1_fp8_ag(
    *,
    moe,
    global_hidden: torch.Tensor,
    local_hidden: torch.Tensor,
    forward_batch,
    input_ids: Optional[torch.Tensor],
    do_shared_local: bool,
    shared_pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[
    bool,
    Optional[torch.Tensor],
    Optional[Tuple[torch.Tensor, torch.Tensor]],
    Optional[TopKOutput],
    Optional[torch.Tensor],
    Optional[torch.cuda.Event],
]:
    """Opt-in Wave 8 Phase-2 H200 D1 DP8 FP8 wire-format AllGather + async TP1
    local shared_experts + local router (covers both Target top_k=6 & Draft top_k=3).

    Requires ``SGLANG_OPT_H200_D1_DP8_FP8_AG=1`` AND ``do_shared_local=True``
    (``SGLANG_SHARED_EXPERT_TP1=1`` + ``SGLANG_DP_SHARED_EXPERT_LOCAL=1``) so
    Humming w13 is the SOLE consumer of the gathered activations:
      1. Main stream quantizes ONLY local rows via ``humming_quant_input_rows``
         (8x less quant work, row-local FP8 E4M3 + FP32 scale);
      2. Main stream FIRST issues ``ca_comm.all_gather`` on ``q_local`` into the
         first half of ``global_dp_buffer`` (5,120 B/row = -50% wire bytes;
         ``q_global`` reuses that buffer with zero extra ``q_global`` allocation,
         while temporary staging tensors such as ``q_local``/``side``/``shared_local``
         are live per-layer allocations managed by the graph pool during capture);
      3. Concurrently on ``moe.alt_stream`` (zero collectives -> deadlock-free):
         (a) local router (gate + topk) packs [scale, ids, weights, zero_pad] into
             a 16B-aligned side payload (64 B/row for top_k=6, 32 B/row for top_k=3)
             and records ``router_ready_ev``;
         (b) TP1 local ``shared_experts`` runs immediately behind the router inside
             FP8 AG's idle SMs + side AG + align/sort and records ``shared_ready_ev``;
      4. Main stream waits ONLY ``router_ready_ev``, runs compact side ``all_gather``,
         unpacks contiguous ``(g_scale, g_ids, g_weights)``, and returns
         ``(q_global, (q_global, g_scale), topk, shared_local, shared_ready_ev)``;
         a single ``try / except BaseException`` guards the entire forked window
         through return-tuple assembly so any failure joins ``alt_stream`` without
         masking the primary exception;
      5. ``MoeRowTransport.return_output`` waits ``shared_ready_ev`` before adding
         ``shared_local[:n]`` post-RS (and applies device-side ``torch.where`` pad
         zeroing when ``W72_D1_DP8_PAD_MASK_v2`` is active).

    Numerical contract (distinct verification gates):
      - Routed-only (given identical router outputs): row-local FP8 quant and
        byte-exact FP8 AG preserve routed MoE numerics;
      - Shared-only: TP1 (``K=2304``) vs TP8 (``8x288``) changes K-reduction order;
      - Full FFN: adding ``shared_local`` after routed reduce-scatter moves BF16
        rounding relative to pre-RS addition (no unconditional <=1 ULP bound is
        claimed; validate full FFN on H200 against FP32/FP64 oracle and
        ``quality_sanity``).
    """
    global _LOGGED_H200_D1_DP8_FP8_AG
    _FAIL = (False, None, None, None, None, None)
    policy = _FROZEN_D1_HYBRID_POLICY
    if policy is not None:
        if not do_shared_local or not policy.fp8_ag_enabled:
            return _FAIL
        min_rows = policy.fp8_ag_min_rows
    else:
        if not do_shared_local or not _h200_d1_dp8_fp8_ag_enabled():
            return _FAIL
        min_rows = _h200_d1_dp8_fp8_ag_min_rows()
    if (
        _is_hip
        or not local_hidden.is_cuda
        or not torch.cuda.is_available()
        or _cached_cuda_device_name() != _H200_DEVICE_NAME
    ):
        return _FAIL
    parallel = get_parallel()
    world_size = parallel.tp_size
    if (
        world_size != _SUPPORTED_LOCAL_ROUTER_WORLD_SIZE
        or parallel.attn_dp_size != world_size
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or forward_batch is None
        or forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
        or is_dp_gatherv_active()
        or world_dp_gather_enabled()
        or moe._enable_a2a_moe
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or get_forward().flashinfer_trtllm_bypass
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return _FAIL
    if (
        local_hidden.dim() != 2
        or global_hidden.dim() != 2
        or local_hidden.dtype != torch.bfloat16
        or global_hidden.dtype != torch.bfloat16
        or not local_hidden.is_contiguous()
        or not global_hidden.is_contiguous()
    ):
        return _FAIL
    local_rows, hidden_dim = local_hidden.shape
    if (
        local_rows <= 0
        or local_rows < min_rows
        or hidden_dim <= 0
        or hidden_dim % 16 != 0
        or global_hidden.shape[0] != world_size * local_rows
        or global_hidden.shape[1] != hidden_dim
    ):
        return _FAIL
    gate = getattr(moe, "gate", None)
    topk_mod = getattr(moe, "topk", None)
    if (
        gate is None
        or topk_mod is None
        or gate.weight.dtype != torch.bfloat16
        or local_rows <= gate.tiny_router_gemm_max_tokens
        or not hasattr(topk_mod, "topk_config")
        or topk_mod.topk_config.output_format != TopKOutputFormat.STANDARD
    ):
        return _FAIL
    top_k = int(getattr(moe, "top_k", 0))
    if top_k not in _SUPPORTED_FP8_AG_TOP_KS:
        return _FAIL
    use_vision_topk = gate.e_score_correction_bias_vl is not None
    is_hash = bool(getattr(moe, "is_hash", False))
    if (use_vision_topk or is_hash) and (
        input_ids is None or input_ids.shape[0] != local_rows
    ):
        return _FAIL

    from sglang.srt.layers.moe.moe_runner.humming import (
        can_humming_async_pre_quant_indexed,
        humming_quant_input_rows,
    )

    if not can_humming_async_pre_quant_indexed(moe.experts, local_hidden):
        return _FAIL

    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return _FAIL

    # Step 1 (main stream): row-local FP8 quant on local_rows only (8x smaller, bitwise).
    quant_pair = humming_quant_input_rows(moe.experts, local_hidden)
    if quant_pair is None:
        return _FAIL
    q_local, scale_local = quant_pair
    if (
        q_local.dtype != torch.float8_e4m3fn
        or not q_local.is_contiguous()
        or q_local.shape != (local_rows, hidden_dim)
        or scale_local.dtype != torch.float32
        or not scale_local.is_contiguous()
        or scale_local.shape != (local_rows, 1)
    ):
        return _FAIL

    # Reuse the first half of global_dp_buffer as contiguous FP8 q_global (0 extra
    # allocation for q_global itself; other per-layer staging tensors stay graph-pool managed).
    global_rows = world_size * local_rows
    q_local_bf16 = q_local.view(torch.bfloat16).view(local_rows, hidden_dim // 2)
    q_global_bf16 = global_hidden.reshape(-1)[: global_rows * (hidden_dim // 2)].view(
        global_rows, hidden_dim // 2
    )
    q_global = q_global_bf16.view(torch.float8_e4m3fn).view(global_rows, hidden_dim)

    # 16B-aligned side packet: [scale (1), ids (top_k), weights (top_k), zero pad].
    # top_k=6 -> 16 int32 = 64 B/row; top_k=3 -> 8 int32 = 32 B/row.
    side_cols = ((1 + 2 * top_k + 3) // 4) * 4
    local_side = torch.zeros(
        (local_rows, side_cols), dtype=torch.int32, device=local_hidden.device
    )
    global_side = torch.empty(
        (global_rows, side_cols), dtype=torch.int32, device=local_hidden.device
    )
    local_side_bf16 = local_side.view(torch.bfloat16)
    global_side_bf16 = global_side.view(torch.bfloat16)

    if not (
        ca_comm.can_all_gather(q_local_bf16, q_global_bf16)
        and ca_comm.can_all_gather(local_side_bf16, global_side_bf16)
    ):
        return _FAIL

    if not _LOGGED_H200_D1_DP8_FP8_AG:
        _LOGGED_H200_D1_DP8_FP8_AG = True
        if parallel.tp_rank == 0:
            logger.info(
                "[W8-D1-FP8-AG] Enabled SGLANG_OPT_H200_D1_DP8_FP8_AG=1 "
                "(dp_size=%d, local_rows=%d, min_rows=%d, hidden=%d, top_k=%d, "
                "wire_bytes_per_row=%d vs bf16=%d, async_local_shared=%s).",
                world_size,
                local_rows,
                min_rows,
                hidden_dim,
                top_k,
                hidden_dim + side_cols * 4,
                hidden_dim * 2,
                getattr(moe, "alt_stream", None) is not None,
            )

    current_stream = torch.cuda.current_stream()
    alt_stream = getattr(moe, "alt_stream", None)
    alt_forked = False
    router_ready_ev: Optional[torch.cuda.Event] = None
    shared_ready_ev: Optional[torch.cuda.Event] = None
    shared_local: Optional[torch.Tensor] = None

    # Issue main-stream FP8 q_local all_gather FIRST (no CUDA Graph stream explosion);
    # alt_stream runs local router -> router_ready_ev -> TP1 local shared_experts -> shared_ready_ev.
    # Unified try / except BaseException covers the ENTIRE forked window through
    # router wait_event, AG #2, unpack, StandardTopKOutput construction, and
    # return-tuple assembly so no exception (including KeyboardInterrupt) can
    # escape with an unjoined alt_stream before event ownership is handed off.
    valid_shared_pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if (
        shared_pre_quant is not None
        and shared_pre_quant[0].shape == local_hidden.shape
        and shared_pre_quant[0].device == local_hidden.device
        and shared_pre_quant[1].device == local_hidden.device
    ):
        valid_shared_pre_quant = shared_pre_quant

    try:
        if alt_stream is not None:
            alt_stream.wait_stream(current_stream)
            alt_forked = True
            local_hidden.record_stream(alt_stream)
            scale_local.record_stream(alt_stream)
            local_side.record_stream(alt_stream)
            if valid_shared_pre_quant is not None:
                valid_shared_pre_quant[0].record_stream(alt_stream)
                valid_shared_pre_quant[1].record_stream(alt_stream)
        ca_comm.all_gather(q_local_bf16, q_global_bf16)
        stream_ctx = (
            torch.cuda.stream(alt_stream) if alt_stream is not None else nullcontext()
        )
        with stream_ctx:
            local_logits = gate(local_hidden)
            if use_vision_topk:
                local_topk = vision_topk(moe, local_logits, input_ids)
            else:
                topk_kwargs = {"input_ids": input_ids} if is_hash else {}
                local_topk = topk_mod(local_hidden, local_logits, **topk_kwargs)
            ids_i32 = local_topk.topk_ids
            if ids_i32.dtype != torch.int32:
                ids_i32 = ids_i32.to(torch.int32)
            w_f32 = local_topk.topk_weights
            if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
                w_f32 = w_f32.to(torch.float32).contiguous()
            local_side[:, 0].copy_(scale_local[:, 0].view(torch.int32))
            local_side[:, 1 : 1 + top_k].copy_(ids_i32)
            local_side[:, 1 + top_k : 1 + 2 * top_k].copy_(w_f32.view(torch.int32))
            if alt_stream is not None:
                local_side.record_stream(current_stream)
                router_ready_ev = alt_stream.record_event()
            shared_local = moe._forward_shared_experts(
                local_hidden, pre_quant_input=valid_shared_pre_quant
            )
            if alt_stream is not None:
                shared_local.record_stream(current_stream)
                shared_ready_ev = alt_stream.record_event()

        # Wait ONLY for router_ready_ev so shared_local keeps overlapping AG #2 + align/sort!
        if router_ready_ev is not None:
            current_stream.wait_event(router_ready_ev)
        ca_comm.all_gather(local_side_bf16, global_side_bf16)
        g_scale = global_side[:, :1].contiguous().view(torch.float32)
        g_ids = global_side[:, 1 : 1 + top_k].contiguous()
        g_weights = (
            global_side[:, 1 + top_k : 1 + 2 * top_k].contiguous().view(torch.float32)
        )
        topk_out = StandardTopKOutput(
            topk_weights=g_weights,
            topk_ids=g_ids,
            router_logits=None,
        )
        result = (
            True,
            q_global,
            (q_global, g_scale),
            topk_out,
            shared_local,
            shared_ready_ev,
        )
    except BaseException:
        if alt_forked:
            joined = False
            if shared_ready_ev is not None:
                try:
                    current_stream.wait_event(shared_ready_ev)
                    joined = True
                except BaseException:
                    pass
            if not joined:
                try:
                    current_stream.wait_stream(alt_stream)
                except BaseException:
                    pass
        raise

    return result


def _resolve_dp_valid_n_tensor(
    forward_batch, *, device: torch.device
) -> Optional[torch.Tensor]:
    """Resolve the live device-side DP-local valid row count scalar (zero host sync).

    Matches ``_zero_dp_local_pad_rows`` source precedence exactly so CUDA-graph
    replays always read the live replay-updated ``valid_n_gpu`` buffer.
    """
    valid_n: Optional[torch.Tensor] = None
    valid_counts = get_dp_valid_num_tokens_gpu()
    if valid_counts is not None and valid_counts.ndim == 1:
        dp_rank = int(get_parallel().attn_dp_rank)
        if 0 <= dp_rank < valid_counts.shape[0]:
            valid_n = valid_counts[dp_rank]
    elif h200_d1_dp8_pad_mask_enabled() and forward_batch is not None:
        n_real = getattr(forward_batch, "num_token_non_padded", None)
        if isinstance(n_real, torch.Tensor) and n_real.numel() == 1:
            valid_n = n_real.reshape(())
    if valid_n is None:
        return None
    if valid_n.device != device:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "valid_n must already reside on the CUDA device during graph capture"
            )
        valid_n = valid_n.to(device=device)
    if valid_n.dtype not in (torch.int32, torch.int64):
        valid_n = valid_n.to(torch.int64)
    return valid_n


def _zero_dp_local_pad_rows(
    tensor: torch.Tensor,
    forward_batch,
) -> torch.Tensor:
    """Device-side conditional zeroing of DP MAX_LEN pad rows ``>= valid_n``.

    Uses ``torch.where`` (bitwise predicated select, NEVER ``NaN * 0``) so
    NaN/Inf in stale CUDA-Graph pad rows cannot survive in ``return_output``
    while preserving the padded ``(local_rows, hidden)`` shape with zero host
    synchronization. Zero overhead when pad masking is inactive.
    """
    num_rows = tensor.shape[0]
    if num_rows <= 0 or tensor.ndim != 2:
        return tensor
    valid_n: Optional[torch.Tensor] = None
    valid_counts = get_dp_valid_num_tokens_gpu()
    if valid_counts is not None and valid_counts.ndim == 1:
        dp_rank = int(get_parallel().attn_dp_rank)
        if 0 <= dp_rank < valid_counts.shape[0]:
            valid_n = valid_counts[dp_rank]
    elif h200_d1_dp8_pad_mask_enabled() and forward_batch is not None:
        n_real = getattr(forward_batch, "num_token_non_padded", None)
        if isinstance(n_real, torch.Tensor) and n_real.numel() == 1:
            valid_n = n_real.reshape(())
    if valid_n is None:
        return tensor
    idx_dtype = (
        valid_n.dtype
        if valid_n.dtype in (torch.int32, torch.int64)
        else torch.int64
    )
    row_idx = torch.arange(num_rows, device=tensor.device, dtype=idx_dtype)
    valid_dev = (
        valid_n
        if valid_n.device == tensor.device and valid_n.dtype == idx_dtype
        else valid_n.to(device=tensor.device, dtype=idx_dtype)
    )
    keep_mask = (row_idx < valid_dev).unsqueeze(1)
    return torch.where(keep_mask, tensor, tensor.new_zeros(()))


def shared_expert_runs_locally(moe):
    """Whether the replicated shared expert can run before the DP gather."""
    return (
        SHARED_EXPERT_LOCAL
        and moe.shared_experts is not None
        and moe._shared_expert_tp1
    )


@contextmanager
def _every_row_routed(forward_batch, num_rows: int):
    # Under CP the real rows are not a prefix, so every row must be routed.
    saved = (
        forward_batch.num_token_non_padded,
        forward_batch.global_num_token_non_padded_cpu,
    )
    if saved[0] is not None:
        forward_batch.num_token_non_padded = torch.full_like(saved[0], num_rows)
    forward_batch.global_num_token_non_padded_cpu = num_rows
    try:
        yield
    finally:
        (
            forward_batch.num_token_non_padded,
            forward_batch.global_num_token_non_padded_cpu,
        ) = saved


def _mask_dp_pad_rows(local_hidden_states, forward_batch) -> None:
    n_real = forward_batch.num_token_non_padded
    num_rows = local_hidden_states.shape[0]
    if n_real is None or num_rows == 0:
        return
    pad = torch.arange(num_rows, device=local_hidden_states.device) >= n_real
    local_hidden_states.masked_fill_(
        pad.view(-1, *([1] * (local_hidden_states.dim() - 1))), 0
    )


def _attn_tp_all_gather_chunks(
    local: torch.Tensor, chunk_rows: list[int]
) -> torch.Tensor:
    # Tensor all_gather stays on aiter AG / pynccl under graph capture; the list
    # all_gather falls back to ProcessGroupNCCL, which invalidates HIP capture.
    max_rows = max(chunk_rows)
    padded = local
    if local.shape[0] != max_rows:
        padded = local.new_zeros((max_rows, *local.shape[1:]))
        padded[: local.shape[0]].copy_(local)
    gathered = local.new_empty((len(chunk_rows) * max_rows, *local.shape[1:]))
    attn_tp_all_gather_into_tensor(gathered, padded.contiguous())
    if all(rows == max_rows for rows in chunk_rows):
        return gathered
    return torch.cat(
        [
            gathered[i * max_rows : i * max_rows + rows]
            for i, rows in enumerate(chunk_rows)
        ]
    )


class MoeRowTransport(ComputeTransport):
    def __init__(
        self,
        moe,
        hidden_states,
        forward_batch,
        input_ids,
        input_ids_global,
        *,
        cp_return_contiguous=False,
        use_cp=None,
        moe_gather=None,
        attn_scatter=None,
        shared_pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        do_cp_shared_local: bool = False,
    ):
        _use_cp = is_cp_active(forward_batch) if use_cp is None else use_cp
        _use_tp_moe_gather = (
            moe_gather
            if moe_gather is not None
            else (
                not _use_cp
                and get_parallel().attn_dp_size > 1
                and get_moe_a2a_backend().is_none()
            )
        )
        _use_tp_attn_a2a_scatter = (
            attn_scatter
            if attn_scatter is not None
            else (
                not _use_cp
                and get_parallel().attn_tp_size > 1
                and not get_moe_a2a_backend().is_none()
            )
        )
        # Variable-length combine sums TP-sharded expert output while returning
        # each DP rank's rows. The producer leaves that sum to the transport.
        _use_reduce_scatterv = (
            _use_tp_moe_gather
            and is_dp_gatherv_active()
            and forward_batch.dp_padding_mode is not None
            and not forward_batch.dp_padding_mode.is_max_len()
        )
        # Equal-chunk combine requires MAX_LEN padding and one attention rank
        # per DP shard; the variable-length path takes precedence.
        _use_reduce_scatter = (
            (envs.SGLANG_DP_USE_REDUCE_SCATTER.get() or use_nvlink_dp_reduce_scatter())
            and _use_tp_moe_gather
            and not _use_reduce_scatterv
            and not should_use_dp_reduce_scatterv()
            and forward_batch.dp_padding_mode is not None
            and forward_batch.dp_padding_mode.is_max_len()
            and get_parallel().tp_size == get_parallel().attn_dp_size
        )
        mlp_reduce_scatter = (
            _use_cp
            or _use_reduce_scatterv
            or _use_reduce_scatter
            or (_use_tp_moe_gather and should_use_dp_reduce_scatterv())
        )
        # A replicated shared expert can run on local rows before the gather;
        # its output is added after returning the routed experts' local slice.
        _shared_local = None
        _shared_ready_event = None
        _shared_alt_stream = None
        _fallback_cp_shared_local = None
        do_shared_local = _use_tp_moe_gather and shared_expert_runs_locally(moe)
        use_tp8_shared = False
        precomputed_topk = None
        pre_quant_input = None
        _use_d1_scatter_rs = False
        _d1_scatter_symm = None
        _use_cp_symm_scatter_rs = False
        _cp_symm_comm = None
        _cp_symm_valid_buf = None
        if _use_cp:
            moe_a2a_backend = get_moe_a2a_backend()
            if moe_a2a_backend.is_none():
                did_cp8_symm = False
                if (
                    cp_return_contiguous
                    and do_cp_shared_local
                    and hidden_states.shape[0] > 0
                ):
                    (
                        did_cp8_symm,
                        q_global,
                        pre_quant_input,
                        precomputed_topk,
                        _shared_local,
                        _shared_ready_event,
                        _shared_alt_stream,
                        _cp_symm_comm,
                        _cp_symm_valid_buf,
                    ) = _try_p_cp8_padded_head_symm_moe(
                        moe=moe,
                        local_hidden=hidden_states,
                        forward_batch=forward_batch,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        do_cp_shared_local=do_cp_shared_local,
                        cp_return_contiguous=cp_return_contiguous,
                    )
                if did_cp8_symm:
                    hidden_states = q_global
                    do_shared_local = True
                    _use_cp_symm_scatter_rs = True
                else:
                    if do_cp_shared_local and hidden_states.shape[0] > 0:
                        _fallback_cp_shared_local = moe._forward_shared_experts(
                            hidden_states
                        )
                    hidden_states = attn_cp_interleave_gather(hidden_states)
            else:
                assert (
                    moe_a2a_backend.is_deepep()
                    or moe_a2a_backend.is_megamoe()
                    or moe_a2a_backend.is_mori()
                ), (
                    "CP requires moe_a2a_backend in ('deepep', 'megamoe', 'mori'), "
                    f"got {moe_a2a_backend.value!r}."
                )
        elif _use_tp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            did_fp8_ag = False
            if (
                do_shared_local
                and not _use_tp_attn_a2a_scatter
                and local_hidden_states.shape[0] > 0
            ):
                (
                    did_fp8_ag,
                    q_global,
                    pre_quant_input,
                    precomputed_topk,
                    _shared_local,
                    _shared_ready_event,
                ) = _try_d1_dp8_tp1_fp8_ag(
                    moe=moe,
                    global_hidden=hidden_states,
                    local_hidden=local_hidden_states,
                    forward_batch=forward_batch,
                    input_ids=input_ids,
                    do_shared_local=do_shared_local,
                    shared_pre_quant=shared_pre_quant,
                )
            try:
                if did_fp8_ag:
                    hidden_states = q_global
                    _d1_scatter_symm = _resolve_d1_moe_scatter_rs_symm(
                        moe=moe,
                        local_hidden=local_hidden_states,
                        shared_local=_shared_local,
                        forward_batch=forward_batch,
                        use_cp=_use_cp,
                        use_reduce_scatter=_use_reduce_scatter,
                        use_reduce_scatterv=_use_reduce_scatterv,
                        use_tp_attn_a2a_scatter=_use_tp_attn_a2a_scatter,
                    )
                    _use_d1_scatter_rs = _d1_scatter_symm is not None
                else:
                    if _can_use_d1_hybrid_tp8_shared(
                        moe=moe,
                        global_hidden=hidden_states,
                        local_hidden=local_hidden_states,
                        forward_batch=forward_batch,
                        do_shared_local=do_shared_local,
                        use_tp_attn_a2a_scatter=_use_tp_attn_a2a_scatter,
                        use_reduce_scatterv=_use_reduce_scatterv,
                    ):
                        do_shared_local = False
                        use_tp8_shared = True
                    if do_shared_local and local_hidden_states.shape[0] > 0:
                        local_pre_quant = (
                            shared_pre_quant
                            if (
                                shared_pre_quant is not None
                                and shared_pre_quant[0].shape
                                == local_hidden_states.shape
                                and shared_pre_quant[0].device
                                == local_hidden_states.device
                            )
                            else None
                        )
                        _shared_local = moe._forward_shared_experts(
                            local_hidden_states, pre_quant_input=local_pre_quant
                        )
                    # Pad rows are not refreshed during graph replay. Stale bf16-max
                    # values can overflow the MoE and contaminate the combine output.
                    if _is_hip:
                        _mask_dp_pad_rows(local_hidden_states, forward_batch)
                    # self_attn has already reduced across attention TP, so these hidden
                    # states are replicated and must not be summed by a partial gather.
                    did_gather = False
                    if not _use_tp_attn_a2a_scatter:
                        did_gather, precomputed_topk = _try_d1_dp8_local_router_gather(
                            moe=moe,
                            global_hidden=hidden_states,
                            local_hidden=local_hidden_states,
                            forward_batch=forward_batch,
                            input_ids=input_ids,
                        )
                    if not did_gather:
                        dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
            except BaseException:
                if _shared_ready_event is not None:
                    try:
                        torch.cuda.current_stream().wait_event(_shared_ready_event)
                    except BaseException:
                        pass
                raise
        _a2a_scatter_chunks = None
        try:
            if _use_tp_attn_a2a_scatter:
                s, r = get_parallel().attn_tp_size, get_parallel().attn_tp_rank
                _a2a_scatter_chunks = list(hidden_states.tensor_split(s))
                hidden_states = _a2a_scatter_chunks[r].contiguous()
                # DSpark next-token layers are not hash-routed and intentionally do not
                # carry token IDs. Only split IDs for callers that actually provide them.
                if input_ids is not None:
                    input_ids = input_ids.tensor_split(s)[r].contiguous()
                if input_ids_global is not None:
                    input_ids_global = input_ids_global.tensor_split(s)[r].contiguous()
            gathered_rows = (
                _every_row_routed(forward_batch, hidden_states.shape[0])
                if _use_cp and get_moe_a2a_backend().is_none()
                else nullcontext()
            )
            self.input = hidden_states
            self.input_ids, self.input_ids_global = input_ids, input_ids_global
            self.batch = forward_batch
            self.cp_return_contiguous = cp_return_contiguous
            self._use_cp = _use_cp
            self._use_tp_moe_gather = _use_tp_moe_gather
            self._use_tp_attn_a2a_scatter = _use_tp_attn_a2a_scatter
            self._use_reduce_scatterv = _use_reduce_scatterv
            self._use_reduce_scatter = _use_reduce_scatter
            self.mlp_reduce_scatter = mlp_reduce_scatter
            self._shared_local = _shared_local
            self._shared_ready_event = _shared_ready_event
            self._shared_alt_stream = _shared_alt_stream
            self._fallback_cp_shared_local = _fallback_cp_shared_local
            self.do_shared_local = do_shared_local
            self.use_tp8_shared = use_tp8_shared
            self.precomputed_topk = precomputed_topk
            self.pre_quant_input = pre_quant_input
            self._use_d1_scatter_rs = _use_d1_scatter_rs
            self._d1_scatter_symm = _d1_scatter_symm
            self._use_cp_symm_scatter_rs = _use_cp_symm_scatter_rs
            self._cp_symm_comm = _cp_symm_comm
            self._cp_symm_valid_buf = _cp_symm_valid_buf
            self._w34_layer_lora_excluded = _w34_moe_has_lora_wrapper(moe)
            self._deferred_mul_sum = None
            self._a2a_scatter_chunks = _a2a_scatter_chunks
            self.gathered_rows = gathered_rows
        except BaseException:
            if _shared_alt_stream is not None:
                try:
                    torch.cuda.current_stream().wait_stream(_shared_alt_stream)
                except BaseException:
                    pass
            elif _shared_ready_event is not None:
                try:
                    torch.cuda.current_stream().wait_event(_shared_ready_event)
                except BaseException:
                    pass
            raise

    def _join_shared_ready_event(self, *, swallow_errors: bool) -> None:
        alt_stream = getattr(self, "_shared_alt_stream", None)
        ev = self._shared_ready_event
        if alt_stream is not None:
            try:
                # Joining via wait_stream ensures BreakableCUDAGraph's hooked
                # wait_stream clears alt_stream from its forked set BEFORE the
                # next _cp_attention eager break. Clear ownership ONLY after
                # wait_stream succeeds so unwind/release can retry on failure.
                torch.cuda.current_stream().wait_stream(alt_stream)
            except BaseException:
                if not swallow_errors:
                    raise
                return
            self._shared_alt_stream = None
            self._shared_ready_event = None
            return
        if ev is not None:
            try:
                torch.cuda.current_stream().wait_event(ev)
            except BaseException:
                if not swallow_errors:
                    raise
            finally:
                # Unconditionally drop event reference so stale/broken
                # events are never retained or retried across cleanup paths.
                self._shared_ready_event = None

    def _finish_p_cp8_symm_scatter_rs(
        self,
        *,
        deferred: Any,
        comm: Any,
        shared_local: Optional[torch.Tensor],
        valid_n: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Complete Wave 34 #1 CP8 PADDED_HEAD scatter-RS after 8-rank lockstep.

        Once all 8 ranks entered ``_use_cp_symm_scatter_rs=True``, peers are
        committed to ``comm._handle.barrier(channel=1)``. Any unexpected
        contract violation MUST fail-fast with ``RuntimeError`` (never single-
        rank stock fallback).
        """
        if deferred is None or getattr(deferred, "mul_sum_kwargs", None) is None:
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Deferred Humming mul_sum_kwargs "
                "missing after entering CP8 symm scatter-RS; refusing single-rank "
                "stock fallback to prevent collective deadlock."
            )
        mul_sum_kwargs = deferred.mul_sum_kwargs
        deferred.mul_sum_kwargs = None
        if (
            comm is None
            or comm._reduce_bufs is None
            or comm._handle is None
            or shared_local is None
        ):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Missing CpPrefillSymm workspace or "
                "shared_local in return_output; refusing single-rank fallback."
            )
        if bool(mul_sum_kwargs.get("is_ep", False)):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Unexpected is_ep=True in deferred "
                "mul_sum_kwargs; refusing single-rank fallback."
            )
        inputs = mul_sum_kwargs.get("inputs")
        topk_weights = mul_sum_kwargs.get("topk_weights")
        topk_ids = mul_sum_kwargs.get("topk_ids")
        routed_scaling_factor = mul_sum_kwargs.get("routed_scaling_factor", None)
        if not (
            isinstance(inputs, torch.Tensor)
            and isinstance(topk_weights, torch.Tensor)
            and isinstance(topk_ids, torch.Tensor)
        ):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] Invalid deferred tensor payload types."
            )
        world = int(comm.world_size)
        rank = int(comm.rank)
        hidden_dim = int(comm.width)
        local_dev = comm._reduce_bufs[rank].device
        if (
            inputs.ndim != 3
            or inputs.shape[0] <= 0
            or inputs.shape[0] % world != 0
            or inputs.shape[2] != hidden_dim
            or inputs.shape[1] not in _W34_PADDED_HEAD_SYMM_MOE_SUPPORTED_TOP_KS
            or inputs.dtype != torch.bfloat16
            or not inputs.is_contiguous()
            or inputs.device != local_dev
        ):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] deferred inputs contract violation: "
                f"shape={tuple(inputs.shape)}, dtype={inputs.dtype}, "
                f"contiguous={inputs.is_contiguous()}, device={inputs.device}"
            )
        global_rows, top_k, _ = inputs.shape
        local_rows = global_rows // world
        if global_rows > comm.max_rows:
            raise RuntimeError(
                f"[W34-P-PADDED-HEAD-SYMM-MOE] global_rows={global_rows} > "
                f"comm.max_rows={comm.max_rows}"
            )
        if (
            topk_weights.shape != (global_rows, top_k)
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or topk_weights.device != local_dev
            or topk_ids.shape != (global_rows, top_k)
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or not topk_ids.is_contiguous()
            or topk_ids.device != local_dev
            or shared_local.ndim != 2
            or shared_local.shape != (local_rows, hidden_dim)
            or shared_local.dtype != torch.bfloat16
            or shared_local.device != local_dev
        ):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] deferred topk/shared contract violation."
            )
        if valid_n is not None and (
            not isinstance(valid_n, torch.Tensor)
            or valid_n.numel() != 1
            or valid_n.device != local_dev
            or valid_n.dtype not in (torch.int32, torch.int64)
        ):
            raise RuntimeError(
                "[W34-P-PADDED-HEAD-SYMM-MOE] deferred valid_n contract violation."
            )

        from sglang.kernels.ops.communication.cp_prefill_symm import (
            w10_sum_slots_add_pad0,
        )
        from sglang.kernels.ops.moe.moe_fused_mul_sum import (
            moe_fused_mul_sum_scatter,
        )

        # Kernel 1: fused weighted sum + ring-staggered NVLink push directly
        # into pre-allocated CpPrefillSymm(user="moe")._reduce_bufs (0 MiB extra).
        own = slice(rank * local_rows, (rank + 1) * local_rows)
        peer_outs = [comm._reduce_bufs[p][own] for p in range(world)]
        moe_fused_mul_sum_scatter(
            inputs,
            topk_weights,
            topk_ids,
            rows=local_rows,
            rank=rank,
            outputs=peer_outs,
            shared=None,
            routed_scaling_factor=routed_scaling_factor,
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if local_dev.type == "cuda" and not capturing:
            dev_idx = (
                local_dev.index
                if local_dev.index is not None
                else torch.cuda.current_device()
            )
            _W34_SYMM_MOE_SCATTER_WARMED.add((dev_idx, world, hidden_dim, top_k))
        # Device-side symmetric barrier on channel 1 (matching stock
        # CpPrefillSymm._REDUCE_CHANNEL); cross-layer overwrite safety is
        # provided by the next layer's 8-rank pull AG.
        comm._handle.barrier(channel=_W34_PADDED_HEAD_SYMM_REDUCE_CHANNEL)
        # Join alt_stream TP1 shared_experts cleanly before reading shared_local.
        self._join_shared_ready_event(swallow_errors=False)

        local_out = torch.empty(
            (local_rows, hidden_dim), dtype=torch.bfloat16, device=local_dev
        )
        slots_view = comm._reduce_bufs[rank][:global_rows].view(
            world, local_rows, hidden_dim
        )
        # Kernel 2: deterministic rank 0..7 FP32 sum rounded to BF16, then
        # FP32 add of local shared rounded to BF16 (2-round ordering matching
        # stock TP1 sum_slots), with dynamic pad0 zeroing.
        w10_sum_slots_add_pad0(
            slots_view,
            shared_local,
            local_out,
            valid_n=valid_n,
            single_round_shared=False,
        )
        if local_dev.type == "cuda" and not capturing:
            dev_idx = (
                local_dev.index
                if local_dev.index is not None
                else torch.cuda.current_device()
            )
            _W34_SYMM_MOE_SUM_WARMED.add((dev_idx, world, hidden_dim))
        self._shared_local = None
        return local_out

    def _finish_d1_moe_scatter_rs(
        self,
        *,
        deferred: Any,
        symm: Optional[D1MoeScatterRsSymm],
        local_out: torch.Tensor,
        shared_local: Optional[torch.Tensor],
        forward_batch: Any,
        allow_defer_sum: bool = False,
    ) -> Optional[Any]:
        """Complete Wave 10 D1 MoE scatter-RS after 8-rank lockstep entry.

        Collective-lockstep invariant: once ``MoeRowTransport`` has entered deferred scatter-RS
        on the 8-rank lockstep gate (``self._use_d1_scatter_rs=True``), peers
        are committed to ``symm.barrier()``. Any unexpected runtime contract
        violation MUST fail-fast with ``RuntimeError`` (never silently return
        and fall back to ``dp_reduce_scatter_tensor`` on a single rank, which
        would deadlock peers in ``symm.barrier()``).
        """
        if deferred is None or getattr(deferred, "mul_sum_kwargs", None) is None:
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] Deferred Humming mul_sum_kwargs missing "
                "after entering scatter-RS scope; refusing single-rank stock RS "
                "fallback to prevent collective deadlock."
            )
        mul_sum_kwargs = deferred.mul_sum_kwargs
        deferred.mul_sum_kwargs = None
        if symm is None or shared_local is None:
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] Missing symm workspace or shared_local "
                "in scatter-RS return_output; refusing single-rank stock RS fallback."
            )
        if bool(mul_sum_kwargs.get("is_ep", False)):
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] Unexpected is_ep=True in deferred "
                "mul_sum_kwargs; refusing single-rank stock RS fallback."
            )
        inputs = mul_sum_kwargs.get("inputs")
        topk_weights = mul_sum_kwargs.get("topk_weights")
        topk_ids = mul_sum_kwargs.get("topk_ids")
        routed_scaling_factor = mul_sum_kwargs.get("routed_scaling_factor", None)
        if not (
            isinstance(inputs, torch.Tensor)
            and isinstance(topk_weights, torch.Tensor)
            and isinstance(topk_ids, torch.Tensor)
        ):
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] Invalid deferred tensor payload types; "
                "refusing single-rank stock RS fallback."
            )
        if local_out.ndim != 2 or not local_out.is_contiguous():
            raise RuntimeError(
                f"[W10-D1-MOE-SCATTER-RS] local_out must be contiguous 2-D, got "
                f"shape={tuple(local_out.shape)} contiguous={local_out.is_contiguous()}"
            )
        local_rows, hidden_dim = local_out.shape
        world = symm.world_size
        if (
            local_rows <= 0
            or local_rows > symm.max_local_rows
            or hidden_dim != symm.hidden_size
            or local_out.dtype != torch.bfloat16
            or local_out.device != symm.device
        ):
            raise RuntimeError(
                f"[W10-D1-MOE-SCATTER-RS] local_out contract violation: "
                f"shape={tuple(local_out.shape)}, dtype={local_out.dtype}, "
                f"device={local_out.device} vs symm(max_rows={symm.max_local_rows}, "
                f"hidden={symm.hidden_size}, device={symm.device})"
            )
        global_rows = world * local_rows
        if (
            inputs.ndim != 3
            or inputs.shape[0] != global_rows
            or inputs.shape[2] != hidden_dim
            or inputs.shape[1] not in _D1_SCATTER_RS_SUPPORTED_TOP_KS
            or inputs.dtype != torch.bfloat16
            or not inputs.is_contiguous()
            or inputs.device != symm.device
        ):
            raise RuntimeError(
                f"[W10-D1-MOE-SCATTER-RS] deferred inputs contract violation: "
                f"shape={tuple(inputs.shape)}, dtype={inputs.dtype}, "
                f"contiguous={inputs.is_contiguous()}, device={inputs.device}"
            )
        top_k = inputs.shape[1]
        if (
            topk_weights.shape != (global_rows, top_k)
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or topk_weights.device != symm.device
            or topk_ids.shape != (global_rows, top_k)
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or not topk_ids.is_contiguous()
            or topk_ids.device != symm.device
            or shared_local.ndim != 2
            or shared_local.shape[0] < local_rows
            or shared_local.shape[1] != hidden_dim
            or shared_local.dtype != torch.bfloat16
            or shared_local.device != symm.device
        ):
            raise RuntimeError(
                "[W10-D1-MOE-SCATTER-RS] deferred topk/shared contract violation; "
                "refusing single-rank stock RS fallback."
            )

        from sglang.kernels.ops.communication.cp_prefill_symm import (
            w10_sum_slots_add_pad0,
        )
        from sglang.kernels.ops.moe.moe_fused_mul_sum import (
            moe_fused_mul_sum_scatter,
        )

        # Kernel 1: fused weighted sum + ring-staggered NVLink cs push to peers.
        moe_fused_mul_sum_scatter(
            inputs,
            topk_weights,
            topk_ids,
            rows=local_rows,
            rank=symm.rank,
            outputs=symm.peer_slots(local_rows),
            shared=None,
            routed_scaling_factor=routed_scaling_factor,
            force_cuda=True,
            store_mode=_D1_SCATTER_RS_STORE_MODE,
            group_rows=_D1_SCATTER_RS_GROUP_ROWS,
        )
        # Device-side symmetric barrier (CUDA Graph capture safe, zero host sync).
        symm.barrier()
        # Join alt_stream local shared_experts right before consuming shared_local.
        self._join_shared_ready_event(swallow_errors=False)
        valid_n = _resolve_dp_valid_n_tensor(forward_batch, device=local_out.device)
        slots_view = symm.local_slots(local_rows)
        shared_view = shared_local[:local_rows]
        if allow_defer_sum:
            from sglang.kernels.ops.layernorm.w13_d1_boundary_fusion import (
                W10DeferredSlotsOutput,
                can_defer_w10_sum_slots_for_w13_boundary,
            )

            if can_defer_w10_sum_slots_for_w13_boundary(
                slots=slots_view,
                shared=shared_view,
                out=local_out,
                valid_n=valid_n,
                forward_batch=forward_batch,
                allow_defer_sum=True,
            ):
                self._shared_local = None
                return W10DeferredSlotsOutput(
                    slots=slots_view,
                    shared=shared_view,
                    out=local_out,
                    valid_n=valid_n,
                    single_round_shared=True,
                )
        # Kernel 2: deterministic rank 0..7 FP32 sum + shared_local + dynamic pad0.
        w10_sum_slots_add_pad0(
            slots_view,
            shared_view,
            local_out,
            valid_n=valid_n,
            single_round_shared=True,
        )
        self._shared_local = None
        return None

    def return_output(self, hidden_states):
        forward_batch = self.batch
        _use_cp = self._use_cp
        _use_tp_moe_gather = self._use_tp_moe_gather
        _use_tp_attn_a2a_scatter = self._use_tp_attn_a2a_scatter
        _use_reduce_scatterv = self._use_reduce_scatterv
        _use_reduce_scatter = self._use_reduce_scatter
        _shared_local = self._shared_local
        _a2a_scatter_chunks = self._a2a_scatter_chunks
        if _use_cp and get_moe_a2a_backend().is_none():
            if self._use_cp_symm_scatter_rs:
                deferred = self._deferred_mul_sum
                self._deferred_mul_sum = None
                comm = self._cp_symm_comm
                self._cp_symm_comm = None
                valid_n = self._cp_symm_valid_buf
                self._cp_symm_valid_buf = None
                self._use_cp_symm_scatter_rs = False
                try:
                    hidden_states = self._finish_p_cp8_symm_scatter_rs(
                        deferred=deferred,
                        comm=comm,
                        shared_local=_shared_local,
                        valid_n=valid_n,
                    )
                except BaseException:
                    self._join_shared_ready_event(swallow_errors=True)
                    raise
                finally:
                    self._shared_local = None
                    self._deferred_mul_sum = None
                    self._cp_symm_comm = None
                    self._cp_symm_valid_buf = None
            elif self.cp_return_contiguous:
                rs_out = _try_p_padded_head_cp_reduce_scatter(
                    hidden_states,
                    layer_lora_excluded=bool(
                        getattr(self, "_w34_layer_lora_excluded", False)
                    ),
                )
                if rs_out is not None:
                    hidden_states = rs_out
                else:
                    parallel = get_parallel()
                    hidden_states = parallel.tp_group.all_reduce(hidden_states)
                    hidden_states = hidden_states.tensor_split(parallel.attn_cp_size)[
                        parallel.attn_cp_rank
                    ].contiguous()
            else:
                hidden_states = attn_cp_interleave_reduce_scatter(hidden_states)
        elif _use_tp_moe_gather:
            deferred = self._deferred_mul_sum
            self._deferred_mul_sum = None
            symm = self._d1_scatter_symm
            self._d1_scatter_symm = None
            use_w10_scatter_rs = self._use_d1_scatter_rs
            self._use_d1_scatter_rs = False
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if use_w10_scatter_rs:
                # Strictly fail-fast on any runtime contract error; NEVER
                # fall back to stock dp_reduce_scatter_tensor on a single rank.
                try:
                    deferred_slots = self._finish_d1_moe_scatter_rs(
                        deferred=deferred,
                        symm=symm,
                        local_out=hidden_states,
                        shared_local=_shared_local,
                        forward_batch=forward_batch,
                        allow_defer_sum=not _use_tp_attn_a2a_scatter,
                    )
                    if deferred_slots is not None:
                        hidden_states = deferred_slots
                except BaseException:
                    self._join_shared_ready_event(swallow_errors=True)
                    raise
                finally:
                    self._shared_local = None
                    self._deferred_mul_sum = None
                    self._d1_scatter_symm = None
            else:
                if should_use_dp_reduce_scatterv() or _use_reduce_scatterv:
                    get_parallel().tp_group.reduce_scatterv(
                        global_hidden_states,
                        output=hidden_states,
                        sizes=get_dp_global_num_tokens(),
                    )
                elif _use_reduce_scatter:
                    dp_reduce_scatter_tensor(hidden_states, global_hidden_states)
                else:
                    dp_scatter(hidden_states, global_hidden_states, forward_batch)
                if _shared_local is not None:
                    self._join_shared_ready_event(swallow_errors=False)
                    n = hidden_states.shape[0]
                    hidden_states = hidden_states + _shared_local[:n]
                    hidden_states = _zero_dp_local_pad_rows(hidden_states, forward_batch)
                    self._shared_local = None
        if _use_tp_attn_a2a_scatter:
            assert _a2a_scatter_chunks is not None
            if _is_hip:
                hidden_states = _attn_tp_all_gather_chunks(
                    hidden_states, chunk_rows=[t.shape[0] for t in _a2a_scatter_chunks]
                )
            else:
                gathered = [torch.empty_like(t) for t in _a2a_scatter_chunks]
                attn_tp_all_gather(gathered, hidden_states.contiguous())
                hidden_states = torch.cat(gathered)
        return hidden_states

    @contextmanager
    def scope(self):
        try:
            if self._use_d1_scatter_rs or self._use_cp_symm_scatter_rs:
                from sglang.srt.layers.moe.moe_runner.humming import (
                    humming_deferred_mul_sum_context,
                )

                deferred_ctx = humming_deferred_mul_sum_context()
            else:
                deferred_ctx = nullcontext()
            with (
                get_forward().scoped(
                    mlp_reduce_scatter=self.mlp_reduce_scatter,
                    defer_moe_finalize=False,
                ),
                self.gathered_rows,
                deferred_ctx as deferred,
            ):
                self._deferred_mul_sum = deferred
                yield
        except BaseException:
            self._deferred_mul_sum = None
            self._join_shared_ready_event(swallow_errors=True)
            raise

    def release(self):
        active_exc = sys.exc_info()[0] is not None
        self._join_shared_ready_event(swallow_errors=active_exc)
        self.input = self._shared_local = self._a2a_scatter_chunks = None
        self._fallback_cp_shared_local = None
        self._deferred_mul_sum = self._d1_scatter_symm = None
        self._cp_symm_comm = None
        self._cp_symm_valid_buf = None
        self._use_d1_scatter_rs = False
        self._use_cp_symm_scatter_rs = False
        self.use_tp8_shared = False
        self.precomputed_topk = self.pre_quant_input = None


def _tbo_gather_moe_input(moe, local, batch, sub, do_shared_local):
    shared_local = (
        moe._forward_shared_experts(local)
        if do_shared_local and local.shape[0] > 0
        else None
    )
    global_hidden = get_tbo_persistent_buffer(
        ("gh", sub),
        get_global_dp_buffer_len(),
        local.shape[1],
        local.dtype,
        local.device,
    )
    parallel = get_parallel()
    local_shard = (
        local
        if parallel.attn_tp_size == 1
        else local.tensor_split(parallel.attn_tp_size)[
            parallel.attn_tp_rank
        ].contiguous()
    )
    tp_sizes = batch._tbo_tp_sizes
    assert local_shard.shape[0] == tp_sizes[parallel.tp_group.rank_in_group]
    comm = get_dp_tbo_comm_stream()
    compute = torch.cuda.current_stream()
    with torch.cuda.stream(comm):
        comm.wait_stream(compute)
        if parallel.attn_tp_size == 1:
            # Keeps the DP gather's optional FP8 wire format.
            dp_gather_replicate(global_hidden, local, batch)
        else:
            parallel.tp_group.all_gatherv(
                local_shard, sizes=tp_sizes, output=global_hidden
            )
        event = _tbo_event(("gather", sub))
        event.record(comm)
    return global_hidden, event, shared_local, local_shard


def _tbo_combine_moe_output(output, batch, sub):
    local = get_tbo_persistent_buffer(
        ("lo", sub),
        get_local_dp_buffer_len(),
        output.shape[1],
        output.dtype,
        output.device,
    )
    event = dp_reduce_scatterv_async(
        local, output, batch._tbo_tp_sizes, event_key=("combine", sub)
    )
    return local, event


def _tbo_wait_moe_output(local, event, shared_local):
    torch.cuda.current_stream().wait_event(event)
    return local + shared_local[: local.shape[0]] if shared_local is not None else local


class MoeFinalize(DeferredFinalize, frozen=True):
    pieces: object = None
    partial: object = None

    def complete(self, *, reduce=True):
        from sglang.srt.layers.moe import post_experts_all_reduce
        from sglang.srt.layers.moe.utils import should_add_replicated_moe_output

        with get_forward().scoped(mlp_reduce_scatter=not reduce):
            value = (
                self.pieces.get_merged() if self.pieces is not None else self.partial
            )
            if reduce:
                value = post_experts_all_reduce(value)
            if (
                self.pieces is not None
                and self.pieces.shared is not None
                and self.pieces.shared_is_replicated
                and should_add_replicated_moe_output()
            ):
                value += self.pieces.shared
            return value


class OverlappedMoeTransport(ComputeTransport):
    """The TBO issue/wait protocol, owned by one microbatch.

    EP ops already return source rows. The TP path gathers normalized 2-D
    input and sums/scatters expert output asynchronously; residual coefficients
    stay on the source rows throughout. Neither finish path sums again.
    """

    is_overlapped = True

    def __init__(self, moe, hidden_states, batch, subbatch_index, rows):
        self.rows = rows
        self.moe, self.input, self.batch = moe, hidden_states, batch
        self.ep = not get_moe_a2a_backend().is_none()
        self.sub = subbatch_index
        self.do_shared_local = not self.ep and shared_expert_runs_locally(moe)
        self.shared_local = None
        self.gather_event = self.combine_event = None
        self.gather_keepalive = self.combine_keepalive = None
        self.global_hidden = self.local_out = None
        self.combined = False

    def release(self):
        events = (self.gather_event, self.combine_event)
        if any(event is not None for event in events):
            current = torch.cuda.current_stream()
            for event in events:
                if event is not None:
                    current.wait_event(event)
        self.gather_event = self.combine_event = None
        self.gather_keepalive = self.combine_keepalive = None
        self.global_hidden = self.local_out = self.shared_local = self.input = None

    def issue_gather(self):
        if self.ep or self.gather_event is not None or self.global_hidden is not None:
            raise RuntimeError("TBO gather cannot be issued twice")
        local = self.input
        (
            self.global_hidden,
            self.gather_event,
            self.shared_local,
            self.gather_keepalive,
        ) = _tbo_gather_moe_input(
            self.moe, local, self.batch, self.sub, self.do_shared_local
        )
        self.input = None

    def wait_gather(self):
        if self.gather_event is None:
            raise RuntimeError("TBO gather was not issued")
        torch.cuda.current_stream().wait_event(self.gather_event)
        self.gather_event = self.gather_keepalive = None
        return self.global_hidden

    def issue_combine(self, output):
        if self.ep or self.combine_event is not None or self.combined:
            raise RuntimeError("TBO combine cannot be issued twice")
        self.local_out, self.combine_event = _tbo_combine_moe_output(
            output, self.batch, self.sub
        )
        self.combine_keepalive = output
        self.global_hidden = None

    def wait_combine(self):
        if self.combine_event is None:
            raise RuntimeError("TBO combine was not issued")
        value = _tbo_wait_moe_output(
            self.local_out, self.combine_event, self.shared_local
        )
        self.combine_event = self.combine_keepalive = None
        self.local_out = self.shared_local = None
        self.combined = True
        return value

    def prepare_output(self, output):
        if not self.ep and not self.combined:
            raise RuntimeError("TBO finish requires the combine wait")
        return output


def _tbo_run_moe(layer, hidden, batch, do_shared_local):
    if hidden.shape[0] == 0:
        # Every rank gathers the same rows, so all ranks skip an empty
        # micro-batch together and no kernel launches on zero rows.
        return hidden
    global_ids = batch._tbo_global_input_ids
    with get_forward().scoped(mlp_reduce_scatter=True):
        return layer.mlp(
            hidden,
            batch,
            input_ids=global_ids,
            input_ids_global=global_ids,
            skip_shared_experts=do_shared_local,
        )
