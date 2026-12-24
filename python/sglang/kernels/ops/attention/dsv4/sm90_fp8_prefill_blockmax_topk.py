"""Opt-in Wave 22 #70 H200 SM90 Prefill-only BlockMax-Pruned Top-K + Fused Finalize.

Stacks cleanly on top of ``#64 W19 K128``, ``#67 HeadPack N=64``,
``#68 HeadPack N=128``, and ``#69 TopK bf16_13`` for ``compress_ratio in (1, 2)``
long-context BF16 (``lc >= 131,072``) prefill scoring on BOTH ``HEAD``
``Sm90FullTopKIndexer`` layers (e.g. ``L2, L8, L14`` with ``c=2`` on ``S5 1M``)
AND ``Sm90DenseBlocksBackend.publish_prefill`` candidate-source layers
(e.g. ``L20`` with ``c=1, candidate_block_size=8`` on ``S4 / S4H / S5``):

  1. Zero-extra-SMEM Gluon epilogue emits ``block_max[B, ceil(L/64)]``
     (``PropagateNan.ALL``) alongside ``scores`` using the proven 0-spill
     ``c3_hp_n128_bmax`` (when ``#68`` is active) or ``p67_hp_n64_bmax``
     (when ``#67`` is active).
  2. ``Sm90DenseBlocksBackend.publish_prefill`` consumes ``chunk.block_max``
     through ``select_candidate_block_ids_from_block_max`` (``64x`` read
     reduction, O(rows) ``scatter_``) whenever ``block_size >= 64`` and
     ``block_size % 64 == 0``, and otherwise uses stock
     ``select_candidate_block_ids(chunk.scores, ...)`` on the exact same
     ``chunk.scores`` buffer (e.g. live ``L20`` ``candidate_block_size == 8``)
     while still running the ``#70`` BlockMax scorer + fused TopK+Finalize.
  3. Single-launch SM90 C++20 fused kernel ``w22_pruned_topk_finalize_bf16_kernel``
     (``__launch_bounds__(512, 2)``, 64 regs, 0/0 B stack/local spills)
     computes a mathematically lossless Pigeonhole lower bound ``tau_LB``,
     prunes >95% of 64-key blocks on LLM attention distributions, auto-falls
     back in-kernel with zero host sync on ``NaN`` or strict ``n_surv >
     floor(n_blocks * fallback_pct / 100)`` (no fixed block floor), and fuses
     deterministic tie-breaking, ascending 2048-element bitonic sort, and
     ``slots[id]``/``raw_indices`` writeback.
  4. Strictly scoped to ``compress_ratio in (1, 2)`` & ``out_dtype == torch.bfloat16``
     (``lc >= 131,072``): automatically skips ``S4 / S4H 128K`` ``c=2`` FP32
     ``65K`` shapes (``lc < 131,072``), skips all candidate consumers
     (``uses_candidates=True``), and enforces single-slab peak HBM
     ``<= 1,024.0 MiB`` across ``L2/8/14`` and ``L20``.

Numeric semantics:
  - Scores are 100% bitwise identical to ``#68 HeadPack N=128`` /
    ``#67 HeadPack N=64`` / ``#64 W19 k128_rs_fp32``.
  - Top-2048 + Finalize output is 100% bitwise identical to
    ``topk_transform_ragged_v2_bf16(det_ties=True)`` +
    ``finalize_prefill_topk`` across all finite, tie, signed-zero
    (``-0.0 == +0.0``), ``±inf``, ``NaN``, underfill, and short-row regimes.
  - ``select_candidate_block_ids_from_block_max`` is 100% bitwise identical to
    ``select_candidate_block_ids`` on the same scores.
  - Independent target-hardware compilation, resource, accuracy, and serving
    validation are required before production rollout; Batch 22b single-GPU
    H200 results (0/0 B spill, BF16 12/12 bitwise PASS, up to +72.4% TopK+Fin)
    are historical design reference only.

Design invariants:
  1. Single strict opt-in switch ``SGLANG_OPT_H200_P_BLOCKMAX_TOPK``
     (``EnvStrictBool(False)``, 0 sub-switches, 0 hot-path ``os.getenv``).
     When OFF or invalid: 0 local discovery probes, 0 hooks installed,
     0 Gluon import, 0 CUDA C++20 build, 0 HBM.
  2. Strict dual static + live role & hardware gating:
     - Prefill-only requiring BOTH static ``dsv41_sm90_role() == "prefill"``
       AND readable live ``get_disagg().disaggregation_mode == "prefill"`` at
       both startup and runtime (missing/unreadable disagg, empty static role,
       static-only or live switch to decode/mix, or ``encoder_only`` fails
       closed immediately).
     - Exact raw unstripped ``props.name == "NVIDIA H200"`` with 132 SMs and
       SM 9.0 CUDA (rejects whitespace variants, NVL, H100, H20-3e, SM100, HIP).
     - Requires active ``dsv41_sm90_on("indexer")``, active BF16 Top-K mode
       (``SGLANG_OPT_H200_INDEXER_BF16_TOPK_MODE != "off"``), active ``#64 W19
       K128``, and at least one active HeadPack backend (``#68 N=128`` or
       ``#67 N=64``) across all TP ranks.
  3. Two-phase startup TP CPU-group consensus:
     - Resolves TP CPU group FIRST (pre-dist unset multi-rank returns ``False``
       without raising or freezing; true singleton unset freezes ``False``;
       pre-dist explicitly set multi-rank fails closed).
     - Phase 1: skips local discovery probes whenever locally OFF/invalid
       while participating symmetrically in Gather #1 BEFORE strict parse.
     - Phase 2: ``fcntl.flock``-guarded C++20 build (fallback to per-PID dir
       ONLY on lock setup errors; build errors propagate directly) +
       frame-scoped sequential sync-before-free Stage 1 (Gluon, ``<= 402,068``
       bytes) then Stage 2 (CUDA, ``82,184`` bytes; ``0`` Stage 1 bytes alive
       at Stage 2 sync; ``0 B`` persistent), refusing ``torch.compile`` and
       CUDA graph capture before allocation, exchanging outcomes in Gather #2
       across all TP ranks before publishing hooks or rolling back.
  4. Fatal-first cycle-safe BFS exception classification & global retraction:
     - Validates every ``CUDA error: ...`` occurrence independently in full
       (comma, colon, semicolon, pipe, newline) on both ``RuntimeError`` and
       ``OSError`` (and typed OOM classes), rejecting any mixed fatal message
       or > 64 KiB / unreadable text across the entire exception chain.
     - Any runtime fault unconditionally revokes ALL process-global state &
       hooks regardless of ``dev_idx``; allocation OOM chunk shrinking is
       restricted strictly to verified recoverable allocation OOM outside
       scorer invocation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n64 import (
    w20_p_indexer_headpack_n64_enabled,
)
from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_headpack_n128 import (
    should_route_w22_headpack_n128,
    w22_p_indexer_headpack_n128_enabled,
)
from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_k128 import (
    W19_BLOCK_R,
    W19_DIM,
    W19_HEADS,
    W19_MIN_SCORES,
    _acquire_prefix_buf,
    _device_index_of,
    _has_padded_output_backing,
    _is_torch_compiling,
    _padded_output_byte_span,
    _scoped_cuda_device,
    _spans_overlap,
    _storage_byte_span,
    w19_p_indexer_k128_enabled,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    BF16_TOPK_MIN_SEQ_LEN,
    _BF16_TOPK_MODE_ENV,
    parse_bf16_topk_mode,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)

H200_P_BLOCKMAX_TOPK_ENV = "SGLANG_OPT_H200_P_BLOCKMAX_TOPK"

W22_BM_EXACT_DEVICE_NAME = "NVIDIA H200"
W22_BM_SM_COUNT = 132
W22_BM_BLOCK_KEYS = 64
W22_BM_BLOCK_R = W19_BLOCK_R  # 32
W22_BM_HEADS = W19_HEADS  # 32
W22_BM_DIM = W19_DIM  # 128
W22_BM_MAX_TOPK = 2048
W22_BM_DEFAULT_FALLBACK_PCT = 35
W22_BM_INT32_MAX = (1 << 31) - 1
W22_BM_SCORE_BUDGET_BYTES = 1 << 30  # 1,024 MiB hard cap
W22_BM_FIXED_RESERVE_BYTES = 16 << 20  # 16 MiB allocator rounding & aux reserve
W22_BM_CANDIDATE_TOPK_BLOCKS_DEFAULT = 256
W22_BM_STOCK_PUBLISH_SUBCHUNK_ROWS_GE8 = 16
W22_BM_STOCK_PUBLISH_SUBCHUNK_ROWS_LT8 = 8

# Complete BF16 Gluon specialization warmup matrix (10 specs per active backend):
#   - rows in (64 [div16], 33 [non-div16], 1 [equal_to_1]) x lens offset in (0, 1)
#   - width in (256 [div16], 257 [non-div16]) for N=128 (512/513 for N=64)
# Peak simultaneously live transient warmup HBM (Gluon stage then CUDA stage
# sequentially, each sync-before-free):
#   - Gluon stage: q(262,144) + k(65,664) + w(4,096) + lens(520) + prefix(12)
#     + scores_bf16(67,584) + bmax_bf16(2,048) = 402,068 bytes (~0.38 MiB)
#   - CUDA stage: scores(16,384) + bmax(256) + lens(8) + slots(32,768)
#     + pg(16,384) + rw(16,384) = 82,184 bytes (~0.08 MiB)
#   - Peak live before allocator rounding = 402,068 bytes (~0.38 MiB) -> 0 B persistent.
W22_BM_PREWARM_ROW_SPECS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (W22_BM_BLOCK_R * 2, (0, 1)),  # rows=64 (div16, >1)
    (W22_BM_BLOCK_R + 1, (0, 1)),  # rows=33 (non-div16, >1)
    (1, (0,)),  # rows=1 (equal_to_1)
)
W22_BM_N128_PREWARM_WIDTHS: tuple[tuple[int, int], ...] = (
    (256, 256),  # div16, OUT_L div16
    (257, 272),  # non-div16, OUT_L div16
)
W22_BM_N64_PREWARM_WIDTHS: tuple[tuple[int, int], ...] = (
    (512, 512),  # div16, OUT_L div16
    (513, 528),  # non-div16, OUT_L div16
)
W22_BM_PREWARM_PEAK_BYTES = 402_068

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))
_UNSET = object()
_W22_MAX_EXC_DIAG_CHARS = 512
_W22_MAX_CLASSIFY_MSG_BYTES = 65536
_W22_MAX_EXC_CHAIN_DEPTH = 16

_NON_RECOVERABLE_PROGRAMMING_EXC_TYPES = (
    TypeError,
    ValueError,
    AttributeError,
    KeyError,
    IndexError,
    AssertionError,
    ZeroDivisionError,
    NameError,
    RecursionError,
    SyntaxError,
    LookupError,
    ArithmeticError,
    NotImplementedError,
    UnboundLocalError,
    BufferError,
)
_NON_RECOVERABLE_RUNTIME_BUG_MARKERS = (
    "shape mismatch",
    "size mismatch",
    "dtype mismatch",
    "device mismatch",
    "stride mismatch",
    "dimension mismatch",
    "invalid argument",
    "invalid value",
    "unexpected keyword",
    "missing required",
    "assertion failed",
    "not implemented",
    "internal compiler error",
    "compiler internal error",
    "illegal",
    "corrupt",
    "segfault",
    "bus error",
    "undefined symbol",
)
_RECOVERABLE_CUDA_ERROR_CODES = frozenset(
    (
        "cuda_error_out_of_memory",
        "cuda_error_launch_out_of_resources",
    )
)
_RECOVERABLE_CUDA_CAMEL_CODES = frozenset(
    (
        "cudaerrormemoryallocation",
        "cudaerrorlaunchoutofresources",
    )
)
_CUDA_ERROR_CODE_RE = re.compile(r"cuda_error_[a-z0-9_]+")
_CUDA_CAMEL_ERROR_RE = re.compile(r"\bcudaerror[a-z0-9]+\b")
# Capture each `cuda error: ...` occurrence independently, stopping only before
# another `cuda error:` (comma/semicolon/colon/pipe/whitespace separated) or newline/EOF.
_CUDA_COLON_SEGMENT_RE = re.compile(
    r"cuda error\s*:\s*(.*?)(?=(?:\s*[,;:|]\s*cuda error\s*:|\s*cuda error\s*:|\s*\n|$))"
)
_RECOVERABLE_CUDA_COLON_RE = re.compile(
    r"^(?:out of memory|too many resources requested for launch)"
    r"(?:\s*\(tried to allocate [^)]*\))?\.?$"
)
_CUDA_ASYNC_FAULT_TOKENS = (
    "illegal memory access",
    "illegal instruction",
    "misaligned address",
    "device-side assert",
    "device side assert",
    "an illegal memory access",
    "unspecified launch failure",
    "launch failure",
    "launch timed out",
    "hardware stack error",
    "ecc error",
    "uncorrectable ecc",
    "initialization error",
    "unknown error",
    "invalid resource",
    "invalid configuration",
    "no kernel image",
    "driver shutting down",
    "not initialized",
    "uninitialized",
    "device not ready",
    "peer access",
    "cudaerrorillegaladdress",
    "cudaerrorlaunchfailure",
    "cudaerrorlaunchtimeout",
    "cudaerrorassert",
    "cuda_error_illegal_address",
    "cuda_error_launch_failed",
    "cuda_error_launch_timeout",
    "cuda_error_assert",
    "stream capture",
    "capture invalidated",
    "operation not permitted when stream is capturing",
    "cudaerrorstreamcapture",
    "cuda_error_stream_capture",
    "cudaerrorcaptured",
    "invalid device context",
    "context is destroyed",
)
_STRICT_PRELAUNCH_COMPILE_EXC_NAMES = frozenset(
    (
        "CompilationError",
        "PTXASError",
        "CompileError",
        "BuildError",
        "JITCompileError",
        "OutOfResources",
        "OutOfMemoryError",
    )
)
_STRICT_LAUNCH_COMPILE_EXC_NAMES = frozenset(
    (
        "CompilationError",
        "PTXASError",
        "CompileError",
        "BuildError",
        "JITCompileError",
        "OutOfResources",
    )
)
_RECOVERABLE_OOM_MSG_TOKENS = (
    "out of memory",
    "cuda out of memory",
    "cuda_error_out_of_memory",
    "cudaerrormemoryallocation",
)
_RECOVERABLE_LAUNCH_COMPILE_MSG_TOKENS = (
    "cuda_error_launch_out_of_resources",
    "cudaerrorlaunchoutofresources",
    "too many resources requested for launch",
    "nvcc error",
    "nvcc fatal",
    "ptxas error",
    "ptxas fatal",
    "ptxas failed",
    "ptxas compilation failed",
    "ninja: build stopped",
    "triton compilation failed",
    "jit compilation failed",
    "compilation failed",
    "failed to compile",
    "compile error",
)
_RECOVERABLE_PRELAUNCH_MSG_TOKENS = (
    "out of memory",
    "cuda out of memory",
    "cuda_error_out_of_memory",
    "cudaerrormemoryallocation",
    "cuda_error_launch_out_of_resources",
    "cudaerrorlaunchoutofresources",
    "too many resources requested for launch",
    "nvcc error",
    "nvcc fatal",
    "ptxas error",
    "ptxas fatal",
    "ptxas failed",
    "ptxas compilation failed",
    "ninja: build stopped",
    "triton compilation failed",
    "jit compilation failed",
    "compilation failed",
    "failed to compile",
    "compile error",
)


@dataclass(frozen=True)
class W22BlockMaxHooks:
    """Published runtime hook bundle installed into ``sm90_prefill.py`` ONLY after Gather #2."""

    enabled_for_request: Callable[..., bool]
    budget: Callable[..., tuple[int, int]]
    score: Callable[..., bool]
    topk_finalize: Callable[..., bool]
    retract_device: Callable[[Optional[int]], None]
    is_recoverable_oom: Callable[[BaseException], bool]


# Process-wide startup-frozen state (never mutated on hot path unless retracted on fault).
_FROZEN_ENABLED: Optional[bool] = None
_FROZEN_ROLE: Optional[str] = None
_AUTHORIZED_DEVICES: set[int] = set()
_WARMED_DEVICES: set[int] = set()
_NUM_SMS_BY_DEV: dict[int, int] = {}
_BACKEND_CAPS_BY_DEV: dict[int, tuple[bool, bool]] = {}  # (has_n128, has_n64)
_CUDA_EXT: Any = None
_LOGGED_ACTIVATION: bool = False


def parse_w22_p_blockmax_topk_env(env_name: str, raw: Optional[str]) -> bool:
    """Strict fail-fast boolean parser (exact ``EnvStrictBool(False)`` semantics)."""
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid value for {env_name}: {raw!r}; expected one of "
        "0/1/true/false/yes/no/on/off"
    )


def _safe_format_exc(
    exc: BaseException, *, max_chars: int = _W22_MAX_EXC_DIAG_CHARS
) -> str:
    """Non-throwing, bounded exception diagnostic with literal fallback."""
    try:
        raw_name = type(exc).__name__
        if isinstance(raw_name, str) and raw_name:
            exc_name = str.__str__(raw_name)[:128]
        else:
            exc_name = "Exception"
    except BaseException:
        exc_name = "Exception"
    try:
        raw_detail = str(exc)
        if not isinstance(raw_detail, str):
            return f"{exc_name}: <unprintable exception>"
        detail = str.__str__(raw_detail)
        if len(detail) > max_chars:
            detail = f"{detail[:max_chars]}...<truncated>"
        return f"{exc_name}: {detail}" if detail else exc_name
    except BaseException:
        return f"{exc_name}: <unprintable exception>"


def _safe_add_note(
    exc: BaseException, prefix: str, secondary_exc: BaseException
) -> None:
    """Best-effort ``exc.add_note(...)`` that never raises or masks ``exc``."""
    try:
        add_note = getattr(exc, "add_note", None)
        if callable(add_note):
            add_note(f"{prefix}: {_safe_format_exc(secondary_exc)}")
    except BaseException:
        pass


def _safe_untruncated_lower_msg(exc: BaseException) -> Optional[str]:
    """Return full lowercase exception text or ``None`` if unreadable / > 64 KiB chars or UTF-8 bytes."""
    try:
        raw = str(exc)
        if not isinstance(raw, str):
            return None
        s = str.__str__(raw)
        if (
            len(s) > _W22_MAX_CLASSIFY_MSG_BYTES
            or len(s.encode("utf-8")) > _W22_MAX_CLASSIFY_MSG_BYTES
        ):
            return None
        return s.lower()
    except BaseException:
        return None


def _has_any_non_recoverable_cuda_error(msg_lower: str) -> bool:
    """True if ``msg_lower`` contains any fatal or unknown CUDA error token/code."""
    if any(tok in msg_lower for tok in _CUDA_ASYNC_FAULT_TOKENS):
        return True
    for code in _CUDA_ERROR_CODE_RE.findall(msg_lower):
        if code not in _RECOVERABLE_CUDA_ERROR_CODES:
            return True
    for camel in _CUDA_CAMEL_ERROR_RE.findall(msg_lower):
        if camel not in _RECOVERABLE_CUDA_CAMEL_CODES:
            return True
    for seg in _CUDA_COLON_SEGMENT_RE.findall(msg_lower):
        seg_clean = seg.strip()
        if not seg_clean or _RECOVERABLE_CUDA_COLON_RE.fullmatch(seg_clean) is None:
            return True
    return False


def _node_passes_fatal_prefilter(exc: BaseException) -> Optional[tuple[str, str]]:
    """Run fatal-first checks on ``exc``; returns ``(cls_name, msg_lower)`` or ``None`` if fatal."""
    accel_cls = getattr(torch, "AcceleratorError", None)
    if (
        isinstance(accel_cls, type)
        and issubclass(accel_cls, BaseException)
        and isinstance(exc, accel_cls)
    ):
        return None
    try:
        cls_name = type(exc).__name__
        if not isinstance(cls_name, str) or not cls_name:
            return None
        cls_name = str.__str__(cls_name)
    except BaseException:
        return None
    if cls_name.lower() == "acceleratorerror":
        return None
    if isinstance(exc, _NON_RECOVERABLE_PROGRAMMING_EXC_TYPES):
        return None
    msg_lower = _safe_untruncated_lower_msg(exc)
    if msg_lower is None:
        return None
    if _has_any_non_recoverable_cuda_error(msg_lower):
        return None
    if any(m in msg_lower for m in _NON_RECOVERABLE_RUNTIME_BUG_MARKERS):
        return None
    return cls_name, msg_lower


def _oom_exc_types_tuple() -> tuple[type[BaseException], ...]:
    oom_types: list[type[BaseException]] = [MemoryError]
    for obj in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
    ):
        if isinstance(obj, type) and issubclass(obj, BaseException):
            oom_types.append(obj)
    return tuple(oom_types)


def _is_single_node_recoverable_prelaunch_error(exc: BaseException) -> bool:
    """Fatal-first, untruncated allowlist check for a single exception node."""
    pre = _node_passes_fatal_prefilter(exc)
    if pre is None:
        return False
    cls_name, msg_lower = pre
    if isinstance(exc, _oom_exc_types_tuple()):
        return True
    if cls_name in _STRICT_PRELAUNCH_COMPILE_EXC_NAMES:
        return True
    if isinstance(exc, (RuntimeError, OSError)):
        return any(tok in msg_lower for tok in _RECOVERABLE_PRELAUNCH_MSG_TOKENS)
    return False


def _is_single_node_recoverable_oom_error(exc: BaseException) -> bool:
    """Fatal-first, untruncated allowlist check strictly for allocation OOM nodes."""
    pre = _node_passes_fatal_prefilter(exc)
    if pre is None:
        return False
    _, msg_lower = pre
    if isinstance(exc, _oom_exc_types_tuple()):
        return True
    if isinstance(exc, RuntimeError):
        return any(tok in msg_lower for tok in _RECOVERABLE_OOM_MSG_TOKENS)
    return False


def _is_single_node_recoverable_launch_compile_error(exc: BaseException) -> bool:
    """Fatal-first allowlist strictly for runtime pre-launch compile/resource faults.

    NEVER accepts typed ``OutOfMemoryError`` / ``MemoryError`` or OOM messages
    so post-allocation launcher OOMs always retract ``#70`` and re-raise
    instead of falling through to stock or triggering chunk retries.
    """
    pre = _node_passes_fatal_prefilter(exc)
    if pre is None:
        return False
    cls_name, msg_lower = pre
    if isinstance(exc, _oom_exc_types_tuple()):
        return False
    if any(tok in msg_lower for tok in _RECOVERABLE_OOM_MSG_TOKENS):
        return False
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return True
    if cls_name in _STRICT_LAUNCH_COMPILE_EXC_NAMES:
        return True
    if isinstance(exc, (RuntimeError, OSError)):
        return any(tok in msg_lower for tok in _RECOVERABLE_LAUNCH_COMPILE_MSG_TOKENS)
    return False


def _iter_exception_chain(
    root: BaseException, *, max_nodes: int = _W22_MAX_EXC_CHAIN_DEPTH
) -> Optional[list[BaseException]]:
    """Cycle-safe bounded BFS over ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions`` (returns ``None`` -> fail-closed fatal)."""
    try:
        queue: list[BaseException] = [root]
        seen: set[int] = set()
        nodes: list[BaseException] = []
        while queue:
            cur = queue.pop(0)
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            nodes.append(cur)
            if len(nodes) > max_nodes:
                return None
            for link_attr in ("__cause__", "__context__"):
                nxt = getattr(cur, link_attr, None)
                if isinstance(nxt, BaseException) and id(nxt) not in seen:
                    queue.append(nxt)
            sub_excs = getattr(cur, "exceptions", None)
            if isinstance(sub_excs, (tuple, list)):
                for sub in sub_excs:
                    if isinstance(sub, BaseException) and id(sub) not in seen:
                        queue.append(sub)
        return nodes
    except BaseException:
        return None


def _is_recoverable_blockmax_prelaunch_error(exc: BaseException) -> bool:
    """Cycle-safe, fatal-first BFS classifier across full untruncated exception chains.

    Traverses ``exc``, ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions`` up to ``_W22_MAX_EXC_CHAIN_DEPTH`` (16)
    unique nodes. Fails closed if ANY node is non-recoverable, fatal,
    unreadable, exceeds 64 KiB, or if the chain exceeds 16 nodes.
    """
    try:
        nodes = _iter_exception_chain(exc)
        if not nodes:
            return False
        return all(_is_single_node_recoverable_prelaunch_error(n) for n in nodes)
    except BaseException:
        return False


def _is_recoverable_blockmax_oom_error(exc: BaseException) -> bool:
    """Cycle-safe, fatal-first BFS classifier strictly for recoverable allocation OOM."""
    try:
        nodes = _iter_exception_chain(exc)
        if not nodes:
            return False
        return all(_is_single_node_recoverable_oom_error(n) for n in nodes)
    except BaseException:
        return False


def _is_recoverable_blockmax_launch_compile_error(exc: BaseException) -> bool:
    """Cycle-safe, fatal-first BFS classifier strictly for runtime compile/resource fallback.

    Rejects ALL OOM errors (typed or message-based) so launcher OOMs never
    silently fall back to stock scorers or trigger chunk shrinking.
    """
    try:
        nodes = _iter_exception_chain(exc)
        if not nodes:
            return False
        return all(_is_single_node_recoverable_launch_compile_error(n) for n in nodes)
    except BaseException:
        return False


def _safe_parallel_attr(parallel: Any, name: str) -> Any:
    if parallel is None:
        return _UNSET
    try:
        return getattr(parallel, name)
    except (AttributeError, RuntimeError, ValueError):
        return _UNSET


def _model_is_encoder_only(model: Any) -> bool:
    if model is None:
        return False
    if bool(getattr(model, "encoder_only", False)):
        return True
    cfg = getattr(model, "config", None)
    if cfg is not None and bool(getattr(cfg, "encoder_only", False)):
        return True
    return False


def _w22_live_is_prefill_mode() -> bool:
    """Check BOTH static role and readable live disagg mode (fail-closed)."""
    if str(dsv41_sm90_role() or "") != "prefill":
        return False
    try:
        disagg = get_disagg()
    except RuntimeError:
        return False
    if disagg is None or bool(getattr(disagg, "encoder_only", False)):
        return False
    return str(getattr(disagg, "disaggregation_mode", "")) == "prefill"


def _resolve_live_role(model: Any) -> str:
    """Require BOTH static role=='prefill' AND readable live disagg=='prefill'.

    Fails closed (never returns ``'prefill'``) if ``get_disagg()`` raises
    ``RuntimeError``, returns ``None``, or if static ``dsv41_sm90_role()`` is
    empty or disagrees with live ``disaggregation_mode``.
    """
    if _model_is_encoder_only(model):
        return "encoder"
    sm90_role = str(dsv41_sm90_role() or "")
    try:
        disagg = get_disagg()
    except RuntimeError:
        return "uninitialized"
    if disagg is None:
        return "uninitialized"
    if bool(getattr(disagg, "encoder_only", False)):
        return "encoder"
    mode = str(getattr(disagg, "disaggregation_mode", ""))
    live_role = mode if mode in ("prefill", "decode") else "mix"
    if sm90_role == "prefill" and live_role == "prefill":
        return "prefill"
    if live_role != "prefill":
        return live_role
    return sm90_role if sm90_role else "unknown"


def _query_is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    """Strict per-device raw unstripped ``"NVIDIA H200"`` 132-SM SM90 CUDA query."""
    if device is None:
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if not torch.cuda.is_available():
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    dev_idx = _device_index_of(device)
    props = torch.cuda.get_device_properties(dev_idx)
    major = int(getattr(props, "major", 0))
    minor = int(getattr(props, "minor", 0))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    raw_name = getattr(props, "name", "")
    name = raw_name if isinstance(raw_name, str) else ""
    return (
        major == 9
        and minor == 0
        and sm_count == W22_BM_SM_COUNT
        and name == W22_BM_EXACT_DEVICE_NAME
    )


def is_verified_h200_sm90_device(device: Optional[torch.device]) -> bool:
    try:
        return _query_is_verified_h200_sm90_device(device)
    except Exception:
        return False


def _resolve_model_cuda_device(model: Any) -> Optional[torch.device]:
    if getattr(torch.version, "hip", None) is not None:
        return None
    if not torch.cuda.is_available():
        return None
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "is_cuda", False):
                return param.device
    return torch.device("cuda", torch.cuda.current_device())


def w22_stock_publish_subchunk_rows(candidate_block_size: int) -> int:
    """Bounded row subchunk size for stock ``select_candidate_block_ids`` on W22 #70 chunks.

    Matches ``sm90._w22_stock_publish_subchunk_rows`` 1:1: ``16`` rows for
    ``bs >= 8`` (non-multiple of 64, e.g. live ``L20 bs=8``), and ``8`` rows
    for ``bs < 8`` or ``bs % 64 == 0`` scorer-fallback chunks (bounding
    unaligned ``F.pad`` to ``<= 16 MiB`` even at 1M context).
    """
    if candidate_block_size < 8 or (
        candidate_block_size >= W22_BM_BLOCK_KEYS
        and (candidate_block_size % W22_BM_BLOCK_KEYS) == 0
    ):
        return W22_BM_STOCK_PUBLISH_SUBCHUNK_ROWS_LT8
    return W22_BM_STOCK_PUBLISH_SUBCHUNK_ROWS_GE8


def _w22_publish_selector_peak_subchunked_bytes(
    lc: int,
    rpc: int,
    *,
    topk_blocks: int,
    candidate_block_size: int,
    include_out_ids: bool = True,
) -> int:
    """Exact worst-case temporary (+ optional per-chunk output) bytes for subchunked stock ``select_candidate_block_ids``."""
    bs = max(int(candidate_block_size), 1)
    n_cand = (lc + bs - 1) // bs
    k_out = min(max(int(topk_blocks), 0), n_cand)
    out_ids_bytes = (4 * rpc * k_out) if include_out_ids else 0
    sub = min(rpc, w22_stock_publish_subchunk_rows(bs))
    padded_lc = n_cand * bs
    pad_bytes = (2 * sub * padded_lc) if (lc % bs) != 0 else 0
    peak_pad_amax = pad_bytes + 2 * sub * n_cand
    peak_masked = 5 * sub * n_cand + 8 * n_cand + 16 * sub
    peak_topk = 2 * sub * n_cand + 16 * sub * k_out + 8 * sub
    return out_ids_bytes + max(peak_pad_amax, peak_masked, peak_topk)


def _w22_publish_selector_peak_bytes(
    lc: int,
    rpc: int,
    *,
    topk_blocks: int,
    candidate_block_size: int,
    include_out_ids: bool = True,
) -> int:
    """Exact worst-case temporary (+ optional per-chunk output) bytes during ``publish_prefill`` candidate selection.

    Models BOTH paths while ``chunk.scores`` (and ``chunk.block_max`` when present) remain live:
      - ``block_size >= 64 and block_size % 64 == 0`` (``select_candidate_block_ids_from_block_max``):
        clone/pad/amax over ``block_max`` (with ``del bm`` immediately after ``amax``) +
        O(rows) ``scatter_`` + ``topk`` (16B/elem includes ``to(int32)`` chunk output).
      - ``block_size % 64 != 0`` (e.g. live ``L20`` ``block_size == 8``): row-subchunked
        stock ``select_candidate_block_ids`` on ``sub = min(rpc, subchunk_rows)`` rows,
        writing directly into preallocated batch ``blocks`` (when ``include_out_ids=False``).
    """
    bs = max(int(candidate_block_size), 1)
    n_bmax = (lc + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
    n_cand = (lc + bs - 1) // bs
    k_out = min(max(int(topk_blocks), 0), n_cand)
    out_ids_bytes = (4 * rpc * k_out) if include_out_ids else 0

    if bs >= W22_BM_BLOCK_KEYS and (bs % W22_BM_BLOCK_KEYS) == 0:
        if bs == W22_BM_BLOCK_KEYS:
            # block_max.clone() [rpc, n_bmax] BF16 + O(rows) scatter_ + topk
            # topk peak: scores(2) + values(2) + indices(8) + int32(4) + gt(1) + invert(1)
            sel_peak = 2 * rpc * n_bmax + 16 * rpc * k_out + 64 * rpc
        else:
            ratio = bs // W22_BM_BLOCK_KEYS
            pad_bm = (-n_bmax) % ratio
            pad_b = (2 * rpc * (n_bmax + pad_bm)) if pad_bm else 0
            # candidate_blocks.py frees padded `bm` immediately after `amax` and frees
            # scatter temporaries before `topk`.
            p_pad_amax = pad_b + 2 * rpc * n_cand
            p_scatter = 2 * rpc * n_cand + 64 * rpc
            p_topk = 2 * rpc * n_cand + 16 * rpc * k_out + 64 * rpc
            sel_peak = max(p_pad_amax, p_scatter, p_topk)
        return out_ids_bytes + sel_peak

    return _w22_publish_selector_peak_subchunked_bytes(
        lc,
        rpc,
        topk_blocks=topk_blocks,
        candidate_block_size=bs,
        include_out_ids=include_out_ids,
    )


def prefill_score_chunk_budget_w22_blockmax(
    lc: int,
    *,
    k: int = W22_BM_MAX_TOPK,
    num_heads: int = W22_BM_HEADS,
    publish: bool = False,
    topk_blocks: int = W22_BM_CANDIDATE_TOPK_BLOCKS_DEFAULT,
    candidate_block_size: int = W22_BM_BLOCK_KEYS,
    retained_output_bytes: int = 0,
    align_rows: int = W22_BM_BLOCK_R,
) -> tuple[int, int]:
    """Compute ``(rows_per_chunk, max_score_slab_bytes)`` strictly ``<= 1,024 MiB``.

    Models the exact worst-case live peak across ALL normal AND fallback phases
    plus ``16 MiB`` fixed reserve AND full batch retained ``blocks`` output
    (``retained_output_bytes = 4 * total_pos_rows * publish_max_width`` across
    1, 2, 3, ..., N consecutive chunks, with 0 final-assembly doubling):
      - Phase 1 (scorer): ``blocks`` + BF16 ``scores`` + BF16 ``block_max`` + ``q_fp8`` + ``w_bf16`` + ``lens``.
      - Phase 2 (``publish=True``): ``blocks`` + BOTH normal path (``64x block_max`` or
        in-place subchunked stock) AND scorer fallback (``block_max=None``, in-place
        subchunked stock with ``used_w22_budget=True``).
      - Phase 3 (``write_sm90_prefill_topk``): ``blocks`` + BOTH fused kernel AND stock
        fallback (``selected[rpc, k]`` int32 + ``_zero_offsets`` alongside live ``block_max``;
        per-chunk ``ids`` is copied and deleted before Phase 3).
    """
    elem_bytes = 2
    out_width = ((lc + 15) // 16) * 16
    n_blocks = (lc + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
    bmax_stride = ((n_blocks + 7) // 8) * 8
    score_row_bytes = elem_bytes * out_width
    bmax_row_bytes = elem_bytes * bmax_stride
    scorer_aux_row_bytes = max(num_heads, 0) * (W22_BM_DIM + 2) + 12
    # Live ScoreChunk metadata during Phase 2/3: chunk.rows (8B) + eff_lens (4B) + optional eff_score_lens (8B) + align (4B)
    chunk_meta_row_bytes = 24
    bs = max(int(candidate_block_size), 1)
    n_cand = (lc + bs - 1) // bs
    k_out = min(max(int(topk_blocks), 0), n_cand)
    # Phase 3 stock fallback: selected[rpc, min(k, 2048)] int32 + zero_offsets[rpc] int32
    topk_fallback_row_bytes = 4 * min(max(int(k), 0), W22_BM_MAX_TOPK) + 4
    is_bmax_publish_bs = bs >= W22_BM_BLOCK_KEYS and (bs % W22_BM_BLOCK_KEYS) == 0
    retained_floor = max(int(retained_output_bytes), 0)

    def _non_score_peak(rpc_val: int) -> int:
        bmax_bytes = rpc_val * bmax_row_bytes
        # Preallocated batch `blocks` + batch `compress_lens`/`compress_lens_i64` stay live across every chunk.
        eff_retained = (
            max(retained_floor, 4 * rpc_val * k_out + 12 * rpc_val)
            if publish
            else max(retained_floor, 12 * rpc_val)
        )
        phase1_non_score = (
            eff_retained
            + bmax_bytes
            + rpc_val * scorer_aux_row_bytes
            + W22_BM_FIXED_RESERVE_BYTES
        )
        phase3_fallback_non_score = (
            eff_retained
            + bmax_bytes
            + rpc_val * chunk_meta_row_bytes
            + rpc_val * topk_fallback_row_bytes
            + W22_BM_FIXED_RESERVE_BYTES
        )
        if not publish:
            return max(phase1_non_score, phase3_fallback_non_score)
        phase2_normal_non_score = (
            eff_retained
            + bmax_bytes
            + rpc_val * chunk_meta_row_bytes
            + _w22_publish_selector_peak_bytes(
                lc,
                rpc_val,
                topk_blocks=topk_blocks,
                candidate_block_size=bs,
                include_out_ids=False,
            )
            + W22_BM_FIXED_RESERVE_BYTES
        )
        if is_bmax_publish_bs:
            # Scorer fallback drops block_max (bmax_bytes == 0) and runs in-place subchunked stock selector.
            phase2_fallback_non_score = (
                eff_retained
                + rpc_val * chunk_meta_row_bytes
                + _w22_publish_selector_peak_subchunked_bytes(
                    lc,
                    rpc_val,
                    topk_blocks=topk_blocks,
                    candidate_block_size=bs,
                    include_out_ids=False,
                )
                + W22_BM_FIXED_RESERVE_BYTES
            )
            return max(
                phase1_non_score,
                phase2_normal_non_score,
                phase2_fallback_non_score,
                phase3_fallback_non_score,
            )
        return max(
            phase1_non_score, phase2_normal_non_score, phase3_fallback_non_score
        )

    def _total_peak(rpc_val: int) -> int:
        return rpc_val * score_row_bytes + _non_score_peak(rpc_val)

    if _total_peak(1) > W22_BM_SCORE_BUDGET_BYTES:
        return 0, 0

    lo = 1
    hi = max(
        1,
        (W22_BM_SCORE_BUDGET_BYTES - W22_BM_FIXED_RESERVE_BYTES)
        // max(1, score_row_bytes + bmax_row_bytes),
    )
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _total_peak(mid) <= W22_BM_SCORE_BUDGET_BYTES:
            lo = mid
        else:
            hi = mid - 1
    rpc = lo
    if align_rows > 1 and rpc >= align_rows:
        rpc = (rpc // align_rows) * align_rows
    while rpc > 1 and _total_peak(rpc) > W22_BM_SCORE_BUDGET_BYTES:
        rpc = max(1, rpc - align_rows) if (align_rows > 1 and rpc > align_rows) else rpc - 1

    non_score_peak = _non_score_peak(rpc)
    max_score_slab_bytes = W22_BM_SCORE_BUDGET_BYTES - non_score_peak
    if max_score_slab_bytes < score_row_bytes:
        return 0, 0
    return rpc, max_score_slab_bytes


def _w22_cuda_header_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "jit"
        / "csrc"
        / "deepseek_v4"
        / "w22_blockmax_topk_fused_finalize.cuh"
    )


def _load_w22_blockmax_cuda_ext() -> Any:
    """Race-free ``fcntl.flock``-guarded SM90 C++20 compilation of ``w22_blockmax_topk_fused_finalize.cuh``.

    Returns the compiled module handle WITHOUT publishing ``_CUDA_EXT`` so
    staged prewarm leaves all process globals untouched until Gather #2 commits.
    """
    if _CUDA_EXT is not None:
        return _CUDA_EXT

    cuh_path = _w22_cuda_header_path()
    if not cuh_path.is_file():
        raise FileNotFoundError(f"Missing W22 BlockMax CUDA header: {cuh_path}")

    from torch.utils.cpp_extension import load_inline

    cuh_hash = hashlib.sha256(cuh_path.read_bytes()).hexdigest()[:16]
    torch_ver = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(getattr(torch, "__version__", "pt")))
    cuda_ver = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", str(getattr(torch.version, "cuda", "cu") or "cu")
    )
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base_ext_dir = os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir()
    cache_tag = f"w22_bmax_topk_{cuh_hash}_{torch_ver}_{cuda_ver}_sm90a_u{uid}"
    build_dir = Path(base_ext_dir) / cache_tag

    cuda_src = f'#include "{cuh_path}"\n'
    cpp_src = """
#include <torch/extension.h>
namespace w22_topk {
void launch_w22_pruned_topk_finalize(
    torch::Tensor scores,
    c10::optional<torch::Tensor> block_max,
    torch::Tensor seq_lens,
    torch::Tensor slots,
    c10::optional<torch::Tensor> page_indices,
    c10::optional<torch::Tensor> raw_indices,
    int64_t topk,
    bool mask_scores,
    int64_t fallback_pct,
    c10::optional<torch::Tensor> telemetry);
}
void w22_pruned_topk_finalize_entry(
    torch::Tensor scores,
    c10::optional<torch::Tensor> block_max,
    torch::Tensor seq_lens,
    torch::Tensor slots,
    c10::optional<torch::Tensor> page_indices,
    c10::optional<torch::Tensor> raw_indices,
    int64_t topk,
    bool mask_scores,
    int64_t fallback_pct,
    c10::optional<torch::Tensor> telemetry) {
  w22_topk::launch_w22_pruned_topk_finalize(
      scores, block_max, seq_lens, slots, page_indices, raw_indices,
      topk, mask_scores, fallback_pct, telemetry);
}
"""

    def _compile(target_dir: Path) -> Any:
        target_dir.mkdir(parents=True, exist_ok=True)
        return load_inline(
            name=f"w22_bmax_topk_ext_{cuh_hash[:8]}",
            cpp_sources=[cpp_src],
            cuda_sources=[cuda_src],
            functions=["w22_pruned_topk_finalize_entry"],
            extra_cuda_cflags=[
                "-std=c++20",
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
            ],
            build_directory=str(target_dir),
            verbose=False,
        )

    lock_fd: Optional[int] = None
    fcntl_mod: Any = None
    use_shared_dir = False
    try:
        import fcntl as _fcntl

        fcntl_mod = _fcntl
        build_dir.parent.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir.parent / f"{cache_tag}.lock"
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl_mod.flock(lock_fd, fcntl_mod.LOCK_EX)
        use_shared_dir = True
    except (ImportError, OSError):
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass
            lock_fd = None
        use_shared_dir = False

    if use_shared_dir:
        try:
            # Execute _compile OUTSIDE the lock-fallback handler so build/CUDA
            # errors propagate straight to startup consensus without silent retry.
            return _compile(build_dir)
        finally:
            if lock_fd is not None:
                try:
                    if fcntl_mod is not None:
                        fcntl_mod.flock(lock_fd, fcntl_mod.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass

    # Fallback to per-PID isolated build dir ONLY when lock setup itself failed.
    pid_dir = Path(tempfile.gettempdir()) / f"{cache_tag}_pid{os.getpid()}"
    return _compile(pid_dir)


def _publish_w22_blockmax_hooks(active: bool) -> None:
    """Install or withdraw runtime hooks in ``sm90_prefill.py``."""
    prefill_mod = sys.modules.get(
        "sglang.srt.layers.attention.dsv4.v41_indexer.sm90_prefill"
    )
    if prefill_mod is None and not active:
        return
    if prefill_mod is None:
        from sglang.srt.layers.attention.dsv4.v41_indexer import (
            sm90_prefill as prefill_mod,
        )
    setter = getattr(prefill_mod, "_set_w22_blockmax_hooks", None)
    if callable(setter):
        setter(get_w22_p_blockmax_topk_hooks() if active else None)


def w22_p_blockmax_topk_hooks_installed() -> bool:
    return bool(
        _FROZEN_ENABLED is True
        and _FROZEN_ROLE == "prefill"
        and _AUTHORIZED_DEVICES
        and _WARMED_DEVICES
        and _CUDA_EXT is not None
    )


def get_w22_p_blockmax_topk_hooks() -> W22BlockMaxHooks:
    return W22BlockMaxHooks(
        enabled_for_request=should_use_w22_blockmax_for_request,
        budget=prefill_score_chunk_budget_w22_blockmax,
        score=try_run_w22_p_blockmax_score,
        topk_finalize=try_run_w22_p_blockmax_topk_finalize,
        retract_device=_retract_device_on_runtime_failure,
        is_recoverable_oom=_is_recoverable_blockmax_oom_error,
    )


def reset_w22_p_blockmax_topk_state() -> None:
    """Reset process-wide state and withdraw runtime hooks (for tests / rollback)."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _CUDA_EXT, _LOGGED_ACTIVATION
    _FROZEN_ENABLED = None
    _FROZEN_ROLE = None
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _BACKEND_CAPS_BY_DEV.clear()
    _CUDA_EXT = None
    _LOGGED_ACTIVATION = False
    _publish_w22_blockmax_hooks(False)


def _retract_all_on_runtime_failure() -> None:
    """Unconditionally revoke ALL process-global BlockMax state & hooks on any fault."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _CUDA_EXT, _LOGGED_ACTIVATION
    _AUTHORIZED_DEVICES.clear()
    _WARMED_DEVICES.clear()
    _NUM_SMS_BY_DEV.clear()
    _BACKEND_CAPS_BY_DEV.clear()
    _CUDA_EXT = None
    _FROZEN_ENABLED = False
    _FROZEN_ROLE = None
    _LOGGED_ACTIVATION = False
    _publish_w22_blockmax_hooks(False)


def _retract_device_on_runtime_failure(dev_idx: Optional[int] = None) -> None:
    """Unconditionally revoke all process-global BlockMax state & hooks without CUDA queries."""
    del dev_idx
    _retract_all_on_runtime_failure()


def w22_p_blockmax_topk_enabled(device: Optional[torch.device] = None) -> bool:
    """Fast hot-path readiness predicate (0 env reads, 0 collectives)."""
    if _FROZEN_ENABLED is not True or _FROZEN_ROLE != "prefill" or _CUDA_EXT is None:
        return False
    if not _w22_live_is_prefill_mode():
        return False
    if device is None:
        return bool(_AUTHORIZED_DEVICES and _WARMED_DEVICES)
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        dev_idx = _device_index_of(device)
    except Exception:
        return False
    return dev_idx in _AUTHORIZED_DEVICES and dev_idx in _WARMED_DEVICES


def should_use_w22_blockmax_for_request(
    *,
    compress_ratio: int,
    use_bf16: bool,
    lc: int,
    device: torch.device,
    is_candidate_source: bool = False,
    uses_candidates: bool = False,
    allow_publish: bool = False,
    candidate_block_size: int = 0,
) -> bool:
    """Strict routing predicate: ``compress_ratio in (1, 2)`` + BF16
    (``lc >= 131,072``) on HEAD FullTopK (``L2, L8, L14``) OR
    ``Sm90DenseBlocksBackend.publish_prefill`` (``L20``, ``allow_publish=True``
    with ``candidate_block_size > 0``).

    - ``S4 / S4H (128K)``: ``L2/8/14`` (``c=2, lc ~= 65.6K < 131,072``) stay on
      ``#68 + #69``; ``L20`` (``c=1, lc >= 131,072, bs=8``) activates ``#70``.
    - ``S5 (1M)``: ALL 4 full-TopK layers (``L2, L8, L14`` at ``lc=131K..524K``
      and ``L20`` at ``lc=131K..1M``) activate ``#70``.
    - Candidate consumers (``uses_candidates=True``) are always vetoed.
    """
    if compress_ratio not in (1, 2) or not use_bf16 or lc < BF16_TOPK_MIN_SEQ_LEN:
        return False
    if uses_candidates:
        return False
    if is_candidate_source or allow_publish:
        if not allow_publish or candidate_block_size <= 0:
            return False
    return w22_p_blockmax_topk_enabled(device)


def can_use_w22_blockmax_score(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    block_max: torch.Tensor,
) -> bool:
    """Validate shapes, dtypes, padded backing, anti-aliasing, and alignment for BF16 score+bmax."""
    if _is_torch_compiling():
        return False
    if isinstance(q, FakeTensor) or isinstance(out, FakeTensor) or isinstance(block_max, FakeTensor):
        return False
    if not w22_p_blockmax_topk_enabled(q.device):
        return False
    for t in (q, weights, keys, lens, out, block_max):
        if not t.is_cuda or t.device != q.device:
            return False
    if q.ndim != 3 or weights.ndim != 2 or keys.ndim != 2 or lens.ndim != 1:
        return False
    if out.ndim != 2 or block_max.ndim != 2:
        return False
    rows, heads, dim = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]))
    width = int(keys.shape[0])
    if rows <= 0 or width < BF16_TOPK_MIN_SEQ_LEN or rows * width < W19_MIN_SCORES:
        return False
    if heads != W22_BM_HEADS or dim != W22_BM_DIM:
        return False
    if q.dtype != torch.float8_e4m3fn or keys.dtype != torch.float8_e4m3fn:
        return False
    if weights.dtype != torch.bfloat16 or out.dtype != torch.bfloat16 or block_max.dtype != torch.bfloat16:
        return False
    if lens.dtype not in (torch.int32, torch.int64):
        return False
    if weights.shape != (rows, heads) or int(keys.shape[1]) != dim or int(lens.shape[0]) != rows:
        return False
    if out.shape != (rows, width):
        return False
    n_blocks = (width + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
    if int(block_max.shape[0]) != rows or int(block_max.shape[1]) < n_blocks:
        return False
    if not (q.is_contiguous() and keys.is_contiguous() and weights.is_contiguous() and lens.is_contiguous()):
        return False
    out_stride0 = int(out.stride(0))
    if int(out.stride(1)) != 1 or out_stride0 < width or out_stride0 > W22_BM_INT32_MAX or out_stride0 % 16 != 0:
        return False
    if int(block_max.stride(1)) != 1 or int(block_max.stride(0)) < n_blocks or int(block_max.stride(0)) % 8 != 0:
        return False
    if ((rows + 31) // 32) * ((out_stride0 + 127) // 128) >= (1 << 31):
        return False
    if (
        int(q.data_ptr()) % 16 != 0
        or int(keys.data_ptr()) % 16 != 0
        or int(out.data_ptr()) % 16 != 0
        or int(block_max.data_ptr()) % 16 != 0
    ):
        return False
    if not _has_padded_output_backing(out) or not _has_padded_output_backing(block_max):
        return False
    # Anti-aliasing: out and block_max must not overlap each other or any input.
    out_span = _padded_output_byte_span(out)
    bm_span = _padded_output_byte_span(block_max)
    if _spans_overlap(out_span, bm_span):
        return False
    for inp in (q, weights, keys, lens):
        in_span = _storage_byte_span(inp)
        if _spans_overlap(out_span, in_span) or _spans_overlap(bm_span, in_span):
            return False
    return True


def _select_bmax_scorer_backend(dev_idx: int, rows: int, width: int, out: torch.Tensor) -> Optional[str]:
    """Select ``n128`` (preferred on long BF16 when warmed & TMA-aligned) or ``n64``."""
    has_n128, has_n64 = _BACKEND_CAPS_BY_DEV.get(dev_idx, (False, False))
    n128_ok = (
        has_n128
        and should_route_w22_headpack_n128(rows, width, out.dtype)
        and width <= W22_BM_INT32_MAX
        and int(out.stride(0)) <= W22_BM_INT32_MAX
    )
    if n128_ok:
        return "n128"
    if has_n64:
        return "n64"
    if has_n128 and width <= W22_BM_INT32_MAX and int(out.stride(0)) <= W22_BM_INT32_MAX:
        return "n128"
    return None


def try_run_w22_p_blockmax_score(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    block_max: torch.Tensor,
    *,
    prefix_buf_fn: Optional[Callable[[torch.device, int, int], torch.Tensor]] = None,
    _log_activation: bool = True,
) -> bool:
    """Unified guard + launch for BF16 score + ``block_max`` emission.

    Both guard validation and kernel launch execute inside ONE ``try/except``
    so guard exceptions, capture failures, sticky CUDA faults, and programming
    bugs retract ``#70`` hooks and re-raise immediately without retry.
    Ordinary guard ``False`` returns ``False`` without retracting hooks.
    Allowlisted recoverable eager pre-launch failure outside capture retracts
    ``#70`` hooks and returns ``False`` so caller falls back to ``#68/#67/#64``.
    """
    global _LOGGED_ACTIVATION
    dev_idx: Optional[int] = None
    capturing = False
    try:
        if not can_use_w22_blockmax_score(q, weights, keys, lens, out, block_max):
            return False
        dev_idx = _device_index_of(q.device)
        backend = _select_bmax_scorer_backend(dev_idx, int(q.shape[0]), int(keys.shape[0]), out)
        if backend is None:
            return False
        with _scoped_cuda_device(dev_idx):
            capturing = bool(torch.cuda.is_current_stream_capturing())
            if capturing and dev_idx not in _WARMED_DEVICES:
                raise RuntimeError(
                    f"W22 BlockMax score called during CUDA graph capture on un-warmed dev {dev_idx}"
                )
            from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_blockmax_gluon import (
                launch_w22_headpack_n64_bmax,
                launch_w22_headpack_n128_bmax,
            )

            rows = int(q.shape[0])
            n_row_blocks = (rows + W22_BM_BLOCK_R - 1) // W22_BM_BLOCK_R
            num_sms = _NUM_SMS_BY_DEV.get(dev_idx)
            if num_sms is None:
                num_sms = int(
                    torch.cuda.get_device_properties(dev_idx).multi_processor_count
                )
                _NUM_SMS_BY_DEV[dev_idx] = num_sms
            acquire_fn = prefix_buf_fn if callable(prefix_buf_fn) else _acquire_prefix_buf
            prefix = acquire_fn(q.device, dev_idx, n_row_blocks)
            lens_i64 = lens if lens.dtype == torch.int64 else lens.to(torch.int64).contiguous()
            if backend == "n128":
                launch_w22_headpack_n128_bmax(
                    q, weights, keys, lens_i64, out, block_max, prefix, num_sms=num_sms
                )
            else:
                launch_w22_headpack_n64_bmax(
                    q, weights, keys, lens_i64, out, block_max, prefix, num_sms=num_sms
                )
        if _log_activation and not _LOGGED_ACTIVATION:
            _LOGGED_ACTIVATION = True
            logger.info(
                "[W22-P-BLOCKMAX-TOPK] First active launch on dev=%d "
                "(rows=%d, width=%d, backend=%s, fallback_pct=%d).",
                dev_idx,
                int(q.shape[0]),
                int(keys.shape[0]),
                backend,
                W22_BM_DEFAULT_FALLBACK_PCT,
            )
        return True
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        _retract_device_on_runtime_failure(dev_idx)
        if capturing or not _is_recoverable_blockmax_launch_compile_error(exc):
            logger.error(
                "[W22-P-BLOCKMAX-TOPK] Non-recoverable %s fault in score+bmax on "
                "dev=%r (%s); retracted hooks/state and aborting without fallback.",
                "capture" if capturing else "CUDA/internal",
                dev_idx,
                _safe_format_exc(exc),
            )
            raise
        logger.warning(
            "[W22-P-BLOCKMAX-TOPK] Allowlisted recoverable eager pre-launch "
            "compile/resource failure in score+bmax on dev=%r (%s); retracted "
            "hooks and falling back to #68/#67/#64.",
            dev_idx,
            _safe_format_exc(exc),
        )
        return False


def can_use_w22_blockmax_topk_finalize(
    *,
    scores: torch.Tensor,
    block_max: Optional[torch.Tensor],
    lens: torch.Tensor,
    slots: torch.Tensor,
    page_indices: Optional[torch.Tensor],
    raw_indices: Optional[torch.Tensor],
    topk: int,
) -> bool:
    """Validate shapes, dtypes, alignment, and device for fused pruned TopK+Finalize."""
    if _is_torch_compiling() or block_max is None or _CUDA_EXT is None:
        return False
    if isinstance(scores, FakeTensor) or isinstance(block_max, FakeTensor):
        return False
    if not w22_p_blockmax_topk_enabled(scores.device):
        return False
    if scores.ndim != 2 or scores.dtype != torch.bfloat16 or int(scores.stride(1)) != 1:
        return False
    if block_max.ndim != 2 or block_max.dtype != torch.bfloat16 or int(block_max.stride(1)) != 1:
        return False
    rows, width = int(scores.shape[0]), int(scores.shape[1])
    if rows < 0 or width <= 0 or topk <= 0 or topk > W22_BM_MAX_TOPK:
        return False
    n_blocks = (width + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
    if int(block_max.shape[0]) != rows or int(block_max.shape[1]) < n_blocks:
        return False
    min_sc_stride = ((width + 7) // 8) * 8
    if int(scores.stride(0)) < min_sc_stride or int(scores.stride(0)) % 8 != 0:
        return False
    if rows > 0 and int(scores.data_ptr()) % 16 != 0:
        return False
    if lens.ndim != 1 or int(lens.shape[0]) != rows or lens.dtype != torch.int32:
        return False
    if slots.ndim != 1 or int(slots.stride(0)) != 1 or int(slots.numel()) <= 0 or slots.dtype != torch.int64:
        return False
    dev = scores.device
    for t in (block_max, lens, slots, page_indices, raw_indices):
        if t is not None and (not t.is_cuda or t.device != dev):
            return False
    for out_t in (page_indices, raw_indices):
        if out_t is not None:
            if out_t.ndim != 2 or out_t.dtype != torch.int32 or int(out_t.stride(1)) != 1:
                return False
            if int(out_t.shape[0]) != rows or int(out_t.shape[1]) < topk:
                return False
    return True


def try_run_w22_p_blockmax_topk_finalize(
    *,
    scores: torch.Tensor,
    block_max: Optional[torch.Tensor],
    lens: torch.Tensor,
    slots: torch.Tensor,
    page_indices: Optional[torch.Tensor],
    raw_indices: Optional[torch.Tensor],
    topk: int,
    mask_scores: bool,
) -> bool:
    """Unified guard + launch for fused BlockMax-pruned Top-2048 + Finalize.

    Both guard validation and CUDA launch run inside ONE ``try/except``.
    Ordinary guard ``False`` returns ``False`` without retracting hooks.
    Capture failures, sticky CUDA faults, and programming/guard exceptions
    retract ``#70`` hooks and re-raise immediately with zero retries.
    Allowlisted recoverable eager pre-launch failure outside capture retracts
    ``#70`` hooks and returns ``False`` so caller falls back cleanly to
    ``topk_transform_ragged_v2`` (including ``#69 bf16_13``) + ``finalize_prefill_topk``.
    """
    dev_idx: Optional[int] = None
    capturing = False
    try:
        if not can_use_w22_blockmax_topk_finalize(
            scores=scores,
            block_max=block_max,
            lens=lens,
            slots=slots,
            page_indices=page_indices,
            raw_indices=raw_indices,
            topk=topk,
        ):
            return False
        if int(scores.shape[0]) == 0:
            return True
        dev_idx = _device_index_of(scores.device)
        with _scoped_cuda_device(dev_idx):
            capturing = bool(torch.cuda.is_current_stream_capturing())
            if capturing and dev_idx not in _WARMED_DEVICES:
                raise RuntimeError(
                    f"W22 BlockMax topk+finalize called during capture on un-warmed dev {dev_idx}"
                )
            ext = _CUDA_EXT
            if ext is None:
                return False
            ext.w22_pruned_topk_finalize_entry(
                scores,
                block_max,
                lens,
                slots,
                page_indices,
                raw_indices,
                int(topk),
                bool(mask_scores),
                int(W22_BM_DEFAULT_FALLBACK_PCT),
                None,
            )
        return True
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        _retract_device_on_runtime_failure(dev_idx)
        if capturing or not _is_recoverable_blockmax_launch_compile_error(exc):
            logger.error(
                "[W22-P-BLOCKMAX-TOPK] Non-recoverable %s fault in fused topk+finalize on "
                "dev=%r (%s); retracted hooks/state and aborting without fallback.",
                "capture" if capturing else "CUDA/internal",
                dev_idx,
                _safe_format_exc(exc),
            )
            raise
        logger.warning(
            "[W22-P-BLOCKMAX-TOPK] Allowlisted recoverable eager pre-launch "
            "compile/resource failure in fused topk+finalize on dev=%r (%s); "
            "retracted hooks and falling back to stock TopK + Finalize.",
            dev_idx,
            _safe_format_exc(exc),
        )
        return False


def _prewarm_w22_gluon_stage1(
    device: torch.device,
    *,
    dev_idx: int,
    num_sms: int,
    has_n128: bool,
    has_n64: bool,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> None:
    """Stage 1 in its own stack frame so ALL views & backings die before Stage 2 allocates."""
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_blockmax_gluon import (
        launch_w22_headpack_n64_bmax,
        launch_w22_headpack_n128_bmax,
    )

    q_buf = None
    keys_buf = None
    weights_buf = None
    lengths_buf = None
    prefix = None
    storage_bf16 = None
    bmax_bf16 = None
    q_v = w_v = k_v = out_v = bm_v = l_v = None
    kept_views: list[torch.Tensor] = []
    primary_exc: Optional[BaseException] = None
    gpu_work_may_be_pending = False
    try:
        try:
            max_rows = 64
            max_width = 513 if has_n64 else 257
            max_out_w = 528 if has_n64 else 272
            max_bmax_w = 16 if has_n64 else 8
            gpu_work_may_be_pending = True
            q_buf = torch.zeros(
                (max_rows, W22_BM_HEADS, W22_BM_DIM),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            keys_buf = torch.zeros(
                (max_width, W22_BM_DIM), device=device, dtype=torch.float8_e4m3fn
            )
            weights_buf = torch.ones(
                (max_rows, W22_BM_HEADS), device=device, dtype=torch.bfloat16
            )
            lengths_buf = torch.full(
                (max_rows + 1,), max_width, device=device, dtype=torch.int64
            )
            max_row_blocks = (max_rows + W22_BM_BLOCK_R - 1) // W22_BM_BLOCK_R
            prefix = torch.empty(
                (max_row_blocks + 1,), dtype=torch.int32, device=device
            )
            storage_bf16 = torch.empty(
                (max_rows * max_out_w,), device=device, dtype=torch.bfloat16
            )
            bmax_bf16 = torch.empty(
                (max_rows * max_bmax_w,), device=device, dtype=torch.bfloat16
            )

            for rows, offsets in W22_BM_PREWARM_ROW_SPECS:
                q_v = q_buf[:rows]
                w_v = weights_buf[:rows]
                kept_views.extend((q_v, w_v))
                if has_n128:
                    for width, out_w in W22_BM_N128_PREWARM_WIDTHS:
                        k_v = keys_buf[:width]
                        n_blk = (width + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
                        bm_w = ((n_blk + 7) // 8) * 8
                        out_v = storage_bf16[: rows * out_w].view(rows, out_w)[:, :width]
                        bm_v = bmax_bf16[: rows * bm_w].view(rows, bm_w)[:, :n_blk]
                        kept_views.extend((k_v, out_v, bm_v))
                        for offset in offsets:
                            l_v = lengths_buf[offset : offset + rows]
                            kept_views.append(l_v)
                            launch_w22_headpack_n128_bmax(
                                q_v, w_v, k_v, l_v, out_v, bm_v, prefix, num_sms=num_sms
                            )
                if has_n64:
                    for width, out_w in W22_BM_N64_PREWARM_WIDTHS:
                        k_v = keys_buf[:width]
                        n_blk = (width + W22_BM_BLOCK_KEYS - 1) // W22_BM_BLOCK_KEYS
                        bm_w = ((n_blk + 7) // 8) * 8
                        out_v = storage_bf16[: rows * out_w].view(rows, out_w)[:, :width]
                        bm_v = bmax_bf16[: rows * bm_w].view(rows, bm_w)[:, :n_blk]
                        kept_views.extend((k_v, out_v, bm_v))
                        for offset in offsets:
                            l_v = lengths_buf[offset : offset + rows]
                            kept_views.append(l_v)
                            launch_w22_headpack_n64_bmax(
                                q_v, w_v, k_v, l_v, out_v, bm_v, prefix, num_sms=num_sms
                            )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if gpu_work_may_be_pending:
                try:
                    torch.cuda.synchronize(device)
                except BaseException as sync_exc:
                    if _sync_errors_out is not None:
                        _sync_errors_out.append(sync_exc)
                    if primary_exc is None:
                        raise
                    _safe_add_note(
                        primary_exc,
                        f"W22 BlockMax Gluon cleanup synchronize(cuda:{dev_idx}) also failed",
                        sync_exc,
                    )
    finally:
        kept_views.clear()
        del (
            kept_views,
            l_v,
            bm_v,
            out_v,
            k_v,
            w_v,
            q_v,
            bmax_bf16,
            storage_bf16,
            prefix,
            lengths_buf,
            weights_buf,
            keys_buf,
            q_buf,
        )


def _prewarm_w22_cuda_stage2(
    device: torch.device,
    *,
    dev_idx: int,
    ext: Any,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> None:
    """Stage 2 in its own stack frame (82,184 B; triggers cudaFuncSetAttribute eagerly)."""
    tk_scores = None
    tk_bmax = None
    tk_lens = None
    tk_slots = None
    tk_pg = None
    tk_rw = None
    primary_exc: Optional[BaseException] = None
    gpu_work_may_be_pending = False
    try:
        try:
            gpu_work_may_be_pending = True
            tk_scores = torch.zeros((2, 4096), device=device, dtype=torch.bfloat16)
            tk_bmax = torch.zeros((2, 64), device=device, dtype=torch.bfloat16)
            tk_lens = torch.tensor([256, 4096], device=device, dtype=torch.int32)
            tk_slots = torch.arange(4096, device=device, dtype=torch.int64)
            tk_pg = torch.empty((2, W22_BM_MAX_TOPK), device=device, dtype=torch.int32)
            tk_rw = torch.empty((2, W22_BM_MAX_TOPK), device=device, dtype=torch.int32)
            for mask_s in (False, True):
                ext.w22_pruned_topk_finalize_entry(
                    tk_scores,
                    tk_bmax,
                    tk_lens,
                    tk_slots,
                    tk_pg,
                    tk_rw,
                    W22_BM_MAX_TOPK,
                    mask_s,
                    W22_BM_DEFAULT_FALLBACK_PCT,
                    None,
                )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if gpu_work_may_be_pending:
                try:
                    torch.cuda.synchronize(device)
                except BaseException as sync_exc:
                    if _sync_errors_out is not None:
                        _sync_errors_out.append(sync_exc)
                    if primary_exc is None:
                        raise
                    _safe_add_note(
                        primary_exc,
                        f"W22 BlockMax CUDA cleanup synchronize(cuda:{dev_idx}) also failed",
                        sync_exc,
                    )
    finally:
        del tk_rw, tk_pg, tk_slots, tk_lens, tk_bmax, tk_scores


@torch.no_grad()
def _prewarm_w22_p_blockmax_topk_staged(
    device: torch.device,
    *,
    has_n128: bool,
    has_n64: bool,
    _sync_errors_out: Optional[list[BaseException]] = None,
) -> Optional[tuple[int, Any]]:
    """Compile C++20 ext + run frame-scoped sequential Gluon & CUDA sync-before-free prewarm."""
    if _is_torch_compiling():
        raise RuntimeError(
            "_prewarm_w22_p_blockmax_topk_staged must be called outside torch.compile"
        )
    if not _query_is_verified_h200_sm90_device(device):
        return None
    if not (has_n128 or has_n64):
        return None
    dev_idx = _device_index_of(device)

    with _scoped_cuda_device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "_prewarm_w22_p_blockmax_topk_staged must be called outside CUDA graph capture"
            )

        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        ext = _load_w22_blockmax_cuda_ext()

        # Stage 1 runs in its own frame so 0 Stage-1 bytes remain alive when Stage 2 starts.
        _prewarm_w22_gluon_stage1(
            device,
            dev_idx=dev_idx,
            num_sms=num_sms,
            has_n128=has_n128,
            has_n64=has_n64,
            _sync_errors_out=_sync_errors_out,
        )
        # Stage 2 runs in its own frame (82,184 B transient -> 0 B persistent).
        _prewarm_w22_cuda_stage2(
            device,
            dev_idx=dev_idx,
            ext=ext,
            _sync_errors_out=_sync_errors_out,
        )

    return num_sms, ext


def _configured_multi_rank_world(model: Any) -> int:
    try:
        parallel = get_parallel()
    except RuntimeError:
        parallel = None
    if parallel is not None:
        for attr in ("tp_size", "world_size"):
            val = _safe_parallel_attr(parallel, attr)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
        pg = _safe_parallel_attr(parallel, "tp_group")
        if pg is not _UNSET and pg is not None:
            w = getattr(pg, "world_size", None)
            if isinstance(w, int) and not isinstance(w, bool) and w > 1:
                return w
    if model is not None:
        objs = [model]
        for sub_attr in ("config", "model_config", "server_args"):
            try:
                sub_obj = getattr(model, sub_attr, None)
            except Exception:
                sub_obj = None
            if sub_obj is not None:
                objs.append(sub_obj)
        for obj in objs:
            for attr in ("tp_size", "tensor_parallel_size", "world_size"):
                try:
                    val = getattr(obj, attr, None)
                except Exception:
                    val = None
                if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                    return val
    for env_key in ("WORLD_SIZE", "SGLANG_TP_SIZE"):
        raw = os.environ.get(env_key)
        if raw is not None:
            try:
                val = int(raw.strip())
                if val > 1:
                    return val
            except ValueError:
                pass
    return 1


def _resolve_tp_group(
    model: Any, _tp_group: Any, *, raw_env: Optional[str]
) -> tuple[Any, int, int, bool]:
    """Resolve TP CPU communication group BEFORE any local discovery probes."""
    if _tp_group is not None:
        tp_rank = int(getattr(_tp_group, "rank_in_group", 0))
        expected_world = int(getattr(_tp_group, "world_size", 1))
        return _tp_group, tp_rank, expected_world, False

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist_world = (
            int(dist.get_world_size()) if hasattr(dist, "get_world_size") else 1
        )
        try:
            parallel = get_parallel()
        except RuntimeError as exc:
            if dist_world > 1:
                raise RuntimeError(
                    "W22 P BlockMax TopK startup consensus requires initialized "
                    f"parallel tp_group when distributed world_size={dist_world} > 1"
                ) from exc
            parallel = None

        if parallel is None:
            return None, 0, 1, False

        rank_val = _safe_parallel_attr(parallel, "tp_rank")
        tp_rank = (
            int(rank_val)
            if isinstance(rank_val, int) and not isinstance(rank_val, bool)
            else 0
        )
        tp_size_val = _safe_parallel_attr(parallel, "tp_size")
        tp_size_int = (
            int(tp_size_val)
            if isinstance(tp_size_val, int) and not isinstance(tp_size_val, bool)
            else None
        )
        cand_group = _safe_parallel_attr(parallel, "tp_group")

        if cand_group is _UNSET or cand_group is None:
            if (tp_size_int is not None and tp_size_int > 1) or dist_world > 1:
                raise RuntimeError(
                    "W22 P BlockMax TopK startup consensus cannot skip "
                    f"tp_group (tp_size={tp_size_int!r}, dist_world={dist_world})"
                )
            return None, tp_rank, 1, False

        cand_world = int(getattr(cand_group, "world_size", 1))
        if tp_size_int is not None and cand_world != tp_size_int:
            raise RuntimeError(
                f"W22 P BlockMax TopK tp_group world_size={cand_world} "
                f"does not match parallel.tp_size={tp_size_int}"
            )
        if cand_world > 1:
            return cand_group, tp_rank, cand_world, False
        if dist_world > 1 and (tp_size_int is None or tp_size_int > 1):
            raise RuntimeError(
                "W22 P BlockMax TopK startup consensus got single-rank "
                f"tp_group under distributed world_size={dist_world}"
            )
        return None, tp_rank, 1, False

    configured_world = _configured_multi_rank_world(model)
    if configured_world > 1:
        if raw_env is None:
            return None, 0, 1, True
        raise RuntimeError(
            "W22 P BlockMax TopK startup consensus cannot freeze as singleton "
            f"before torch.distributed is initialized (configured world_size={configured_world})"
        )
    return None, 0, 1, False


def _probe_local_eligibility(
    model: Any,
) -> tuple[str, bool, bool, bool, bool, bool, bool, Optional[torch.device], Optional[str]]:
    """Exception-safe local discovery packaged into Phase-1 Gather #1."""
    try:
        local_role = _resolve_live_role(model)
        local_dev = _resolve_model_cuda_device(model)
        local_hw_ok = _query_is_verified_h200_sm90_device(local_dev)
        local_idx_on = bool(dsv41_sm90_on("indexer"))
        local_bf16_on = parse_bf16_topk_mode(os.environ.get(_BF16_TOPK_MODE_ENV)) != "off"
        local_k128_ready = bool(
            local_dev is not None and w19_p_indexer_k128_enabled(local_dev)
        )
        local_n128_ready = bool(
            local_dev is not None and w22_p_indexer_headpack_n128_enabled(local_dev)
        )
        local_n64_ready = bool(
            local_dev is not None and w20_p_indexer_headpack_n64_enabled(local_dev)
        )
        return (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_bf16_on,
            local_k128_ready,
            local_n128_ready,
            local_n64_ready,
            local_dev,
            None,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("", False, False, False, False, False, False, None, _safe_format_exc(exc))


def coordinate_and_precompile_w22_p_blockmax_topk(
    model: Any,
    *,
    _tp_group: Any = None,
) -> bool:
    """Two-phase startup fail-closed TP CPU-group consensus & staged prewarm."""
    global _FROZEN_ENABLED, _FROZEN_ROLE, _CUDA_EXT

    if _FROZEN_ENABLED is not None:
        return _FROZEN_ENABLED

    local_raw = os.environ.get(H200_P_BLOCKMAX_TOPK_ENV)
    try:
        tp_group, tp_rank, expected_world, early_predist_off = _resolve_tp_group(
            model, _tp_group, raw_env=local_raw
        )
    except Exception:
        reset_w22_p_blockmax_topk_state()
        raise

    if early_predist_off:
        return False

    if tp_group is None and local_raw is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_blockmax_hooks(False)
        return False

    # Skip local hardware/role/subsystem discovery probes whenever the local
    # switch is OFF (or unparseable) while still participating in Gather #1 so
    # multi-rank flag consensus remains symmetric and deadlock-free.
    try:
        local_flag_hint: Optional[bool] = parse_w22_p_blockmax_topk_env(
            H200_P_BLOCKMAX_TOPK_ENV, local_raw
        )
    except ValueError:
        local_flag_hint = None

    if local_flag_hint is True:
        (
            local_role,
            local_hw_ok,
            local_idx_on,
            local_bf16_on,
            local_k128_ready,
            local_n128_ready,
            local_n64_ready,
            local_dev,
            local_disc_err,
        ) = _probe_local_eligibility(model)
    else:
        local_role = ""
        local_hw_ok = False
        local_idx_on = False
        local_bf16_on = False
        local_k128_ready = False
        local_n128_ready = False
        local_n64_ready = False
        local_dev = None
        local_disc_err = None
    local_payload = (
        local_raw,
        local_role,
        local_hw_ok,
        local_idx_on,
        local_bf16_on,
        local_k128_ready,
        local_n128_ready,
        local_n64_ready,
        local_disc_err,
    )

    gathered = (
        tp_group.all_gather_object(local_payload)
        if tp_group is not None
        else [local_payload]
    )
    if len(gathered) != expected_world:
        reset_w22_p_blockmax_topk_state()
        raise RuntimeError(
            f"W22 P BlockMax TopK consensus gathered {len(gathered)} payloads, "
            f"expected all {expected_world} TP ranks"
        )

    parsed_flags: list[bool] = []
    roles: list[str] = []
    hw_flags: list[bool] = []
    idx_flags: list[bool] = []
    bf16_flags: list[bool] = []
    k128_flags: list[bool] = []
    n128_flags: list[bool] = []
    n64_flags: list[bool] = []
    disc_errs: list[tuple[int, str]] = []
    try:
        for r, item in enumerate(gathered):
            (
                raw_val,
                role_val,
                hw_val,
                idx_val,
                bf16_val,
                k128_val,
                n128_val,
                n64_val,
                derr_val,
            ) = item
            parsed_flags.append(
                parse_w22_p_blockmax_topk_env(
                    f"{H200_P_BLOCKMAX_TOPK_ENV}[rank={r}]", raw_val
                )
            )
            roles.append(str(role_val))
            hw_flags.append(bool(hw_val))
            idx_flags.append(bool(idx_val))
            bf16_flags.append(bool(bf16_val))
            k128_flags.append(bool(k128_val))
            n128_flags.append(bool(n128_val))
            n64_flags.append(bool(n64_val))
            if derr_val is not None:
                disc_errs.append((r, str(derr_val)))
    except ValueError:
        reset_w22_p_blockmax_topk_state()
        raise

    if len(set(parsed_flags)) != 1:
        reset_w22_p_blockmax_topk_state()
        raise ValueError(
            f"Cross-rank mismatch in {H200_P_BLOCKMAX_TOPK_ENV}: {parsed_flags!r}"
        )

    if not parsed_flags[0]:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = None
        _FROZEN_ENABLED = False
        _publish_w22_blockmax_hooks(False)
        return False

    if disc_errs:
        reset_w22_p_blockmax_topk_state()
        summary = ", ".join(f"rank={r}: {msg}" for r, msg in disc_errs)
        raise RuntimeError(
            f"W22 P BlockMax TopK local discovery failed with "
            f"{H200_P_BLOCKMAX_TOPK_ENV}=1: {summary}"
        )

    if len(set(roles)) != 1:
        reset_w22_p_blockmax_topk_state()
        raise ValueError(
            f"Cross-rank role mismatch with {H200_P_BLOCKMAX_TOPK_ENV}=1: {roles!r}"
        )

    agreed_role = roles[0]
    if agreed_role != "prefill":
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_blockmax_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-BLOCKMAX-TOPK] %s=1 disabled on role=%s (strictly prefill-only).",
                H200_P_BLOCKMAX_TOPK_ENV,
                agreed_role,
            )
        return False

    agreed_n128 = all(n128_flags)
    agreed_n64 = all(n64_flags)
    if (
        not all(idx_flags)
        or not all(bf16_flags)
        or not all(k128_flags)
        or not (agreed_n128 or agreed_n64)
    ):
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_blockmax_hooks(False)
        if tp_rank == 0:
            logger.warning(
                "[W22-P-BLOCKMAX-TOPK] %s=1 disabled symmetrically: requires active "
                "indexer (%r), BF16 Top-K mode (%r), W19 K128 (%r), and HeadPack "
                "N=128 (%r) or N=64 (%r) across all %d rank(s).",
                H200_P_BLOCKMAX_TOPK_ENV,
                idx_flags,
                bf16_flags,
                k128_flags,
                n128_flags,
                n64_flags,
                expected_world,
            )
        return False

    if not all(hw_flags) or local_dev is None:
        _AUTHORIZED_DEVICES.clear()
        _FROZEN_ROLE = agreed_role
        _FROZEN_ENABLED = False
        _publish_w22_blockmax_hooks(False)
        if tp_rank == 0:
            logger.info(
                "[W22-P-BLOCKMAX-TOPK] %s=1 disabled: requires homogeneous raw "
                "'NVIDIA H200' 132-SM SM90 CUDA across all ranks (%r).",
                H200_P_BLOCKMAX_TOPK_ENV,
                hw_flags,
            )
        return False

    # Phase 2: C++20 ext compile + sequential sync-before-free staged prewarm + Gather #2.
    dev_idx: Optional[int] = None
    local_warm_ok = False
    local_fatal = False
    local_warm_err = ""
    local_exc: Optional[BaseException] = None
    staged_num_sms: Optional[int] = None
    staged_ext: Any = None
    cleanup_sync_errs: list[BaseException] = []
    try:
        dev_idx = _device_index_of(local_dev)
        res = _prewarm_w22_p_blockmax_topk_staged(
            local_dev,
            has_n128=agreed_n128,
            has_n64=agreed_n64,
            _sync_errors_out=cleanup_sync_errs,
        )
        if res is not None:
            staged_num_sms, staged_ext = res
            local_warm_ok = staged_num_sms is not None and staged_ext is not None
        if not local_warm_ok:
            local_warm_err = "ineligible hardware during staged prewarm"
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        local_exc = exc
        local_warm_ok = False
        if cleanup_sync_errs:
            local_fatal = True
            primary_diag = _safe_format_exc(exc)
            sync_diag = _safe_format_exc(cleanup_sync_errs[0])
            if cleanup_sync_errs[0] is exc:
                local_warm_err = f"cleanup synchronize failed: {sync_diag}"
            else:
                local_warm_err = (
                    f"{primary_diag} | cleanup synchronize failed: {sync_diag}"
                )
        else:
            local_fatal = not _is_recoverable_blockmax_prelaunch_error(exc)
            local_warm_err = _safe_format_exc(exc)

    warm_payload = (local_warm_ok, local_fatal, local_warm_err)
    try:
        warm_statuses = (
            tp_group.all_gather_object(warm_payload)
            if tp_group is not None
            else [warm_payload]
        )
    except BaseException as barrier_exc:
        reset_w22_p_blockmax_topk_state()
        if local_exc is not None:
            _safe_add_note(
                local_exc,
                "W22 BlockMax TopK startup outcome barrier also failed",
                barrier_exc,
            )
            raise local_exc
        raise

    if len(warm_statuses) != expected_world:
        reset_w22_p_blockmax_topk_state()
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            f"W22 P BlockMax TopK warmup consensus gathered {len(warm_statuses)} "
            f"payloads, expected all {expected_world} TP ranks"
        )

    if any(bool(fatal) for _, fatal, _ in warm_statuses):
        reset_w22_p_blockmax_topk_state()
        if local_exc is not None and local_fatal:
            raise local_exc
        errs = [
            (r, err)
            for r, (ok, fatal, err) in enumerate(warm_statuses)
            if fatal or not ok
        ]
        raise RuntimeError(
            "W22 P BlockMax TopK aborted due to non-recoverable fault during "
            f"startup warmup: {errs!r}"
        )

    if not all(bool(ok) for ok, _, _ in warm_statuses):
        reset_w22_p_blockmax_topk_state()
        if tp_rank == 0:
            failed = [
                (r, err)
                for r, (ok, _, err) in enumerate(warm_statuses)
                if not ok
            ]
            logger.warning(
                "[W22-P-BLOCKMAX-TOPK] Startup warmup failed on >=1 rank (%r); "
                "rolled back symmetrically on all %d rank(s) -> staying on "
                "#68/#67/#64 + #69.",
                failed,
                expected_world,
            )
        return False

    assert dev_idx is not None and staged_num_sms is not None and staged_ext is not None
    _NUM_SMS_BY_DEV[dev_idx] = staged_num_sms
    _BACKEND_CAPS_BY_DEV[dev_idx] = (agreed_n128, agreed_n64)
    _CUDA_EXT = staged_ext
    _WARMED_DEVICES.clear()
    _WARMED_DEVICES.add(dev_idx)
    _AUTHORIZED_DEVICES.clear()
    _AUTHORIZED_DEVICES.add(dev_idx)
    _FROZEN_ROLE = agreed_role
    _FROZEN_ENABLED = True
    _publish_w22_blockmax_hooks(True)
    if tp_rank == 0:
        logger.info(
            "[W22-P-BLOCKMAX-TOPK] Precompiled & warmed BlockMax-pruned TopK + "
            "Fused Finalize on %s (dev_idx=%d, world_size=%d, backends=(n128=%s, n64=%s), "
            "routing=compress_ratio_in_(1,2)&bf16>=%d, fallback_pct=%d, prefill-only).",
            local_dev,
            dev_idx,
            expected_world,
            agreed_n128,
            agreed_n64,
            BF16_TOPK_MIN_SEQ_LEN,
            W22_BM_DEFAULT_FALLBACK_PCT,
        )
    return True
