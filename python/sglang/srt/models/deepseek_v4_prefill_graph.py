# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Breakable CUDA graphs of DeepSeek-V4.1 prefill-CP layer ranges.

Under prefill context parallelism a decoder layer launches about 60 kernels and
costs about 4 ms of host time whatever its row count, so short prompts are
host-bound. With the ``prefill_graph`` subsystem on, the decoder layers run from
breakable CUDA graphs keyed on the exact CP-local row count: every layer, or under
decoder SWA bounded replay the layers before the switch (head) and from it (tail).
The ops that read per-forward metadata run eagerly between graph segments against
the live batch: in every layer the CP KV gather, the window-KV store, the
compressor and indexer and the attention core (one break), the Engram lookup, and
the DSpark aux capture.

Rows are never padded: a range replays only when its row count equals a captured
one, so the graph runs the kernels eager prefill runs on the same shapes and is
bitwise identical to it. A shape is captured on its second forward, by every rank
in lockstep (interleave CP shards are rank-uniform); breaks are no-op stubs while
capturing, and the first replay computes the forward that triggered the capture.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
import types
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import (
    InterleaveCPStrategy,
    attn_cp_interleave_gather,
)
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.token_dispatcher.standard import (
    _cp_head_pad_mask_eligible,
    cp_head_pad_mask_eligibility_reason,
    set_cp_head_pad_mask_state,
    warmup_cp_head_pad_mask_kernel,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
    has_forward_context,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models.deepseek_v4_cp_prefill import (
    _ATTN_SYMM_MIN_ROWS,
    force_moe_row_transport_scope,
    start_cp_compressor_gather,
    start_cp_kv_gather,
)
from sglang.srt.models.deepseek_v4_mhc import (
    HcCombined,
    HcNormed,
    HcQuantized,
    HcState,
    sm90_hc_rows,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_forward,
    get_parallel,
    get_platform,
    get_schedule,
    get_serving,
)
from sglang.srt.utils import is_cuda, is_hip, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

FULL = "full"
HEAD = "head"
TAIL = "tail"

# Largest CP-local rows a range is captured for, by device. Measured on H20 and
# H20-3e (TP8 + prefill CP8, with and without PD): a 2048-row head cost 2.5 GiB
# with no TTFT gain. A device without an entry keeps the eager path.
_MAX_ROWS = {
    "NVIDIA H20": {FULL: 512, HEAD: 512, TAIL: 128},
    "NVIDIA H20-3e": {FULL: 512, HEAD: 512, TAIL: 128},
    "NVIDIA H200": {FULL: 640, HEAD: 640, TAIL: 204},
}
# Graphs kept per range, least recently used evicted first; measured on H20-3e.
_MAX_GRAPHS = 32
# Eager forwards of a shape before it is captured: they JIT-compile its kernels.
_WARMUP = 1
# Capture needs this much free device memory on every rank; a capture under
# exhausted memory segfaulted inside NCCL.
_MIN_FREE_BYTES = 1 << 30
_LOG_EVERY = 200
_H200_DEVICE_NAME = "NVIDIA H200"
_H200_EXTRA_HEAD_ROW_CAP = 4096
_H200_EXTRA_HEAD_RANGE_CAP = 2048
_H200_PADDED_HEAD_BUCKET_ALIGN = 128
_H200_PADDED_HEAD_BUCKET_CAP = 4096
_H200_PADDED_HEAD_MAX_BUCKETS = 4
_H200_PADDED_TAIL_MAX_BUCKETS = 32
_SWA_TAIL_WINDOW = 128

# Explicit per-bucket / per-variant lifecycle states for H200 padded CUDA graphs.
# HEAD online serving strictly hits VALIDATED buckets only; TAIL tracks exact
# graph_key (distinguishing HcCombined vs HcNormed and every input/tail spec
# dimension) and reports BUCKET_PARTIAL when only a subset of expected variants
# for a bucket is validated.
BUCKET_UNPREPARED = "UNPREPARED"
BUCKET_PREPARED = "PREPARED"
BUCKET_CAPTURED = "CAPTURED"
BUCKET_VALIDATED = "VALIDATED"
BUCKET_PARTIAL = "PARTIAL"
BUCKET_DISABLED = "DISABLED"

# Sentinel returned by ``_run_padded_tail`` ONLY when all ranks unanimously
# agree no padded TAIL bucket applies (e.g. ``rows > max(padded_tail_buckets)``)
# so ``_run`` can safely fall through to exact-row graph handling.
_PADDED_TAIL_BYPASS = object()

_PADDED_TAIL_STATE_CODES = {
    BUCKET_UNPREPARED: 0,
    BUCKET_PREPARED: 1,
    BUCKET_CAPTURED: 2,
    BUCKET_VALIDATED: 3,
    BUCKET_PARTIAL: 4,
    BUCKET_DISABLED: 5,
}
_PADDED_TAIL_VALID_ENTRY_STATES = frozenset(
    (
        BUCKET_UNPREPARED,
        BUCKET_PREPARED,
        BUCKET_VALIDATED,
        BUCKET_DISABLED,
    )
)


def _is_tail_key_invariant_broken(state: str, graph_present: bool) -> bool:
    """Return True if a TAIL graph_key enters ``_run_padded_tail`` in a broken
    lifecycle state:
      - ``BUCKET_VALIDATED`` without a live entry in ``self.graphs``, OR
      - stray transient ``BUCKET_CAPTURED``, OR
      - any invalid/unknown state outside ``_PADDED_TAIL_VALID_ENTRY_STATES``.
    """
    if state not in _PADDED_TAIL_VALID_ENTRY_STATES:
        return True
    if state == BUCKET_VALIDATED and not graph_present:
        return True
    return False


class _FrozenProtectedStateDict(dict):
    """Write-protected dict for ``_padded_tail_key_states``.

    Any key currently in ``_protected_keys`` (the 8-rank consensus-frozen
    immutable TAIL key set) is strictly read-only: ``__setitem__``,
    ``__delitem__``, ``pop``, ``popitem``, ``clear``, ``setdefault``,
    ``update``, and ``|=`` raise ``RuntimeError`` until symmetric 8-rank
    unfreeze clears ``_protected_keys``.
    """

    __slots__ = ("_protected_keys",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._protected_keys: frozenset = frozenset()

    def _set_protected_keys(self, keys: frozenset) -> None:
        self._protected_keys = frozenset(keys)

    def _guard_key(self, key: Any) -> None:
        if key in self._protected_keys:
            raise RuntimeError(
                f"cannot mutate frozen validated tail key state: {key!r}"
            )

    def __setitem__(self, key: Any, value: Any) -> None:
        self._guard_key(key)
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        self._guard_key(key)
        super().__delitem__(key)

    def pop(self, key: Any, *args: Any) -> Any:
        self._guard_key(key)
        return super().pop(key, *args)

    def popitem(self) -> Tuple[Any, Any]:
        if self:
            last_key = next(reversed(self))
            self._guard_key(last_key)
        return super().popitem()

    def clear(self) -> None:
        if self._protected_keys:
            for k in self:
                self._guard_key(k)
        super().clear()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._guard_key(key)
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        incoming = dict(*args, **kwargs)
        if self._protected_keys:
            for k in incoming:
                self._guard_key(k)
        super().update(incoming)

    def __ior__(self, other: Any) -> "_FrozenProtectedStateDict":
        self.update(other)
        return self
_TAIL_VARIANT_CODES = {
    "None": 0,
    "HcCombined": 1,
    "HcNormed": 2,
}
_PADDED_TAIL_CONSENSUS_FIELDS = (
    "eligible",
    "bucket_rows",
    "actual_rows",
    "variant",
    "capture_mode",
    "kstate",
    "graph_present",
    "invariant_broken",
    "alt_bucket",
    "broken_alt_bucket",
    "graph_key_lo",
    "graph_key_hi",
    "input_sig_lo",
    "input_sig_hi",
    "tail_spec_lo",
    "tail_spec_hi",
    "alt_key_lo",
    "alt_key_hi",
)


def _h200_extra_head_rows() -> frozenset[int]:
    """Opt-in exact HEAD CP-local row whitelist above ``_MAX_ROWS`` on H200.

    Default empty (OFF): preserves standard ``rows <= max_rows[region]`` cap.
    Setting ``SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_ROWS=2048`` allows
    capturing exact 16K subchunk extends (``2048`` rows/rank) as a single HEAD
    BreakableCUDAGraph without triggering spurious captures for arbitrary
    intermediate row counts ``641..2047``.
    """
    raw = os.getenv("SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_ROWS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return frozenset()
    rows = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_ROWS={raw!r}: "
                f"expected comma-separated positive integers <= {_H200_EXTRA_HEAD_ROW_CAP}"
            ) from exc
        if val <= 0 or val > _H200_EXTRA_HEAD_ROW_CAP:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_ROWS={raw!r}: "
                f"row count {val} must be in [1, {_H200_EXTRA_HEAD_ROW_CAP}]"
            )
        rows.add(val)
    return frozenset(rows)


def _h200_extra_head_max_rows() -> int:
    """Opt-in HEAD CP-local range ceiling above ``_MAX_ROWS`` on H200 (default 0 OFF).

    Note: on non-repeating S4H datasets (unique per-request tail lengths such as
    1669, 1735, 1770, 2046), unpadded exact-row range capture must be paired
    with ``SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_WARMUP >= 2`` and
    ``EXTRA_MAX_GRAPHS <= 2`` so 2-shot shapes never pay a ~250 ms lazy capture
    stall with zero subsequent replays.
    """
    raw = os.getenv("SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_MAX_ROWS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return 0
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_MAX_ROWS={raw!r}: "
            f"expected int in [0, {_H200_EXTRA_HEAD_RANGE_CAP}]"
        ) from exc
    if val < 0 or val > _H200_EXTRA_HEAD_RANGE_CAP:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_HEAD_MAX_ROWS={val}: "
            f"expected int in [0, {_H200_EXTRA_HEAD_RANGE_CAP}]"
        )
    return val


def _h200_extra_head_warmup() -> int:
    """Warmup eager forwards before capturing a large extra HEAD graph (default 2,
    i.e. captures on 3rd sighting so 2-shot shapes never trigger wasted captures)."""
    raw = os.getenv("SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_WARMUP", "2").strip()
    if not raw:
        return 2
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_WARMUP={raw!r}: expected int in [1, 32]"
        ) from exc
    if val < 1 or val > 32:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_WARMUP={val}: expected int in [1, 32]"
        )
    return val


def _h200_extra_head_max_graphs() -> int:
    """Strict cap on concurrent large (>max_rows[HEAD]) graphs in the pool (default 2)."""
    raw = os.getenv("SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MAX_GRAPHS", "2").strip()
    if not raw:
        return 2
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MAX_GRAPHS={raw!r}: expected int in [1, 8]"
        ) from exc
    if val < 1 or val > 8:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MAX_GRAPHS={val}: expected int in [1, 8]"
        )
    return val


def _h200_extra_head_min_free_bytes() -> int:
    """Stricter per-rank free HBM floor for large extra HEAD graphs (default 4 GiB)."""
    raw = os.getenv("SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MIN_FREE_GB", "4").strip()
    if not raw:
        return 4 << 30
    try:
        gb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MIN_FREE_GB={raw!r}: expected int in [1, 64]"
        ) from exc
    if gb < 1 or gb > 64:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_EXTRA_MIN_FREE_GB={gb}: expected int in [1, 64]"
        )
    return gb << 30


def h200_padded_head_buckets(
    *,
    head_cap: Optional[int] = None,
    allow_max_buckets_override: bool = True,
) -> Tuple[int, ...]:
    """Opt-in sorted bucketed padded HEAD CP-local row capacities on H200.

    Default empty (OFF): rows are never padded and ``PrefillGraphRunner`` keeps
    exact-row capture semantics. When enabled on an eligible H200 prefill-CP
    Humming server and pre-captured during startup (``PRECAPTURE=1``), online
    ``HEAD`` forwards with ``head_cap < actual_rows <= max(buckets)`` replay the
    smallest ``VALIDATED`` bucket ``B >= actual_rows`` (preserving rank-major 2D
    ``input_ids_global`` alignment, slicing eager breaks to ``[:actual_rows]``,
    masking padded MoE rows to ``topk_ids = -1`` in-graph, and slicing/cloning
    the returned ``HcState`` back to ``[:actual_rows]``).

    ``SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MAX_BUCKETS`` (default ``4``,
    strictly validated raw canonical ASCII digit in ``"1".."8"`` with no
    whitespace trimming) controls the maximum allowed bucket count (e.g. ``5``
    for ``1024,1664,1792,2048,2304``) when ``allow_max_buckets_override=True``.
    """
    if allow_max_buckets_override:
        raw_max = os.getenv(
            "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MAX_BUCKETS"
        )
        if raw_max is None:
            max_buckets = _H200_PADDED_HEAD_MAX_BUCKETS
        elif len(raw_max) == 1 and raw_max in "12345678":
            max_buckets = int(raw_max)
        else:
            raise ValueError(
                "Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MAX_BUCKETS="
                f"{raw_max!r}: expected canonical ASCII digit in [1, 8]"
            )
    else:
        max_buckets = _H200_PADDED_HEAD_MAX_BUCKETS
    raw = os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_BUCKETS", ""
    ).strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return ()
    min_cap = (
        _MAX_ROWS[_H200_DEVICE_NAME][HEAD] if head_cap is None else int(head_cap)
    )
    buckets = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_BUCKETS={raw!r}: "
                f"expected comma-separated multiples of {_H200_PADDED_HEAD_BUCKET_ALIGN} "
                f"in ({min_cap}, {_H200_PADDED_HEAD_BUCKET_CAP}]"
            ) from exc
        if (
            val <= min_cap
            or val > _H200_PADDED_HEAD_BUCKET_CAP
            or val % _H200_PADDED_HEAD_BUCKET_ALIGN != 0
        ):
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_BUCKETS={raw!r}: "
                f"bucket {val} must be a multiple of {_H200_PADDED_HEAD_BUCKET_ALIGN} "
                f"in ({min_cap}, {_H200_PADDED_HEAD_BUCKET_CAP}]"
            )
        buckets.add(val)
    if len(buckets) > max_buckets:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_BUCKETS={raw!r}: "
            f"at most {max_buckets} buckets allowed (got {len(buckets)})"
        )
    return tuple(sorted(buckets))


def h200_padded_head_warmup() -> int:
    """Exact-bucket out-of-capture MoeRowTransport warmup passes before capture (default 1)."""
    raw = os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_WARMUP", "1"
    ).strip()
    if not raw:
        return 1
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_WARMUP={raw!r}: "
            "expected int in [1, 32]"
        ) from exc
    if val < 1 or val > 32:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_WARMUP={val}: "
            "expected int in [1, 32]"
        )
    return val


def _h200_padded_head_min_free_bytes() -> int:
    """Per-rank free HBM floor required BEFORE capturing a padded HEAD bucket (default 4 GiB)."""
    raw = os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MIN_FREE_GB", "4"
    ).strip()
    if not raw:
        return 4 << 30
    try:
        gb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MIN_FREE_GB={raw!r}: "
            "expected int in [1, 64]"
        ) from exc
    if gb < 1 or gb > 64:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MIN_FREE_GB={gb}: "
            "expected int in [1, 64]"
        )
    return gb << 30


def _h200_padded_head_post_min_free_bytes() -> int:
    """Per-rank free HBM floor required AFTER capturing a padded HEAD bucket
    before publishing it as VALIDATED (default 4 GiB, prevents 5 GiB -> 2 GiB
    headroom breach from publishing)."""
    raw = os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_POST_MIN_FREE_GB", ""
    ).strip()
    if not raw:
        return _h200_padded_head_min_free_bytes()
    try:
        gb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_POST_MIN_FREE_GB={raw!r}: "
            "expected int in [1, 64]"
        ) from exc
    if gb < 1 or gb > 64:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_POST_MIN_FREE_GB={gb}: "
            "expected int in [1, 64]"
        )
    return gb << 30


def _h200_padded_head_moe_mask_enabled() -> bool:
    """Whether padded HEAD graphs enforce in-graph topk_ids=-1 masking (default True).

    Setting ``0`` is an explicit uncertified experimental ablation mode only;
    certified production usage requires ``1`` (default).
    """
    return os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_MOE_MASK", "1"
    ).strip().lower() not in ("0", "false", "no", "off")


def h200_padded_head_precapture_enabled() -> bool:
    """Whether startup serving_shapes pre-captures configured padded HEAD buckets (default OFF)."""
    return os.getenv(
        "SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_PRECAPTURE", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def h200_padded_tail_buckets(*, tail_cap: Optional[int] = None) -> Tuple[int, ...]:
    """Opt-in strictly ascending positive CP-local row buckets for H200 padded TAIL graphs.

    Default empty (OFF): unconditionally preserves exact-row 47-patch TAIL graphs.
    When configured (e.g. ``"1,2,4,8,16,32,48,64,80,96,128,160,192,204"``),
    invalid syntax, non-positive entries, duplicates, non-ascending order, or
    values exceeding ``tail_cap`` (204 on H200 by default, or 256 when
    ``SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256=1``) fail fast with ``ValueError``.
    """
    raw = os.getenv("SGLANG_OPT_H200_PADDED_TAIL_BUCKETS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return ()
    if tail_cap is None:
        max_cap = (
            256
            if PrefillGraphRunner._h200_tail_max_rows_256_enabled()
            else _MAX_ROWS[_H200_DEVICE_NAME][TAIL]
        )
    else:
        max_cap = int(tail_cap)
    if max_cap <= 0:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
            f"TAIL cap {max_cap} must be positive"
        )
    buckets: List[int] = []
    prev = 0
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
                "empty bucket entry in comma-separated list"
            )
        if tok.lower() in ("true", "false"):
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
                f"expected strictly ascending positive ints in [1, {max_cap}], got {tok!r}"
            )
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
                f"expected strictly ascending positive ints in [1, {max_cap}], got {tok!r}"
            ) from exc
        if val <= 0 or val > max_cap:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
                f"bucket {val} out of valid range [1, {max_cap}]"
            )
        if val <= prev:
            raise ValueError(
                f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
                f"buckets must be strictly ascending without duplicates (got {val} after {prev})"
            )
        buckets.append(val)
        prev = val
    if len(buckets) > _H200_PADDED_TAIL_MAX_BUCKETS:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PADDED_TAIL_BUCKETS={raw!r}: "
            f"at most {_H200_PADDED_TAIL_MAX_BUCKETS} buckets allowed (got {len(buckets)})"
        )
    return tuple(buckets)


def h200_padded_tail_precapture_enabled() -> bool:
    """Whether startup serving_shapes pre-captures configured padded TAIL buckets (default True)."""
    raw = os.getenv("SGLANG_OPT_H200_PADDED_TAIL_PRECAPTURE", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on", "y"):
        return True
    if raw in ("0", "false", "no", "off", "n"):
        return False
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_PADDED_TAIL_PRECAPTURE={raw!r}: expected boolean"
    )


def h200_padded_tail_online_capture_enabled() -> bool:
    """Whether an unvalidated online padded TAIL ``(bucket, variant)`` may run
    controlled 8-rank consensus capture when no larger validated bucket exists
    (default True; set 0 for strict zero-online-capture mode)."""
    raw = os.getenv("SGLANG_OPT_H200_PADDED_TAIL_ONLINE_CAPTURE", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on", "y"):
        return True
    if raw in ("0", "false", "no", "off", "n"):
        return False
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_PADDED_TAIL_ONLINE_CAPTURE={raw!r}: expected boolean"
    )


def h200_padded_tail_always_consensus_enabled() -> bool:
    """Diagnostic override forcing per-step 18-field Gloo consensus on every
    padded TAIL step, even for startup-frozen immutable ``VALIDATED`` keys
    (default False -> O(1) zero-Gloo steady-state replay; set 1 for diagnostics)."""
    raw = os.getenv(
        "SGLANG_OPT_H200_PADDED_TAIL_ALWAYS_CONSENSUS", "0"
    ).strip().lower()
    if raw in ("", "0", "false", "no", "off", "n"):
        return False
    if raw in ("1", "true", "yes", "on", "y"):
        return True
    raise ValueError(
        f"Invalid SGLANG_OPT_H200_PADDED_TAIL_ALWAYS_CONSENSUS={raw!r}: expected boolean"
    )


def _tail_state_variant(state_spec: tuple) -> str:
    """Canonical label for the mHC boundary variant entering TAIL."""
    kind = state_spec[1] if len(state_spec) >= 2 else None
    if kind is HcNormed:
        return "HcNormed"
    if kind is HcCombined:
        return "HcCombined"
    if kind is None:
        return "HcMaterialized"
    return getattr(kind, "__name__", str(kind))


def _tail_variant_from_graph_key(graph_key: tuple) -> str:
    try:
        args = graph_key[2][0]
        return _tail_state_variant(args.state_spec)
    except (IndexError, TypeError, AttributeError):
        return "unknown"


def _tail_min_normed_rows(
    *,
    cp_size: int,
    norm_threshold_rows: Optional[int],
    max_chunk_tokens: int = 0,
) -> Optional[int]:
    """Smallest CP-local TAIL row count achievable by a single-request prompt
    at ``cp_size * norm_threshold_rows`` tokens (16 on H200 CP8 where
    ``post_combine_norm_min = 512`` -> 4096 tokens, ``SWA_WINDOW = 128``)."""
    if norm_threshold_rows is None or int(norm_threshold_rows) <= 0 or cp_size <= 1:
        return None
    norm_tokens = cp_size * int(norm_threshold_rows)
    if max_chunk_tokens > 0 and norm_tokens > max_chunk_tokens:
        return None
    tail_tokens = min(norm_tokens, _SWA_TAIL_WINDOW)
    return (tail_tokens + cp_size - 1) // cp_size


def _h200_padded_tail_min_free_bytes() -> int:
    """Per-rank free HBM floor required BEFORE capturing a padded TAIL bucket."""
    raw = os.getenv("SGLANG_OPT_H200_PADDED_TAIL_MIN_FREE_GB", "").strip()
    if not raw:
        return _h200_padded_head_min_free_bytes()
    try:
        gb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PADDED_TAIL_MIN_FREE_GB={raw!r}: "
            "expected int in [1, 64]"
        ) from exc
    if gb < 1 or gb > 64:
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_PADDED_TAIL_MIN_FREE_GB={gb}: "
            "expected int in [1, 64]"
        )
    return gb << 30


def _h200_padded_tail_post_min_free_bytes() -> int:
    """Per-rank free HBM floor required AFTER capturing a padded TAIL bucket.

    Shares ``SGLANG_OPT_H200_PADDED_HEAD_POST_MIN_FREE_GB`` /
    ``SGLANG_OPT_H200_PREFILL_GRAPH_PADDED_HEAD_POST_MIN_FREE_GB`` when no
    TAIL-specific override is set.
    """
    for env_name in (
        "SGLANG_OPT_H200_PADDED_TAIL_POST_MIN_FREE_GB",
        "SGLANG_OPT_H200_PADDED_HEAD_POST_MIN_FREE_GB",
    ):
        raw = os.getenv(env_name, "").strip()
        if raw:
            try:
                gb = int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {env_name}={raw!r}: expected int in [1, 64]"
                ) from exc
            if gb < 1 or gb > 64:
                raise ValueError(
                    f"Invalid {env_name}={gb}: expected int in [1, 64]"
                )
            return gb << 30
    return _h200_padded_head_post_min_free_bytes()


def _tail_inline_attn_enabled() -> bool:
    """Whether TAIL prefill graphs inline SWA KV gather/store and FlashMLA
    attention (leaving only the 5 dynamic-context indexer layers as breaks)."""
    return os.getenv("SGLANG_DSV4_PREFILL_GRAPH_TAIL_INLINE_ATTN", "1").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class _TailAttnBuffers:
    """Fixed-address metadata buffers owned by one captured TAIL graph.

    Refreshed once before replay so all 20 TAIL layers execute their SWA KV
    all-gather, fused norm/RoPE store (skipping padded ``out_loc == -1`` rows)
    and ``flash_mla_with_kvcache`` inside CUDA graph segments without per-layer
    ``cp_attention`` breaks or ``o.copy_``. ``sched_metas`` holds fresh
    ``FlashMLASchedMeta`` objects captured inside Segment 1 and kept alive for
    the graph's lifetime so the pool never aliases their ~5 KiB schedule slots.
    """

    __slots__ = (
        "rows",
        "cp_size",
        "gather_index",
        "swa_out_cache_loc",
        "pos_global",
        "swa_page_indices",
        "swa_topk_lengths",
        "extra_page_indices",
        "extra_topk_lengths",
        "sched_metas",
    )

    def __init__(
        self,
        *,
        rows: int,
        cp_size: int,
        tail: "LateLayerTail",
        core: Any,
        present_ratios: Tuple[int, ...],
        extra_ratios: Tuple[int, ...],
    ) -> None:
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            _create_flashmla_metadata,
        )

        self.rows = rows
        self.cp_size = cp_size
        global_cap = cp_size * rows
        device = core.swa_page_indices.device
        self.gather_index = torch.zeros(
            (global_cap,), dtype=tail.cp_metadata.gather_index.dtype, device=device
        )
        self.swa_out_cache_loc = torch.full(
            (global_cap,), -1, dtype=tail.swa_out_cache_loc.dtype, device=device
        )
        self.pos_global = torch.zeros(
            (global_cap,), dtype=tail.pos_global.dtype, device=device
        )
        self.swa_page_indices = torch.full(
            (rows, core.swa_page_indices.shape[1]),
            -1,
            dtype=core.swa_page_indices.dtype,
            device=device,
        )
        self.swa_topk_lengths = torch.ones(
            (rows,),
            dtype=core.swa_topk_lengths.dtype,
            device=device,
        )
        self.extra_page_indices: Dict[int, torch.Tensor] = {
            r: torch.full(
                (rows, core.sparse_page_indices(r).shape[1]),
                -1,
                dtype=core.sparse_page_indices(r).dtype,
                device=device,
            )
            for r in extra_ratios
        }
        self.extra_topk_lengths: Dict[int, torch.Tensor] = {
            r: torch.ones(
                (rows,),
                dtype=core.sparse_topk_lengths(r).dtype,
                device=device,
            )
            for r in extra_ratios
        }
        self.sched_metas: Dict[int, Any] = {
            r: _create_flashmla_metadata() for r in present_ratios
        }

    def refresh(
        self,
        tail: "LateLayerTail",
        attn_backend: Any,
        *,
        actual_rows: Optional[int] = None,
    ) -> None:
        core = attn_backend.forward_metadata.core_attn_metadata
        live_rows = self.rows if actual_rows is None else int(actual_rows)
        if live_rows <= 0 or live_rows > self.rows:
            raise RuntimeError(
                f"TAIL inline graph invalid actual_rows={live_rows} for bucket={self.rows}"
            )
        global_cap = self.cp_size * self.rows
        live_global_cap = self.cp_size * live_rows
        src_gi = tail.cp_metadata.gather_index
        total = src_gi.shape[0]
        if total > live_global_cap or total > global_cap:
            raise RuntimeError(
                f"TAIL inline graph global_cap={global_cap} "
                f"(live={live_global_cap}) < total={total}"
            )
        if total > 0:
            if live_rows < self.rows:
                # Contract #1: remap owner_rank * live_rows + slot into the
                # bucket-padded CP all-gather layout owner_rank * self.rows + slot.
                owner_rank = torch.div(src_gi, live_rows, rounding_mode="floor")
                slot = torch.remainder(src_gi, live_rows)
                remapped = owner_rank * self.rows + slot
                self.gather_index[:total].copy_(remapped)
            else:
                self.gather_index[:total].copy_(src_gi)
            if total < global_cap:
                # Point padded tail slots at the remapped 0-th live global token
                # (guaranteed finite & in-bounds) while swa_out_cache_loc == -1
                # skips all KV cache writes for [total:global_cap].
                self.gather_index[total:].copy_(
                    self.gather_index[:1].expand(global_cap - total)
                )
        else:
            self.gather_index.zero_()

        src_swa_loc = tail.swa_out_cache_loc
        if src_swa_loc.shape[0] != total:
            raise RuntimeError(
                f"TAIL inline graph swa_out_cache_loc len {src_swa_loc.shape[0]} != {total}"
            )
        if total > 0:
            self.swa_out_cache_loc[:total].copy_(src_swa_loc)
        if total < global_cap:
            self.swa_out_cache_loc[total:].fill_(-1)

        src_pos = tail.pos_global
        if src_pos.shape[0] != total:
            raise RuntimeError(
                f"TAIL inline graph pos_global len {src_pos.shape[0]} != {total}"
            )
        if total > 0:
            self.pos_global[:total].copy_(src_pos)
        if total < global_cap:
            self.pos_global[total:].zero_()

        src_swa_pi = core.swa_page_indices
        src_swa_tl = core.swa_topk_lengths
        if (
            src_swa_pi.shape[0] != live_rows
            or src_swa_pi.shape[1] != self.swa_page_indices.shape[1]
            or src_swa_tl.shape != (live_rows,)
        ):
            raise RuntimeError(
                f"TAIL inline graph SWA metadata shape mismatch: "
                f"swa_page_indices={tuple(src_swa_pi.shape)}, "
                f"swa_topk_lengths={tuple(src_swa_tl.shape)}, "
                f"expected live_rows={live_rows} width={self.swa_page_indices.shape[1]}"
            )
        self.swa_page_indices[:live_rows].copy_(src_swa_pi)
        self.swa_topk_lengths[:live_rows].copy_(src_swa_tl)
        if live_rows < self.rows:
            self.swa_page_indices[live_rows:].fill_(-1)
            self.swa_topk_lengths[live_rows:].fill_(1)
        for ratio, buf in self.extra_page_indices.items():
            src_epi = core.sparse_page_indices(ratio)
            if src_epi.shape[0] != live_rows or src_epi.shape[1] != buf.shape[1]:
                raise RuntimeError(
                    f"TAIL inline graph c{ratio} extra_page_indices shape "
                    f"{tuple(src_epi.shape)} != ({live_rows}, {buf.shape[1]})"
                )
            buf[:live_rows].copy_(src_epi)
            if live_rows < self.rows:
                buf[live_rows:].fill_(-1)
        for ratio, buf in self.extra_topk_lengths.items():
            src_etl = core.sparse_topk_lengths(ratio)
            if src_etl.shape != (live_rows,):
                raise RuntimeError(
                    f"TAIL inline graph c{ratio} extra_topk_lengths shape "
                    f"{tuple(src_etl.shape)} != ({live_rows},)"
                )
            buf[:live_rows].copy_(src_etl)
            if live_rows < self.rows:
                buf[live_rows:].fill_(1)


def _can_capture_tail_attn(
    model,
    start: int,
    end: int,
    rows: int,
    forward_batch: "ForwardBatch",
    tail: Optional["LateLayerTail"],
    attn_backend: Any,
) -> Optional[tuple]:
    """Return a hashable TAIL inline-attention spec if every layer in
    ``[start, end)`` can safely capture SWA gather/store + FlashMLA in-graph,
    else None (falling back to the original per-layer ``cp_attention`` break)."""
    if (
        not _tail_inline_attn_enabled()
        or rows <= 0
        or rows >= _ATTN_SYMM_MIN_ROWS
        or tail is None
        or forward_batch.forward_mode.is_idle()
        or getattr(forward_batch, "encoder_swa_replay", False)
        or not is_cuda()
        or is_hip()
        or is_xpu()
    ):
        return None
    cp_meta = getattr(tail, "cp_metadata", None)
    if (
        cp_meta is None
        or getattr(cp_meta, "gather_index", None) is None
        or getattr(tail, "pos_global", None) is None
        or getattr(tail, "swa_out_cache_loc", None) is None
        or getattr(tail, "local_lens_cpu", None) is None
    ):
        return None
    if not isinstance(get_cp_strategy(), InterleaveCPStrategy):
        return None
    platform = get_platform()
    if platform.is_sm100 or platform.is_sm120:
        return None
    if attn_backend is None:
        return None
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        DSV4AttnMetadata,
        DSV4Metadata,
    )

    meta = getattr(attn_backend, "forward_metadata", None)
    if not isinstance(meta, DSV4Metadata):
        return None
    core = meta.core_attn_metadata
    if not isinstance(core, DSV4AttnMetadata):
        return None
    if (
        getattr(attn_backend, "trtllm_attn", True)
        or getattr(attn_backend, "is_dspark_draft", True)
        or getattr(attn_backend, "pre_kv_store_hook", None) is not None
        or getattr(attn_backend, "hisparse_coordinator", None) is not None
        or attn_backend._use_sparse_prefill(forward_batch, num_qo_tokens=rows)
    ):
        return None
    pool = getattr(attn_backend, "token_to_kv_pool", None)
    if (
        pool is None
        or getattr(pool, "request_window", None) is not None
        or getattr(pool, "uniform_fp8", False)
    ):
        return None
    cp_size = get_parallel().attn_cp_size
    total = int(cp_meta.total_seq_lens)
    if (
        total <= 0
        or total > cp_size * rows
        or cp_meta.gather_index.shape[0] != total
        or tail.swa_out_cache_loc.shape[0] != total
        or tail.pos_global.shape[0] != total
    ):
        return None
    if (
        core.swa_page_indices is None
        or core.swa_topk_lengths is None
        or core.swa_page_indices.ndim != 2
        or core.swa_page_indices.shape[0] != rows
        or core.swa_page_indices.shape[1] <= 0
        or core.swa_page_indices.shape[1] % 64 != 0
        or core.swa_topk_lengths.shape != (rows,)
    ):
        return None
    present_ratios = set()
    extra_widths: Dict[int, int] = {}
    tail_source_kv_layer_id = getattr(attn_backend, "tail_source_kv_layer_id", None)
    for i in range(start, end):
        attn = getattr(model.layers[i], "self_attn", None)
        if (
            attn is None
            or not getattr(attn, "is_dsv41", False)
            or getattr(attn, "use_mega_attention", False)
        ):
            return None
        ratio = getattr(attn, "compress_ratio", None)
        if ratio not in (0, 1, 2):
            return None
        if attn.compressor is not None and attn.layer_id != tail_source_kv_layer_id:
            return None
        if ratio == 0 and attn.indexer is not None:
            return None
        present_ratios.add(ratio)
        if ratio != 0:
            epi = core.sparse_page_indices(ratio)
            etl = core.sparse_topk_lengths(ratio)
            if (
                epi is None
                or etl is None
                or epi.ndim != 2
                or epi.shape[0] != rows
                or epi.shape[1] <= 0
                or epi.shape[1] % 64 != 0
                or etl.shape != (rows,)
            ):
                return None
            extra_widths[ratio] = int(epi.shape[1])
    return (
        int(core.swa_page_indices.shape[1]),
        tuple(sorted(extra_widths.items())),
        tail.pos_global.dtype,
        tail.swa_out_cache_loc.dtype,
        tail_source_kv_layer_id,
        tuple(sorted(present_ratios)),
    )


_W36_HEAD_OVERLAP_Q_WOA_ENV = "SGLANG_OPT_H200_P_HEAD_OVERLAP_Q_WOA"
_W36_HEAD_OVERLAP_Q_WOA_MIN_ROWS = 512
_W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER = 20
_W36_HEAD_OVERLAP_Q_WOA_WORLD_SIZE = 8
_W36_WO_A_ZERO_ROW_SCALE = float(2.0**-22)
_W36_LOGGED_HEAD_OVERLAP_ACTIVE = False
_W36_HEAD_OVERLAP_STATS: Dict[str, int] = {
    "activations": 0,
    "fallbacks": 0,
    "skew_fallbacks": 0,
}


def parse_w36_head_overlap_q_woa_env(raw: Optional[str]) -> bool:
    """Strict parser for ``SGLANG_OPT_H200_P_HEAD_OVERLAP_Q_WOA``.

    Accepts unset/empty/``"0"`` -> ``False`` and exact ``"1"`` -> ``True``.
    Rejects any whitespace-padded or non-binary string fail-closed.
    """
    if raw is None or raw == "":
        return False
    if raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"Invalid {_W36_HEAD_OVERLAP_Q_WOA_ENV}={raw!r}: "
        "expected exact '0' or '1' (no whitespace or aliases)"
    )


def reset_w36_head_overlap_state() -> None:
    """Reset W36 observability counters and one-shot log banner."""
    global _W36_LOGGED_HEAD_OVERLAP_ACTIVE
    _W36_LOGGED_HEAD_OVERLAP_ACTIVE = False
    _W36_HEAD_OVERLAP_STATS["activations"] = 0
    _W36_HEAD_OVERLAP_STATS["fallbacks"] = 0
    _W36_HEAD_OVERLAP_STATS["skew_fallbacks"] = 0


def get_w36_head_overlap_stats() -> Dict[str, int]:
    """Return a copy of W36 HEAD overlap activation and fallback counters."""
    return dict(_W36_HEAD_OVERLAP_STATS)


def record_w36_head_overlap_fallback() -> None:
    """Increment the W36 HEAD overlap fallback counter."""
    _W36_HEAD_OVERLAP_STATS["fallbacks"] += 1


def record_w36_head_overlap_activation(
    *,
    layer_id: int,
    bucket_rows: int,
    local_heads: int,
    v_head_dim: int,
) -> None:
    """Record W36 HEAD overlap activation and emit a one-shot rank-0 banner."""
    global _W36_LOGGED_HEAD_OVERLAP_ACTIVE
    _W36_HEAD_OVERLAP_STATS["activations"] += 1
    if (
        _live.capturing
        and 0 <= int(layer_id) < _W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER
    ):
        _live.w36_capture_layer_mask |= 1 << int(layer_id)
    if not _W36_LOGGED_HEAD_OVERLAP_ACTIVE:
        _W36_LOGGED_HEAD_OVERLAP_ACTIVE = True
        try:
            tp_rank = int(getattr(get_parallel(), "tp_rank", 0))
            cp_size = int(getattr(get_parallel(), "attn_cp_size", 1))
        except Exception:
            tp_rank, cp_size = 0, 1
        if tp_rank == 0:
            n_cols = local_heads * v_head_dim
            stock_mib = (2 * bucket_rows * n_cols * 2) / (1024.0 * 1024.0)
            padded_rows = ((bucket_rows + 3) // 4) * 4
            bridge_mib = (
                bucket_rows * n_cols + padded_rows * (n_cols // 32) * 4
            ) / (1024.0 * 1024.0)
            logger.info(
                "[W36-P-HEAD-OVERLAP-Q-WOA] Active (cp_size=%d, layer_id=%d, "
                "bucket_rows=%d, local_heads=%d, v_head_dim=%d, "
                "attn_symm_min_rows=%d, bridge_mib=%.1f vs stock_q_plus_o_mib=%.1f).",
                cp_size,
                layer_id,
                bucket_rows,
                local_heads,
                v_head_dim,
                _ATTN_SYMM_MIN_ROWS,
                bridge_mib,
                stock_mib,
            )


def _w36_current_disaggregation_mode() -> str:
    try:
        raw_disagg_mode = getattr(get_disagg(), "disaggregation_mode", None)
    except Exception:
        return "null"
    if raw_disagg_mode is None:
        return "null"
    raw_disagg_mode = getattr(raw_disagg_mode, "value", raw_disagg_mode)
    return str(raw_disagg_mode).strip().lower()


def _w36_is_h200_sm90_device(device: Optional[torch.device] = None) -> bool:
    try:
        dev_name = (
            torch.cuda.get_device_name(device)
            if device is not None
            else torch.cuda.get_device_name()
        )
    except Exception:
        return False
    if dev_name != _H200_DEVICE_NAME:
        return False
    get_props = getattr(torch.cuda, "get_device_properties", None)
    if callable(get_props):
        if device is not None:
            dev_arg: Any = device
        else:
            try:
                dev_arg = torch.cuda.current_device()
            except Exception:
                dev_arg = 0
        try:
            props = get_props(dev_arg)
        except Exception:
            if torch.cuda.is_available():
                return False
            props = None
        if props is not None:
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            sm_count = getattr(props, "multi_processor_count", None)
            if (
                isinstance(major, int)
                and not isinstance(major, bool)
                and isinstance(minor, int)
                and not isinstance(minor, bool)
                and (major, minor) != (9, 0)
            ):
                return False
            if (
                isinstance(sm_count, int)
                and not isinstance(sm_count, bool)
                and sm_count != 132
            ):
                return False
    return True


def w36_head_overlap_q_woa_runtime_eligible(
    *,
    device: Optional[torch.device] = None,
    layer_id: Optional[int] = None,
    late_layer_start: Optional[int] = None,
    trust_agreed_hw: bool = False,
) -> bool:
    """Strict fail-closed runtime eligibility for W36 HEAD overlap + fused wo_a.

    Enforces 3P H200 SM90 CP8 prefill-only HEAD isolation:
    never activates on D1 decode, DP>1, non-CP8, HIP/XPU, non-H200, or TAIL layers.
    When ``trust_agreed_hw=True`` (entered from ``PrefillGraphRunner`` capture
    after startup 8-rank hardware consensus succeeded), avoids re-querying
    ``torch.cuda.get_device_properties()`` per layer so a transient single-rank
    driver query error cannot split capture branches across ranks.
    """
    if not is_cuda() or is_hip() or is_xpu():
        return False
    if device is not None and device.type != "cuda":
        return False
    if _w36_current_disaggregation_mode() == "decode":
        return False
    try:
        from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role

        if dsv41_sm90_role() == "decode":
            return False
    except Exception:
        pass
    try:
        parallel = get_parallel()
    except Exception:
        return False
    if (
        bool(getattr(parallel, "attn_dp_enabled", False))
        or int(getattr(parallel, "attn_dp_size", 1)) != 1
        or int(getattr(parallel, "attn_cp_size", 1))
        != _W36_HEAD_OVERLAP_Q_WOA_WORLD_SIZE
        or int(getattr(parallel, "tp_size", 1))
        != _W36_HEAD_OVERLAP_Q_WOA_WORLD_SIZE
        or int(getattr(parallel, "attn_tp_size", 1)) != 1
        or int(getattr(parallel, "tp_rank", -2))
        != int(getattr(parallel, "attn_cp_rank", -1))
    ):
        return False
    if not isinstance(get_cp_strategy(), InterleaveCPStrategy):
        return False
    if not trust_agreed_hw and not _w36_is_h200_sm90_device(device):
        return False
    if layer_id is not None:
        head_end = (
            min(_W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER, int(late_layer_start))
            if late_layer_start is not None
            else _W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER
        )
        if int(layer_id) < 0 or int(layer_id) >= head_end:
            return False
    return True


class _Live:
    """What the eager breaks read on replay; they run with their capture-time
    arguments, so per-forward state comes from here."""

    capturing: bool = False
    forward_batch: Optional[ForwardBatch] = None
    tail: Optional[LateLayerTail] = None
    # The DSpark aux packer the breaks write into (AuxHiddenStatePacker.slot).
    packer: Any = None
    tail_bufs: Optional[_TailAttnBuffers] = None
    # Unpadded CP-local row count during a bucketed padded HEAD graph replay;
    # None for exact (unpadded) graphs.
    actual_rows: Optional[int] = None
    # Active graph region (HEAD / TAIL / FULL) and W36 startup-agreed state.
    region: Optional[str] = None
    w36_overlap_q_woa: Optional[bool] = None
    w36_hw_agreed: bool = False
    w36_capture_layer_mask: int = 0
    head_layer_end: int = 20


_live = _Live()


def is_capturing() -> bool:
    """True while a layer range is being captured: the attention defers its CP
    span to `cp_attention` and the range body routes Engram and DSpark aux
    through their breaks."""
    return _live.capturing


def is_tail_inline_capturing() -> bool:
    """True while a TAIL range is capturing with inline SWA + FlashMLA attention."""
    return _live.capturing and _live.tail_bufs is not None


def is_w36_head_overlap_q_woa_capturing(
    *,
    layer_id: int,
    device: Optional[torch.device] = None,
) -> bool:
    """True iff an active HEAD capture should defer ``_compute_q_b`` and fuse
    ``wo_a_rope_quant_block32_rows`` directly into graph ``(o_fp8, o_scale)``."""
    if not _live.capturing or _live.tail_bufs is not None or _live.region != HEAD:
        return False
    if _live.w36_overlap_q_woa is False:
        return False
    if _live.w36_overlap_q_woa is None:
        if not parse_w36_head_overlap_q_woa_env(
            os.getenv(_W36_HEAD_OVERLAP_Q_WOA_ENV)
        ):
            return False
    return w36_head_overlap_q_woa_runtime_eligible(
        device=device,
        layer_id=layer_id,
        late_layer_start=_live.head_layer_end,
        trust_agreed_hw=bool(_live.w36_hw_agreed),
    )


@contextmanager
def w36_head_overlap_scope(
    enabled: bool,
    *,
    region: str = HEAD,
    head_layer_end: int = _W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER,
    hw_agreed: bool = False,
):
    """Scoped override of W36 live capture state for isolated tests and microbenches."""
    enabled_b = bool(enabled)
    if region is not None and not isinstance(region, str):
        raise TypeError(f"region must be str or None, got {type(region).__name__}")
    if isinstance(head_layer_end, bool):
        raise TypeError("head_layer_end must be int, not bool")
    clamped_end = min(_W36_HEAD_OVERLAP_Q_WOA_MAX_HEAD_LAYER, int(head_layer_end))
    hw_agreed_b = bool(hw_agreed)
    saved = (
        _live.region,
        _live.w36_overlap_q_woa,
        _live.head_layer_end,
        _live.w36_hw_agreed,
        _live.w36_capture_layer_mask,
    )
    _live.region = region
    _live.w36_overlap_q_woa = enabled_b
    _live.head_layer_end = clamped_end
    _live.w36_hw_agreed = hw_agreed_b
    _live.w36_capture_layer_mask = 0
    try:
        yield
    finally:
        (
            _live.region,
            _live.w36_overlap_q_woa,
            _live.head_layer_end,
            _live.w36_hw_agreed,
            _live.w36_capture_layer_mask,
        ) = saved


class CpAttentionInputs(NamedTuple):
    """The activations the CP attention span reads, deferred to its break."""

    x: torch.Tensor
    q_lora: torch.Tensor
    kv: torch.Tensor
    positions: torch.Tensor


def _cp_attention(layer, x, q_lora, kv, positions, q, attn_sink, o) -> None:
    # MQALayer._forward_prepare's CP branch from the gather on, its sources and
    # MQALayer.forward's attention core, on the live batch. The cp gathers start
    # as MQALayer._start_cp_prefill_gathers starts them before q_b.
    forward_batch = _live.forward_batch
    attn_backend = get_attn_backend()
    actual_rows = _live.actual_rows
    is_padded = actual_rows is not None and actual_rows < o.shape[0]
    if is_padded:
        if actual_rows <= 0:
            raise RuntimeError(
                f"Padded HEAD graph received invalid actual_rows={actual_rows} "
                f"(bucket={o.shape[0]})"
            )
        x = x[:actual_rows]
        q_lora = q_lora[:actual_rows]
        kv = kv[:actual_rows]
        positions = positions[:actual_rows]
        q = q[:actual_rows]
        o_live = o[:actual_rows]
    else:
        o_live = o
    finish_kv = finish_projected = None
    if layer.cp_prefill_symm:
        finish_kv = start_cp_kv_gather(kv=kv, forward_batch=forward_batch)
        if layer.compress_ratio in (1, 2) and attn_backend.cp_low_ratio_compressor_runs(
            layer, forward_batch
        ):
            finish_projected = start_cp_compressor_gather(
                compressor=layer.compressor, x=x, forward_batch=forward_batch
            )
    kv = (
        finish_kv()
        if finish_kv is not None
        else cp_materialize_global_token_order(
            kv, forward_batch, torch.cuda.current_stream()
        )
    )
    tail = attn_backend.forward_metadata.late_layer_tail
    kv_len = kv.total_tokens if hasattr(kv, "total_tokens") else kv.shape[0]
    global_positions = (
        tail.pos_global if tail is not None else forward_batch.positions[:kv_len]
    )
    get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=layer.layer_id,
        swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
        kv=kv,
        kv_weight=layer.kv_norm.weight.data,
        eps=layer.eps,
        freqs_cis=layer.freqs_cis,
        positions=global_positions,
    )
    del kv
    if layer.compress_ratio in (1, 2) and (
        layer.compressor is not None or layer.indexer is not None
    ):
        attn_backend.forward_low_ratio_sources(
            layer=layer,
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            cp_projected=None if finish_projected is None else finish_projected(),
        )
    else:
        if layer.indexer is not None:
            layer.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                q_lora_quant=None,
            )
        if layer.compressor is not None:
            attn_backend.forward_core_compressor(
                x, forward_batch, layer.layer_id, layer.compressor
            )
    from sglang.srt.layers.cp.interleave import cp_sub8_local_logical_tokens

    num_local = cp_sub8_local_logical_tokens(forward_batch)
    if num_local == 0:
        # All CP collectives, SWA/compressed KV stores, and indexers above ran
        # in lockstep. Skip rank-local FlashMLA on empty logical ranks so
        # all-zero topk_length / all--1 indices never crash or emit NaNs.
        o.zero_()
        return
    out = attn_backend.forward(
        q=q,
        k=q,
        v=q,
        layer=layer.attn_mqa,
        forward_batch=forward_batch,
        compress_ratio=layer.compress_ratio,
        attn_sink=attn_sink,
        save_kv_cache=False,
    )
    if out.dtype != o_live.dtype or out.numel() != o_live.numel():
        raise RuntimeError(
            f"CP attention returned {out.dtype} {tuple(out.shape)}, the graph "
            f"holds {o_live.dtype} {tuple(o_live.shape)}"
        )
    o_live.view(out.shape).copy_(out)
    if is_padded:
        o[actual_rows:].zero_()
    if num_local is not None and 0 < num_local < o_live.shape[0]:
        o_live[num_local:].zero_()


def _no_op(*args, **kwargs) -> None:
    return None


cp_attention = eager_on_graph(_cp_attention, capture_stub=_no_op)


def _drain_pending_cp_gather(finish_fn: Optional[Callable]) -> None:
    """Locally join a pending ``CpPrefillSymm`` copy-engine stream on error.

    Never invokes NCCL fallback closures (which carry no ``_cp_symm_stream``),
    avoiding any single-rank collective entry during exception unwinding.
    If ``wait_stream`` fails, falls back to blocking stream/device synchronize;
    if cleanup still fails, raises fail-closed so buffer-lifetime violations are
    never silently swallowed.
    """
    if finish_fn is None:
        return
    stream = getattr(finish_fn, "_cp_symm_stream", None)
    if stream is None:
        return
    try:
        torch.cuda.current_stream().wait_stream(stream)
        return
    except Exception as wait_exc:
        sync_fn = getattr(stream, "synchronize", None)
        if callable(sync_fn):
            try:
                sync_fn()
                return
            except Exception as sync_exc:
                raise RuntimeError(
                    "Failed to drain pending CpPrefillSymm stream after "
                    f"wait_stream error ({wait_exc!r}) and stream.synchronize "
                    f"error ({sync_exc!r})"
                ) from sync_exc
        cuda_sync = getattr(torch.cuda, "synchronize", None)
        if callable(cuda_sync):
            try:
                cuda_sync()
                return
            except Exception as dev_sync_exc:
                raise RuntimeError(
                    "Failed to drain pending CpPrefillSymm stream after "
                    f"wait_stream error ({wait_exc!r}) and cuda.synchronize "
                    f"error ({dev_sync_exc!r})"
                ) from dev_sync_exc
        raise RuntimeError(
            "Failed to drain pending CpPrefillSymm stream: "
            f"wait_stream failed ({wait_exc!r}) and no synchronize fallback available"
        ) from wait_exc


def _cp_attention_overlap_q_woa(
    layer, x, q_lora, kv, positions, attn_sink, o_fp8, o_scale
) -> None:
    """W36 Option A+ HEAD break: start CP KV + compressor gathers FIRST, overlap
    deferred ``_compute_q_b`` on live rows while copy engines pull peer shards,
    then run ``wo_a_rope_quant_block32_rows`` directly into fixed-address graph
    ``(o_fp8, o_scale)`` bridge tensors with zero ``o_live.copy_``."""
    from sglang.kernels.ops.attention.dsv4.wo_a_rope_quant import (
        wo_a_rope_quant_block32_rows,
    )
    from sglang.srt.layers.cp.interleave import cp_sub8_local_logical_tokens

    forward_batch = _live.forward_batch
    attn_backend = get_attn_backend()
    bucket_rows = int(o_fp8.shape[0])
    actual_rows = _live.actual_rows
    if actual_rows is not None and (actual_rows <= 0 or actual_rows > bucket_rows):
        raise RuntimeError(
            f"W36 HEAD overlap graph received invalid actual_rows={actual_rows} "
            f"(bucket={bucket_rows})"
        )
    is_padded = actual_rows is not None and actual_rows < bucket_rows
    live_rows = int(actual_rows) if is_padded else bucket_rows
    if is_padded:
        x = x[:live_rows]
        q_lora = q_lora[:live_rows]
        kv = kv[:live_rows]
        positions = positions[:live_rows]

    finish_kv = None
    finish_projected = None
    q = None
    try:
        if layer.cp_prefill_symm:
            finish_kv = start_cp_kv_gather(kv=kv, forward_batch=forward_batch)
            if layer.compress_ratio in (
                1,
                2,
            ) and attn_backend.cp_low_ratio_compressor_runs(layer, forward_batch):
                finish_projected = start_cp_compressor_gather(
                    compressor=layer.compressor, x=x, forward_batch=forward_batch
                )
        # Overlap wq_b + q_rope behind in-flight CpPrefillSymm KV/compressor pulls.
        q = layer._compute_q_b(q_lora, positions, None, defer_rope=False)

        if finish_kv is not None:
            kv_global = finish_kv()
            finish_kv = None
        else:
            kv_global = cp_materialize_global_token_order(
                kv, forward_batch, torch.cuda.current_stream()
            )
        tail = attn_backend.forward_metadata.late_layer_tail
        kv_len = (
            kv_global.total_tokens
            if hasattr(kv_global, "total_tokens")
            else kv_global.shape[0]
        )
        global_positions = (
            tail.pos_global if tail is not None else forward_batch.positions[:kv_len]
        )
        get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=layer.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv_global,
            kv_weight=layer.kv_norm.weight.data,
            eps=layer.eps,
            freqs_cis=layer.freqs_cis,
            positions=global_positions,
        )
        del kv_global
        if layer.compress_ratio in (1, 2) and (
            layer.compressor is not None or layer.indexer is not None
        ):
            cp_proj = None
            if finish_projected is not None:
                cp_proj = finish_projected()
                finish_projected = None
            attn_backend.forward_low_ratio_sources(
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                cp_projected=cp_proj,
            )
        else:
            if finish_projected is not None:
                finish_projected()
                finish_projected = None
            if layer.indexer is not None:
                layer.indexer(
                    x=x,
                    q_lora=q_lora,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    q_lora_quant=None,
                )
            if layer.compressor is not None:
                attn_backend.forward_core_compressor(
                    x, forward_batch, layer.layer_id, layer.compressor
                )
    except BaseException as exc:
        drain_errors: List[BaseException] = []
        seen_stream_ids: set[int] = set()
        for pending_fn in (finish_kv, finish_projected):
            stream = getattr(pending_fn, "_cp_symm_stream", None)
            if stream is None:
                continue
            sid = id(stream)
            if sid in seen_stream_ids:
                continue
            seen_stream_ids.add(sid)
            try:
                _drain_pending_cp_gather(pending_fn)
            except BaseException as drain_exc:
                drain_errors.append(drain_exc)
        if drain_errors:
            raise RuntimeError(
                f"W36 CP attention unwind failed to drain {len(drain_errors)} "
                f"pending symmetric gather stream(s) while handling {exc!r}: "
                f"{drain_errors[0]!r}"
            ) from exc
        raise

    num_local = cp_sub8_local_logical_tokens(forward_batch)
    if num_local == 0:
        # All CP collectives, SWA/compressed KV stores, and indexers above ran
        # in lockstep. Skip rank-local FlashMLA on empty logical ranks and zero
        # the pre-quantized bridge cleanly with neutral finite FP32 scales.
        del q
        o_fp8.zero_()
        o_scale.fill_(_W36_WO_A_ZERO_ROW_SCALE)
        return

    out = attn_backend.forward(
        q=q,
        k=q,
        v=q,
        layer=layer.attn_mqa,
        forward_batch=forward_batch,
        compress_ratio=layer.compress_ratio,
        attn_sink=attn_sink,
        save_kv_cache=False,
    )
    del q

    expected_heads = int(layer.n_local_heads)
    expected_vdim = int(layer.attn_mqa.v_head_dim)
    expected_cols = expected_heads * expected_vdim
    if (
        out.dtype != torch.bfloat16
        or out.numel() != live_rows * expected_cols
        or tuple(o_fp8.shape) != (bucket_rows, expected_cols)
    ):
        raise RuntimeError(
            f"W36 CP attention returned {out.dtype} {tuple(out.shape)}, expected "
            f"bfloat16 ({live_rows}, {expected_heads}, {expected_vdim}) for "
            f"o_fp8 {tuple(o_fp8.shape)}"
        )
    if out.ndim == 3 and tuple(out.shape) == (
        live_rows,
        expected_heads,
        expected_vdim,
    ):
        out_3d = out
    else:
        out_3d = out.contiguous().view(live_rows, expected_heads, expected_vdim)
    if out_3d.stride(2) != 1 or out_3d.stride(1) != expected_vdim:
        out_3d = out_3d.contiguous()

    valid_rows = live_rows
    if num_local is not None and 0 < num_local < live_rows:
        valid_rows = int(num_local)

    wo_a_rope_quant_block32_rows(
        out_3d[:valid_rows],
        layer.freqs_cis,
        positions[:valid_rows],
        out=o_fp8[:valid_rows],
        scale=o_scale[:valid_rows],
    )
    del out_3d, out
    if valid_rows < bucket_rows:
        o_fp8[valid_rows:].zero_()
        o_scale[valid_rows:].fill_(_W36_WO_A_ZERO_ROW_SCALE)


cp_attention_overlap_q_woa = eager_on_graph(
    _cp_attention_overlap_q_woa, capture_stub=_no_op
)


def _cp_tail_indexer(layer, x, q_lora, positions, out_page_indices) -> None:
    """Eager break for the 5 dynamic-context TAIL indexer layers (L20/24/28/32/36).

    Writes the live top-k pool slots directly into ``out_page_indices``, the
    static buffer captured by the following in-graph ``flash_mla_with_kvcache``
    layers. Under bucketed padded TAIL replay (``_live.actual_rows < bucket``),
    zeros/masks the padded suffix ``[actual_rows:]`` to ``-1`` and exposes a
    zero-copy ``[:actual_rows]`` view so downstream shape checks against
    ``core.sparse_raw_indices`` remain exact.
    """
    forward_batch = _live.forward_batch
    attn_backend = get_attn_backend()
    meta = attn_backend.forward_metadata
    tail = meta.late_layer_tail
    q_lens_cpu = tail.local_lens_cpu
    num_local = sum(q_lens_cpu)
    core = meta.core_metadata
    attr = f"c{layer.compress_ratio}_sparse_page_indices"
    saved_page_indices = getattr(core, attr)
    live_rows = _live.actual_rows
    if live_rows is not None and live_rows < out_page_indices.shape[0]:
        if live_rows <= 0:
            raise RuntimeError(
                f"Padded TAIL graph received invalid actual_rows={live_rows} "
                f"(bucket={out_page_indices.shape[0]})"
            )
        clear_from = min(max(0, num_local), live_rows)
        out_page_indices[clear_from:].fill_(-1)
        live_page_view = out_page_indices[:live_rows]
    else:
        live_page_view = out_page_indices
    setattr(core, attr, live_page_view)
    try:
        attn_backend._low_ratio_index_topk(
            layer,
            x[:num_local],
            q_lora[:num_local],
            None,
            positions[:num_local].to(torch.int64),
            forward_batch,
            rows_per_request=q_lens_cpu,
        )
    finally:
        setattr(core, attr, saved_page_indices)


cp_tail_indexer = eager_on_graph(_cp_tail_indexer, capture_stub=_no_op)


def cp_tail_attention_inline(
    layer, x, q_lora, kv, positions, attn_q, attn_sink
) -> torch.Tensor:
    """In-graph TAIL attention: SWA KV all-gather + reorder + fused store +
    optional indexer-only break + ``flash_mla_with_kvcache`` returning ``o``
    directly with zero ``o.copy_``."""
    tail_bufs = _live.tail_bufs
    assert tail_bufs is not None
    attn_backend = get_attn_backend()
    pool = get_token_to_kv_pool()

    from sglang.kernels.ops.attention.dsv4.w14_p_zero_copy_rope import (
        RankMajorGathered,
        can_use_w14_p_zero_copy_for_device,
    )

    gathered = attn_cp_interleave_gather(kv)
    if (
        gathered.is_cuda
        and tail_bufs.gather_index is not None
        and can_use_w14_p_zero_copy_for_device(gathered.device)
    ):
        kv_global: Any = RankMajorGathered(
            gathered=gathered,
            total_tokens=int(tail_bufs.gather_index.shape[0]),
            cp_size=get_parallel().attn_cp_size,
            physical_rank_len=int(kv.shape[0]),
            gather_index=tail_bufs.gather_index,
        )
    else:
        kv_global = gathered.index_select(0, tail_bufs.gather_index)
    pool.set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=layer.layer_id,
        swa_loc=tail_bufs.swa_out_cache_loc,
        kv=kv_global,
        kv_weight=layer.kv_norm.weight.data,
        eps=layer.eps,
        freqs_cis=layer.freqs_cis,
        positions=tail_bufs.pos_global,
    )
    del gathered, kv_global

    ratio = layer.compress_ratio
    extra_k_cache = None
    extra_indices = None
    extra_topk_lengths = None
    if ratio != 0:
        extra_page_indices = tail_bufs.extra_page_indices[ratio]
        if layer.indexer is not None:
            cp_tail_indexer(layer, x, q_lora, positions, extra_page_indices)
        extra_k_cache = pool.get_extra_key_buffer(layer.layer_id)
        extra_page_size = pool.get_extra_key_page_size(layer.layer_id)
        extra_total_dim = pool.get_extra_key_bytes_per_token(layer.layer_id)
        extra_k_cache = extra_k_cache[:, : extra_page_size * extra_total_dim].view(
            extra_k_cache.shape[0], extra_page_size, 1, extra_total_dim
        )
        extra_indices = extra_page_indices.unsqueeze(1)
        extra_topk_lengths = tail_bufs.extra_topk_lengths[ratio]

    swa_k_cache = pool.get_swa_key_buffer_radix(layer.layer_id)
    swa_kv_page_size = pool.get_swa_key_page_size()
    k_cache_total_dim = pool.get_swa_key_bytes_per_token()
    swa_k_cache = swa_k_cache[:, : swa_kv_page_size * k_cache_total_dim].view(
        swa_k_cache.shape[0], swa_kv_page_size, 1, k_cache_total_dim
    )
    q = attn_q.unsqueeze(1) if attn_q.ndim == 3 else attn_q
    o = attn_backend._flash_mla_with_kvcache(
        q=q,
        k_cache=swa_k_cache,
        head_dim_v=attn_backend.head_dim_v,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=tail_bufs.sched_metas[ratio],
        softmax_scale=attn_backend.softmax_scale,
        is_fp8_kvcache=True,
        indices=tail_bufs.swa_page_indices.unsqueeze(1),
        topk_length=tail_bufs.swa_topk_lengths,
        attn_sink=attn_sink,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_lengths,
    )[0]
    return o.squeeze(1)


def _engram_lookup(engram, x, hash_ids, input_ids, out) -> None:
    actual_rows = _live.actual_rows
    if actual_rows is not None and actual_rows < out.shape[0]:
        if actual_rows <= 0:
            raise RuntimeError(
                f"Padded HEAD graph received invalid actual_rows={actual_rows} "
                f"(bucket={out.shape[0]})"
            )
        out[:actual_rows].copy_(
            engram(
                x[:actual_rows],
                hash_ids[:actual_rows],
                _live.forward_batch,
                input_ids=input_ids[:actual_rows],
                cp_all_tokens=True,
            )
        )
        out[actual_rows:].zero_()
        return
    out.copy_(
        engram(
            x, hash_ids, _live.forward_batch, input_ids=input_ids, cp_all_tokens=True
        )
    )


engram_lookup = eager_on_graph(_engram_lookup, capture_stub=_no_op)


def _write_dspark_aux(residual, tail, packer) -> None:
    from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

    aux = residual if tail is None else tail.rows(residual)
    mhc_stream_mean(aux, out=packer.slot(aux[:, 0]))


def _dspark_aux(residual, use_tail_rows: bool) -> None:
    actual_rows = _live.actual_rows
    if actual_rows is not None and actual_rows < residual.shape[0]:
        if actual_rows <= 0:
            raise RuntimeError(
                f"Padded HEAD graph received invalid actual_rows={actual_rows} "
                f"(bucket={residual.shape[0]})"
            )
        residual = residual[:actual_rows]
    _write_dspark_aux(residual, _live.tail if use_tail_rows else None, _live.packer)


dspark_aux = eager_on_graph(_dspark_aux, capture_stub=_no_op)


# ---------------------------------------------------------------------------
# The mHC state crossing a range boundary, as graph inputs and outputs
# ---------------------------------------------------------------------------


def flatten_state(state: HcState) -> tuple:
    """The state's tensors and the structure `rebuild_state` needs; the structure
    is part of the graph key."""
    assert isinstance(state.streams, torch.Tensor), "prefill graphs are CUDA only"
    leaves = [state.streams]
    if state.pre is not None:
        leaves.append(state.pre)
    input_kind = None
    if isinstance(state.input, (HcNormed, HcCombined)):
        input_kind = type(state.input)
        leaves.append(state.input.rows)
    elif isinstance(state.input, HcQuantized):
        pair = state.input.pair
        input_kind = (HcQuantized, type(pair), len(pair))
        leaves.extend((state.input.rows, *pair))
    elif state.input is not None:
        raise TypeError(f"unsupported mHC input {type(state.input)}")
    num_stats = None if state.stats is None else len(state.stats)
    if num_stats is not None:
        leaves.extend(state.stats)
    return leaves, (state.pre is not None, input_kind, num_stats)


def rebuild_state(leaves: List[torch.Tensor], spec: tuple) -> HcState:
    has_pre, input_kind, num_stats = spec
    it = iter(leaves)
    streams = next(it)
    pre = next(it) if has_pre else None
    hc_input = None
    if input_kind in (HcNormed, HcCombined):
        hc_input = input_kind(next(it))
    elif input_kind is not None:
        _, pair_type, pair_len = input_kind
        rows = next(it)
        pair = [next(it) for _ in range(pair_len)]
        hc_input = HcQuantized(
            rows, pair_type(*pair) if pair_type is not tuple else tuple(pair)
        )
    stats = None if num_stats is None else tuple(next(it) for _ in range(num_stats))
    return HcState(streams, pre, hc_input, stats)


# ---------------------------------------------------------------------------
# The layers of one range, as the model's layer loop runs them
# ---------------------------------------------------------------------------


class _RangeArgs(NamedTuple):
    start: int
    end: int
    # The range ends at the bounded-replay switch, which reads the state the way
    # the loop's iteration at the switch materializes it.
    ends_at_switch: bool
    state_spec: tuple
    num_state: int


def _run_range(
    model,
    args: _RangeArgs,
    tensors: List[Optional[torch.Tensor]],
    *,
    forward_batch: ForwardBatch,
    tail: Optional[LateLayerTail],
    capture_dspark: bool,
    packer,
    capturing: bool,
    aux_outputs: Optional[List[torch.Tensor]] = None,
) -> tuple:
    """Layers [start, end) of a prefill-CP forward, as
    DeepseekV4Model._forward_layers_hc_pre_from_prev runs them on CUDA; with
    ``capturing`` the Engram lookup and the DSpark aux capture are breaks."""
    n = args.num_state
    state = rebuild_state(tensors[:n], args.state_spec)
    positions, input_ids, input_ids_global, hash_ids = tensors[n:]
    if input_ids_global is None:
        input_ids_global = input_ids
    hidden_states = residual_batch.set_written(state, forward_batch)
    try:
        for i in range(args.start, args.end):
            layer = model.layers[i]
            dspark = capture_dspark and i in model.dspark_layers_to_capture
            if layer.engram is not None or dspark:
                hidden_states = state = _materialize(
                    model, i, hidden_states, input_ids, input_ids_global, forward_batch
                )
            if layer.engram is not None:
                hash_cols = hash_ids[:, layer.engram.layer_hash_index]
                peer_engram_inline = False
                if capturing:
                    import os

                    peer = getattr(layer.engram.embed, "peer", None)
                    peer_engram_inline = (
                        os.getenv("SGLANG_OPT_DSV4_SM90_INDEXER_SLIM", "0")
                        .strip()
                        .lower()
                        in ("1", "true", "yes", "on")
                        and peer is not None
                        and getattr(peer, "ready", True)
                        and not getattr(
                            layer.engram.embed, "staged_by_scheduler", False
                        )
                        and getattr(forward_batch, "engram_staged_rows", None) is None
                    )
                if capturing and not peer_engram_inline:
                    residual = torch.empty_like(state.residual)
                    engram_lookup(
                        layer.engram, state.residual, hash_cols, input_ids, residual
                    )
                else:
                    residual = layer.engram(
                        state.residual,
                        hash_cols,
                        forward_batch,
                        input_ids=input_ids,
                        cp_all_tokens=True,
                    )
                state = state.with_residual(residual)
                hidden_states = residual_batch.set_written(state, forward_batch)
            if dspark:
                use_tail_rows = tail is not None and i < model.late_layer_start
                if capturing:
                    if aux_outputs is not None and not use_tail_rows:
                        from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                        aux_outputs.append(mhc_stream_mean(state.residual))
                    else:
                        dspark_aux(state.residual, use_tail_rows)
                else:
                    _write_dspark_aux(
                        state.residual, tail if use_tail_rows else None, packer
                    )
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                )
        if args.ends_at_switch:
            state = _materialize(
                model,
                args.end,
                hidden_states,
                input_ids,
                input_ids_global,
                forward_batch,
            )
        else:
            state = residual_batch.read_output(
                hidden_states, forward_batch, hc_boundary.FinalRead(), None
            )
            state = state.materialized(model.layers[args.end - 1].hc_cfg)
    finally:
        residual_batch.clear(forward_batch)
    return flatten_state(state)


def _materialize(model, i, hidden_states, input_ids, input_ids_global, batch):
    call = hc_boundary.LayerCall(input_ids, input_ids_global)
    next_boundary = (
        hc_boundary.HcRead(model.layers[i], True).bind(batch, call).next_boundary
    )
    return hc_boundary.materialize(hidden_states, batch, next=next_boundary)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _padded_input_shape(
    t: torch.Tensor,
    *,
    bucket_rows: int,
    cp_size: int,
    is_global_ids: bool,
) -> Tuple[int, ...]:
    lead = cp_size * bucket_rows if is_global_ids else bucket_rows
    return (lead, *t.shape[1:])


def _copy_padded_input(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    actual_rows: int,
    bucket_rows: int,
    cp_size: int,
    is_global_ids: bool,
) -> None:
    """Copy unpadded ``src`` into bucket-sized ``dst`` with zero-padded tails.

    For rank-major ``input_ids_global`` of shape ``[cp_size * actual_rows, ...]``,
    pads each CP rank's slice independently into ``[cp_size, bucket_rows, ...]``
    so rank ``p``'s token IDs stay 1-to-1 aligned with ``attn_cp_interleave_gather``.
    """
    if actual_rows == bucket_rows:
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
        return
    if is_global_ids:
        dst_2d = dst.view(cp_size, bucket_rows, *src.shape[1:])
        src_2d = src.view(cp_size, actual_rows, *src.shape[1:])
        dst_2d[:, :actual_rows].copy_(src_2d)
        dst_2d[:, actual_rows:].zero_()
    else:
        dst[:actual_rows].copy_(src)
        dst[actual_rows:].zero_()


def _can_pad_head_inputs(
    *,
    region: str,
    actual_rows: int,
    bucket_rows: int,
    state_spec: tuple,
    inputs: List[Optional[torch.Tensor]],
    global_ids_slot: int,
    cp_size: int,
) -> bool:
    """Verify strict structural invariants before padding a HEAD graph call."""
    if (
        region != HEAD
        or cp_size <= 1
        or actual_rows <= 0
        or bucket_rows < actual_rows
        # HEAD always enters at layer 0 with materialized HcState(streams) only.
        or state_spec != (False, None, None)
    ):
        return False
    for slot, t in enumerate(inputs):
        if t is None:
            continue
        if t.ndim < 1:
            return False
        expected = cp_size * actual_rows if slot == global_ids_slot else actual_rows
        if t.shape[0] != expected:
            return False
    return True


def _tail_has_engram(model, start: int, end: int) -> bool:
    """Return True if any layer in ``[start, end)`` carries an Engram conv layer."""
    layers = getattr(model, "layers", None)
    if layers is None:
        return False
    for i in range(start, min(end, len(layers))):
        if getattr(layers[i], "engram", None) is not None:
            return True
    return False


def _can_pad_tail_inputs(
    *,
    model,
    start: int,
    end: int,
    region: str,
    actual_rows: int,
    bucket_rows: int,
    state_spec: tuple,
    inputs: List[Optional[torch.Tensor]],
    global_ids_slot: int,
    cp_size: int,
    tail_spec: Optional[tuple],
) -> Optional[bool]:
    """Verify strict structural invariants before padding a TAIL graph call.

    Returns ``global_ids_rank_major`` (``True`` if ``inputs[global_ids_slot]`` is
    rank-major ``[cp_size * actual_rows, ...]``, ``False`` if local ``[actual_rows, ...]``
    or ``None``) when eligible, else ``None`` (fail-closed to eager).
    """
    if (
        region != TAIL
        or cp_size <= 1
        or actual_rows <= 0
        or bucket_rows < actual_rows
        or tail_spec is None
        or _tail_has_engram(model, start, end)
    ):
        return None
    if len(state_spec) != 3 or state_spec[1] not in (None, HcNormed, HcCombined):
        return None
    global_ids_rank_major = False
    for slot, t in enumerate(inputs):
        if t is None:
            continue
        if t.ndim < 1:
            return None
        if slot == global_ids_slot:
            if t.shape[0] == cp_size * actual_rows:
                global_ids_rank_major = True
            elif t.shape[0] == actual_rows:
                global_ids_rank_major = False
            else:
                return None
        elif t.shape[0] != actual_rows:
            return None
    return global_ids_rank_major


def _unpack_pad_ctx(pad_ctx: tuple) -> Tuple[int, int, int, int, Tuple[int, ...], bool]:
    """Unpack 5-tuple (HEAD) or 6-tuple (TAIL/HEAD) pad context."""
    if len(pad_ctx) == 5:
        actual_rows, bucket_rows, cp_size, global_ids_slot, moe_topks = pad_ctx
        return actual_rows, bucket_rows, cp_size, global_ids_slot, moe_topks, True
    (
        actual_rows,
        bucket_rows,
        cp_size,
        global_ids_slot,
        moe_topks,
        global_ids_rank_major,
    ) = pad_ctx
    return (
        actual_rows,
        bucket_rows,
        cp_size,
        global_ids_slot,
        moe_topks,
        bool(global_ids_rank_major),
    )


def _collect_head_moe_topks(model, start: int, end: int) -> Tuple[int, ...]:
    topks = set()
    layers = getattr(model, "layers", None)
    if layers is not None:
        for i in range(start, min(end, len(layers))):
            mlp = getattr(layers[i], "mlp", None)
            cfg = getattr(mlp, "config", None)
            tk = getattr(cfg, "num_experts_per_tok", None)
            if isinstance(tk, int) and tk > 0:
                topks.add(tk)
    return tuple(sorted(topks)) if topks else (6,)


class _Graph:
    __slots__ = (
        "graph",
        "inputs",
        "outputs",
        "out_spec",
        "replays",
        "last_use",
        "tail_bufs",
        "aux_outputs",
        "head_pad_buf",
        "bucket_rows",
        "cp_size",
    )

    def __init__(
        self,
        graph,
        inputs,
        outputs,
        out_spec,
        *,
        tail_bufs: Optional[_TailAttnBuffers] = None,
        aux_outputs: Tuple[torch.Tensor, ...] = (),
        head_pad_buf: Optional[torch.Tensor] = None,
        bucket_rows: Optional[int] = None,
        cp_size: int = 1,
    ):
        self.graph = graph
        self.inputs = inputs
        self.outputs = outputs
        self.out_spec = out_spec
        self.replays = 0
        self.last_use = 0
        self.tail_bufs = tail_bufs
        self.aux_outputs = aux_outputs
        self.head_pad_buf = head_pad_buf
        self.bucket_rows = bucket_rows
        self.cp_size = cp_size


class _Stats:
    __slots__ = ("eager", "captured", "replayed", "failed", "low_memory")

    def __init__(self):
        self.eager = self.captured = self.replayed = 0
        self.failed = self.low_memory = 0

    def __repr__(self):
        return " ".join(f"{name}={getattr(self, name)}" for name in self.__slots__)


# body(tensors, capturing) -> (output state leaves, output state spec)
Body = Callable[[List[Optional[torch.Tensor]], bool], tuple]


class PrefillGraphRunner:
    """Per-model cache of layer-range graphs. Every decision is a function of the
    shapes, the key and collective votes, so all ranks take the same path."""

    def __init__(
        self,
        *,
        max_rows: Dict[str, int],
        max_graphs: int = _MAX_GRAPHS,
        warmup: int = _WARMUP,
        min_free_bytes: int = _MIN_FREE_BYTES,
        extra_head_rows: frozenset[int] = frozenset(),
        extra_head_max_rows: int = 0,
        extra_head_warmup: Optional[int] = None,
        extra_head_max_graphs: int = 2,
        extra_head_min_free_bytes: Optional[int] = None,
        padded_head_buckets: Tuple[int, ...] = (),
        padded_head_warmup: Optional[int] = None,
        padded_head_min_free_bytes: Optional[int] = None,
        padded_head_post_min_free_bytes: Optional[int] = None,
        padded_head_moe_mask: bool = True,
        head_moe_topks: Optional[Tuple[int, ...]] = None,
        padded_tail_buckets: Tuple[int, ...] = (),
        padded_tail_warmup: Optional[int] = None,
        padded_tail_min_free_bytes: Optional[int] = None,
        padded_tail_post_min_free_bytes: Optional[int] = None,
        padded_tail_moe_mask: bool = True,
        tail_moe_topks: Optional[Tuple[int, ...]] = None,
        padded_tail_online_capture: bool = True,
        padded_tail_always_consensus: bool = False,
        padded_tail_max_graphs: Optional[int] = None,
        padded_tail_expect_precapture: bool = False,
        tail_norm_threshold_rows: Optional[int] = None,
        tail_max_chunk_tokens: int = 0,
        device_name: str = "",
        enable_prefill_cp: bool = False,
        cp_size: int = 1,
        w36_head_overlap_q_woa: bool = False,
        w36_hw_agreed: bool = False,
        w36_skew_fallbacks: int = 0,
        head_layer_end: int = 20,
    ) -> None:
        self.max_rows = max_rows
        self.max_graphs = max_graphs
        self.warmup = warmup
        self.min_free_bytes = min_free_bytes
        self.extra_head_rows = frozenset(extra_head_rows)
        self.extra_head_max_rows = extra_head_max_rows
        self.extra_head_warmup = (
            max(warmup, extra_head_warmup)
            if extra_head_warmup is not None
            else max(warmup, 2)
        )
        self.extra_head_max_graphs = max(1, extra_head_max_graphs)
        self.extra_head_min_free_bytes = (
            max(min_free_bytes, extra_head_min_free_bytes)
            if extra_head_min_free_bytes is not None
            else max(min_free_bytes, 4 << 30)
        )
        head_cap = max_rows.get(HEAD, 0)
        self.device_name = device_name
        self.enable_prefill_cp = bool(enable_prefill_cp)
        self.cp_size = int(cp_size)
        self.padded_head_buckets: Tuple[int, ...] = tuple(
            sorted(b for b in padded_head_buckets if b > head_cap)
        )
        self.padded_head_warmup = (
            max(1, padded_head_warmup)
            if padded_head_warmup is not None
            else max(1, warmup)
        )
        self.padded_head_min_free_bytes = (
            max(min_free_bytes, padded_head_min_free_bytes)
            if padded_head_min_free_bytes is not None
            else max(min_free_bytes, 4 << 30)
        )
        self.padded_head_post_min_free_bytes = (
            max(min_free_bytes, padded_head_post_min_free_bytes)
            if padded_head_post_min_free_bytes is not None
            else self.padded_head_min_free_bytes
        )
        self.padded_head_moe_mask = bool(padded_head_moe_mask)
        self._head_moe_topks: Optional[Tuple[int, ...]] = head_moe_topks
        # Explicit per-bucket lifecycle state machine:
        # UNPREPARED -> PREPARED -> CAPTURED -> VALIDATED | DISABLED.
        self.padded_head_bucket_states: Dict[int, str] = {
            b: BUCKET_UNPREPARED for b in self.padded_head_buckets
        }
        self._padded_head_prepared_passes: Dict[int, int] = {}
        self._padded_head_precapture_active: bool = False
        tail_cap = max_rows.get(TAIL, 0)
        self.padded_tail_buckets: Tuple[int, ...] = tuple(
            sorted(b for b in padded_tail_buckets if 0 < b <= tail_cap)
        )
        self.padded_tail_warmup = (
            max(1, padded_tail_warmup)
            if padded_tail_warmup is not None
            else max(1, warmup)
        )
        self.padded_tail_min_free_bytes = (
            max(min_free_bytes, padded_tail_min_free_bytes)
            if padded_tail_min_free_bytes is not None
            else self.padded_head_min_free_bytes
        )
        self.padded_tail_post_min_free_bytes = (
            max(min_free_bytes, padded_tail_post_min_free_bytes)
            if padded_tail_post_min_free_bytes is not None
            else self.padded_head_post_min_free_bytes
        )
        self.padded_tail_moe_mask = bool(padded_tail_moe_mask)
        self._tail_moe_topks: Optional[Tuple[int, ...]] = tail_moe_topks
        self.padded_tail_online_capture: bool = bool(padded_tail_online_capture)
        # Backing flag for read-only ``padded_tail_always_consensus`` property.
        # Resolved symmetrically across all ranks during startup freeze and
        # voted in ``capture_mode_bits`` on every non-frozen entry.
        self._padded_tail_always_consensus: bool = bool(padded_tail_always_consensus)
        self.padded_tail_max_graphs: int = (
            max(1, int(padded_tail_max_graphs))
            if padded_tail_max_graphs is not None
            else max(len(self.padded_tail_buckets) * 2 + 8, 48)
        )
        self._tail_norm_threshold_rows: Optional[int] = (
            int(tail_norm_threshold_rows)
            if tail_norm_threshold_rows is not None
            else (sm90_hc_rows(device_name).post_combine_norm_min if device_name else None)
        )
        self._tail_min_normed_rows: Optional[int] = _tail_min_normed_rows(
            cp_size=self.cp_size,
            norm_threshold_rows=self._tail_norm_threshold_rows,
            max_chunk_tokens=tail_max_chunk_tokens,
        )
        # Exact graph_key lifecycle state machine for H200 padded TAIL graphs
        # (keyed by full graph_key = (TAIL, bucket_rows, key, input_sig) so an
        # HcCombined validation ticket can NEVER authorize an uncaptured HcNormed
        # or mismatched tail_spec/input_sig key):
        #   UNPREPARED -> PREPARED -> CAPTURED -> VALIDATED | DISABLED.
        self._padded_tail_key_states: _FrozenProtectedStateDict = (
            _FrozenProtectedStateDict()
        )
        self._padded_tail_key_prepared_passes: Dict[tuple, int] = {}
        self._padded_tail_graph_keys: set[tuple] = set()
        self._padded_tail_variant_keys: Dict[Tuple[int, str], set[tuple]] = {}
        self._padded_tail_warned_misses: set[tuple] = set()
        self._padded_tail_precapture_active: bool = False
        self._padded_tail_precapture_target: int = 0
        self._padded_tail_precapture_completed: bool = not bool(
            padded_tail_expect_precapture
        )
        # Startup-frozen immutable VALIDATED graph map (8-rank Gloo intersection
        # published ONCE at set_padded_tail_precapture_mode(False)). Exposed as a
        # read-only MappingProxyType and permanently exempt from _evict_lru; the
        # zero-Gloo fast path reads ONLY this immutable proxy (never mutable dicts),
        # making rank-local frozen-key state/graph divergence impossible.
        self._padded_tail_frozen_ready: bool = False
        self._frozen_zero_gloo_enabled: bool = False
        self._frozen_tail_graphs: types.MappingProxyType = types.MappingProxyType({})
        self._frozen_immutable_tail_keys: frozenset[tuple] = frozenset()
        self._frozen_immutable_bucket_variants: types.MappingProxyType = (
            types.MappingProxyType({})
        )
        self._frozen_immutable_variant_buckets: types.MappingProxyType = (
            types.MappingProxyType({})
        )
        self.graphs: Dict[tuple, _Graph] = {}
        self._seen: Dict[tuple, int] = {}
        self._failed: set = set()
        self._buffers: Dict[tuple, torch.Tensor] = {}
        self._clock = 0
        self.stats = _Stats()
        self._pending_tail_spec: Optional[tuple] = None
        self._pending_aux: Optional[List[torch.Tensor]] = None
        self._pending_head_pad_cfg: Optional[tuple] = None
        self._pending_head_model_slice: Optional[tuple] = None
        self._pending_tail_pad_cfg: Optional[tuple] = None
        self._w36_head_overlap_q_woa_effective: bool = bool(w36_head_overlap_q_woa)
        self._w36_hw_agreed: bool = bool(w36_hw_agreed and w36_head_overlap_q_woa)
        self._w36_skew_fallbacks: int = int(w36_skew_fallbacks)
        self._w36_head_layer_end: int = min(20, int(head_layer_end))

    @property
    def w36_head_overlap_q_woa_enabled(self) -> bool:
        """Read-only startup 8-rank-agreed W36 HEAD overlap + fused wo_a state."""
        return self._w36_head_overlap_q_woa_effective

    def set_padded_head_precapture_mode(self, enabled: bool) -> None:
        """Toggle startup pre-capture window (enabled only by warmup.py before
        server readiness and unconditionally disabled in ``finally``)."""
        self._padded_head_precapture_active = bool(enabled)

    def validated_padded_head_buckets(self) -> List[int]:
        return [
            b
            for b in self.padded_head_buckets
            if self.padded_head_bucket_states.get(b) == BUCKET_VALIDATED
        ]

    def disabled_padded_head_buckets(self) -> List[int]:
        return [
            b
            for b in self.padded_head_buckets
            if self.padded_head_bucket_states.get(b) == BUCKET_DISABLED
        ]

    def padded_head_status(self) -> Dict[str, Any]:
        """Worker-authoritative capability and per-bucket validation state,
        exposed via ``get_internal_state`` so ``warmup.py`` never initializes
        CUDA in the tokenizer process and never assumes capture succeeded."""
        w36_stats = globals().get("_W36_HEAD_OVERLAP_STATS") or {}
        return {
            "supported": bool(
                self.padded_head_buckets
                and self.device_name == _H200_DEVICE_NAME
                and self.enable_prefill_cp
                and self.cp_size > 1
            ),
            "device_name": self.device_name,
            "enable_prefill_cp": self.enable_prefill_cp,
            "cp_size": self.cp_size,
            "buckets": list(self.padded_head_buckets),
            "warmup": self.padded_head_warmup,
            "moe_mask": self.padded_head_moe_mask,
            "precapture_active": self._padded_head_precapture_active,
            "bucket_states": {
                str(b): self.padded_head_bucket_states.get(b, BUCKET_DISABLED)
                for b in self.padded_head_buckets
            },
            "validated_buckets": self.validated_padded_head_buckets(),
            "disabled_buckets": self.disabled_padded_head_buckets(),
            "w36_head_overlap_q_woa_enabled": bool(
                getattr(self, "_w36_head_overlap_q_woa_effective", False)
            ),
            "w36_attn_symm_min_rows": 1024,
            "w36_head_overlap_activations": int(w36_stats.get("activations", 0)),
            "w36_head_overlap_fallbacks": int(w36_stats.get("fallbacks", 0)),
            "w36_head_overlap_skew_fallbacks": int(
                getattr(self, "_w36_skew_fallbacks", 0)
            ),
        }

    @property
    def padded_tail_always_consensus(self) -> bool:
        """Read-only effective cross-rank-agreed diagnostic consensus mode.

        Preventing rank-local mutation guarantees that once startup freeze
        publishes ``_frozen_zero_gloo_enabled``, no single rank can unilaterally
        flip into ``_all_ranks_min_max()`` while peers take zero-Gloo replay.
        """
        return self._padded_tail_always_consensus

    def _clear_frozen_immutable_tail_keys(self) -> None:
        self._padded_tail_frozen_ready = False
        self._frozen_zero_gloo_enabled = False
        self._frozen_tail_graphs = types.MappingProxyType({})
        self._frozen_immutable_tail_keys = frozenset()
        self._frozen_immutable_bucket_variants = types.MappingProxyType({})
        self._frozen_immutable_variant_buckets = types.MappingProxyType({})
        self._padded_tail_key_states._set_protected_keys(frozenset())

    def _stage_frozen_tail_indices(
        self, frozen_keys: frozenset[tuple]
    ) -> Optional[
        Tuple[
            Dict[tuple, Any],
            Dict[Tuple[int, str], frozenset[tuple]],
            Dict[str, Tuple[int, ...]],
        ]
    ]:
        if not frozen_keys or self._padded_tail_always_consensus:
            return None
        frozen_map = {k: self.graphs[k] for k in frozen_keys if k in self.graphs}
        if len(frozen_map) != len(frozen_keys):
            return None
        bv_map: Dict[Tuple[int, str], List[tuple]] = {}
        by_variant: Dict[str, set[int]] = {}
        for gk in frozen_map:
            b_rows = int(gk[1])
            v_name = _tail_variant_from_graph_key(gk)
            bv_map.setdefault((b_rows, v_name), []).append(gk)
            by_variant.setdefault(v_name, set()).add(b_rows)
        return (
            frozen_map,
            {bv: frozenset(gks) for bv, gks in bv_map.items()},
            {v_name: tuple(sorted(bs)) for v_name, bs in by_variant.items()},
        )

    def _commit_staged_frozen_tail_indices(
        self,
        staged: Tuple[
            Dict[tuple, Any],
            Dict[Tuple[int, str], frozenset[tuple]],
            Dict[str, Tuple[int, ...]],
        ],
    ) -> None:
        frozen_map, bv_frozen, variant_buckets = staged
        self._frozen_tail_graphs = types.MappingProxyType(frozen_map)
        self._frozen_immutable_tail_keys = frozenset(frozen_map.keys())
        self._frozen_immutable_bucket_variants = types.MappingProxyType(bv_frozen)
        self._frozen_immutable_variant_buckets = types.MappingProxyType(
            variant_buckets
        )
        self._padded_tail_key_states._set_protected_keys(
            self._frozen_immutable_tail_keys
        )
        self._padded_tail_frozen_ready = True
        self._frozen_zero_gloo_enabled = True

    def _rebuild_frozen_tail_indices(self, frozen_keys: frozenset[tuple]) -> None:
        staged = self._stage_frozen_tail_indices(frozen_keys)
        if staged is None:
            self._clear_frozen_immutable_tail_keys()
            return
        self._commit_staged_frozen_tail_indices(staged)

    def _freeze_immutable_tail_keys(self) -> None:
        """One-shot startup 8-rank Gloo intersection consensus for immutable TAIL graphs.

        Runs ONCE when ``set_padded_tail_precapture_mode(False)`` executes
        symmetrically across all workers. Coordinates ``padded_tail_buckets``
        presence, ``always_consensus``, validated key sets, and local index
        materialization across all ranks via a final unanimous readiness
        reduction BEFORE publishing frozen keys on any rank:
          - Even if ``self.padded_tail_buckets`` is locally empty on one rank,
            every rank still joins the consensus collectives so CP8 ranks never
            diverge into a collective hang; any empty-bucket rank forces a
            symmetric clear/fallback across all ranks.
          - If ANY rank has ``always_consensus=True``, ALL ranks symmetrically
            promote ``_padded_tail_always_consensus = True``, clear frozen keys,
            and disable ``_frozen_zero_gloo_enabled``.
          - If ANY rank hits a local exception during gather materialization or
            staged index construction, ALL ranks observe the failed readiness
            vote and symmetrically clear frozen keys to stay on the per-step
            18-field Gloo consensus path (preventing 7-vs-1 collective deadlock).
          - If the final readiness collective itself fails, fail fast instead of
            continuing with unverified rank state.
        """
        local_has_buckets = bool(self.padded_tail_buckets)
        eligible_to_freeze = False
        local_by_token: Dict[str, tuple] = {}
        local_prep_ok = True
        try:
            eligible_to_freeze = bool(
                local_has_buckets
                and self._padded_tail_precapture_completed
                and not self._padded_tail_precapture_active
                and not self._padded_head_precapture_active
            )
            collision = False
            if eligible_to_freeze and not self._padded_tail_always_consensus:
                for gk in self._padded_tail_graph_keys:
                    if (
                        self._padded_tail_key_states.get(gk) == BUCKET_VALIDATED
                        and gk in self.graphs
                    ):
                        tok = _canonical_token(gk)
                        if tok in local_by_token and local_by_token[tok] != gk:
                            collision = True
                            break
                        local_by_token[tok] = gk
            if collision:
                eligible_to_freeze = False
                local_by_token.clear()
        except Exception:  # noqa: BLE001 - still join collectives so peers do not hang
            logger.exception(
                "DSV4 prefill graph padded TAIL startup freeze local key "
                "collection failed; voting fallback across all ranks."
            )
            eligible_to_freeze = False
            local_by_token.clear()
            local_prep_ok = False

        payload = {
            "has_buckets": local_has_buckets,
            "eligible": bool(eligible_to_freeze and local_prep_ok),
            "always_consensus": bool(self._padded_tail_always_consensus),
            "tokens": sorted(local_by_token.keys()),
        }
        gathered = None
        local_ok = local_prep_ok
        try:
            gathered = _all_ranks_gather_object(payload)
        except Exception:  # noqa: BLE001 - coordinate fallback via readiness vote below
            logger.exception(
                "DSV4 prefill graph padded TAIL startup freeze gather failed; "
                "coordinating symmetric fallback across all ranks."
            )
            local_ok = False

        local_force_always_consensus = bool(self._padded_tail_always_consensus)
        all_always_consensus = bool(self._padded_tail_always_consensus)
        per_rank_always_consensus: Optional[List[bool]] = None
        staged = None
        staged_count = 0

        if local_ok:
            try:
                if not gathered or not all(isinstance(p, dict) for p in gathered):
                    local_ok = False
                else:
                    per_rank_always_consensus = [
                        bool(p.get("always_consensus") is True) for p in gathered
                    ]
                    if any(per_rank_always_consensus):
                        local_force_always_consensus = True
                        all_always_consensus = all(per_rank_always_consensus)
                        local_ok = False
                    elif not all(p.get("has_buckets") is True for p in gathered) or not all(
                        p.get("eligible") is True for p in gathered
                    ):
                        local_ok = False
                    else:
                        token_sets = [set(p.get("tokens") or ()) for p in gathered]
                        common_tokens = (
                            set.intersection(*token_sets) if token_sets else set()
                        )
                        frozen_keys = frozenset(
                            local_by_token[tok]
                            for tok in common_tokens
                            if tok in local_by_token
                        )
                        if len(frozen_keys) != len(common_tokens):
                            local_ok = False
                        elif frozen_keys:
                            staged = self._stage_frozen_tail_indices(frozen_keys)
                            if staged is None:
                                local_ok = False
                            else:
                                staged_count = len(staged[0])
                        else:
                            staged = None
                            staged_count = 0
            except Exception:  # noqa: BLE001 - coordinate fallback via readiness vote below
                logger.exception(
                    "DSV4 prefill graph padded TAIL startup freeze index staging "
                    "failed; coordinating symmetric fallback across all ranks."
                )
                local_ok = False
                staged = None
                staged_count = 0

        # Final unanimous readiness vote BEFORE publishing frozen keys on ANY rank.
        # Slot 0: local readiness (1 iff staged snapshot is complete and ready).
        # Slot 1: any rank requiring always_consensus=True.
        # Slot 2: staged frozen key count (must match identically across all ranks).
        # Slot 3: local padded_tail_buckets presence (all ranks must agree).
        local_ready = bool(
            local_has_buckets
            and local_ok
            and not local_force_always_consensus
            and staged is not None
        )
        try:
            vote_mins, vote_maxs = _all_ranks_min_max(
                [
                    1 if local_ready else 0,
                    1 if local_force_always_consensus else 0,
                    staged_count if local_ready else 0,
                    1 if local_has_buckets else 0,
                ]
            )
        except Exception as vote_exc:  # noqa: BLE001 - collective error cannot continue split
            self._clear_frozen_immutable_tail_keys()
            logger.error(
                "FATAL: DSV4 prefill graph padded TAIL startup freeze readiness "
                "consensus vote failed; refusing to continue with unverified "
                "rank state: %s",
                vote_exc,
            )
            raise RuntimeError(
                "DSV4 prefill graph padded TAIL startup freeze readiness vote "
                "failed; failing fast to prevent cross-rank collective desync."
            ) from vote_exc

        if vote_maxs[1] > 0:
            if vote_mins[1] == 0 or not all_always_consensus:
                logger.warning(
                    "DSV4 prefill graph padded TAIL always_consensus drift detected "
                    "across ranks during startup freeze (local=%s, per_rank=%s); "
                    "forcing always_consensus=True and disabling zero-Gloo frozen "
                    "fastpath symmetrically across all ranks.",
                    self._padded_tail_always_consensus,
                    per_rank_always_consensus,
                )
            self._padded_tail_always_consensus = True
            self._clear_frozen_immutable_tail_keys()
            return

        if vote_mins[3] == 0:
            if vote_maxs[3] > 0:
                logger.warning(
                    "DSV4 prefill graph padded TAIL bucket configuration drift detected "
                    "across ranks during startup freeze (local_has_buckets=%s); "
                    "clearing frozen keys symmetrically across all ranks.",
                    local_has_buckets,
                )
            self._clear_frozen_immutable_tail_keys()
            return

        if vote_mins[0] == 0 or vote_mins[2] != vote_maxs[2] or vote_mins[2] <= 0:
            if local_ready:
                logger.warning(
                    "DSV4 prefill graph padded TAIL startup freeze rejected by "
                    "cross-rank readiness consensus (min_ready=%d, count_min=%d, "
                    "count_max=%d); clearing frozen keys symmetrically across all ranks.",
                    vote_mins[0],
                    vote_mins[2],
                    vote_maxs[2],
                )
            self._clear_frozen_immutable_tail_keys()
            return

        assert staged is not None
        self._commit_staged_frozen_tail_indices(staged)
        if get_parallel().tp_rank == 0 and self._frozen_immutable_tail_keys:
            logger.info(
                "DSV4 prefill graph padded TAIL frozen immutable fastpath ready: "
                "%d/%d local validated keys frozen across %d ranks "
                "(variants=%s, frozen_zero_gloo=%d, always_consensus=%d)",
                len(self._frozen_immutable_tail_keys),
                len(local_by_token),
                len(gathered) if gathered is not None else 1,
                sorted(
                    f"{b}:{v}" for (b, v) in self._frozen_immutable_bucket_variants
                ),
                int(self._frozen_zero_gloo_enabled),
                int(self._padded_tail_always_consensus),
            )

    def set_padded_tail_precapture_mode(self, enabled: bool) -> None:
        """Toggle startup padded TAIL pre-capture window (unconditionally reset in ``finally``).

        Setting ``enabled=True`` clears any prior frozen snapshot so startup
        pre-capture runs under full 18-field cross-rank Gloo consensus.
        Setting ``enabled=False`` marks startup pre-capture completed on every
        worker symmetrically and publishes the one-shot 8-rank immutable
        ``VALIDATED`` intersection for O(1) zero-Gloo steady-state replay.
        """
        enabled_b = bool(enabled)
        self._padded_tail_precapture_active = enabled_b
        if enabled_b:
            self._clear_frozen_immutable_tail_keys()
        else:
            self._padded_tail_precapture_target = 0
            self._padded_tail_precapture_completed = True
            self._freeze_immutable_tail_keys()

    def set_padded_tail_precapture_target(self, bucket_rows: int) -> None:
        """Force a specific target bucket ``B`` during startup padded TAIL pre-capture
        (``0`` clears the override back to smallest-bucket selection)."""
        target = int(bucket_rows)
        if target < 0 or (target > 0 and target not in self.padded_tail_buckets):
            raise ValueError(
                f"Invalid padded TAIL precapture target={target} "
                f"(configured buckets={list(self.padded_tail_buckets)})"
            )
        self._padded_tail_precapture_target = target

    def expected_padded_tail_variants(self, bucket_rows: int) -> Tuple[str, ...]:
        """Expected mHC boundary variants for startup pre-capture of ``bucket_rows``.

        On H200 CP8 (``post_combine_norm_min=512``, ``SWA_WINDOW=128``), buckets
        ``< 16`` pre-capture ``HcCombined`` (and online ``HcNormed`` with ``< 16``
        rows seamlessly replays on validated ``bucket >= 16``), while buckets
        ``>= 16`` pre-capture BOTH ``HcCombined`` and ``HcNormed``.
        """
        if (
            self._tail_min_normed_rows is not None
            and bucket_rows >= self._tail_min_normed_rows
        ):
            return ("HcCombined", "HcNormed")
        return ("HcCombined",)

    def _register_padded_tail_key(self, bucket_rows: int, graph_key: tuple) -> str:
        variant = _tail_variant_from_graph_key(graph_key)
        self._padded_tail_graph_keys.add(graph_key)
        self._padded_tail_variant_keys.setdefault((bucket_rows, variant), set()).add(
            graph_key
        )
        return variant

    def _padded_tail_variant_state(self, bucket_rows: int, variant: str) -> str:
        keys = self._padded_tail_variant_keys.get((bucket_rows, variant), ())
        if not keys:
            return BUCKET_UNPREPARED
        if any(
            k in self._frozen_tail_graphs
            or (
                self._padded_tail_key_states.get(k) == BUCKET_VALIDATED
                and k in self.graphs
            )
            for k in keys
        ):
            return BUCKET_VALIDATED
        if any(self._padded_tail_key_states.get(k) == BUCKET_CAPTURED for k in keys):
            return BUCKET_CAPTURED
        if any(self._padded_tail_key_states.get(k) == BUCKET_PREPARED for k in keys):
            return BUCKET_PREPARED
        if all(self._padded_tail_key_states.get(k) == BUCKET_DISABLED for k in keys):
            return BUCKET_DISABLED
        return BUCKET_UNPREPARED

    def _padded_tail_bucket_summary_state(self, bucket_rows: int) -> str:
        if bucket_rows not in self.padded_tail_buckets:
            return BUCKET_DISABLED
        expected = self.expected_padded_tail_variants(bucket_rows)
        states = [self._padded_tail_variant_state(bucket_rows, v) for v in expected]
        if all(s == BUCKET_VALIDATED for s in states):
            return BUCKET_VALIDATED
        if all(s == BUCKET_DISABLED for s in states):
            return BUCKET_DISABLED
        if any(s == BUCKET_VALIDATED for s in states):
            return BUCKET_PARTIAL
        if any(s == BUCKET_CAPTURED for s in states):
            return BUCKET_CAPTURED
        if any(s == BUCKET_PREPARED for s in states):
            return BUCKET_PREPARED
        if any(s == BUCKET_DISABLED for s in states):
            return BUCKET_DISABLED
        return BUCKET_UNPREPARED

    @property
    def padded_tail_bucket_states(self) -> Dict[int, str]:
        return {
            b: self._padded_tail_bucket_summary_state(b)
            for b in self.padded_tail_buckets
        }

    def padded_tail_variant_states(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for b in self.padded_tail_buckets:
            seen_v: set[str] = set()
            for v in self.expected_padded_tail_variants(b):
                out[f"{b}:{v}"] = self._padded_tail_variant_state(b, v)
                seen_v.add(v)
            extra_v = sorted(
                v
                for (bk, v) in self._padded_tail_variant_keys
                if bk == b and v not in seen_v
            )
            for v in extra_v:
                out[f"{b}:{v}"] = self._padded_tail_variant_state(b, v)
        return out

    def validated_padded_tail_variants(self) -> List[str]:
        return [
            k
            for k, st in self.padded_tail_variant_states().items()
            if st == BUCKET_VALIDATED
        ]

    def disabled_padded_tail_variants(self) -> List[str]:
        return [
            k
            for k, st in self.padded_tail_variant_states().items()
            if st == BUCKET_DISABLED
        ]

    def unvalidated_padded_tail_variants(self) -> List[str]:
        vstates = self.padded_tail_variant_states()
        out: List[str] = []
        for b in self.padded_tail_buckets:
            for v in self.expected_padded_tail_variants(b):
                tag = f"{b}:{v}"
                if vstates.get(tag) != BUCKET_VALIDATED:
                    out.append(tag)
        return out

    def validated_padded_tail_buckets(self) -> List[int]:
        return [
            b
            for b in self.padded_tail_buckets
            if self._padded_tail_bucket_summary_state(b) == BUCKET_VALIDATED
        ]

    def disabled_padded_tail_buckets(self) -> List[int]:
        return [
            b
            for b in self.padded_tail_buckets
            if self._padded_tail_bucket_summary_state(b) == BUCKET_DISABLED
        ]

    def _padded_tail_graph_count(self) -> int:
        return sum(
            1
            for k in self._padded_tail_graph_keys
            if k in self.graphs or k in self._frozen_tail_graphs
        )

    def padded_tail_status(self) -> Dict[str, Any]:
        """Worker-authoritative capability and per-(bucket, variant) validation state."""
        vstates = self.padded_tail_variant_states()
        return {
            "supported": bool(
                self.padded_tail_buckets
                and self.device_name == _H200_DEVICE_NAME
                and self.enable_prefill_cp
                and self.cp_size > 1
            ),
            "device_name": self.device_name,
            "enable_prefill_cp": self.enable_prefill_cp,
            "cp_size": self.cp_size,
            "tail_max_rows": int(self.max_rows.get(TAIL, 0)),
            "head_max_rows": int(self.max_rows.get(HEAD, 0)),
            "buckets": list(self.padded_tail_buckets),
            "warmup": self.padded_tail_warmup,
            "moe_mask": self.padded_tail_moe_mask,
            "online_capture": self.padded_tail_online_capture,
            "always_consensus": self.padded_tail_always_consensus,
            "frozen_ready": self._padded_tail_frozen_ready,
            "frozen_zero_gloo_enabled": self._frozen_zero_gloo_enabled,
            "frozen_key_count": len(self._frozen_immutable_tail_keys),
            "frozen_variants": sorted(
                f"{b}:{v}" for (b, v) in self._frozen_immutable_bucket_variants
            ),
            "max_graphs": self.padded_tail_max_graphs,
            "norm_threshold_rows": self._tail_norm_threshold_rows,
            "min_normed_tail_rows": self._tail_min_normed_rows,
            "expected_variants": {
                str(b): list(self.expected_padded_tail_variants(b))
                for b in self.padded_tail_buckets
            },
            "precapture_active": self._padded_tail_precapture_active,
            "precapture_target": self._padded_tail_precapture_target,
            "precapture_completed": self._padded_tail_precapture_completed,
            "bucket_states": {
                str(b): self._padded_tail_bucket_summary_state(b)
                for b in self.padded_tail_buckets
            },
            "validated_buckets": self.validated_padded_tail_buckets(),
            "disabled_buckets": self.disabled_padded_tail_buckets(),
            "variant_states": vstates,
            "validated_variants": [
                k for k, st in vstates.items() if st == BUCKET_VALIDATED
            ],
            "disabled_variants": [
                k for k, st in vstates.items() if st == BUCKET_DISABLED
            ],
            "unvalidated_variants": self.unvalidated_padded_tail_variants(),
        }

    @staticmethod
    def _h200_tail_max_rows_256_enabled() -> bool:
        """Strict fail-fast parser for SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256 (default OFF)."""
        env_mod = globals().get("envs")
        if env_mod is not None:
            return bool(env_mod.SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256.get())
        try:
            from sglang.srt.environ import envs as _envs
        except ImportError:
            raw = os.getenv("SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256")
            if raw is None:
                return False
            norm = raw.strip().lower()
            if norm in ("1", "true", "yes", "on"):
                return True
            if norm in ("0", "false", "no", "off"):
                return False
            raise ValueError(
                f"Invalid value for SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256: {raw!r}; "
                "expected one of 0/1/true/false/yes/no/on/off"
            )
        return bool(_envs.SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256.get())

    @classmethod
    def _resolve_agreed_tail_cap(
        cls,
        *,
        device_name: str,
        base_tail_cap: int,
    ) -> int:
        """Unconditionally validate and agree effective TAIL row cap across TP ranks.

        Every eligible TP worker (including OFF ranks and empty padded-bucket
        configs) joins one startup TP CPU-group MIN/MAX exchange so a 7+1 switch
        split or single-rank parse error fails fast symmetrically before serving
        instead of splitting at a later exact-row capture vote. Zero per-step cost.
        """
        local_valid = 1
        local_err: Optional[ValueError] = None
        local_enabled = False
        try:
            local_enabled = cls._h200_tail_max_rows_256_enabled()
        except ValueError as exc:
            local_valid = 0
            local_err = exc
        local_cap = (
            256
            if (local_valid and device_name == _H200_DEVICE_NAME and local_enabled)
            else int(base_tail_cap)
        )
        local_flag = 1 if (local_valid and local_enabled) else 0
        mins, maxs = _all_ranks_min_max([local_valid, local_cap, local_flag])
        min_valid, min_cap, min_flag = mins
        _, max_cap, max_flag = maxs
        if min_valid == 0:
            if local_err is not None:
                raise local_err
            raise ValueError(
                "Another TP rank failed strict parsing of "
                "SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256; aborting startup symmetrically."
            )
        if min_cap != max_cap or min_flag != max_flag:
            raise ValueError(
                "Cross-rank mismatch for SGLANG_OPT_H200_P_TAIL_MAX_ROWS_256 / "
                f"effective TAIL row cap across TP ranks (device={device_name!r}, "
                f"local_enabled={local_enabled}, local_tail_cap={local_cap}, "
                f"min_tail_cap={min_cap}, max_tail_cap={max_cap}, "
                f"min_enabled={min_flag}, max_enabled={max_flag})"
            )
        return local_cap

    @staticmethod
    def _parse_w36_head_overlap_env(raw: Optional[str]) -> bool:
        if raw is None or raw == "":
            return False
        if raw == "0":
            return False
        if raw == "1":
            return True
        raise ValueError(
            f"Invalid SGLANG_OPT_H200_P_HEAD_OVERLAP_Q_WOA={raw!r}: "
            "expected exact '0' or '1' (no whitespace or aliases)"
        )

    @classmethod
    def _resolve_agreed_w36_config(
        cls,
        *,
        device_name: str,
        parallel: Any,
        disaggregation_mode: str,
        enable_prefill_cp: bool,
    ) -> Tuple[bool, int]:
        """Unconditionally validate and agree W36 HEAD overlap across all TP/CP
        ranks at startup so rank env or capability skew never deadlocks capture
        or replay."""
        w36_valid = 1
        w36_req = False
        w36_err: Optional[ValueError] = None
        try:
            w36_req = cls._parse_w36_head_overlap_env(
                os.getenv("SGLANG_OPT_H200_P_HEAD_OVERLAP_Q_WOA")
            )
        except ValueError as exc:
            w36_valid = 0
            w36_err = exc

        role_is_decode = disaggregation_mode == "decode"
        if not role_is_decode:
            try:
                from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_role

                if dsv41_sm90_role() == "decode":
                    role_is_decode = True
            except Exception:
                pass
        cp_rank = int(
            getattr(parallel, "attn_cp_rank", getattr(parallel, "tp_rank", -1))
        )
        sm90_ok = True
        get_props = getattr(torch.cuda, "get_device_properties", None)
        if callable(get_props):
            try:
                dev_idx = torch.cuda.current_device()
            except Exception:
                dev_idx = 0
            try:
                props = get_props(dev_idx)
            except Exception:
                if torch.cuda.is_available():
                    sm90_ok = False
                props = None
            if props is not None:
                major = getattr(props, "major", None)
                minor = getattr(props, "minor", None)
                sm_count = getattr(props, "multi_processor_count", None)
                if (
                    isinstance(major, int)
                    and not isinstance(major, bool)
                    and isinstance(minor, int)
                    and not isinstance(minor, bool)
                    and (major, minor) != (9, 0)
                ):
                    sm90_ok = False
                if (
                    isinstance(sm_count, int)
                    and not isinstance(sm_count, bool)
                    and sm_count != 132
                ):
                    sm90_ok = False
        hw_role_elig = bool(
            is_cuda()
            and not is_hip()
            and not is_xpu()
            and device_name == _H200_DEVICE_NAME
            and sm90_ok
            and enable_prefill_cp
            and not role_is_decode
            and not bool(getattr(parallel, "attn_dp_enabled", False))
            and int(getattr(parallel, "attn_dp_size", 1)) == 1
            and int(getattr(parallel, "attn_cp_size", 1)) == 8
            and int(getattr(parallel, "tp_size", 1)) == 8
            and int(getattr(parallel, "attn_tp_size", 1)) == 1
            and int(getattr(parallel, "tp_rank", -2)) == cp_rank
        )
        w36_eff = 1 if (w36_valid and w36_req and hw_role_elig) else 0

        mins, maxs = _all_ranks_min_max([w36_valid, 1 if w36_req else 0, w36_eff])
        if mins[0] == 0:
            if w36_err is not None:
                raise w36_err
            raise ValueError(
                "Another TP rank failed strict parsing of "
                "SGLANG_OPT_H200_P_HEAD_OVERLAP_Q_WOA; aborting startup symmetrically."
            )

        skew_fallbacks = 0
        agreed_w36 = bool(mins[2] == 1 and maxs[2] == 1 and mins[1] == maxs[1])
        if mins[1] != maxs[1] or mins[2] != maxs[2]:
            skew_fallbacks += 1
            w36_stats = globals().get("_W36_HEAD_OVERLAP_STATS")
            if isinstance(w36_stats, dict):
                w36_stats["skew_fallbacks"] = w36_stats.get("skew_fallbacks", 0) + 1
            if int(getattr(parallel, "tp_rank", 0)) == 0:
                logger.error(
                    "[W36-P-HEAD-OVERLAP-Q-WOA] Cross-rank skew detected at startup "
                    "(req=%d/%d eff=%d/%d); disabling W36 overlap symmetrically on all ranks.",
                    mins[1],
                    maxs[1],
                    mins[2],
                    maxs[2],
                )
            agreed_w36 = False

        return agreed_w36, skew_fallbacks

    @classmethod
    def maybe_create(cls, model) -> Optional[PrefillGraphRunner]:
        if not (dsv41_sm90_on("prefill_graph") and is_cuda()):
            return None
        device_name = torch.cuda.get_device_name()
        max_rows = _MAX_ROWS.get(device_name)
        parallel = get_parallel()
        if (
            max_rows is None
            or parallel.attn_cp_size == 1
            or parallel.attn_tp_size != 1
            or parallel.attn_dp_size != 1
            or model.pp_group.world_size != 1
            or not model.hc_pre_from_prev_sublayer
            or not get_moe_a2a_backend().is_none()
        ):
            return None
        agreed_tail_cap = cls._resolve_agreed_tail_cap(
            device_name=device_name,
            base_tail_cap=max_rows.get(TAIL, 0),
        )
        if agreed_tail_cap != max_rows.get(TAIL, 0):
            max_rows = {**max_rows, TAIL: agreed_tail_cap}
        head_cap = max_rows.get(HEAD, 0)
        extra_head_rows = (
            frozenset(r for r in _h200_extra_head_rows() if r > head_cap)
            if device_name == _H200_DEVICE_NAME
            else frozenset()
        )
        extra_head_max = (
            _h200_extra_head_max_rows() if device_name == _H200_DEVICE_NAME else 0
        )
        has_extra = bool(extra_head_rows) or extra_head_max > head_cap
        extra_min_free = _h200_extra_head_min_free_bytes() if has_extra else None
        extra_warmup = _h200_extra_head_warmup() if has_extra else None
        extra_max_graphs = _h200_extra_head_max_graphs() if has_extra else 2
        enable_prefill_cp = (
            parallel.attn_cp_size > 1
            and bool(getattr(parallel, "enable_prefill_cp", True))
            and isinstance(get_cp_strategy(), InterleaveCPStrategy)
        )
        try:
            raw_disagg_mode = getattr(
                get_disagg(), "disaggregation_mode", None
            )
        except Exception:
            raw_disagg_mode = None
        if raw_disagg_mode is None:
            disaggregation_mode = "null"
        else:
            raw_disagg_mode = getattr(
                raw_disagg_mode, "value", raw_disagg_mode
            )
            disaggregation_mode = str(raw_disagg_mode).strip().lower()
        w36_head_overlap_q_woa, w36_skew_fallbacks = cls._resolve_agreed_w36_config(
            device_name=device_name,
            parallel=parallel,
            disaggregation_mode=disaggregation_mode,
            enable_prefill_cp=enable_prefill_cp,
        )
        raw_late_start = getattr(model, "late_layer_start", None)
        head_layer_end = (
            min(20, int(raw_late_start))
            if isinstance(raw_late_start, int) and raw_late_start > 0
            else 20
        )
        if device_name == _H200_DEVICE_NAME and enable_prefill_cp:
            requested_padded = h200_padded_head_buckets(
                head_cap=head_cap,
                allow_max_buckets_override=(disaggregation_mode != "decode"),
            )
        else:
            requested_padded = ()
        padded_moe_mask = _h200_padded_head_moe_mask_enabled()
        padded_head_buckets: Tuple[int, ...] = ()
        if requested_padded:
            if padded_moe_mask:
                elig_reason = cp_head_pad_mask_eligibility_reason(model=model)
                if elig_reason is not None:
                    if parallel.tp_rank == 0:
                        logger.warning(
                            "DSV4 prefill graph disabling padded HEAD buckets %s: "
                            "MoE pad-mask capability ineligible (%s); keeping "
                            "original eager path across all ranks.",
                            list(requested_padded),
                            elig_reason,
                        )
                else:
                    padded_head_buckets = requested_padded
            else:
                if parallel.tp_rank == 0:
                    logger.warning(
                        "DSV4 prefill graph padded HEAD MOE_MASK=0 is an "
                        "UNCERTIFIED experimental ablation mode (excluded from "
                        "safe production envelope): padded MoE rows will NOT be "
                        "masked to -1."
                    )
                padded_head_buckets = requested_padded
        has_padded = bool(padded_head_buckets)
        padded_min_free = (
            _h200_padded_head_min_free_bytes() if has_padded else None
        )
        padded_post_min_free = (
            _h200_padded_head_post_min_free_bytes() if has_padded else None
        )
        padded_warmup = h200_padded_head_warmup() if has_padded else None
        head_moe_topks: Optional[Tuple[int, ...]] = None
        if has_padded:
            # Cache once at startup ONLY when padded HEAD buckets are active so
            # default OFF / TAIL / FULL / 48K incur zero per-forward layer scans.
            start_l = int(getattr(model, "start_layer", 0) or 0)
            end_l = getattr(model, "late_layer_start", None)
            if end_l is None:
                layers_attr = getattr(model, "layers", None)
                end_l = int(
                    getattr(
                        model, "end_layer", len(layers_attr) if layers_attr else 0
                    )
                    or 0
                )
            head_moe_topks = _collect_head_moe_topks(model, start_l, int(end_l))

        # Parse SGLANG_OPT_H200_PADDED_TAIL_BUCKETS fail-fast so invalid configs
        # raise ValueError immediately; enable ONLY on eligible H200 CP prefill.
        tail_cap = max_rows.get(TAIL, 0)
        parsed_tail_buckets = h200_padded_tail_buckets(tail_cap=tail_cap)
        requested_padded_tail = (
            parsed_tail_buckets
            if (device_name == _H200_DEVICE_NAME and enable_prefill_cp)
            else ()
        )
        padded_tail_buckets: Tuple[int, ...] = ()
        tail_moe_topks: Optional[Tuple[int, ...]] = None
        if requested_padded_tail:
            layers_attr = getattr(model, "layers", None)
            tail_start = getattr(model, "late_layer_start", None)
            tail_end = int(
                getattr(
                    model, "end_layer", len(layers_attr) if layers_attr else 0
                )
                or 0
            )
            tail_start_i = (
                int(tail_start)
                if tail_start is not None
                else int(getattr(model, "start_layer", 0) or 0)
            )
            if _tail_has_engram(model, tail_start_i, tail_end):
                if parallel.tp_rank == 0:
                    logger.warning(
                        "DSV4 prefill graph disabling padded TAIL buckets %s: "
                        "Engram layer found in TAIL [%d, %d); keeping exact-row TAIL.",
                        list(requested_padded_tail),
                        tail_start_i,
                        tail_end,
                    )
            elif padded_moe_mask:
                tail_elig = cp_head_pad_mask_eligibility_reason(
                    model=model,
                    start_layer=tail_start_i,
                    end_layer=tail_end,
                )
                if tail_elig is not None:
                    if parallel.tp_rank == 0:
                        logger.warning(
                            "DSV4 prefill graph disabling padded TAIL buckets %s: "
                            "MoE pad-mask capability ineligible (%s); keeping "
                            "exact-row TAIL across all ranks.",
                            list(requested_padded_tail),
                            tail_elig,
                        )
                else:
                    padded_tail_buckets = requested_padded_tail
            else:
                padded_tail_buckets = requested_padded_tail
        has_padded_tail = bool(padded_tail_buckets)
        padded_tail_precapture = (
            h200_padded_tail_precapture_enabled() if parsed_tail_buckets else False
        )
        padded_tail_online_capture = (
            h200_padded_tail_online_capture_enabled() if parsed_tail_buckets else True
        )
        padded_tail_always_consensus = (
            h200_padded_tail_always_consensus_enabled() if parsed_tail_buckets else False
        )
        padded_tail_min_free = (
            _h200_padded_tail_min_free_bytes() if has_padded_tail else None
        )
        padded_tail_post_min_free = (
            _h200_padded_tail_post_min_free_bytes() if has_padded_tail else None
        )
        padded_tail_warmup = 1 if has_padded_tail else None
        tail_max_chunk_tokens = 0
        skip_server_warmup = False
        if has_padded_tail:
            try:
                tail_max_chunk_tokens = int(
                    getattr(get_schedule(), "chunked_prefill_size", 0) or 0
                )
            except Exception:
                tail_max_chunk_tokens = 0
            try:
                skip_server_warmup = bool(
                    getattr(get_serving(), "skip_server_warmup", False)
                )
            except Exception:
                skip_server_warmup = False
            layers_attr = getattr(model, "layers", None)
            tail_start = getattr(model, "late_layer_start", None)
            tail_start_i = (
                int(tail_start)
                if tail_start is not None
                else int(getattr(model, "start_layer", 0) or 0)
            )
            tail_end = int(
                getattr(
                    model, "end_layer", len(layers_attr) if layers_attr else 0
                )
                or 0
            )
            tail_moe_topks = _collect_head_moe_topks(model, tail_start_i, tail_end)
        padded_tail_expect_precapture = bool(
            has_padded_tail and padded_tail_precapture and not skip_server_warmup
        )
        tail_norm_threshold_rows = (
            sm90_hc_rows(device_name).post_combine_norm_min if has_padded_tail else None
        )

        if parallel.tp_rank == 0:
            if has_padded:
                logger.info(
                    "DSV4 prefill graph on: CP-local row caps %s, padded HEAD "
                    "buckets=%s (warmup=%d, pre_min_free=%d GiB, post_min_free=%d GiB, "
                    "moe_pad_mask=%d, precapture=%d, online_lazy_capture=0)",
                    max_rows,
                    list(padded_head_buckets),
                    padded_warmup,
                    padded_min_free >> 30,
                    padded_post_min_free >> 30,
                    int(padded_moe_mask),
                    int(h200_padded_head_precapture_enabled()),
                )
            elif has_extra:
                logger.info(
                    "DSV4 prefill graph on: CP-local row caps %s, extra HEAD whitelist=%s "
                    "range_max=%d (warmup=%d, max_extra_graphs=%d, min_free=%d GiB)",
                    max_rows,
                    sorted(extra_head_rows),
                    extra_head_max,
                    extra_warmup,
                    extra_max_graphs,
                    extra_min_free >> 30,
                )
            else:
                logger.info("DSV4 prefill graph on: CP-local row caps %s", max_rows)
            if has_padded_tail:
                logger.info(
                    "DSV4 prefill graph padded TAIL enabled: buckets=%s "
                    "(warmup=%d, pre_min_free=%d GiB, post_min_free=%d GiB, "
                    "moe_pad_mask=%d, precapture=%d, online_lazy_capture=%d, "
                    "always_consensus=%d, norm_threshold_rows=%s)",
                    list(padded_tail_buckets),
                    padded_tail_warmup,
                    padded_tail_min_free >> 30,
                    padded_tail_post_min_free >> 30,
                    int(padded_moe_mask),
                    int(padded_tail_precapture),
                    int(padded_tail_online_capture),
                    int(padded_tail_always_consensus),
                    tail_norm_threshold_rows,
                )
        return cls(
            max_rows=max_rows,
            extra_head_rows=extra_head_rows,
            extra_head_max_rows=extra_head_max,
            extra_head_warmup=extra_warmup,
            extra_head_max_graphs=extra_max_graphs,
            extra_head_min_free_bytes=extra_min_free,
            padded_head_buckets=padded_head_buckets,
            padded_head_warmup=padded_warmup,
            padded_head_min_free_bytes=padded_min_free,
            padded_head_post_min_free_bytes=padded_post_min_free,
            padded_head_moe_mask=padded_moe_mask,
            head_moe_topks=head_moe_topks,
            padded_tail_buckets=padded_tail_buckets,
            padded_tail_warmup=padded_tail_warmup,
            padded_tail_min_free_bytes=padded_tail_min_free,
            padded_tail_post_min_free_bytes=padded_tail_post_min_free,
            padded_tail_moe_mask=padded_moe_mask,
            tail_moe_topks=tail_moe_topks,
            padded_tail_online_capture=padded_tail_online_capture,
            padded_tail_always_consensus=padded_tail_always_consensus,
            padded_tail_expect_precapture=padded_tail_expect_precapture,
            tail_norm_threshold_rows=tail_norm_threshold_rows,
            tail_max_chunk_tokens=tail_max_chunk_tokens,
            device_name=device_name,
            enable_prefill_cp=enable_prefill_cp,
            cp_size=parallel.attn_cp_size,
            w36_head_overlap_q_woa=w36_head_overlap_q_woa,
            w36_hw_agreed=w36_head_overlap_q_woa,
            w36_skew_fallbacks=w36_skew_fallbacks,
            head_layer_end=head_layer_end,
        )

    @staticmethod
    def eligible(forward_batch: ForwardBatch) -> bool:
        """Whether this CP extend may run its layers from graphs."""
        return (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not get_forward().sp_active
            and not get_global_expert_distribution_recorder().recording
        )

    # -- entry points ------------------------------------------------------------

    def run_layers(
        self,
        model,
        *,
        region: str,
        start: int,
        end: int,
        state: HcState,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        tail: Optional[LateLayerTail],
        capture_dspark: bool,
        packer,
    ) -> Optional[HcState]:
        """The state after layers [start, end) from a graph, or None when the
        caller runs them eagerly."""
        leaves, spec = flatten_state(state)
        rows = leaves[0].shape[0]
        args = _RangeArgs(start, end, region == HEAD, spec, len(leaves))
        ids_global = None if input_ids_global is input_ids else input_ids_global
        inputs = [*leaves, positions, input_ids, ids_global, hash_ids]
        tail_spec = (
            _can_capture_tail_attn(
                model, start, end, rows, forward_batch, tail, get_attn_backend()
            )
            if (
                region == TAIL
                and _tail_inline_attn_enabled()
                and is_cuda()
                and not is_hip()
                and not is_xpu()
                and has_forward_context()
            )
            else None
        )
        key = (
            args,
            capture_dspark,
            forward_batch.num_token_non_padded is None,
            tail_spec,
        )
        captured_aux: Optional[List[torch.Tensor]] = (
            [] if tail_spec is not None else None
        )

        def body(tensors, capturing):
            aux_list = captured_aux if (capturing and captured_aux is not None) else None
            if aux_list is not None:
                aux_list.clear()
            return _run_range(
                model,
                args,
                tensors,
                forward_batch=forward_batch,
                tail=tail,
                capture_dspark=capture_dspark,
                packer=packer,
                capturing=capturing,
                aux_outputs=aux_list,
            )

        prev_spec, prev_aux, prev_pad, prev_head_slice, prev_tail_pad = (
            self._pending_tail_spec,
            self._pending_aux,
            self._pending_head_pad_cfg,
            getattr(self, "_pending_head_model_slice", None),
            self._pending_tail_pad_cfg,
        )
        self._pending_tail_spec, self._pending_aux = tail_spec, captured_aux
        # Zero host overhead for default OFF / TAIL / FULL / <=640 / 48K: only
        # build pending pad config when a padded HEAD or TAIL bucket applies.
        if (
            region == HEAD
            and self.padded_head_buckets
            and rows > self.max_rows[HEAD]
            and rows <= self.padded_head_buckets[-1]
        ):
            if self._head_moe_topks is None:
                self._head_moe_topks = _collect_head_moe_topks(model, start, end)
            self._pending_head_pad_cfg = (
                args.num_state + 2,
                spec,
                self._head_moe_topks,
            )
            self._pending_head_model_slice = (model, start, end)
            self._pending_tail_pad_cfg = None
        elif (
            region == TAIL
            and self.padded_tail_buckets
            and 0 < rows <= self.padded_tail_buckets[-1]
        ):
            if self._tail_moe_topks is None:
                self._tail_moe_topks = _collect_head_moe_topks(model, start, end)
            self._pending_head_pad_cfg = None
            self._pending_head_model_slice = None
            self._pending_tail_pad_cfg = (
                args.num_state + 2,
                spec,
                self._tail_moe_topks,
                model,
                start,
                end,
            )
        else:
            self._pending_head_pad_cfg = None
            self._pending_head_model_slice = None
            self._pending_tail_pad_cfg = None
        try:
            out = self._run(
                region=region,
                key=key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
            )
        finally:
            self._pending_tail_spec = prev_spec
            self._pending_aux = prev_aux
            self._pending_head_pad_cfg = prev_pad
            self._pending_head_model_slice = prev_head_slice
            self._pending_tail_pad_cfg = prev_tail_pad
        return None if out is None else rebuild_state(*out)

    def _select_padded_head_bucket(self, region: str, rows: int) -> Optional[int]:
        if (
            region != HEAD
            or not self.padded_head_buckets
            or rows <= self.max_rows[region]
        ):
            return None
        for b in self.padded_head_buckets:
            if rows <= b:
                return b
        return None

    def _is_padded_head_bucket(self, region: str, rows: int) -> bool:
        return region == HEAD and rows in self.padded_head_buckets

    def _select_padded_tail_bucket(self, region: str, rows: int) -> Optional[int]:
        if region != TAIL or not self.padded_tail_buckets or rows <= 0:
            return None
        if (
            self._padded_tail_precapture_active
            and self._padded_tail_precapture_target > 0
        ):
            target = self._padded_tail_precapture_target
            if target in self.padded_tail_buckets and rows <= target:
                return target
            return None
        for b in self.padded_tail_buckets:
            if rows <= b:
                return b
        return None

    def _is_padded_tail_bucket(self, region: str, rows: int) -> bool:
        return region == TAIL and rows in self.padded_tail_buckets

    def _is_padded_bucket(self, region: str, rows: int) -> bool:
        return self._is_padded_head_bucket(region, rows) or self._is_padded_tail_bucket(
            region, rows
        )

    def _disable_padded_bucket(
        self, bucket_rows: int, graph_key: Optional[tuple] = None
    ) -> None:
        self.padded_head_bucket_states[bucket_rows] = BUCKET_DISABLED
        if graph_key is not None:
            self._failed.add(graph_key)
            self.graphs.pop(graph_key, None)

    def _disable_padded_tail_key(
        self, bucket_rows: int, graph_key: tuple
    ) -> None:
        if graph_key in self._frozen_immutable_tail_keys:
            raise RuntimeError(
                f"cannot disable frozen validated tail key: {graph_key!r}"
            )
        self._register_padded_tail_key(bucket_rows, graph_key)
        self._padded_tail_key_states[graph_key] = BUCKET_DISABLED
        self._failed.add(graph_key)
        self.graphs.pop(graph_key, None)

    @staticmethod
    def _build_padded_tail_graph_key(
        *,
        region: str,
        bucket_rows: int,
        key,
        inputs,
        global_ids_slot: int,
        global_ids_rank_major: bool,
        cp_size: int,
    ) -> tuple:
        input_sig = tuple(
            None
            if t is None
            else (
                _padded_input_shape(
                    t,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=(
                        slot == global_ids_slot and global_ids_rank_major
                    ),
                ),
                t.dtype,
            )
            for slot, t in enumerate(inputs)
        )
        return (region, bucket_rows, key, input_sig)

    def _release_unreferenced_buffers(
        self, replaced_buffers: Dict[tuple, Optional[torch.Tensor]]
    ) -> None:
        """Restore or pop ``self._buffers`` entries created/grown for a rejected
        padded HEAD capture so large static HBM allocations are truly reclaimed
        before ``empty_cache()``, while keeping buffers owned by published graphs."""
        if not replaced_buffers:
            return
        published_ptrs = {
            t.data_ptr()
            for g in (*self.graphs.values(), *self._frozen_tail_graphs.values())
            for t in g.inputs
            if t is not None
        }
        for buf_key, prev_buf in replaced_buffers.items():
            cur = self._buffers.get(buf_key)
            if cur is None or cur.data_ptr() in published_ptrs:
                continue
            if prev_buf is not None:
                self._buffers[buf_key] = prev_buf
            else:
                self._buffers.pop(buf_key, None)

    def _is_extra_head(self, region: str, rows: int) -> bool:
        if (
            region != HEAD
            or rows <= self.max_rows[region]
            or self._is_padded_head_bucket(region, rows)
        ):
            return False
        return rows in self.extra_head_rows or (
            self.extra_head_max_rows > 0 and rows <= self.extra_head_max_rows
        )

    def _run(self, *, region, key, inputs, body, forward_batch, tail, packer):
        rows = inputs[0].shape[0]
        bucket_rows = self._select_padded_head_bucket(region, rows)
        if bucket_rows is not None:
            return self._run_padded_head(
                region=region,
                rows=rows,
                bucket_rows=bucket_rows,
                key=key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
            )
        if region == TAIL and self.padded_tail_buckets:
            tail_bucket_rows = self._select_padded_tail_bucket(region, rows)
            padded_out = self._run_padded_tail(
                region=region,
                rows=rows,
                bucket_rows=tail_bucket_rows,
                key=key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
            )
            if padded_out is not _PADDED_TAIL_BYPASS:
                return padded_out
        if not (0 < rows <= self.max_rows[region] or self._is_extra_head(region, rows)):
            self.stats.eager += 1
            return None
        graph_key = (
            region,
            rows,
            key,
            tuple(None if t is None else (tuple(t.shape), t.dtype) for t in inputs),
        )
        graph = self.graphs.get(graph_key)
        if graph is None:
            graph = self._maybe_capture(graph_key, inputs, body, forward_batch, tail)
            if graph is None:
                self.stats.eager += 1
                return None
        self._clock += 1
        graph.last_use = self._clock
        return self._replay(graph, inputs, forward_batch, tail, packer)

    def _run_padded_head(
        self,
        *,
        region: str,
        rows: int,
        bucket_rows: int,
        key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
    ):
        # F2 runtime fail-closed gate: never execute a padded HEAD bucket when
        # certified MoE pad-mask capability is ineligible.
        if self.padded_head_moe_mask and not _cp_head_pad_mask_eligible():
            self.stats.eager += 1
            return None
        cp_size = get_parallel().attn_cp_size
        pad_cfg = self._pending_head_pad_cfg
        if pad_cfg is None:
            self.stats.eager += 1
            return None
        global_ids_slot, state_spec, moe_topks = pad_cfg
        if not _can_pad_head_inputs(
            region=region,
            actual_rows=rows,
            bucket_rows=bucket_rows,
            state_spec=state_spec,
            inputs=inputs,
            global_ids_slot=global_ids_slot,
            cp_size=cp_size,
        ):
            self.stats.eager += 1
            return None
        input_sig = tuple(
            None
            if t is None
            else (
                _padded_input_shape(
                    t,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=(slot == global_ids_slot),
                ),
                t.dtype,
            )
            for slot, t in enumerate(inputs)
        )
        graph_key = (region, bucket_rows, key, input_sig)
        pad_ctx = (rows, bucket_rows, cp_size, global_ids_slot, moe_topks)
        bstate = self.padded_head_bucket_states.get(bucket_rows, BUCKET_DISABLED)

        # Fast path (both online serving and post-validation warmup): hit ONLY
        # explicitly VALIDATED buckets already published in self.graphs.
        if bstate == BUCKET_VALIDATED:
            graph = self.graphs.get(graph_key)
            if graph is not None:
                self._clock += 1
                graph.last_use = self._clock
                return self._replay(
                    graph, inputs, forward_batch, tail, packer, pad_ctx=pad_ctx
                )
            self.stats.eager += 1
            return None

        # F3 strict online serving boundary: online user requests NEVER trigger
        # lazy capture or accumulate warmup counts for unprepared/disabled buckets.
        if (
            not self._padded_head_precapture_active
            or bstate == BUCKET_DISABLED
            or graph_key in self._failed
            or rows != bucket_rows
        ):
            self.stats.eager += 1
            return None

        # Startup pre-capture state machine on exact bucket shape B == rows:
        #   UNPREPARED -> PREPARED (exact-B out-of-capture MoeRowTransport warmup)
        #   PREPARED   -> CAPTURED -> VALIDATED | DISABLED
        if bstate == BUCKET_UNPREPARED:
            return self._prepare_padded_head_bucket_eager(
                bucket_rows=bucket_rows,
                graph_key=graph_key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
                pad_ctx=pad_ctx,
            )
        if bstate == BUCKET_PREPARED:
            return self._capture_and_validate_padded_head(
                graph_key=graph_key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
                pad_ctx=pad_ctx,
            )
        self.stats.eager += 1
        return None

    def _prepare_padded_head_bucket_eager(
        self,
        *,
        bucket_rows: int,
        graph_key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
        pad_ctx,
    ):
        """Execute one exact-B out-of-capture eager forward along the EXACT
        in-graph ``MoeRowTransport`` + pad-mask path so every B-specialized
        kernel (PyNccl AG/RS, StandardDispatcher pad-mask, moe_fused_mul_sum,
        Humming, DeepGEMM, mHC, Engram) compiles outside CUDA graph capture."""
        _, _, cp_size, _, moe_topks = pad_ctx
        prep_setup_ok = True
        head_pad_state = None
        w34_symm_requested = False
        w34_rs_requested = False
        w34_symm_plan = None
        w34_dispatch_sig = None
        try:
            device = inputs[0].device
            hidden_size = int(inputs[0].shape[-1]) if inputs[0].ndim >= 2 else 0
            raw_w34_symm = os.getenv("SGLANG_OPT_H200_P_PADDED_HEAD_SYMM_MOE")
            if raw_w34_symm is not None and raw_w34_symm.strip(" \t\r\n").lower() not in (
                "",
                "0",
                "false",
                "no",
                "off",
            ):
                w34_symm_requested = True
                from sglang.srt.models.deepseek_common.moe_transport import (
                    prewarm_w34_padded_head_symm_moe_local,
                )

                head_slice = getattr(self, "_pending_head_model_slice", None)
                if head_slice is not None:
                    h_model, h_start, h_end = head_slice
                else:
                    h_model, h_start, h_end = None, 0, 0
                # Phase 1: strictly local JIT/Triton prewarm + read-only cache
                # inspection (zero collectives before cross-rank vote).
                w34_symm_plan = prewarm_w34_padded_head_symm_moe_local(
                    device=device,
                    hidden_size=hidden_size,
                    topks=moe_topks,
                    model=h_model,
                    start_layer=h_start,
                    end_layer=h_end,
                )
            raw_w34_rs = os.getenv("SGLANG_OPT_H200_P_PADDED_HEAD_REDUCE_SCATTER")
            if raw_w34_rs is not None and raw_w34_rs.strip(" \t\r\n").lower() not in (
                "",
                "0",
                "false",
                "no",
                "off",
            ):
                w34_rs_requested = True
                from sglang.srt.models.deepseek_common.moe_transport import (
                    prewarm_w34_padded_head_rs_if_enabled,
                )

                prewarm_w34_padded_head_rs_if_enabled(
                    device=device,
                    dtype=inputs[0].dtype,
                )
            if w34_symm_requested or w34_rs_requested:
                from sglang.srt.models.deepseek_common.moe_transport import (
                    compute_w34_padded_head_dispatch_signature,
                )

                w34_dispatch_sig = compute_w34_padded_head_dispatch_signature(
                    device=device,
                    bucket_rows=bucket_rows,
                    hidden_size=hidden_size,
                    dtype=inputs[0].dtype,
                    symm_plan=w34_symm_plan,
                )
            if self.padded_head_moe_mask:
                warmup_cp_head_pad_mask_kernel(device, topks=moe_topks)
                valid_buf = torch.tensor(
                    [bucket_rows], dtype=torch.int32, device=device
                )
                head_pad_state = (valid_buf, bucket_rows, cp_size)
        except Exception:  # noqa: BLE001 - all ranks vote before any collective init
            logger.exception(
                "DSV4 prefill graph padded HEAD eager-prepare setup failed for rows %d",
                bucket_rows,
            )
            prep_setup_ok = False
        w36_eff_i = (
            1 if getattr(self, "_w36_head_overlap_q_woa_effective", False) else 0
        )
        mins, maxs = _all_ranks_min_max(
            [
                1 if prep_setup_ok else 0,
                1 if w34_symm_requested else 0,
                1 if (w34_symm_plan is not None and w34_symm_plan.eligible) else 0,
                1 if w34_rs_requested else 0,
                w36_eff_i,
            ]
        )
        if (
            not mins[0]
            or mins[1] != maxs[1]
            or mins[2] != maxs[2]
            or mins[3] != maxs[3]
            or mins[4] != maxs[4]
        ):
            if mins[0] and (
                mins[1] != maxs[1]
                or mins[2] != maxs[2]
                or mins[3] != maxs[3]
                or mins[4] != maxs[4]
            ):
                if mins[4] != maxs[4]:
                    self._w36_skew_fallbacks = (
                        int(getattr(self, "_w36_skew_fallbacks", 0)) + 1
                    )
                    w36_stats = globals().get("_W36_HEAD_OVERLAP_STATS")
                    if isinstance(w36_stats, dict):
                        w36_stats["skew_fallbacks"] = (
                            w36_stats.get("skew_fallbacks", 0) + 1
                        )
                logger.error(
                    "DSV4 prefill graph padded HEAD W34/W36 rank skew "
                    "(symm_req=%d/%d symm_elig=%d/%d rs_req=%d/%d w36=%d/%d) for rows %d; "
                    "disabling bucket symmetrically.",
                    mins[1],
                    maxs[1],
                    mins[2],
                    maxs[2],
                    mins[3],
                    maxs[3],
                    mins[4],
                    maxs[4],
                    bucket_rows,
                )
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.failed += 1
            self.stats.eager += 1
            return None
        if (mins[1] and mins[2]) or mins[3]:
            from sglang.srt.models.deepseek_common.moe_transport import (
                finalize_w34_padded_head_symm_moe_collective,
            )

            # Phase 2: vote effective bucket dispatch (#1/#1A settings and pull
            # caps) and ordered missing symm keys across all ranks before any
            # cache miss enters get_cp_prefill_symm rendezvous or eager body.
            try:
                symm_ok = finalize_w34_padded_head_symm_moe_collective(
                    w34_symm_plan,
                    dispatch_signature=w34_dispatch_sig,
                    gather_fn=_all_ranks_gather_object,
                )
            except Exception:  # noqa: BLE001 - mid-collective failure fails fast
                self._disable_padded_bucket(bucket_rows, graph_key)
                self.stats.failed += 1
                raise
            if not symm_ok:
                self._disable_padded_bucket(bucket_rows, graph_key)
                self.stats.failed += 1
                self.stats.eager += 1
                return None

        # Run the real exact-B HEAD body eagerly on the exact in-graph
        # MoeRowTransport path (forcing bind_cp_moe_symm_transport -> None).
        try:
            with (
                force_moe_row_transport_scope(),
                self._scope(
                    forward_batch,
                    tail,
                    packer,
                    capturing=False,
                    tail_bufs=None,
                    actual_rows=None,
                    head_pad_state=head_pad_state,
                ),
            ):
                out = body(inputs, False)
        except Exception:  # noqa: BLE001 - mid-collective eager prepare fails fast
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.failed += 1
            raise

        passes = self._padded_head_prepared_passes.get(bucket_rows, 0) + 1
        self._padded_head_prepared_passes[bucket_rows] = passes
        self.stats.eager += 1
        if passes >= self.padded_head_warmup:
            self.padded_head_bucket_states[bucket_rows] = BUCKET_PREPARED
        return out

    def _capture_and_validate_padded_head(
        self,
        *,
        graph_key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
        pad_ctx,
    ):
        """F1 hardened capture + post-capture HBM floor + first-replay validation.

        1. Pre-capture free HBM room check across all ranks.
        2. Pre-capture static preparation (pad-mask precompile, 4B scalar buf,
           full static input allocations, shared pool handle) OUTSIDE capture,
           gated by a full-rank ``_all_ranks(prep_ok)`` consensus barrier BEFORE
           any rank enters collective graph capture.
        3. Collective capture body (mid-collective failure marks bucket DISABLED
           and fails fast instead of pretending a post-hoc CPU vote can unwind
           a split NCCL collective).
        4. Post-capture free HBM floor check across all ranks BEFORE publishing.
        5. First-replay validation across all ranks -> ``VALIDATED`` (or ``DISABLED``).
        """
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        actual_rows, bucket_rows, cp_size, _, moe_topks = pad_ctx
        if not self._every_rank_has_capture_room(
            min_free_bytes=self.padded_head_min_free_bytes
        ):
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.eager += 1
            return None

        # Step 2: ALL fallible per-rank static preparation BEFORE entering collectives.
        ca_comm = get_parallel().tp_group.ca_comm
        prep_ok = True
        static = None
        head_pad_buf: Optional[torch.Tensor] = None
        head_pad_state = None
        pool = None
        stream = None
        free_before = 0
        prev_buffers = dict(self._buffers)
        try:
            if (
                ca_comm is not None
                and not ca_comm.disabled
                and not isinstance(ca_comm, CustomAllReduceV2)
            ):
                raise RuntimeError(
                    "Legacy CustomAllReduce unsupported for padded HEAD capture"
                )
            device = inputs[0].device
            if self.padded_head_moe_mask:
                warmup_cp_head_pad_mask_kernel(device, topks=moe_topks)
                head_pad_buf = torch.tensor(
                    [actual_rows], dtype=torch.int32, device=device
                )
                head_pad_state = (head_pad_buf, bucket_rows, cp_size)
            static = self._static_inputs(graph_key[0], inputs, pad_ctx=pad_ctx)
            pool = get_or_create_global_graph_memory_pool(torch.cuda)
            set_graph_pool_id(pool)
            stream = get_or_create_global_graph_capture_stream()
            free_before = torch.cuda.mem_get_info()[0]
        except Exception:  # noqa: BLE001 - all ranks vote BEFORE entering collectives
            logger.exception(
                "DSV4 prefill graph padded HEAD pre-capture static preparation "
                "failed for %s",
                graph_key,
            )
            prep_ok = False

        replaced_buffers = {
            k: prev_buffers.get(k)
            for k, v in self._buffers.items()
            if prev_buffers.get(k) is not v
        }

        if not _all_ranks(prep_ok):
            del static, head_pad_buf
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.failed += 1
            self.stats.eager += 1
            return None

        # Step 3: Collective graph capture with two-phase cross-rank failure
        # consensus so a single-rank exception in __enter__, body, __exit__, or
        # wait_stream synchronizes all ranks before cleanup/raise (never leaving
        # healthy peers hanging at the post-capture collective).
        start = time.perf_counter()
        leaves, out_spec = [], None
        graph = None
        capture_ok = True
        mid_capture_exc: Optional[BaseException] = None
        teardown_ok = True
        teardown_exc: Optional[BaseException] = None
        phase1_voted = False
        ca_discarded = False
        w36_capture_mask = 0
        w36_on = bool(getattr(self, "_w36_head_overlap_q_woa_effective", False))
        try:
            with graph_capture(stream=stream) as ctx:
                try:
                    graph = BreakableCUDAGraph()
                    with (
                        self._scope(
                            forward_batch,
                            tail,
                            None,
                            capturing=True,
                            tail_bufs=None,
                            head_pad_state=head_pad_state,
                            region=HEAD,
                            w36_overlap_q_woa=w36_on,
                            w36_hw_agreed=(
                                w36_on and bool(getattr(self, "_w36_hw_agreed", False))
                            ),
                            head_layer_end=getattr(self, "_w36_head_layer_end", 20),
                        ),
                        graph_pool_capture_scope(),
                        BreakableCUDAGraphCapture(
                            cuda_graph=graph,
                            pool=pool,
                            stream=ctx.stream,
                            capture_error_mode="thread_local",
                        ),
                    ):
                        leaves, out_spec = body(static, True)
                        w36_capture_mask = int(
                            getattr(_live, "w36_capture_layer_mask", 0)
                        )
                except BaseException as exc:  # noqa: BLE001 - vote BEFORE CA exit
                    capture_ok = False
                    mid_capture_exc = exc
                    logger.error(
                        "FATAL mid-collective failure during padded HEAD graph capture "
                        "for %s (coordinating cross-rank vote): %s",
                        graph_key,
                        exc,
                    )
                # Phase 1 vote INSIDE graph_capture BEFORE ca_comm.capture().__exit__
                # invokes collective _register_graph_inputs().
                phase1_voted = True
                capture_ok = _all_ranks(capture_ok)
                if not capture_ok:
                    if isinstance(ca_comm, CustomAllReduceV2) and not ca_comm.disabled:
                        ca_comm.discard_pending_graph_inputs()
                        ca_discarded = True
            if capture_ok:
                torch.cuda.current_stream().wait_stream(stream)
        except BaseException as exc:  # noqa: BLE001 - graph_capture enter/exit or wait_stream fault
            teardown_ok = False
            teardown_exc = exc
            logger.error(
                "FATAL failure during padded HEAD graph_capture context/wait_stream "
                "for %s (coordinating cross-rank vote): %s",
                graph_key,
                exc,
            )

        if not phase1_voted:
            _all_ranks(False)
            capture_ok = False

        all_capture_ok = _all_ranks(capture_ok and teardown_ok)
        if not all_capture_ok:
            if (
                not ca_discarded
                and isinstance(ca_comm, CustomAllReduceV2)
                and not ca_comm.disabled
            ):
                ca_comm.discard_pending_graph_inputs()
            del graph, leaves, head_pad_buf, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.failed += 1
            first_exc = mid_capture_exc if mid_capture_exc is not None else teardown_exc
            if first_exc is not None:
                if isinstance(first_exc, (KeyboardInterrupt, SystemExit)):
                    raise first_exc
                raise RuntimeError(
                    f"DSV4 padded HEAD mid-collective capture failed for {graph_key}; "
                    "all ranks synchronized on DISABLED/cleanup and failing fast."
                ) from first_exc
            raise RuntimeError(
                f"DSV4 padded HEAD mid-collective capture failed on a peer rank for "
                f"{graph_key}; all ranks synchronized on DISABLED/cleanup and failing fast."
            )

        # Step 4: Post-capture free HBM & W36 capture-branch unanimity across
        # all ranks BEFORE publishing the graph (catches single-rank mem_get_info
        # exceptions so peers never hang waiting at the collective vote).
        post_query_ok = True
        post_hbm_ok = False
        free_after = 0
        try:
            free_after = torch.cuda.mem_get_info()[0]
            post_hbm_ok = free_after >= self.padded_head_post_min_free_bytes
        except Exception:  # noqa: BLE001 - coordinate post-capture HBM query across ranks
            logger.exception(
                "DSV4 prefill graph padded HEAD post-capture mem_get_info failed for %s",
                graph_key,
            )
            free_after = 0
            post_hbm_ok = False
            post_query_ok = False

        post_mins, post_maxs = _all_ranks_min_max(
            [
                1 if (post_query_ok and post_hbm_ok) else 0,
                w36_capture_mask,
                1 if post_query_ok else 0,
            ]
        )
        if not post_mins[0] or not post_mins[2] or post_mins[1] != post_maxs[1]:
            del graph, leaves, head_pad_buf, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_bucket(bucket_rows, graph_key)
            if not post_mins[2]:
                self.stats.failed += 1
                logger.error(
                    "DSV4 prefill graph rejected padded HEAD rows %d: post-capture "
                    "mem_get_info failed on at least one rank; bucket disabled "
                    "symmetrically across all ranks.",
                    bucket_rows,
                )
            elif not post_mins[0]:
                self.stats.low_memory += 1
                logger.warning(
                    "DSV4 prefill graph rejected padded HEAD rows %d: post-capture "
                    "free HBM %.2f GiB < post_min_free %d GiB on at least one rank "
                    "(pre=%.2f GiB); bucket disabled, static buffers released, and unpublished.",
                    bucket_rows,
                    free_after / 2**30,
                    self.padded_head_post_min_free_bytes >> 30,
                    free_before / 2**30,
                )
            else:
                self._w36_skew_fallbacks = (
                    int(getattr(self, "_w36_skew_fallbacks", 0)) + 1
                )
                w36_stats = globals().get("_W36_HEAD_OVERLAP_STATS")
                if isinstance(w36_stats, dict):
                    w36_stats["skew_fallbacks"] = (
                        w36_stats.get("skew_fallbacks", 0) + 1
                    )
                self.stats.failed += 1
                logger.error(
                    "DSV4 prefill graph rejected padded HEAD rows %d: post-capture "
                    "W36 layer-mask skew (min=0x%x max=0x%x); bucket disabled symmetrically.",
                    bucket_rows,
                    post_mins[1],
                    post_maxs[1],
                )
            self.stats.eager += 1
            return None

        # Step 5: CAPTURED -> first-replay validation across all ranks -> VALIDATED.
        # Every rank participates in _all_ranks(replay_ok) so a single-rank replay
        # failure never leaves healthy ranks blocked indefinitely waiting on the vote.
        entry = _Graph(
            graph,
            static,
            leaves,
            out_spec,
            head_pad_buf=head_pad_buf,
            bucket_rows=bucket_rows,
            cp_size=cp_size,
        )
        self.padded_head_bucket_states[bucket_rows] = BUCKET_CAPTURED
        self.stats.captured += 1
        self._clock += 1
        entry.last_use = self._clock
        replay_ok = True
        replay_exc: Optional[BaseException] = None
        out = None
        try:
            out = self._replay(
                entry, inputs, forward_batch, tail, packer, pad_ctx=pad_ctx
            )
        except BaseException as exc:  # noqa: BLE001 - coordinate failure across all ranks
            replay_ok = False
            replay_exc = exc
            logger.error(
                "FATAL failure during padded HEAD first-replay validation for %s "
                "(coordinating cross-rank DISABLED + fail-fast): %s",
                graph_key,
                exc,
            )
        all_replay_ok = _all_ranks(replay_ok)
        if not all_replay_ok:
            del entry, graph, leaves, head_pad_buf, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_bucket(bucket_rows, graph_key)
            self.stats.failed += 1
            if replay_exc is not None:
                raise RuntimeError(
                    f"DSV4 padded HEAD first-replay validation failed for {graph_key}; "
                    "all ranks synchronized on DISABLED and failing fast."
                ) from replay_exc
            raise RuntimeError(
                f"DSV4 padded HEAD first-replay validation failed on a peer rank for "
                f"{graph_key}; all ranks synchronized on DISABLED and failing fast."
            )

        self.graphs[graph_key] = entry
        self.padded_head_bucket_states[bucket_rows] = BUCKET_VALIDATED
        logger.info(
            "DSV4 prefill graph validated padded HEAD rows %d: %d segments in %.0f ms, "
            "%.0f MiB, %d graphs, %.1f GiB free (all ranks confirmed)",
            bucket_rows,
            len(graph._segments),
            (time.perf_counter() - start) * 1e3,
            (free_before - free_after) / 2**20,
            len(self.graphs),
            free_after / 2**30,
        )
        return out

    def _run_padded_tail(
        self,
        *,
        region: str,
        rows: int,
        bucket_rows: Optional[int],
        key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
    ):
        # Compute local padded-TAIL decision and lifecycle state WITHOUT early
        # returning so every rank unconditionally participates in the single
        # pre-entry cross-rank consensus before any collective graph branch.
        cp_size = get_parallel().attn_cp_size
        pad_cfg = self._pending_tail_pad_cfg
        tail_spec = self._pending_tail_spec
        local_eligible = False
        global_ids_slot = -1
        state_spec = None
        moe_topks: Tuple[int, ...] = ()
        model = None
        start_l = 0
        end_l = 0
        global_ids_rank_major: Optional[bool] = None
        graph_key: Optional[tuple] = None
        input_sig = None
        variant = "None"
        pad_ctx = None
        kstate = BUCKET_UNPREPARED
        graph_present = False
        in_failed = False
        invariant_broken = False
        alt_bucket_selected = -1
        alt_key_selected: Optional[tuple] = None
        alt_pad_ctx_selected = None
        broken_alt_bucket = -1
        broken_alt_keys: List[Tuple[int, tuple]] = []

        # Steady-state frozen immutable fastpath eligibility.
        # Architectural zero-deadlock symmetry proof (matching W8 Padded HEAD):
        #   (1) `_frozen_immutable_tail_keys` and its bucket/variant index are
        #       published ONCE via an exact 8-rank Gloo intersection at
        #       `set_padded_tail_precapture_mode(False)`, so every rank holds
        #       the exact same immutable frozenset.
        #   (2) Every component of `graph_key` — `region=TAIL`, `bucket_rows`
        #       (from CP-broadcast `rows.max_local`), `state_spec` (from identical
        #       HEAD `cp_rows >= post_combine_norm_min`), model constants
        #       `capture_dspark` & `tail_spec`, and `input_sig` (derived solely
        #       from `bucket_rows` + constant dtypes) — is mathematically identical
        #       across all 8 CP ranks on every step.
        #   (3) Frozen graphs are snapshotted into a read-only MappingProxyType
        #       ``self._frozen_tail_graphs`` and write-protected in
        #       ``self._padded_tail_key_states`` (plus exempt from ``_evict_lru``).
        #       The zero-Gloo fast path trusts ONLY ``self._frozen_tail_graphs``
        #       and never reads mutable dicts, so rank-local state/graph
        #       corruption cannot split 7 peers on fast path vs 1 peer on Gloo.
        #   (4) Any genuinely uncaptured / non-frozen ``(bucket, variant)`` misses
        #       ``self._frozen_tail_graphs`` on ALL 8 ranks simultaneously and
        #       synchronously enters the preserved 18-field Gloo consensus +
        #       two-phase P0-1 capture fault barrier + P1-2 repair below.
        #   (5) ``always_consensus`` is coordinated across all 8 ranks during
        #       startup freeze (any rank with True forces all ranks to True and
        #       clears ``_frozen_zero_gloo_enabled`` / frozen keys), is exposed
        #       only as a read-only property, and is voted in ``capture_mode_bits``
        #       on every non-frozen entry.
        frozen_fastpath_allowed = bool(
            self._frozen_zero_gloo_enabled
            and self._padded_tail_frozen_ready
            and bool(self._frozen_tail_graphs)
            and not self._padded_tail_precapture_active
            and not self._padded_head_precapture_active
            and self._padded_tail_precapture_completed
        )
        if frozen_fastpath_allowed and bucket_rows is None:
            return _PADDED_TAIL_BYPASS

        if (
            bucket_rows is not None
            and not (self.padded_tail_moe_mask and not _cp_head_pad_mask_eligible())
            and pad_cfg is not None
            and tail_spec is not None
            and tail is not None
        ):
            global_ids_slot, state_spec, moe_topks, model, start_l, end_l = pad_cfg
            global_ids_rank_major = _can_pad_tail_inputs(
                model=model,
                start=start_l,
                end=end_l,
                region=region,
                actual_rows=rows,
                bucket_rows=bucket_rows,
                state_spec=state_spec,
                inputs=inputs,
                global_ids_slot=global_ids_slot,
                cp_size=cp_size,
                tail_spec=tail_spec,
            )
            if global_ids_rank_major is not None:
                local_eligible = True
                graph_key = self._build_padded_tail_graph_key(
                    region=region,
                    bucket_rows=bucket_rows,
                    key=key,
                    inputs=inputs,
                    global_ids_slot=global_ids_slot,
                    global_ids_rank_major=global_ids_rank_major,
                    cp_size=cp_size,
                )
                input_sig = graph_key[3]
                variant = _tail_state_variant(state_spec)
                pad_ctx = (
                    rows,
                    bucket_rows,
                    cp_size,
                    global_ids_slot,
                    moe_topks,
                    global_ids_rank_major,
                )
                if frozen_fastpath_allowed:
                    # Frozen O(1) Hit #1: exact primary (bucket, variant, key, input_sig)
                    # Trusts ONLY read-only ``self._frozen_tail_graphs`` (0 Gloo, 0 hash,
                    # zero reads of mutable ``_padded_tail_key_states`` / ``graphs`` / ``_failed``).
                    frozen_entry = self._frozen_tail_graphs.get(graph_key)
                    if frozen_entry is not None:
                        self._clock += 1
                        frozen_entry.last_use = self._clock
                        return self._replay(
                            frozen_entry,
                            inputs,
                            forward_batch,
                            tail,
                            packer,
                            pad_ctx=pad_ctx,
                        )
                    # Frozen O(1) Hit #2: deterministic smallest larger frozen
                    # bucket for exact same `(variant, key, input_sig)` (e.g.,
                    # sub-16 HcNormed deterministically landing on frozen 16:HcNormed).
                    for frozen_alt_b in self._frozen_immutable_variant_buckets.get(
                        variant, ()
                    ):
                        if frozen_alt_b <= bucket_rows:
                            continue
                        frozen_alt_key = self._build_padded_tail_graph_key(
                            region=region,
                            bucket_rows=frozen_alt_b,
                            key=key,
                            inputs=inputs,
                            global_ids_slot=global_ids_slot,
                            global_ids_rank_major=global_ids_rank_major,
                            cp_size=cp_size,
                        )
                        frozen_alt_entry = self._frozen_tail_graphs.get(frozen_alt_key)
                        if frozen_alt_entry is None:
                            continue
                        frozen_alt_rank_major = _can_pad_tail_inputs(
                            model=model,
                            start=start_l,
                            end=end_l,
                            region=region,
                            actual_rows=rows,
                            bucket_rows=frozen_alt_b,
                            state_spec=state_spec,
                            inputs=inputs,
                            global_ids_slot=global_ids_slot,
                            cp_size=cp_size,
                            tail_spec=tail_spec,
                        )
                        if frozen_alt_rank_major is None:
                            break
                        self._clock += 1
                        frozen_alt_entry.last_use = self._clock
                        frozen_alt_pad_ctx = (
                            rows,
                            frozen_alt_b,
                            cp_size,
                            global_ids_slot,
                            moe_topks,
                            frozen_alt_rank_major,
                        )
                        return self._replay(
                            frozen_alt_entry,
                            inputs,
                            forward_batch,
                            tail,
                            packer,
                            pad_ctx=frozen_alt_pad_ctx,
                        )

                # Non-frozen / consensus path: read mutable lifecycle state and
                # enter full 18-field cross-rank Gloo consensus + P1-2 repair.
                kstate = self._padded_tail_key_states.get(graph_key, BUCKET_UNPREPARED)
                graph_present = graph_key in self.graphs
                in_failed = graph_key in self._failed
                invariant_broken = _is_tail_key_invariant_broken(kstate, graph_present)

                # Pre-compute Fast Path #2 fallback candidate so all ranks vote
                # on the exact same fallback bucket & key before replaying.
                if (
                    not invariant_broken
                    and not (kstate == BUCKET_VALIDATED and graph_present)
                    and not self._padded_tail_precapture_active
                ):
                    for alt_bucket in self.padded_tail_buckets:
                        if alt_bucket <= bucket_rows:
                            continue
                        alt_key = self._build_padded_tail_graph_key(
                            region=region,
                            bucket_rows=alt_bucket,
                            key=key,
                            inputs=inputs,
                            global_ids_slot=global_ids_slot,
                            global_ids_rank_major=global_ids_rank_major,
                            cp_size=cp_size,
                        )
                        alt_state = self._padded_tail_key_states.get(
                            alt_key, BUCKET_UNPREPARED
                        )
                        alt_present = alt_key in self.graphs
                        if _is_tail_key_invariant_broken(alt_state, alt_present):
                            broken_alt_keys.append((alt_bucket, alt_key))
                            if broken_alt_bucket < 0:
                                broken_alt_bucket = alt_bucket
                            continue
                        if (
                            alt_bucket_selected < 0
                            and alt_state == BUCKET_VALIDATED
                            and alt_present
                        ):
                            alt_rank_major = _can_pad_tail_inputs(
                                model=model,
                                start=start_l,
                                end=end_l,
                                region=region,
                                actual_rows=rows,
                                bucket_rows=alt_bucket,
                                state_spec=state_spec,
                                inputs=inputs,
                                global_ids_slot=global_ids_slot,
                                cp_size=cp_size,
                                tail_spec=tail_spec,
                            )
                            if alt_rank_major is not None:
                                alt_bucket_selected = alt_bucket
                                alt_key_selected = alt_key
                                alt_pad_ctx_selected = (
                                    rows,
                                    alt_bucket,
                                    cp_size,
                                    global_ids_slot,
                                    moe_topks,
                                    alt_rank_major,
                                )

        under_cap = self._padded_tail_graph_count() < self.padded_tail_max_graphs
        capture_mode_bits = (
            (int(bool(self._padded_tail_precapture_active)) << 0)
            | (int(bool(self._padded_tail_precapture_completed)) << 1)
            | (int(bool(self._padded_head_precapture_active)) << 2)
            | (int(bool(self.padded_tail_online_capture)) << 3)
            | (int(bool(under_cap)) << 4)
            | (int(bool(self.padded_tail_moe_mask)) << 5)
            | (int(bool(self._padded_tail_always_consensus)) << 6)
            | (int(bool(self._frozen_zero_gloo_enabled)) << 7)
            | (max(0, int(self._padded_tail_precapture_target)) << 8)
        )
        passes_seen = (
            self._padded_tail_key_prepared_passes.get(graph_key, 0)
            if graph_key is not None
            else 0
        )
        kstate_code = (
            _PADDED_TAIL_STATE_CODES.get(kstate, 6)
            | ((1 if in_failed else 0) << 4)
            | (min(passes_seen, 255) << 8)
        )
        variant_code = _TAIL_VARIANT_CODES.get(variant, 3)
        gk_lo, gk_hi = (
            _stable_digest_pair(graph_key) if graph_key is not None else (0, 0)
        )
        isig_lo, isig_hi = (
            _stable_digest_pair(input_sig) if input_sig is not None else (0, 0)
        )
        tspec_lo, tspec_hi = _stable_digest_pair((key, tail_spec))
        alt_lo, alt_hi = (
            _stable_digest_pair(alt_key_selected)
            if alt_key_selected is not None
            else (0, 0)
        )

        # Single lightweight deterministic cross-rank consensus BEFORE entering
        # ANY branch (exact replay / fallback replay / prepare / capture / eager).
        # Zero communication overhead when world_size == 1.
        fp_values = [
            1 if local_eligible else 0,
            -1 if bucket_rows is None else int(bucket_rows),
            int(rows),
            variant_code,
            capture_mode_bits,
            kstate_code,
            1 if graph_present else 0,
            1 if invariant_broken else 0,
            alt_bucket_selected,
            broken_alt_bucket,
            gk_lo,
            gk_hi,
            isig_lo,
            isig_hi,
            tspec_lo,
            tspec_hi,
            alt_lo,
            alt_hi,
        ]
        mins, maxs = _all_ranks_min_max(fp_values)

        same_primary_key = (
            mins[1] == maxs[1]
            and mins[1] > 0
            and mins[10] == maxs[10]
            and mins[11] == maxs[11]
        )

        # P1-2: Lifecycle invariant enforcement (VALIDATED <=> key in self.graphs,
        # and no stray BUCKET_CAPTURED or unknown state on entry for primary OR alt).
        # Takes strict priority over generic consensus-mismatch Eager fallback so
        # ALL ranks emit ERROR and symmetrically disable broken key(s) & pop graphs.
        any_primary_invariant_broken = maxs[7] > 0
        max_broken_alt = maxs[9]
        if any_primary_invariant_broken or max_broken_alt > 0:
            logger.error(
                "DSV4 prefill graph padded TAIL lifecycle invariant violation "
                "(bucket=%s actual_rows=%d variant=%s local_state=%s "
                "local_graph_present=%s primary_broken_any=%s broken_alt_bucket=%d "
                "graph_key=%s); symmetrically disabling broken key(s) and "
                "falling back to eager across all ranks.",
                bucket_rows,
                rows,
                variant,
                kstate,
                graph_present,
                any_primary_invariant_broken,
                max_broken_alt,
                graph_key,
            )
            if any_primary_invariant_broken:
                if same_primary_key and graph_key is not None and bucket_rows is not None:
                    self._disable_padded_tail_key(bucket_rows, graph_key)
                elif invariant_broken and graph_key is not None and bucket_rows is not None:
                    self._disable_padded_tail_key(bucket_rows, graph_key)
            if max_broken_alt > 0:
                for b_alt, k_alt in broken_alt_keys:
                    self._disable_padded_tail_key(b_alt, k_alt)
                if (
                    local_eligible
                    and same_primary_key
                    and bucket_rows is not None
                    and max_broken_alt > bucket_rows
                    and global_ids_rank_major is not None
                ):
                    sym_alt_key = self._build_padded_tail_graph_key(
                        region=region,
                        bucket_rows=max_broken_alt,
                        key=key,
                        inputs=inputs,
                        global_ids_slot=global_ids_slot,
                        global_ids_rank_major=global_ids_rank_major,
                        cp_size=cp_size,
                    )
                    self._disable_padded_tail_key(max_broken_alt, sym_alt_key)
            self.stats.failed += 1
            self.stats.eager += 1
            return None

        mismatches = [
            f"{name}(local={fp_values[i]},min={mins[i]},max={maxs[i]})"
            for i, name in enumerate(_PADDED_TAIL_CONSENSUS_FIELDS)
            if mins[i] != maxs[i]
        ]
        if mismatches:
            logger.warning(
                "DSV4 prefill graph padded TAIL cross-rank pre-entry consensus "
                "mismatch -> fail-closed eager on all ranks: %s "
                "(bucket=%s actual_rows=%d variant=%s)",
                ", ".join(mismatches),
                bucket_rows,
                rows,
                variant,
            )
            self.stats.eager += 1
            return None

        # All ranks unanimously agreed no padded TAIL bucket applies (e.g.
        # rows > max(padded_tail_buckets)); allow exact-row path in ``_run``.
        if bucket_rows is None:
            return _PADDED_TAIL_BYPASS

        if not local_eligible:
            self.stats.eager += 1
            return None

        assert graph_key is not None and pad_ctx is not None

        # Fast path #1: exact (bucket, variant, key, input_sig) VALIDATED hit.
        # Consensus above guarantees graph_key is present in self.graphs on every rank.
        if kstate == BUCKET_VALIDATED:
            graph = self.graphs[graph_key]
            self._clock += 1
            graph.last_use = self._clock
            return self._replay(
                graph, inputs, forward_batch, tail, packer, pad_ctx=pad_ctx
            )

        # Fast path #2 (online serving): consensus above guarantees all ranks
        # selected the identical smallest larger VALIDATED bucket & graph_key.
        if alt_bucket_selected > 0 and alt_key_selected is not None:
            graph = self.graphs[alt_key_selected]
            self._clock += 1
            graph.last_use = self._clock
            return self._replay(
                graph,
                inputs,
                forward_batch,
                tail,
                packer,
                pad_ctx=alt_pad_ctx_selected,
            )

        if kstate == BUCKET_DISABLED or in_failed:
            self.stats.eager += 1
            return None

        if self._padded_tail_precapture_active:
            if not under_cap:
                self._disable_padded_tail_key(bucket_rows, graph_key)
                self.stats.eager += 1
                return None
        else:
            # Stay quietly eager during pre-startup warmups (prefill_shapes /
            # HEAD precapture) before startup TAIL precapture runs in descending
            # bucket order so static buffers allocate at max bucket size first.
            if (
                not self._padded_tail_precapture_completed
                or self._padded_head_precapture_active
            ):
                self.stats.eager += 1
                return None
            can_online_capture = self.padded_tail_online_capture and under_cap
            if graph_key not in self._padded_tail_warned_misses:
                self._padded_tail_warned_misses.add(graph_key)
                if get_parallel().tp_rank == 0:
                    logger.warning(
                        "DSV4 prefill graph padded TAIL online miss: "
                        "bucket=%d actual_rows=%d variant=%s state_spec=%r "
                        "validated_for_bucket=%s validated_variants=%s "
                        "(online_capture=%d, tail_graphs=%d/%d) -> %s",
                        bucket_rows,
                        rows,
                        variant,
                        state_spec,
                        [
                            v
                            for v in self.expected_padded_tail_variants(bucket_rows)
                            if self._padded_tail_variant_state(bucket_rows, v)
                            == BUCKET_VALIDATED
                        ],
                        self.validated_padded_tail_variants(),
                        int(self.padded_tail_online_capture),
                        self._padded_tail_graph_count(),
                        self.padded_tail_max_graphs,
                        "controlled 8-rank online capture"
                        if can_online_capture
                        else "eager fallback",
                    )
            if not can_online_capture:
                self.stats.eager += 1
                return None

        if kstate == BUCKET_UNPREPARED:
            return self._prepare_padded_tail_bucket_eager(
                bucket_rows=bucket_rows,
                graph_key=graph_key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
                pad_ctx=pad_ctx,
            )
        if kstate == BUCKET_PREPARED:
            return self._capture_and_validate_padded_tail(
                graph_key=graph_key,
                inputs=inputs,
                body=body,
                forward_batch=forward_batch,
                tail=tail,
                packer=packer,
                pad_ctx=pad_ctx,
            )
        # Unexpected lifecycle state (e.g. stale BUCKET_CAPTURED): never fail
        # silently — log explicitly and symmetrically disable across all ranks.
        logger.error(
            "DSV4 prefill graph padded TAIL unexpected lifecycle state %s for "
            "bucket=%d (%s) %s; disabling key and falling back to eager.",
            kstate,
            bucket_rows,
            variant,
            graph_key,
        )
        self._disable_padded_tail_key(bucket_rows, graph_key)
        self.stats.failed += 1
        self.stats.eager += 1
        return None

    def _prepare_padded_tail_bucket_eager(
        self,
        *,
        bucket_rows: int,
        graph_key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
        pad_ctx,
    ):
        """Execute one bucket-sized out-of-capture pass along the EXACT in-graph
        ``cp_tail_attention_inline`` + ``MoeRowTransport`` + pad-mask path so every
        ``bucket_rows``-specialized kernel compiles outside CUDA graph capture."""
        (
            actual_rows,
            _,
            cp_size,
            global_ids_slot,
            moe_topks,
            global_ids_rank_major,
        ) = _unpack_pad_ctx(pad_ctx)
        tail_spec = self._pending_tail_spec
        captured_aux = self._pending_aux
        prep_setup_ok = True
        head_pad_state = None
        prep_inputs: Optional[List[Optional[torch.Tensor]]] = None
        prep_tail_bufs: Optional[_TailAttnBuffers] = None
        try:
            device = inputs[0].device
            if self.padded_tail_moe_mask:
                warmup_cp_head_pad_mask_kernel(device, topks=moe_topks)
                valid_buf = torch.tensor(
                    [actual_rows], dtype=torch.int32, device=device
                )
                head_pad_state = (valid_buf, bucket_rows, cp_size)
            prep_inputs = []
            for slot, t in enumerate(inputs):
                if t is None:
                    prep_inputs.append(None)
                    continue
                is_global = slot == global_ids_slot and global_ids_rank_major
                shape = _padded_input_shape(
                    t,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=is_global,
                )
                buf = torch.empty(shape, dtype=t.dtype, device=t.device)
                _copy_padded_input(
                    buf,
                    t,
                    actual_rows=actual_rows,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=is_global,
                )
                prep_inputs.append(buf)
            attn_backend = get_attn_backend()
            _, extra_widths, _, _, _, present_ratios = tail_spec
            prep_tail_bufs = _TailAttnBuffers(
                rows=bucket_rows,
                cp_size=cp_size,
                tail=tail,
                core=attn_backend.forward_metadata.core_attn_metadata,
                present_ratios=present_ratios,
                extra_ratios=tuple(r for r, _ in extra_widths),
            )
            prep_tail_bufs.refresh(tail, attn_backend, actual_rows=actual_rows)
        except Exception:  # noqa: BLE001 - all ranks vote before entering collectives
            logger.exception(
                "DSV4 prefill graph padded TAIL eager-prepare setup failed for rows %d",
                bucket_rows,
            )
            prep_setup_ok = False
        if not _all_ranks(prep_setup_ok):
            del prep_inputs, prep_tail_bufs
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.failed += 1
            self.stats.eager += 1
            return None

        live_actual_rows = actual_rows if actual_rows < bucket_rows else None
        prep_run_ok = True
        prep_run_exc: Optional[BaseException] = None
        leaves, out_spec = [], None
        try:
            with (
                force_moe_row_transport_scope(),
                self._scope(
                    forward_batch,
                    tail,
                    packer,
                    capturing=True,
                    tail_bufs=prep_tail_bufs,
                    actual_rows=live_actual_rows,
                    head_pad_state=head_pad_state,
                ),
            ):
                leaves, out_spec = body(prep_inputs, True)
        except BaseException as exc:  # noqa: BLE001 - coordinate failure across all ranks
            prep_run_ok = False
            prep_run_exc = exc
            logger.error(
                "FATAL failure during padded TAIL eager-prepare for rows=%d %s "
                "(coordinating cross-rank vote): %s",
                bucket_rows,
                graph_key,
                exc,
            )
        if not _all_ranks(prep_run_ok):
            del prep_inputs, prep_tail_bufs, leaves
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.failed += 1
            if prep_run_exc is not None:
                raise prep_run_exc
            raise RuntimeError(
                f"DSV4 padded TAIL eager-prepare failed on a peer rank for "
                f"rows={bucket_rows} {graph_key}; all ranks synchronized on DISABLED."
            )

        if captured_aux and packer is not None:
            if live_actual_rows is not None:
                packer.extend(
                    tuple(a[:live_actual_rows].clone() for a in captured_aux)
                )
            else:
                packer.extend(tuple(a.clone() for a in captured_aux))

        if live_actual_rows is not None:
            out_state = rebuild_state(leaves, out_spec).take_rows(
                lambda t: t[:live_actual_rows].clone()
            )
            out = flatten_state(out_state)
        else:
            out = (
                [None if o is None else o.clone() for o in leaves],
                out_spec,
            )
        del prep_inputs, prep_tail_bufs

        self._register_padded_tail_key(bucket_rows, graph_key)
        passes = self._padded_tail_key_prepared_passes.get(graph_key, 0) + 1
        self._padded_tail_key_prepared_passes[graph_key] = passes
        self.stats.eager += 1
        if passes >= self.padded_tail_warmup:
            self._padded_tail_key_states[graph_key] = BUCKET_PREPARED
        else:
            self._padded_tail_key_states[graph_key] = BUCKET_UNPREPARED
        return out

    def _capture_and_validate_padded_tail(
        self,
        *,
        graph_key,
        inputs,
        body,
        forward_batch,
        tail,
        packer,
        pad_ctx,
    ):
        """Hardened 5-step padded TAIL capture matching W8 HEAD safety invariants.

        1. Pre-capture free HBM room check across all ranks.
        2. Pre-capture static preparation (pad-mask precompile, 4B scalar buf,
           static inputs, bucket-sized ``_TailAttnBuffers``, shared pool handle)
           OUTSIDE capture, gated by ``_all_ranks(prep_ok)`` BEFORE collectives.
        3. Collective ``BreakableCUDAGraphCapture`` (mid-collective failure marks
           bucket ``DISABLED``, releases unreferenced buffers, and fails fast).
        4. Post-capture free HBM floor check across all ranks BEFORE publishing
           (reclaiming newly created/grown ``self._buffers`` on reject).
        5. Cross-rank synchronized first-replay validation -> ``VALIDATED`` /
           ``DISABLED`` (never leaves healthy ranks hanging on single-rank fault).
        """
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        (
            actual_rows,
            bucket_rows,
            cp_size,
            _,
            moe_topks,
            _,
        ) = _unpack_pad_ctx(pad_ctx)
        tail_spec = self._pending_tail_spec
        captured_aux = self._pending_aux
        variant = self._register_padded_tail_key(bucket_rows, graph_key)
        if not self._every_rank_has_capture_room(
            min_free_bytes=self.padded_tail_min_free_bytes
        ):
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.eager += 1
            return None

        ca_comm = get_parallel().tp_group.ca_comm
        prep_ok = True
        static = None
        tail_pad_buf: Optional[torch.Tensor] = None
        tail_bufs: Optional[_TailAttnBuffers] = None
        head_pad_state = None
        pool = None
        stream = None
        prev_buffers = dict(self._buffers)
        try:
            if (
                ca_comm is not None
                and not ca_comm.disabled
                and not isinstance(ca_comm, CustomAllReduceV2)
            ):
                raise RuntimeError(
                    "Legacy CustomAllReduce unsupported for padded TAIL capture"
                )
            device = inputs[0].device
            if self.padded_tail_moe_mask:
                warmup_cp_head_pad_mask_kernel(device, topks=moe_topks)
                tail_pad_buf = torch.tensor(
                    [actual_rows], dtype=torch.int32, device=device
                )
                head_pad_state = (tail_pad_buf, bucket_rows, cp_size)
            static = self._static_inputs(graph_key[0], inputs, pad_ctx=pad_ctx)
            attn_backend = get_attn_backend()
            _, extra_widths, _, _, _, present_ratios = tail_spec
            tail_bufs = _TailAttnBuffers(
                rows=bucket_rows,
                cp_size=cp_size,
                tail=tail,
                core=attn_backend.forward_metadata.core_attn_metadata,
                present_ratios=present_ratios,
                extra_ratios=tuple(r for r, _ in extra_widths),
            )
            tail_bufs.refresh(tail, attn_backend, actual_rows=actual_rows)
            pool = get_or_create_global_graph_memory_pool(torch.cuda)
            set_graph_pool_id(pool)
            stream = get_or_create_global_graph_capture_stream()
        except Exception:  # noqa: BLE001 - all ranks vote BEFORE entering collectives
            logger.exception(
                "DSV4 prefill graph padded TAIL pre-capture static preparation "
                "failed for %s",
                graph_key,
            )
            prep_ok = False

        replaced_buffers = {
            k: prev_buffers.get(k)
            for k, v in self._buffers.items()
            if prev_buffers.get(k) is not v
        }

        if not _all_ranks(prep_ok):
            del static, tail_pad_buf, tail_bufs
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.failed += 1
            self.stats.eager += 1
            return None

        start = time.perf_counter()
        free_before = 0
        leaves, out_spec = [], None
        graph = None
        capture_ok = True
        mid_capture_exc: Optional[BaseException] = None
        teardown_ok = True
        teardown_exc: Optional[BaseException] = None
        phase1_voted = False
        ca_discarded = False
        live_actual_rows = actual_rows if actual_rows < bucket_rows else None
        try:
            free_before = torch.cuda.mem_get_info()[0]
            with graph_capture(stream=stream) as ctx:
                try:
                    graph = BreakableCUDAGraph()
                    with (
                        self._scope(
                            forward_batch,
                            tail,
                            None,
                            capturing=True,
                            tail_bufs=tail_bufs,
                            actual_rows=live_actual_rows,
                            head_pad_state=head_pad_state,
                        ),
                        graph_pool_capture_scope(),
                        BreakableCUDAGraphCapture(
                            cuda_graph=graph,
                            pool=pool,
                            stream=ctx.stream,
                            capture_error_mode="thread_local",
                        ),
                    ):
                        leaves, out_spec = body(static, True)
                except BaseException as exc:  # noqa: BLE001 - vote BEFORE CA exit!
                    capture_ok = False
                    mid_capture_exc = exc
                    logger.error(
                        "FATAL mid-collective failure during padded TAIL graph capture "
                        "for rows=%d (%s) %s (coordinating cross-rank vote): %s",
                        bucket_rows,
                        variant,
                        graph_key,
                        exc,
                    )
                # Phase 1 vote INSIDE graph_capture BEFORE ca_comm.capture().__exit__
                # invokes collective _register_graph_inputs(). All ranks discard
                # pending CA inputs symmetrically so healthy peers never hang.
                phase1_voted = True
                capture_ok = _all_ranks(capture_ok)
                if not capture_ok:
                    if isinstance(ca_comm, CustomAllReduceV2) and not ca_comm.disabled:
                        ca_comm.discard_pending_graph_inputs()
                        ca_discarded = True
            if capture_ok:
                torch.cuda.current_stream().wait_stream(stream)
        except BaseException as exc:  # noqa: BLE001 - graph_capture enter/exit or wait_stream fault
            teardown_ok = False
            teardown_exc = exc
            logger.error(
                "FATAL failure during padded TAIL graph_capture context/wait_stream "
                "for rows=%d (%s) %s (coordinating cross-rank vote): %s",
                bucket_rows,
                variant,
                graph_key,
                exc,
            )

        # If a rank failed inside graph_capture.__enter__ before Phase 1, match
        # peers' Phase 1 vote so healthy ranks discard CA inputs and exit cleanly.
        if not phase1_voted:
            _all_ranks(False)
            capture_ok = False

        # Phase 2 vote AFTER graph_capture exit + wait_stream so any single-rank
        # failure in __enter__, capture body, __exit__, or wait_stream synchronizes
        # ALL ranks symmetrically before cleanup or raise (zero 7-rank deadlock).
        all_capture_ok = _all_ranks(capture_ok and teardown_ok)
        if not all_capture_ok:
            if (
                not ca_discarded
                and isinstance(ca_comm, CustomAllReduceV2)
                and not ca_comm.disabled
            ):
                ca_comm.discard_pending_graph_inputs()
            del graph, leaves, tail_pad_buf, tail_bufs, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.failed += 1
            first_exc = mid_capture_exc if mid_capture_exc is not None else teardown_exc
            if first_exc is not None:
                if isinstance(first_exc, (KeyboardInterrupt, SystemExit)):
                    raise first_exc
                raise RuntimeError(
                    f"DSV4 padded TAIL mid-collective capture failed for rows={bucket_rows} "
                    f"({variant}) {graph_key}; all ranks synchronized on DISABLED/cleanup "
                    "and failing fast."
                ) from first_exc
            raise RuntimeError(
                f"DSV4 padded TAIL mid-collective capture failed on a peer rank for "
                f"rows={bucket_rows} ({variant}) {graph_key}; all ranks synchronized on "
                "DISABLED/cleanup and failing fast."
            )

        try:
            free_after = torch.cuda.mem_get_info()[0]
            post_hbm_ok = free_after >= self.padded_tail_post_min_free_bytes
        except Exception:  # noqa: BLE001 - coordinate post-capture HBM check across ranks
            logger.exception(
                "DSV4 prefill graph padded TAIL post-capture mem_get_info failed for %s",
                graph_key,
            )
            free_after = 0
            post_hbm_ok = False
        if not _all_ranks(post_hbm_ok):
            del graph, leaves, tail_pad_buf, tail_bufs, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.low_memory += 1
            logger.warning(
                "DSV4 prefill graph rejected padded TAIL rows %d (%s): post-capture "
                "free HBM %.2f GiB < post_min_free %d GiB on at least one rank "
                "(pre=%.2f GiB); variant disabled, static buffers released, and unpublished.",
                bucket_rows,
                variant,
                free_after / 2**30,
                self.padded_tail_post_min_free_bytes >> 30,
                free_before / 2**30,
            )
            self.stats.eager += 1
            return None

        entry = _Graph(
            graph,
            static,
            leaves,
            out_spec,
            tail_bufs=tail_bufs,
            aux_outputs=tuple(captured_aux) if captured_aux else (),
            head_pad_buf=tail_pad_buf,
            bucket_rows=bucket_rows,
            cp_size=cp_size,
        )
        self._padded_tail_key_states[graph_key] = BUCKET_CAPTURED
        self.stats.captured += 1
        self._clock += 1
        entry.last_use = self._clock
        replay_ok = True
        replay_exc: Optional[BaseException] = None
        out = None
        try:
            out = self._replay(
                entry, inputs, forward_batch, tail, packer, pad_ctx=pad_ctx
            )
        except BaseException as exc:  # noqa: BLE001 - coordinate failure across all ranks
            replay_ok = False
            replay_exc = exc
            logger.error(
                "FATAL failure during padded TAIL first-replay validation for "
                "rows=%d (%s) %s (coordinating cross-rank DISABLED + fail-fast): %s",
                bucket_rows,
                variant,
                graph_key,
                exc,
            )
        all_replay_ok = _all_ranks(replay_ok)
        if not all_replay_ok:
            del entry, graph, leaves, tail_pad_buf, tail_bufs, static
            self._release_unreferenced_buffers(replaced_buffers)
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            self._disable_padded_tail_key(bucket_rows, graph_key)
            self.stats.failed += 1
            if replay_exc is not None:
                raise RuntimeError(
                    f"DSV4 padded TAIL first-replay validation failed for rows={bucket_rows} "
                    f"({variant}) {graph_key}; all ranks synchronized on DISABLED and failing fast."
                ) from replay_exc
            raise RuntimeError(
                f"DSV4 padded TAIL first-replay validation failed on a peer rank for "
                f"rows={bucket_rows} ({variant}) {graph_key}; all ranks synchronized on DISABLED and failing fast."
            )

        self.graphs[graph_key] = entry
        self._padded_tail_key_states[graph_key] = BUCKET_VALIDATED
        logger.info(
            "DSV4 prefill graph validated padded TAIL rows %d (%s): %d segments "
            "(tail_inline) in %.0f ms, %.0f MiB, %d graphs, %.1f GiB free "
            "(all ranks confirmed)",
            bucket_rows,
            variant,
            len(graph._segments),
            (time.perf_counter() - start) * 1e3,
            (free_before - free_after) / 2**20,
            len(self.graphs),
            free_after / 2**30,
        )
        return out

    def _maybe_capture(self, graph_key, inputs, body, forward_batch, tail):
        if graph_key in self._failed:
            return None
        seen = self._seen.get(graph_key, 0)
        self._seen[graph_key] = seen + 1
        region, rows = graph_key[0], graph_key[1]
        is_extra = self._is_extra_head(region, rows)
        req_warmup = self.extra_head_warmup if is_extra else self.warmup
        req_free_bytes = (
            self.extra_head_min_free_bytes if is_extra else self.min_free_bytes
        )
        if seen < req_warmup or not self._every_rank_has_capture_room(
            min_free_bytes=req_free_bytes
        ):
            return None
        if is_extra:
            extra_keys = [k for k in self.graphs if self._is_extra_head(k[0], k[1])]
            if len(extra_keys) >= self.extra_head_max_graphs:
                victim = min(extra_keys, key=lambda k: self.graphs[k].last_use)
                evicted = self.graphs.pop(victim)
                logger.info(
                    "DSV4 prefill graph evicted extra %s rows %d (%d replays)",
                    victim[0],
                    victim[1],
                    evicted.replays,
                )
        if (
            sum(
                1
                for k in self.graphs
                if k[0] == region
                and not self._is_padded_bucket(k[0], k[1])
                and k not in self._padded_tail_graph_keys
            )
            >= self.max_graphs
        ):
            self._evict_lru(region)
        return self._capture(graph_key, inputs, body, forward_batch, tail)

    def _every_rank_has_capture_room(
        self, *, min_free_bytes: Optional[int] = None
    ) -> bool:
        # Replay needs every rank's graph (the segments hold collectives), so the
        # ranks capture together or not at all.
        threshold = self.min_free_bytes if min_free_bytes is None else min_free_bytes
        free, _ = torch.cuda.mem_get_info()
        if _all_ranks(free >= threshold):
            return True
        self.stats.low_memory += 1
        if self.stats.low_memory % _LOG_EVERY == 1:
            logger.warning(
                "DSV4 prefill graph: a rank has under %d MiB free (this rank "
                "%.1f GiB); shapes not captured yet run eagerly (%d so far)",
                threshold >> 20,
                free / 2**30,
                self.stats.low_memory,
            )
        return False

    def _evict_lru(self, region: str) -> None:
        candidates = [
            k
            for k in self.graphs
            if k[0] == region
            and not self._is_padded_bucket(k[0], k[1])
            and k not in self._padded_tail_graph_keys
            and k not in self._frozen_immutable_tail_keys
        ]
        if not candidates:
            # Permanently exempt startup-frozen immutable TAIL graphs from LRU eviction!
            candidates = [
                k
                for k in self.graphs
                if k[0] == region and k not in self._frozen_immutable_tail_keys
            ]
        if not candidates:
            return
        non_extra = [k for k in candidates if not self._is_extra_head(k[0], k[1])]
        pool = non_extra if non_extra else candidates
        victim = min(pool, key=lambda k: self.graphs[k].last_use)
        graph = self.graphs.pop(victim)
        logger.info(
            "DSV4 prefill graph evicted %s rows %d (%d replays)",
            victim[0],
            victim[1],
            graph.replays,
        )

    def _static_inputs(
        self, region, inputs, *, pad_ctx=None
    ) -> List[Optional[torch.Tensor]]:
        """Fixed-address inputs of a new graph. The graphs of one range never
        replay concurrently and load their inputs right before replay, so they
        share one growing buffer per input slot (views of its prefix)."""
        static = []
        for slot, t in enumerate(inputs):
            if t is None:
                static.append(None)
                continue
            if pad_ctx is not None:
                (
                    actual_rows,
                    bucket_rows,
                    cp_size,
                    global_ids_slot,
                    _,
                    global_ids_rank_major,
                ) = _unpack_pad_ctx(pad_ctx)
                is_global_ids = slot == global_ids_slot and global_ids_rank_major
                target_shape = _padded_input_shape(
                    t,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=is_global_ids,
                )
                target_numel = math.prod(target_shape)
            else:
                target_shape = t.shape
                target_numel = t.numel()
            buf_key = (region, slot, t.dtype)
            buf = self._buffers.get(buf_key)
            if buf is None or buf.numel() < target_numel:
                # Earlier graphs keep the old buffer alive through their views.
                buf = self._buffers[buf_key] = torch.empty(
                    target_numel, dtype=t.dtype, device=t.device
                )
            s = buf[:target_numel].view(target_shape)
            if pad_ctx is not None:
                (
                    actual_rows,
                    bucket_rows,
                    cp_size,
                    global_ids_slot,
                    _,
                    global_ids_rank_major,
                ) = _unpack_pad_ctx(pad_ctx)
                _copy_padded_input(
                    s,
                    t,
                    actual_rows=actual_rows,
                    bucket_rows=bucket_rows,
                    cp_size=cp_size,
                    is_global_ids=(slot == global_ids_slot and global_ids_rank_major),
                )
            else:
                s.copy_(t)
            static.append(s)
        return static

    def _capture(self, graph_key, inputs, body, forward_batch, tail):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        tail_spec = self._pending_tail_spec
        captured_aux = self._pending_aux

        ca_comm = get_parallel().tp_group.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and not isinstance(ca_comm, CustomAllReduceV2)
        ):
            # Legacy CA keeps pending graph buffers in C++ and cannot discard a failed capture.
            return None
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info()[0]
        ok, leaves, out_spec = True, [], None
        tail_bufs: Optional[_TailAttnBuffers] = None
        w36_capture_mask = 0
        w36_on = (
            bool(getattr(self, "_w36_head_overlap_q_woa_effective", False))
            if graph_key[0] == HEAD
            else False
        )
        stream = get_or_create_global_graph_capture_stream()
        with graph_capture(stream=stream) as ctx:
            try:
                static = self._static_inputs(graph_key[0], inputs)
                if tail_spec is not None:
                    attn_backend = get_attn_backend()
                    _, extra_widths, _, _, _, present_ratios = tail_spec
                    tail_bufs = _TailAttnBuffers(
                        rows=graph_key[1],
                        cp_size=get_parallel().attn_cp_size,
                        tail=tail,
                        core=attn_backend.forward_metadata.core_attn_metadata,
                        present_ratios=present_ratios,
                        extra_ratios=tuple(r for r, _ in extra_widths),
                    )
                    tail_bufs.refresh(tail, attn_backend)
                pool = get_or_create_global_graph_memory_pool(torch.cuda)
                set_graph_pool_id(pool)
                graph = BreakableCUDAGraph()
                with (
                    self._scope(
                        forward_batch,
                        tail,
                        None,
                        capturing=True,
                        tail_bufs=tail_bufs,
                        region=graph_key[0],
                        w36_overlap_q_woa=w36_on,
                        w36_hw_agreed=(
                            w36_on and bool(getattr(self, "_w36_hw_agreed", False))
                        ),
                        head_layer_end=getattr(self, "_w36_head_layer_end", 20),
                    ),
                    graph_pool_capture_scope(),
                    BreakableCUDAGraphCapture(
                        cuda_graph=graph,
                        pool=pool,
                        stream=ctx.stream,
                        capture_error_mode="thread_local",
                    ),
                ):
                    leaves, out_spec = body(static, True)
                    w36_capture_mask = int(
                        getattr(_live, "w36_capture_layer_mask", 0)
                    )
            except Exception:  # noqa: BLE001 - every rank votes on the outcome below
                logger.exception("DSV4 prefill graph capture failed for %s", graph_key)
                ok = False
            # CA input registration on context exit must follow the same vote on every rank.
            cap_mins, cap_maxs = _all_ranks_min_max(
                [1 if ok else 0, w36_capture_mask]
            )
            if cap_mins[0] == 1 and cap_mins[1] != cap_maxs[1]:
                self._w36_skew_fallbacks = (
                    int(getattr(self, "_w36_skew_fallbacks", 0)) + 1
                )
                w36_stats = globals().get("_W36_HEAD_OVERLAP_STATS")
                if isinstance(w36_stats, dict):
                    w36_stats["skew_fallbacks"] = (
                        w36_stats.get("skew_fallbacks", 0) + 1
                    )
                logger.error(
                    "DSV4 prefill graph capture W36 layer-mask skew for %s "
                    "(min=0x%x max=0x%x); rejecting graph symmetrically across all ranks.",
                    graph_key,
                    cap_mins[1],
                    cap_maxs[1],
                )
            ok = bool(cap_mins[0] == 1 and cap_mins[1] == cap_maxs[1])
            if not ok:
                if isinstance(ca_comm, CustomAllReduceV2) and not ca_comm.disabled:
                    ca_comm.discard_pending_graph_inputs()
        torch.cuda.current_stream().wait_stream(stream)
        if not ok:
            self._failed.add(graph_key)
            self.stats.failed += 1
            return None
        entry = self.graphs[graph_key] = _Graph(
            graph,
            static,
            leaves,
            out_spec,
            tail_bufs=tail_bufs,
            aux_outputs=tuple(captured_aux) if captured_aux else (),
        )
        self.stats.captured += 1
        free_after = torch.cuda.mem_get_info()[0]
        logger.info(
            "DSV4 prefill graph captured %s rows %d: %d segments%s in %.0f ms, "
            "%.0f MiB, %d graphs, %.1f GiB free",
            graph_key[0],
            graph_key[1],
            len(graph._segments),
            " (tail_inline)" if tail_bufs is not None else "",
            (time.perf_counter() - start) * 1e3,
            (free_before - free_after) / 2**20,
            len(self.graphs),
            free_after / 2**30,
        )
        return entry

    @contextmanager
    def _scope(
        self,
        forward_batch,
        tail,
        packer,
        *,
        capturing: bool,
        tail_bufs: Optional[_TailAttnBuffers] = None,
        actual_rows: Optional[int] = None,
        head_pad_state: Optional[Tuple[torch.Tensor, int, int]] = None,
        region: Optional[str] = None,
        w36_overlap_q_woa: Optional[bool] = False,
        w36_hw_agreed: bool = False,
        head_layer_end: int = 20,
    ):
        if region is not None and not isinstance(region, str):
            raise TypeError(f"region must be str or None, got {type(region).__name__}")
        if isinstance(head_layer_end, bool):
            raise TypeError("head_layer_end must be int, not bool")
        head_layer_end_i = min(20, int(head_layer_end))
        w36_hw_agreed_b = bool(w36_hw_agreed)
        saved = (
            _live.capturing,
            _live.forward_batch,
            _live.tail,
            _live.packer,
            _live.tail_bufs,
            _live.actual_rows,
            getattr(_live, "region", None),
            getattr(_live, "w36_overlap_q_woa", None),
            getattr(_live, "w36_hw_agreed", False),
            getattr(_live, "w36_capture_layer_mask", 0),
            getattr(_live, "head_layer_end", 20),
        )
        prev_pad_mask = set_cp_head_pad_mask_state(head_pad_state)
        _live.capturing = capturing
        _live.forward_batch = forward_batch
        _live.tail = tail
        _live.packer = packer
        _live.tail_bufs = tail_bufs
        _live.actual_rows = actual_rows
        _live.region = region
        _live.w36_overlap_q_woa = w36_overlap_q_woa
        _live.w36_hw_agreed = w36_hw_agreed_b
        _live.w36_capture_layer_mask = 0
        _live.head_layer_end = head_layer_end_i
        try:
            yield
        finally:
            (
                _live.capturing,
                _live.forward_batch,
                _live.tail,
                _live.packer,
                _live.tail_bufs,
                _live.actual_rows,
                _live.region,
                _live.w36_overlap_q_woa,
                _live.w36_hw_agreed,
                _live.w36_capture_layer_mask,
                _live.head_layer_end,
            ) = saved
            set_cp_head_pad_mask_state(prev_pad_mask)

    # -- replay ------------------------------------------------------------------

    def _replay(self, graph, inputs, forward_batch, tail, packer, *, pad_ctx=None):
        live_actual_rows: Optional[int] = None
        head_pad_state = None
        refresh_actual_rows: Optional[int] = None
        if pad_ctx is not None:
            (
                actual_rows,
                bucket_rows,
                cp_size,
                global_ids_slot,
                _,
                global_ids_rank_major,
            ) = _unpack_pad_ctx(pad_ctx)
            for slot, (s, t) in enumerate(zip(graph.inputs, inputs)):
                if t is not None:
                    _copy_padded_input(
                        s,
                        t,
                        actual_rows=actual_rows,
                        bucket_rows=bucket_rows,
                        cp_size=cp_size,
                        is_global_ids=(
                            slot == global_ids_slot and global_ids_rank_major
                        ),
                    )
            if graph.head_pad_buf is not None:
                graph.head_pad_buf.fill_(actual_rows)
                head_pad_state = (graph.head_pad_buf, bucket_rows, cp_size)
            refresh_actual_rows = actual_rows
            if actual_rows < bucket_rows:
                live_actual_rows = actual_rows
        else:
            for s, t in zip(graph.inputs, inputs):
                if t is not None and s.data_ptr() != t.data_ptr():
                    s.copy_(t)
        if graph.tail_bufs is not None:
            graph.tail_bufs.refresh(
                tail, get_attn_backend(), actual_rows=refresh_actual_rows
            )
        with self._scope(
            forward_batch,
            tail,
            packer,
            capturing=False,
            tail_bufs=graph.tail_bufs,
            actual_rows=live_actual_rows,
            head_pad_state=head_pad_state,
        ):
            with graph_pool_replay_scope():
                graph.graph.replay()
        if graph.aux_outputs and packer is not None:
            if live_actual_rows is not None:
                packer.extend(
                    tuple(a[:live_actual_rows].clone() for a in graph.aux_outputs)
                )
            else:
                packer.extend(graph.aux_outputs)
        graph.replays += 1
        self.stats.replayed += 1
        if self.stats.replayed % _LOG_EVERY == 0:
            logger.info(
                "DSV4 prefill graph stats: %s, graphs %d", self.stats, len(self.graphs)
            )
        if live_actual_rows is not None:
            # Slice and clone live prefix [:actual_rows] off the graph pool via
            # HcState.take_rows (which also cleanly drops any HcQuantized TMA scales).
            out_state = rebuild_state(graph.outputs, graph.out_spec).take_rows(
                lambda t: t[:live_actual_rows].clone()
            )
            return flatten_state(out_state)
        # Pool blocks are rewritten by the next replay of any graph in the pool.
        return [None if o is None else o.clone() for o in graph.outputs], graph.out_spec


def _all_ranks(ok: bool) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().tp_group.cpu_group,
    )
    return bool(flag.item())


def _canonical_token(obj: Any) -> str:
    """Process-independent deterministic canonical encoding for graph keys."""
    if obj is None:
        return "N"
    if isinstance(obj, bool):
        return "B1" if obj else "B0"
    if isinstance(obj, int):
        return f"I{obj}"
    if isinstance(obj, str):
        return f"S{len(obj)}:{obj}"
    if isinstance(obj, type):
        return f"T{obj.__module__}.{obj.__qualname__}"
    if isinstance(obj, tuple):
        inner = ",".join(_canonical_token(x) for x in obj)
        return f"({type(obj).__qualname__}:{inner})"
    if isinstance(obj, list):
        inner = ",".join(_canonical_token(x) for x in obj)
        return f"[{inner}]"
    return f"R{type(obj).__qualname__}:{obj!s}"


def _stable_digest_pair(obj: Any) -> Tuple[int, int]:
    """Return two 60-bit non-negative BLAKE2b digests safe for signed int64 negation."""
    digest = hashlib.blake2b(
        _canonical_token(obj).encode("utf-8"), digest_size=16
    ).digest()
    mask = (1 << 60) - 1
    lo = int.from_bytes(digest[:8], "little") & mask
    hi = int.from_bytes(digest[8:16], "little") & mask
    return lo, hi


def _all_ranks_min_max(values: List[int]) -> Tuple[List[int], List[int]]:
    """Single-collective MIN/MAX across TP ranks via Gloo CPU group (0 overhead for tp_size<=1)."""
    parallel = get_parallel()
    if getattr(parallel, "tp_size", 1) <= 1:
        return list(values), list(values)
    n = len(values)
    packed = torch.tensor(
        list(values) + [-v for v in values],
        dtype=torch.int64,
    )
    torch.distributed.all_reduce(
        packed,
        op=torch.distributed.ReduceOp.MIN,
        group=parallel.tp_group.cpu_group,
    )
    out = packed.tolist()
    return [int(out[i]) for i in range(n)], [int(-out[n + i]) for i in range(n)]


def _all_ranks_gather_object(obj: Any) -> List[Any]:
    """One-shot object gather across TP ranks via Gloo CPU group (0 overhead for tp_size<=1)."""
    parallel = get_parallel()
    tp_size = int(getattr(parallel, "tp_size", 1) or 1)
    if tp_size <= 1:
        return [obj]
    tp_group = parallel.tp_group
    world_size = int(getattr(tp_group, "world_size", tp_size) or tp_size)
    gathered: List[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        gathered,
        obj,
        group=tp_group.cpu_group,
    )
    return gathered
