# SPDX-License-Identifier: Apache-2.0
"""Dynamic-M specialization-exact Triton/Gluon fast launch & host glue caching.

Opt-in Wave 17 P-48K CPU launch-wall optimization gated strictly behind
``SGLANG_OPT_H200_P_FAST_LAUNCH`` (registered in ``sglang.srt.environ`` as
``EnvStrictBool(False)``, default OFF).

Why a specialization-exact dynamic-M cache (vs ``diffusion/common/fast_launch``):
  1. Prefill ``M`` varies across chunks (e.g., S4H 6088 / 6092 / 6144 / 4120),
     so keying on exact tensor shapes causes near-100% misses; keying on
     Triton's exact compilation specialization classes (device, every operand's
     CUDA device + dtype + 16B/8B/1B alignment, scalar int ``eq0/eq1/div16/div8``
     + ``i32/u32/i64/u64`` width, exact IEEE-754 float bits preserving signed
     zero and rejecting non-float/NaN, constexprs, and compile options) hits in
     2-4 entries for all dynamic ``M`` while guaranteeing bit-identical PTX.
  2. Supports strided / sliced outputs (e.g., ``block32_act_quant_ue8m0_mn_major``
     whose scale tensor is ``empty((G, align4(M))).T[:M]``) and ``@gluon.jit``
     kernels, both rejected by ``@replay_launches``.
  3. Zero GPU HBM overhead (0 B device allocations), zero hot-path ``os.getenv``
     after first validated parse, zero Gloo sync, zero closure allocation on
     cache hits, and fail-closed on:
     - ``torch.compiler.is_compiling()`` (checked FIRST at wrapper entry before
       any ``data_ptr()`` or fast-key work),
     - ``SGLANG_OPT_H200_P_FAST_LAUNCH`` OFF (100% stock bypass),
     - active or uninspectable/missing Triton ``knobs.runtime.launch_{enter,exit}_hook``,
     - non-CUDA or cross-device primary OR secondary operands,
     - non-canonical float scalars (e.g., ``int`` passed to float param) or NaN,
     - CUDA Graph capture cache miss (never compiles/mutates cache in capture;
       cache hits replay exact ``cuLaunchKernelEx`` onto capturing stream),
     - Triton/Gluon ``CompiledKernel`` / launcher arity / metadata ABI mismatch
       (validated once on ``record()``; zero signature inspection on hits).
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import struct
import types
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

import torch

try:
    import triton as _triton_mod
except Exception:
    _triton_mod = None

try:
    from triton.runtime import driver as _triton_driver
except Exception:
    _triton_driver = None

try:
    from triton import knobs as _triton_knobs
    from triton.knobs import HookChain as _TritonHookChain
except Exception:
    _triton_knobs = None
    _TritonHookChain = None

try:
    from triton.compiler.compiler import CompiledKernel as _TritonCompiledKernel
except Exception:
    _TritonCompiledKernel = None

logger = logging.getLogger(__name__)

H200_P_FAST_LAUNCH_ENV = "SGLANG_OPT_H200_P_FAST_LAUNCH"
_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))
_MISSING = object()
_INVALID_SPEC = object()
_DEFAULT_MAX_CACHE_ENTRIES = 256
_TRITON_LAUNCHER_PREFIX_ARITY = 9
_TRITON_VERSION_RE = re.compile(
    r"^(\d+)\.(\d+)(?:\.(\d+))?(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
    r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?$",
    re.ASCII,
)
_VERIFIED_TRITON_LAUNCHER_MOD_PREFIXES = ("triton.backends.", "triton.runtime.")
_FORBIDDEN_FUNC_CO_FLAGS = (
    inspect.CO_VARARGS
    | inspect.CO_VARKEYWORDS
    | inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
)

_T = TypeVar("_T")

_FAST_LAUNCH_ENABLED: Optional[bool] = None
_CACHED_ENVS: Dict[str, Any] = {}
_CACHED_PDL_SUPPORT: Dict[int, bool] = {}
_REGISTERED_CACHES: list[FastTritonKernelCache] = []
_RESET_HOOKS: list[Callable[[], None]] = []

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_U32_MAX = (1 << 32) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def parse_h200_p_fast_launch_env(raw: Optional[str] = None) -> bool:
    """Fail-fast parser matching ``EnvStrictBool(False)`` (default OFF)."""
    if raw is None:
        try:
            from sglang.srt.environ import envs as _sgl_envs

            field = getattr(_sgl_envs, H200_P_FAST_LAUNCH_ENV, None)
            if field is not None and callable(getattr(field, "get", None)):
                return bool(field.get())
        except ImportError:
            pass
        val = os.environ.get(H200_P_FAST_LAUNCH_ENV)
        if val is None:
            return False
    else:
        val = raw
    norm = str(val).strip().lower()
    if norm in _FALSE_VALUES:
        return False
    if norm in _TRUE_VALUES:
        return True
    raise ValueError(
        f"Invalid {H200_P_FAST_LAUNCH_ENV}={val!r}; expected one of "
        "'0', '1', 'false', 'true', 'off', 'on', 'no', 'yes'."
    )


def is_h200_p_fast_launch_enabled() -> bool:
    """Return cached master switch (validated once per process; default OFF)."""
    global _FAST_LAUNCH_ENABLED
    enabled = _FAST_LAUNCH_ENABLED
    if enabled is None:
        enabled = parse_h200_p_fast_launch_env()
        _FAST_LAUNCH_ENABLED = enabled
    return enabled


def fast_launch_active() -> bool:
    """Entry-point predicate: check ``is_compiling()`` FIRST before fast work."""
    if is_compiling():
        return False
    return is_h200_p_fast_launch_enabled()


def cached_validated_env(key: str, loader: Callable[[], _T]) -> _T:
    """Cache a validated env parser result when fast-launch is ON.

    When fast-launch is OFF, runs ``loader()`` directly with zero caching so
    default behavior is 100% stock. When ON, runs ``loader()`` on first call
    (preserving fail-fast ``ValueError`` validation) and caches the result.
    """
    if not is_h200_p_fast_launch_enabled():
        return loader()
    val = _CACHED_ENVS.get(key, _MISSING)
    if val is _MISSING:
        val = loader()
        _CACHED_ENVS[key] = val
    return val


def cached_is_arch_support_pdl(device_idx: int, checker: Callable[[], bool]) -> bool:
    """Cache ``is_arch_support_pdl()`` per CUDA device when fast-launch is ON."""
    if device_idx < 0 or not is_h200_p_fast_launch_enabled():
        return checker()
    val = _CACHED_PDL_SUPPORT.get(device_idx)
    if val is None:
        val = bool(checker())
        _CACHED_PDL_SUPPORT[device_idx] = val
    return val


def register_fast_launch_reset_hook(hook: Callable[[], None]) -> None:
    """Register a module-level cache reset callback for unit tests."""
    _RESET_HOOKS.append(hook)


def reset_fast_launch_state_for_tests() -> None:
    """Reset all fast-launch caches and master-flag cache (unit tests only)."""
    global _FAST_LAUNCH_ENABLED
    _FAST_LAUNCH_ENABLED = None
    _CACHED_ENVS.clear()
    _CACHED_PDL_SUPPORT.clear()
    for cache in _REGISTERED_CACHES:
        cache.clear()
    for hook in _RESET_HOOKS:
        hook()


def ptr_spec(
    tensor: Optional[torch.Tensor], expected_dev: Optional[int] = None
) -> Any:
    """Triton pointer specialization key including CUDA device validation.

    Returns:
      - ``None`` for ``None`` pointer operands,
      - ``_INVALID_SPEC`` if ``tensor`` is non-CUDA or on a different device
        than ``expected_dev`` (forces fail-closed stock fallback),
      - ``(dtype, align_class, dev_idx)`` otherwise.
    """
    if tensor is None:
        return None
    dev = getattr(tensor, "device", None)
    if getattr(dev, "type", None) != "cuda":
        return _INVALID_SPEC
    idx = getattr(dev, "index", None)
    t_dev = current_device_index() if idx is None else int(idx)
    if expected_dev is not None and t_dev != expected_dev:
        return _INVALID_SPEC
    ptr = tensor.data_ptr()
    if (ptr & 15) == 0:
        align = 16
    elif (ptr & 7) == 0:
        align = 8
    else:
        align = 1
    return (tensor.dtype, align, t_dev)


def int_spec(value: int) -> Any:
    """Triton integer specialization class: eq0/eq1 + width + div16/div8."""
    if type(value) is not int:
        return _INVALID_SPEC
    if value == 0:
        return 0
    if value == 1:
        return 1
    if _I32_MIN <= value <= _I32_MAX:
        base = 2
    elif 0 < value <= _U32_MAX:
        base = 5
    elif _I64_MIN <= value <= _I64_MAX:
        base = 8
    else:
        base = 11
    if (value & 15) == 0:
        return base
    if (value & 7) == 0:
        return base + 1
    return base + 2


def float_spec(value: Any) -> Optional[bytes]:
    """Canonical IEEE-754 float64 bit key preserving signed zero.

    Returns ``None`` (forcing stock fallback without altering stock scalar
    typing) for non-``float`` inputs (such as ``int``) and ``NaN``.
    """
    if type(value) is not float or value != value:
        return None
    return struct.pack("!d", value)


def device_index_of(tensor: torch.Tensor) -> int:
    """Return integer CUDA device index, or ``-1`` for non-CUDA tensors."""
    dev = getattr(tensor, "device", None)
    if getattr(dev, "type", None) != "cuda":
        return -1
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    return int(torch.cuda.current_device())


def is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None)
    return bool(fn()) if callable(fn) else False


def current_device_index() -> int:
    accel = getattr(torch, "accelerator", None)
    fn = getattr(accel, "current_device_index", None)
    if callable(fn):
        return int(fn())
    return int(torch.cuda.current_device())


def is_current_stream_capturing() -> bool:
    cuda = getattr(torch, "cuda", None)
    fn = getattr(cuda, "is_current_stream_capturing", None)
    return bool(fn()) if callable(fn) else False


def _get_current_stream(device_idx: int) -> Optional[int]:
    if _triton_driver is None:
        return None
    active = getattr(_triton_driver, "active", None)
    getter = getattr(active, "get_current_stream", None)
    if not callable(getter):
        return None
    return getter(device_idx)


def _triton_version_supported() -> bool:
    """Verify tested Triton 3.x (>= 3.3) version structurally; fail closed."""
    if _triton_mod is None:
        return False
    ver = getattr(_triton_mod, "__version__", None)
    if not isinstance(ver, str):
        return False
    m = _TRITON_VERSION_RE.match(ver.strip())
    if m is None:
        return False
    major = int(m.group(1))
    minor = int(m.group(2))
    return major == 3 and minor >= 3


def _validate_launcher_callable(
    compiled: Any, run: Any, expected_arity: int
) -> bool:
    """Validate ``compiled.run`` once at record time (zero inspection on hits).

    Accepts ONLY:
      1. An unmodified instance of the exact active Triton launcher class
         (``type(run) is driver.active.launcher_cls`` — never a subclass)
         whose class lives under ``triton.backends.*`` or ``triton.runtime.*``,
         on a verified ``triton.compiler.compiler.CompiledKernel`` instance; OR
      2. A real C-extension ``launch`` builtin (``type(run) is
         types.BuiltinFunctionType``) from ``__triton_launcher`` / ``triton.*``
         on a verified ``CompiledKernel`` with a verified driver ``launcher_cls``; OR
      3. A plain fixed-arity Python function (``type(run) is types.FunctionType``)
         verified directly from its ``__code__`` object (exact positional
         ``co_argcount == expected_arity``, no ``*args``/``**kwargs``, no
         keyword-only args, no defaults, no generator/coroutine flags, and no
         ``__signature__`` or ``__wrapped__`` overrides — never trusting
         ``inspect.signature()``).

    Rejected subclasses of ``launcher_cls`` and all other callables fail closed
    immediately without falling through.
    """
    active = (
        getattr(_triton_driver, "active", None)
        if _triton_driver is not None
        else None
    )
    launcher_cls = getattr(active, "launcher_cls", None)
    cls_mod = (
        getattr(launcher_cls, "__module__", "")
        if isinstance(launcher_cls, type)
        else ""
    )
    cls_verified = (
        isinstance(launcher_cls, type)
        and isinstance(cls_mod, str)
        and cls_mod.startswith(_VERIFIED_TRITON_LAUNCHER_MOD_PREFIXES)
    )
    compiled_verified = _TritonCompiledKernel is not None and isinstance(
        compiled, _TritonCompiledKernel
    )

    if isinstance(launcher_cls, type) and isinstance(run, launcher_cls):
        if type(run) is not launcher_cls:
            return False
        if (
            not compiled_verified
            or not cls_verified
            or isinstance(run, (types.FunctionType, types.MethodType))
            or "__call__" in getattr(run, "__dict__", ())
        ):
            return False
        return True

    if type(run) is types.BuiltinFunctionType:
        if not compiled_verified or not cls_verified:
            return False
        run_name = getattr(run, "__name__", None)
        run_mod = getattr(run, "__module__", "")
        return (
            run_name == "launch"
            and isinstance(run_mod, str)
            and (run_mod == "__triton_launcher" or run_mod.startswith("triton."))
        )

    if type(run) is types.FunctionType:
        run_dict = getattr(run, "__dict__", ())
        if "__signature__" in run_dict or "__wrapped__" in run_dict:
            return False
        if run.__defaults__ is not None or run.__kwdefaults__ is not None:
            return False
        code = getattr(run, "__code__", None)
        if not isinstance(code, types.CodeType):
            return False
        if (code.co_flags & _FORBIDDEN_FUNC_CO_FLAGS) != 0:
            return False
        if code.co_kwonlyargcount != 0:
            return False
        return code.co_argcount == expected_arity

    return False


def _launch_hooked() -> bool:
    """Fail closed when Triton launch hooks are active, missing, or unknown."""
    if _triton_knobs is None:
        return True
    runtime = getattr(_triton_knobs, "runtime", None)
    if runtime is None:
        return True
    enter_hook = getattr(runtime, "launch_enter_hook", _MISSING)
    exit_hook = getattr(runtime, "launch_exit_hook", _MISSING)
    if enter_hook is _MISSING or exit_hook is _MISSING:
        return True
    for hook in (enter_hook, exit_hook):
        if hook is None:
            continue
        if _TritonHookChain is not None and isinstance(hook, _TritonHookChain):
            calls = getattr(hook, "calls", _MISSING)
            if calls is _MISSING or bool(calls):
                return True
        else:
            return True
    return False


class FastTritonKernelCache:
    """Per-kernel bounded cache of compiled Triton/Gluon direct launchers."""

    __slots__ = ("name", "_max_entries", "_cache", "_disabled", "_warned")

    def __init__(
        self, name: str, *, max_entries: int = _DEFAULT_MAX_CACHE_ENTRIES
    ) -> None:
        self.name = name
        self._max_entries = max(1, int(max_entries))
        self._cache: Dict[Tuple[Any, ...], Tuple[Callable, Any, Any]] = {}
        self._disabled = False
        self._warned = False
        _REGISTERED_CACHES.append(self)

    def clear(self) -> None:
        self._cache.clear()
        self._disabled = False
        self._warned = False

    def _validate_compiled(
        self, jit_fn: Any, compiled: Any, param_values: Tuple[Any, ...]
    ) -> Optional[Tuple[Callable, Any, Any]]:
        if not _triton_version_supported():
            return None
        run = getattr(compiled, "run", None)
        if not callable(run):
            return None
        function = getattr(compiled, "function", None)
        if function is None:
            return None
        packed_metadata = getattr(compiled, "packed_metadata", _MISSING)
        if packed_metadata is _MISSING or packed_metadata is None:
            return None
        src = getattr(compiled, "src", None)
        sig = getattr(src, "signature", None)
        if not isinstance(sig, dict) or len(sig) != len(param_values):
            return None
        arg_names = getattr(jit_fn, "arg_names", None)
        if arg_names is None or len(arg_names) != len(param_values):
            return None
        if not all(isinstance(k, str) for k in sig):
            return None
        if tuple(sig.keys()) != tuple(arg_names):
            return None

        # Validate launcher adapter / direct code-object arity once on record()
        # (never on hits, and never trusting inspect.signature()).
        expected_arity = _TRITON_LAUNCHER_PREFIX_ARITY + len(param_values)
        if not _validate_launcher_callable(compiled, run, expected_arity):
            return None

        return (run, function, packed_metadata)

    def try_launch(
        self,
        grid: Tuple[int, ...],
        device_idx: int,
        key: Optional[Tuple[Any, ...]],
        param_values: Tuple[Any, ...],
    ) -> bool:
        """Attempt direct ``CompiledKernel.run`` launch from cache (zero closure).

        Returns ``True`` if launched directly, or ``False`` if caller must run
        stock Triton/Gluon launch (and optionally call :meth:`record`).
        """
        if (
            self._disabled
            or device_idx < 0
            or key is None
            or _INVALID_SPEC in key
            or is_compiling()
            or not is_h200_p_fast_launch_enabled()
        ):
            return False

        entry = self._cache.get(key)
        if entry is None:
            return False

        if len(grid) == 1:
            gx, gy, gz = grid[0], 1, 1
        elif len(grid) == 2:
            gx, gy, gz = grid[0], grid[1], 1
        elif len(grid) == 3:
            gx, gy, gz = grid[0], grid[1], grid[2]
        else:
            return False
        if gx <= 0 or gy <= 0 or gz <= 0:
            return False

        if _launch_hooked() or current_device_index() != device_idx:
            return False

        stream = _get_current_stream(device_idx)
        if stream is None:
            return False

        run, function, packed_metadata = entry
        run(
            gx,
            gy,
            gz,
            stream,
            function,
            packed_metadata,
            None,
            None,
            None,
            *param_values,
        )
        return True

    def record(
        self,
        jit_fn: Any,
        device_idx: int,
        key: Optional[Tuple[Any, ...]],
        param_values: Tuple[Any, ...],
        compiled: Any,
        capturing: bool,
    ) -> None:
        """Validate and cache ``compiled`` after a stock miss outside capture."""
        if (
            self._disabled
            or capturing
            or device_idx < 0
            or key is None
            or _INVALID_SPEC in key
            or compiled is None
            or is_compiling()
            or not is_h200_p_fast_launch_enabled()
            or _launch_hooked()
            or len(self._cache) >= self._max_entries
            or current_device_index() != device_idx
            or _get_current_stream(device_idx) is None
        ):
            return

        validated = self._validate_compiled(jit_fn, compiled, param_values)
        if validated is None:
            self._disabled = True
            if not self._warned:
                self._warned = True
                logger.debug(
                    "[W17-FastLaunch] %s keeps normal Triton launch path "
                    "(CompiledKernel ABI mismatch).",
                    self.name,
                )
            return

        self._cache[key] = validated
