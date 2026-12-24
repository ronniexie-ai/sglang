"""Wave 16 Phase 1B NUMA physical-core pinning helpers (default OFF).

Controlled by three opt-in environment variables (all default ``""`` = OFF):

- ``SGLANG_OPT_H200_P_CPU_PIN_SCHED_SPEC``:
  Pipe-separated per-GPU core groups for scheduler processes, e.g.
  ``"4-11|12-19|20-27|28-35|52-59|60-67|68-75|76-83"``.
  Applied at the end of ``configure_scheduler_process`` before
  ``Scheduler.__init__`` so Mooncake, NCCL Proxy, CUDA, and HiCache/Engram
  threads inherit the physical core mask natively.

- ``SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC``:
  Pipe-separated core groups for ``TokenizerWorker`` processes, e.g.
  ``"36-37|38-39|40-41|42-43|84-85|86-87|88-89|90-91"`` (per-worker) or
  ``"36-43|84-91"`` (socket-pool, round-robin via ``slot % len(groups)``).
  Slots are leased via non-blocking ``fcntl.flock`` lock files inside a
  per-instance directory scoped by EUID, parent PID, and ``PortArgs.instance_id``
  so Uvicorn worker restarts reclaim the exact vacated slot with zero drift or
  lock leaks, while container restarts and co-located instances remain isolated.

- ``SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES``:
  Exactly two pipe-separated core groups ``"<main_router_cores>|<detok_cores>"``,
  e.g. ``"44-45|46-47"``. The detokenizer (and optional detokenizer router) binds
  group 1 before initializing ZMQ threads. The main ``launch_server`` /
  ``MultiTokenizerRouter`` process MUST NEVER narrow its affinity before spawning
  ``TP0..TP7`` or ``TokenizerWorker`` subprocesses (otherwise ``numa_utils`` sees
  an empty intersection for ``TP4..TP7`` and workers inherit the main mask); it
  binds group 0 across all its threads only AFTER all child processes have been
  spawned, and temporarily restores its base affinity on the supervisor main
  thread whenever Uvicorn spawns replacement/extra workers.

Zero hot-path env reads, zero per-step synchronization, and 100% no-op when all
three environment variables are unset or ``""``.
"""

from __future__ import annotations

import atexit
import errno
import fcntl
import hashlib
import logging
import multiprocessing
import os
import re
import shutil
import tempfile
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENV_SCHED_SPEC = "SGLANG_OPT_H200_P_CPU_PIN_SCHED_SPEC"
ENV_TOKENIZER_SPEC = "SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC"
ENV_AUX_CORES = "SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES"

_CORE_TOKEN_RE = re.compile(r"^[0-9]+(?:-[0-9]+)?$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_MAX_TOKENIZER_SLOT_SCAN = 1024

# Active leases kept alive for the lifetime of this worker process so GC cannot
# prematurely close a lock fd while the worker is still running.
_ACTIVE_SLOT_LEASES: List["TokenizerSlotLease"] = []


def _get_raw_env(env_field: Any) -> str:
    val = env_field.get()
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{env_field.name} must be a string, got {val!r}")
    return val


def any_w16_cpu_pin_env_set() -> bool:
    """Return True iff at least one Wave 16 CPU pinning env var is non-empty."""
    return bool(
        _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_SCHED_SPEC)
        or _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC)
        or _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES)
    )


def _default_get_affinity(pid: int = 0) -> set[int]:
    fn = getattr(os, "sched_getaffinity", None)
    if fn is None:
        raise RuntimeError(
            "os.sched_getaffinity is unavailable on this platform; "
            "cannot use SGLANG_OPT_H200_P_CPU_PIN_*."
        )
    return set(fn(pid))


def _default_set_affinity(pid: int, cpus: Iterable[int]) -> None:
    fn = getattr(os, "sched_setaffinity", None)
    if fn is None:
        raise RuntimeError(
            "os.sched_setaffinity is unavailable on this platform; "
            "cannot use SGLANG_OPT_H200_P_CPU_PIN_*."
        )
    fn(pid, cpus)


def _default_cpu_count() -> Optional[int]:
    return os.cpu_count()


def _default_list_process_tids() -> List[int]:
    task_dir = "/proc/self/task"
    try:
        entries = os.listdir(task_dir)
    except OSError:
        return []
    tids: List[int] = []
    for name in entries:
        if name.isascii() and name.isdigit():
            tids.append(int(name))
    return tids


# Module-level syscall hooks (overridable in CPU unit tests on non-Linux hosts).
_sched_getaffinity: Callable[[int], set[int]] = _default_get_affinity
_sched_setaffinity: Callable[[int, Iterable[int]], None] = _default_set_affinity
_get_cpu_count: Callable[[], Optional[int]] = _default_cpu_count
_list_process_tids: Callable[[], List[int]] = _default_list_process_tids


def get_current_affinity() -> frozenset[int]:
    """Return the calling thread's current allowed CPU affinity mask."""
    return frozenset(_sched_getaffinity(0))


def format_cpu_set(cpus: Iterable[int]) -> str:
    """Format a set of CPU indices compactly as Linux range syntax (e.g. '4-11')."""
    ordered = sorted(set(cpus))
    if not ordered:
        return ""
    ranges: List[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = cpu
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def parse_core_group(
    group_str: str,
    *,
    env_name: str,
    cpu_count: Optional[int] = None,
    allowed_cpus: Optional[frozenset[int]] = None,
) -> frozenset[int]:
    """Strictly parse a single comma-separated CPU core group (e.g. ``'4-11'``).

    Rejects empty segments, whitespace, negative numbers, reversed ranges,
    non-ASCII/illegal characters, out-of-bounds CPUs, and any CPU set that is
    disjoint from or not contained within ``allowed_cpus``.
    """
    if not isinstance(group_str, str) or not group_str:
        raise ValueError(f"{env_name}: empty CPU core group")

    if cpu_count is not None and cpu_count <= 0:
        raise ValueError(f"{env_name}: invalid cpu_count={cpu_count}")

    if allowed_cpus is not None and not allowed_cpus:
        raise ValueError(f"{env_name}: current allowed CPU affinity set is empty")

    upper_bound: Optional[int] = None
    if cpu_count is not None:
        upper_bound = cpu_count - 1
    if allowed_cpus is not None:
        max_allowed = max(allowed_cpus)
        upper_bound = (
            max_allowed if upper_bound is None else min(upper_bound, max_allowed)
        )

    cpus: set[int] = set()
    segments = group_str.split(",")
    for seg in segments:
        if not seg:
            raise ValueError(
                f"{env_name}: empty CPU segment in core group {group_str!r}"
            )
        if not _CORE_TOKEN_RE.fullmatch(seg):
            raise ValueError(
                f"{env_name}: invalid CPU token {seg!r} in core group {group_str!r} "
                "(expected non-negative ASCII integer or 'start-end' range with no spaces)"
            )
        if "-" in seg:
            start_s, end_s = seg.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if start > end:
                raise ValueError(
                    f"{env_name}: reversed CPU range {seg!r} in core group {group_str!r}"
                )
        else:
            start = end = int(seg)

        # Bounds check BEFORE expanding range() to prevent OOM on huge ranges.
        if cpu_count is not None and end >= cpu_count:
            raise ValueError(
                f"{env_name}: CPU index {end} in {seg!r} is out of range "
                f"(cpu_count={cpu_count})"
            )
        if upper_bound is not None and end > upper_bound:
            raise ValueError(
                f"{env_name}: CPU index {end} in {seg!r} exceeds allowed affinity "
                f"range (allowed={format_cpu_set(allowed_cpus or ())})"
            )
        cpus.update(range(start, end + 1))

    if not cpus:
        raise ValueError(f"{env_name}: core group {group_str!r} resolved to empty set")

    frozen = frozenset(cpus)
    if allowed_cpus is not None:
        overlap = frozen & allowed_cpus
        if not overlap:
            raise ValueError(
                f"{env_name}: requested CPUs {format_cpu_set(frozen)} are disjoint "
                f"from current allowed CPU affinity {format_cpu_set(allowed_cpus)}"
            )
        disallowed = frozen - allowed_cpus
        if disallowed:
            raise ValueError(
                f"{env_name}: requested CPUs {format_cpu_set(frozen)} include CPUs "
                f"{format_cpu_set(disallowed)} outside current allowed CPU affinity "
                f"{format_cpu_set(allowed_cpus)}"
            )
    return frozen


def parse_core_groups_spec(
    raw_spec: Optional[str],
    *,
    env_name: str,
    expected_group_count: Optional[int] = None,
    cpu_count: Optional[int] = None,
    allowed_cpus: Optional[frozenset[int]] = None,
    check_affinity: bool = True,
) -> Optional[Tuple[frozenset[int], ...]]:
    """Parse a pipe-separated CPU core spec string.

    Returns ``None`` if ``raw_spec`` is ``None`` or ``""`` (OFF).
    Raises ``ValueError`` on any malformed syntax, whitespace-only string,
    wrong group count, out-of-range CPU, or disallowed/disjoint affinity.
    """
    if raw_spec is None or raw_spec == "":
        return None
    if not isinstance(raw_spec, str):
        raise ValueError(f"{env_name}: expected string spec, got {raw_spec!r}")
    if raw_spec.strip() == "":
        raise ValueError(
            f"{env_name}: contains only whitespace ({raw_spec!r}); "
            "leave unset or empty '' to disable"
        )

    eff_cpu_count = _get_cpu_count() if cpu_count is None else cpu_count
    eff_allowed = (
        get_current_affinity()
        if (check_affinity and allowed_cpus is None)
        else allowed_cpus
    )

    raw_groups = raw_spec.split("|")
    if any(g == "" for g in raw_groups):
        raise ValueError(
            f"{env_name}: empty group in spec {raw_spec!r} (leading/trailing/consecutive '|')"
        )
    if expected_group_count is not None and len(raw_groups) != expected_group_count:
        raise ValueError(
            f"{env_name}: expected exactly {expected_group_count} '|'-separated "
            f"core groups, got {len(raw_groups)} in {raw_spec!r}"
        )

    parsed = tuple(
        parse_core_group(
            group_str,
            env_name=env_name,
            cpu_count=eff_cpu_count,
            allowed_cpus=eff_allowed,
        )
        for group_str in raw_groups
    )
    return parsed


def apply_affinity_to_current_process(
    cpus: frozenset[int],
    *,
    role: str,
    validate_against_current: bool = True,
) -> frozenset[int]:
    """Bind the calling thread and every existing TID of this process to ``cpus``."""
    if not cpus:
        raise ValueError(f"[W16 NUMA PIN] Refusing to bind {role} to empty CPU set")
    if validate_against_current:
        allowed = get_current_affinity()
        if not (cpus & allowed):
            raise ValueError(
                f"[W16 NUMA PIN] Target CPUs {format_cpu_set(cpus)} for {role} are "
                f"disjoint from current allowed affinity {format_cpu_set(allowed)}"
            )
        disallowed = cpus - allowed
        if disallowed:
            raise ValueError(
                f"[W16 NUMA PIN] Target CPUs {format_cpu_set(cpus)} for {role} include "
                f"disallowed CPUs {format_cpu_set(disallowed)} "
                f"(allowed={format_cpu_set(allowed)})"
            )

    # Bind calling thread first so permission/EINVAL failures surface immediately.
    _sched_setaffinity(0, cpus)

    # Also bind all pre-existing threads (e.g. MultiTokenizerRouter loop, ZMQ I/O,
    # PD bootstrap server, OpenBLAS/torch init threads) on Linux.
    tids = _list_process_tids()
    bound_tids = 0
    for tid in tids:
        try:
            _sched_setaffinity(tid, cpus)
            bound_tids += 1
        except ProcessLookupError:
            # Transient thread exited between listing /proc/self/task and syscall.
            continue
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                continue
            raise

    logger.info(
        "[W16 NUMA PIN] Bound %s (pid=%d, tids=%d) -> CPUs %s",
        role,
        os.getpid(),
        bound_tids or 1,
        format_cpu_set(cpus),
    )
    return cpus


@contextmanager
def temporary_thread_affinity(
    temp_cpus: frozenset[int],
    restore_cpus: frozenset[int],
) -> Iterator[None]:
    """Temporarily switch ONLY the calling thread's affinity, always restoring it.

    Used by the Uvicorn supervisor main thread when spawning replacement/extra
    ``TokenizerWorker`` children so workers inherit the unpinned base affinity
    while ``MultiTokenizerRouter`` and ZMQ threads stay locked on ``restore_cpus``.
    """
    _sched_setaffinity(0, temp_cpus)
    try:
        yield
    finally:
        _sched_setaffinity(0, restore_cpus)


def validate_w16_cpu_pin_envs(
    *,
    expected_sched_slots: Optional[Sequence[int]] = None,
) -> bool:
    """Startup fail-fast validation of all Wave 16 CPU pin env vars.

    Validates syntax, bounds, allowed affinity, conflict with
    ``SGLANG_SET_CPU_AFFINITY``, and scheduler slot coverage WITHOUT modifying
    the parent process's affinity mask (preserving ``numa_utils`` for TP4..TP7).

    Returns ``True`` if at least one pinning env var is active, else ``False``.
    """
    raw_sched = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_SCHED_SPEC)
    raw_tok = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC)
    raw_aux = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES)

    if not raw_sched and not raw_tok and not raw_aux:
        return False

    if raw_sched:
        if envs.SGLANG_SET_CPU_AFFINITY.get():
            raise ValueError(
                f"Cannot enable both SGLANG_SET_CPU_AFFINITY=1 and {ENV_SCHED_SPEC}; "
                "disable SGLANG_SET_CPU_AFFINITY when using Wave 16 NUMA pinning."
            )
        sched_groups = parse_core_groups_spec(raw_sched, env_name=ENV_SCHED_SPEC)
        assert sched_groups is not None
        if expected_sched_slots is not None:
            for slot in expected_sched_slots:
                if slot < 0 or slot >= len(sched_groups):
                    raise ValueError(
                        f"{ENV_SCHED_SPEC} defines {len(sched_groups)} group(s), "
                        f"which does not cover local scheduler slot/gpu_id={slot}"
                    )

    if raw_tok:
        parse_core_groups_spec(raw_tok, env_name=ENV_TOKENIZER_SPEC)

    if raw_aux:
        parse_core_groups_spec(
            raw_aux, env_name=ENV_AUX_CORES, expected_group_count=2
        )

    return True


def apply_w16_scheduler_cpu_pin(
    gpu_id: int,
    *,
    local_rank: Optional[int] = None,
) -> Optional[frozenset[int]]:
    """Bind the current scheduler process (and all its threads) per ``SCHED_SPEC``.

    Called at the end of ``configure_scheduler_process`` before ``Scheduler.__init__``.
    Returns the bound CPU set, or ``None`` when ``SCHED_SPEC`` is unset/empty.
    """
    raw_sched = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_SCHED_SPEC)
    if not raw_sched:
        return None
    if envs.SGLANG_SET_CPU_AFFINITY.get():
        raise ValueError(
            f"Cannot enable both SGLANG_SET_CPU_AFFINITY=1 and {ENV_SCHED_SPEC}; "
            "disable SGLANG_SET_CPU_AFFINITY when using Wave 16 NUMA pinning."
        )

    slot_idx = (
        local_rank
        if (
            local_rank is not None
            and envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.get()
        )
        else gpu_id
    )
    if not isinstance(slot_idx, int) or isinstance(slot_idx, bool) or slot_idx < 0:
        raise ValueError(
            f"{ENV_SCHED_SPEC}: invalid scheduler gpu_id/slot_idx={slot_idx!r}"
        )

    # Parse without enforcing per-group affinity yet: TP0..TP3 have NUMA 0
    # affinity from numactl while groups 4..7 hold NUMA 1 CPUs (and vice versa).
    # We strictly validate syntax & cpu_count for ALL groups, then strictly
    # validate the target group for this rank against os.sched_getaffinity(0).
    groups = parse_core_groups_spec(
        raw_sched, env_name=ENV_SCHED_SPEC, check_affinity=False
    )
    assert groups is not None
    if slot_idx >= len(groups):
        raise ValueError(
            f"{ENV_SCHED_SPEC} defines {len(groups)} group(s), "
            f"which does not cover gpu_id/slot={slot_idx}"
        )
    target = groups[slot_idx]
    return apply_affinity_to_current_process(
        target,
        role=f"scheduler(gpu_id={gpu_id},slot={slot_idx})",
        validate_against_current=True,
    )


def parse_w16_aux_cores(
    *, check_affinity: bool = True
) -> Optional[Tuple[frozenset[int], frozenset[int]]]:
    """Parse ``SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES`` into ``(main_cpus, detok_cpus)``."""
    raw_aux = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_AUX_CORES)
    if not raw_aux:
        return None
    groups = parse_core_groups_spec(
        raw_aux,
        env_name=ENV_AUX_CORES,
        expected_group_count=2,
        check_affinity=check_affinity,
    )
    assert groups is not None and len(groups) == 2
    return groups[0], groups[1]


def parse_w16_aux_main_cpus() -> Optional[frozenset[int]]:
    """Return group 0 of ``AUX_CORES`` (main/MultiTokenizerRouter), or ``None``."""
    parsed = parse_w16_aux_cores(check_affinity=False)
    if parsed is None:
        return None
    main_cpus = parsed[0]
    allowed = get_current_affinity()
    if not (main_cpus & allowed):
        raise ValueError(
            f"{ENV_AUX_CORES}: main CPUs {format_cpu_set(main_cpus)} are disjoint "
            f"from current allowed CPU affinity {format_cpu_set(allowed)}"
        )
    disallowed = main_cpus - allowed
    if disallowed:
        raise ValueError(
            f"{ENV_AUX_CORES}: main CPUs {format_cpu_set(main_cpus)} include "
            f"disallowed CPUs {format_cpu_set(disallowed)} "
            f"(allowed={format_cpu_set(allowed)})"
        )
    return main_cpus


def apply_w16_main_cpu_pin() -> Optional[frozenset[int]]:
    """Bind the main process (all threads) to group 0 of ``AUX_CORES``.

    MUST ONLY be called after all child subprocesses have been spawned.
    """
    main_cpus = parse_w16_aux_main_cpus()
    if main_cpus is None:
        return None
    return apply_affinity_to_current_process(
        main_cpus, role="main/MultiTokenizerRouter", validate_against_current=True
    )


def apply_w16_detokenizer_cpu_pin(role: str = "detokenizer") -> Optional[frozenset[int]]:
    """Bind the detokenizer / detokenizer_router process to group 1 of ``AUX_CORES``."""
    parsed = parse_w16_aux_cores(check_affinity=False)
    if parsed is None:
        return None
    _, detok_cpus = parsed
    return apply_affinity_to_current_process(
        detok_cpus, role=role, validate_against_current=True
    )


def _resolve_owner_pid() -> int:
    parent_pid = getattr(multiprocessing.current_process(), "_parent_pid", None)
    if isinstance(parent_pid, int) and parent_pid > 0:
        return parent_pid
    ppid = os.getppid()
    if ppid > 0:
        return ppid
    return os.getpid()


def _resolve_instance_token(port_args: Any) -> str:
    instance_id = getattr(port_args, "instance_id", "") if port_args is not None else ""
    if isinstance(instance_id, str) and instance_id:
        if _SAFE_TOKEN_RE.fullmatch(instance_id):
            return instance_id
        return hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:12]
    ipc_name = (
        getattr(port_args, "tokenizer_worker_ipc_name", None)
        if port_args is not None
        else None
    )
    if isinstance(ipc_name, str) and ipc_name:
        return hashlib.sha256(ipc_name.encode("utf-8")).hexdigest()[:12]
    return "default"


def resolve_w16_tokenizer_slot_dir(
    port_args: Any = None,
    *,
    owner_pid: Optional[int] = None,
    base_dir: Optional[str] = None,
) -> str:
    """Compute the deterministic per-instance slot lock directory path."""
    root = base_dir if base_dir is not None else tempfile.gettempdir()
    pid = owner_pid if owner_pid is not None else _resolve_owner_pid()
    token = _resolve_instance_token(port_args)
    return os.path.join(root, f"sglang_w16_tok_slots_u{os.geteuid()}_p{pid}_{token}")


def _ensure_safe_slot_dir(slot_dir: str) -> None:
    if os.path.lexists(slot_dir):
        if os.path.islink(slot_dir) or not os.path.isdir(slot_dir):
            raise RuntimeError(
                f"[W16 NUMA PIN] Refusing to use unsafe tokenizer slot path {slot_dir!r}"
            )
    os.makedirs(slot_dir, mode=0o700, exist_ok=True)
    if os.path.islink(slot_dir) or not os.path.isdir(slot_dir):
        raise RuntimeError(
            f"[W16 NUMA PIN] Unsafe tokenizer slot directory {slot_dir!r}"
        )


def prepare_w16_tokenizer_slot_dir(
    port_args: Any = None,
    *,
    base_dir: Optional[str] = None,
) -> Optional[str]:
    """Create the per-instance tokenizer slot directory in the parent process.

    Returns ``None`` (creating nothing) when ``TOKENIZER_SPEC`` is unset/empty.
    """
    raw_tok = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC)
    if not raw_tok:
        return None
    parse_core_groups_spec(raw_tok, env_name=ENV_TOKENIZER_SPEC)
    slot_dir = resolve_w16_tokenizer_slot_dir(
        port_args, owner_pid=os.getpid(), base_dir=base_dir
    )
    _ensure_safe_slot_dir(slot_dir)
    return slot_dir


def cleanup_w16_tokenizer_slot_dir(slot_dir: Optional[str]) -> None:
    """Remove the per-instance tokenizer slot directory after all workers exit."""
    if not slot_dir:
        return
    if os.path.islink(slot_dir):
        return
    shutil.rmtree(slot_dir, ignore_errors=True)


class TokenizerSlotLease:
    """Kernel-backed ``fcntl.flock`` lease for a ``TokenizerWorker`` CPU slot.

    The kernel automatically releases the lock on process exit (including
    ``SIGKILL``), ensuring restarted Uvicorn workers reclaim the exact vacated
    slot without drift or stale lock files. Lock files are never unlinked by
    workers (preventing inode-unlink races); the parent removes the per-instance
    directory after all workers exit.
    """

    def __init__(self, slot: int, cpus: frozenset[int], fd: int, lock_path: str):
        self.slot = slot
        self.cpus = cpus
        self._fd: Optional[int] = fd
        self._owner_pid: int = os.getpid()
        self.lock_path = lock_path
        self._finalizer = weakref.finalize(
            self, _close_fd_safely, fd, self._owner_pid
        )

    @property
    def is_held(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        self._finalizer.detach()
        _close_fd_safely(fd, self._owner_pid)
        try:
            _ACTIVE_SLOT_LEASES.remove(self)
        except ValueError:
            pass


def _close_fd_safely(fd: int, owner_pid: int) -> None:
    try:
        # Only explicitly LOCK_UN in the process that acquired the lease; a
        # forked child shares the open file description and must only close()
        # its duplicate fd so the parent's flock stays intact.
        if os.getpid() == owner_pid:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)
    except OSError:
        pass


def _release_all_active_leases() -> None:
    for lease in list(_ACTIVE_SLOT_LEASES):
        lease.release()


def _close_inherited_leases_after_fork() -> None:
    for lease in list(_ACTIVE_SLOT_LEASES):
        fd = lease._fd
        lease._fd = None
        lease._finalizer.detach()
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    _ACTIVE_SLOT_LEASES.clear()


atexit.register(_release_all_active_leases)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_inherited_leases_after_fork)


def acquire_tokenizer_slot_lease(
    groups: Sequence[frozenset[int]],
    *,
    slot_dir: str,
    max_slots: Optional[int] = None,
) -> TokenizerSlotLease:
    """Atomically lease the lowest free tokenizer slot via non-blocking ``flock``."""
    if not groups:
        raise ValueError(f"{ENV_TOKENIZER_SPEC}: groups must be non-empty")
    _ensure_safe_slot_dir(slot_dir)
    scan_limit = (
        max_slots
        if max_slots is not None
        else max(len(groups) * 4, _MAX_TOKENIZER_SLOT_SCAN)
    )
    open_flags = (
        os.O_CREAT
        | os.O_RDWR
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    for slot in range(scan_limit):
        lock_path = os.path.join(slot_dir, f"slot_{slot:04d}.lock")
        fd = os.open(lock_path, open_flags, 0o600)
        lease: Optional[TokenizerSlotLease] = None
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    os.close(fd)
                    fd = -1
                    continue
                raise
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            except OSError:
                # Diagnostic PID stamp is best-effort; lock is already held by kernel.
                pass
            cpus = groups[slot % len(groups)]
            lease = TokenizerSlotLease(slot=slot, cpus=cpus, fd=fd, lock_path=lock_path)
            fd = -1  # Ownership transferred to TokenizerSlotLease
            _ACTIVE_SLOT_LEASES.append(lease)
            return lease
        except BaseException:
            if lease is not None:
                lease.release()
            elif fd >= 0:
                os.close(fd)
            raise

    raise RuntimeError(
        f"[W16 NUMA PIN] Failed to acquire a free tokenizer slot within "
        f"[0, {scan_limit}) in {slot_dir!r}"
    )


def apply_w16_tokenizer_cpu_pin(
    port_args: Any = None,
    *,
    slot_dir: Optional[str] = None,
    owner_pid: Optional[int] = None,
) -> Optional[TokenizerSlotLease]:
    """Lease a deterministic slot and bind the current ``TokenizerWorker`` process.

    Called in ``TokenizerWorker.__init__`` right after ``torch.set_num_threads(1)``
    and before ``super().__init__`` loads ``fastokens`` / starts ZMQ threads.
    Returns the held ``TokenizerSlotLease``, or ``None`` when OFF.
    """
    raw_tok = _get_raw_env(envs.SGLANG_OPT_H200_P_CPU_PIN_TOKENIZER_SPEC)
    if not raw_tok:
        return None
    groups = parse_core_groups_spec(raw_tok, env_name=ENV_TOKENIZER_SPEC)
    assert groups is not None

    resolved_dir = (
        slot_dir
        if slot_dir is not None
        else resolve_w16_tokenizer_slot_dir(port_args, owner_pid=owner_pid)
    )
    lease = acquire_tokenizer_slot_lease(groups, slot_dir=resolved_dir)
    try:
        apply_affinity_to_current_process(
            lease.cpus,
            role=f"TokenizerWorker(slot={lease.slot})",
            validate_against_current=True,
        )
    except BaseException:
        lease.release()
        raise
    return lease
