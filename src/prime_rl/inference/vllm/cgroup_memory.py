"""Fix vLLM's host free-memory estimate under cgroup v2 containers and Slurm jobs.

vLLM 0.35.0 reads ``/sys/fs/cgroup/memory.max`` and ``/sys/fs/cgroup/memory.current`` at the top of the cgroup mount.
Inside a container cgroup with nested jobs, that reads only the container root instead of walking the process's cgroup
hierarchy, and counts reclaimable page cache (``inactive_file``) as occupied memory. When clean cache from earlier
jobs sits in an ancestor cgroup, vLLM underestimates available RAM and skips safetensors prefetching.

This patch resolves the process's cgroup v2 directory via ``/proc/self/cgroup`` under the most inclusive usable
``cgroup2`` mount in ``/proc/self/mountinfo``, evaluates remaining headroom
``max(0, limit - max(0, current - inactive_file))`` at every ancestor with a finite ``memory.max``, and takes the
minimum across all finite ancestors and host ``MemAvailable``.

Conservative limitation: only ``inactive_file`` from ``memory.stat`` is credited as reclaimable. Unlike the Linux
kernel's host-level ``MemAvailable`` (which also credits a fraction of ``active_file`` and reclaimable slab while
accounting for watermarks and reserves), clean ``active_file`` cache and ``slab_reclaimable`` are not subtracted from
``memory.current``. A cgroup holding large clean ``active_file`` cache (for example, files read repeatedly inside a
tight job limit) will therefore have its available headroom underestimated, which can skip feasible safetensors
auto-prefetch or trip hard memory gates such as DeepSeek V4.1 Engram's shared-memory check
(``vllm.models.deepseek_v41.common.engram._shm_shortfall``).
"""

from __future__ import annotations

import os
import posixpath
import re
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

PROC_CGROUP = Path("/proc/self/cgroup")
PROC_MOUNTINFO = Path("/proc/self/mountinfo")

_REBIND_TARGETS = (
    ("vllm.model_executor.model_loader.weight_utils", "get_available_memory"),
    ("vllm.distributed.device_communicators.shm_broadcast", "check_cgroup_memory_available"),
    ("vllm.models.deepseek_v41.common.engram", "get_available_memory"),
    ("vllm.models.deepseek_v41.amd.ops.engram_host_table", "get_memory_node_info"),
    ("vllm.models.deepseek_v41.nvidia.ops.engram_fabric_table", "get_memory_node_info"),
    ("vllm.platforms.cpu", "get_memory_node_info"),
    ("vllm.v1.worker.cpu.shm", "get_memory_node_info"),
    ("vllm.v1.worker.cpu_worker", "get_memory_node_info"),
)

_STATE = threading.local()


class _CgroupV2ReadError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class CgroupMemorySnapshot:
    limit_bytes: int | None
    usage_bytes: int | None
    headroom_bytes: int | None


def _unescape_mountinfo(path: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), path)


def _normalize_posix(path: str) -> str:
    norm = posixpath.normpath("/" + path.lstrip("/"))
    return norm if norm == "/" else norm.rstrip("/")


def _read_cgroup_v2_path(proc_cgroup: Path) -> str | None:
    try:
        lines = proc_cgroup.read_text().splitlines()
    except (OSError, UnicodeError) as exc:
        raise _CgroupV2ReadError from exc
    for line in lines:
        if line.startswith("0::"):
            return _normalize_posix(line[3:] or "/")
    return None


def _cgroup_v2_mounts(proc_mountinfo: Path) -> list[tuple[str, str]]:
    try:
        lines = proc_mountinfo.read_text().splitlines()
    except (OSError, UnicodeError) as exc:
        raise _CgroupV2ReadError from exc
    mounts: list[tuple[str, str]] = []
    for line in lines:
        before, sep, after = line.partition(" - ")
        if not sep:
            continue
        left = before.split()
        right = after.split()
        if len(left) < 5 or not right or right[0] != "cgroup2":
            continue
        mount_root = _normalize_posix(_unescape_mountinfo(left[3]))
        mount_point = _unescape_mountinfo(left[4])
        mounts.append((mount_root, mount_point))
    return mounts


def _is_usable_dir(path: Path) -> bool:
    try:
        return path.is_dir() and os.access(path, os.X_OK)
    except OSError:
        return False


def _mount_root_depth(mount_root: str) -> tuple[int, int]:
    if mount_root == "/":
        return (0, 0)
    return (mount_root.count("/"), len(mount_root))


def _resolve_cgroup_v2_dirs(cgroup_path: str, mounts: list[tuple[str, str]]) -> tuple[Path, Path] | None:
    # Prefer the most inclusive usable mount (shallowest mount_root) so all accessible ancestors are visible.
    prefix_matches: list[tuple[tuple[int, int], Path, Path]] = []
    fallback: list[tuple[Path, Path]] = []
    for mount_root, mount_point in mounts:
        mount_dir = Path(mount_point)
        if mount_root == "/":
            rel = cgroup_path.lstrip("/")
            prefix_matches.append((_mount_root_depth(mount_root), mount_dir, mount_dir / rel if rel else mount_dir))
        elif cgroup_path == mount_root:
            prefix_matches.append((_mount_root_depth(mount_root), mount_dir, mount_dir))
        elif cgroup_path.startswith(mount_root + "/"):
            rel = cgroup_path[len(mount_root) + 1 :]
            prefix_matches.append((_mount_root_depth(mount_root), mount_dir, mount_dir / rel))
        else:
            rel = cgroup_path.lstrip("/")
            fallback.append((mount_dir, mount_dir / rel if rel else mount_dir))

    prefix_matches.sort(key=lambda item: item[0])
    for _, mount_dir, proc_dir in prefix_matches:
        if _is_usable_dir(proc_dir):
            return mount_dir, proc_dir
    for mount_dir, proc_dir in fallback:
        if _is_usable_dir(proc_dir):
            return mount_dir, proc_dir
    return None


def _iter_ancestors(proc_dir: Path, mount_dir: Path) -> Iterator[Path]:
    cur = proc_dir
    while True:
        yield cur
        if cur == mount_dir or cur.parent == cur:
            break
        cur = cur.parent


def _read_limit_bytes(directory: Path) -> int | None:
    max_path = directory / "memory.max"
    try:
        raw = max_path.read_text().strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise _CgroupV2ReadError from exc
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise _CgroupV2ReadError from exc
    if value < 0:
        raise _CgroupV2ReadError
    return value


def _read_usage_bytes(cgroup_dir: Path) -> int:
    try:
        current = int((cgroup_dir / "memory.current").read_text().strip())
        stat_lines = (cgroup_dir / "memory.stat").read_text().splitlines()
    except (OSError, UnicodeError, ValueError) as exc:
        raise _CgroupV2ReadError from exc
    if current < 0:
        raise _CgroupV2ReadError

    inactive_file = 0
    for line in stat_lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "inactive_file":
            try:
                inactive_file = int(parts[1])
            except ValueError as exc:
                raise _CgroupV2ReadError from exc
            if inactive_file < 0:
                raise _CgroupV2ReadError
            break

    # Conservatively credit only inactive_file as reclaimable (not active_file or slab_reclaimable).
    return max(0, current - inactive_file)


def read_cgroup_v2_snapshot(
    proc_cgroup: Path | None = None,
    proc_mountinfo: Path | None = None,
) -> tuple[bool, CgroupMemorySnapshot | None]:
    """Return ``(is_cgroup_v2, snapshot)`` aggregating tightest limit and minimum headroom across finite ancestors."""
    if sys.platform != "linux":
        return False, None
    cgroup_path = _read_cgroup_v2_path(proc_cgroup or PROC_CGROUP)
    if cgroup_path is None:
        return False, None
    mounts = _cgroup_v2_mounts(proc_mountinfo or PROC_MOUNTINFO)
    if not mounts:
        return False, None
    dirs = _resolve_cgroup_v2_dirs(cgroup_path, mounts)
    if dirs is None:
        raise _CgroupV2ReadError
    mount_dir, proc_dir = dirs

    tightest_limit: int | None = None
    min_headroom: int | None = None
    for directory in _iter_ancestors(proc_dir, mount_dir):
        limit = _read_limit_bytes(directory)
        if limit is None:
            continue
        usage = _read_usage_bytes(directory)
        headroom = max(0, limit - usage)
        if tightest_limit is None or limit < tightest_limit:
            tightest_limit = limit
        if min_headroom is None or headroom < min_headroom:
            min_headroom = headroom

    if tightest_limit is None or min_headroom is None:
        return True, CgroupMemorySnapshot(limit_bytes=None, usage_bytes=None, headroom_bytes=None)

    # min_headroom <= tightest_limit always holds (for the ancestor setting tightest_limit, headroom <= limit),
    # so effective_usage = tightest_limit - min_headroom keeps (limit - usage) == min_headroom for every consumer.
    return True, CgroupMemorySnapshot(
        limit_bytes=tightest_limit,
        usage_bytes=tightest_limit - min_headroom,
        headroom_bytes=min_headroom,
    )


def _call_bypassed(fn, *args, **kwargs):
    prev_bypass = getattr(_STATE, "bypass", False)
    prev_snapshot = getattr(_STATE, "snapshot", None)
    _STATE.bypass = True
    _STATE.snapshot = None
    try:
        return fn(*args, **kwargs)
    finally:
        _STATE.bypass = prev_bypass
        _STATE.snapshot = prev_snapshot


def _call_with_snapshot(snapshot: CgroupMemorySnapshot, fn, *args, **kwargs):
    prev_bypass = getattr(_STATE, "bypass", False)
    prev_snapshot = getattr(_STATE, "snapshot", None)
    _STATE.bypass = False
    _STATE.snapshot = snapshot
    try:
        return fn(*args, **kwargs)
    finally:
        _STATE.bypass = prev_bypass
        _STATE.snapshot = prev_snapshot


def patch_cgroup_memory() -> None:
    """Replace vLLM's cgroup v2 memory reads with ancestor-aware, reclaimable-cache-aware reads."""
    from vllm.utils import cpu_resource_utils

    if not getattr(cpu_resource_utils.get_available_memory, "_prime_rl_cgroup_memory", False):
        orig_limit = cpu_resource_utils.get_cgroup_memory_limit
        orig_usage = cpu_resource_utils.get_cgroup_memory_usage
        orig_available = cpu_resource_utils.get_available_memory
        orig_check = cpu_resource_utils.check_cgroup_memory_available
        orig_node_info = cpu_resource_utils.get_memory_node_info

        @wraps(orig_limit)
        def get_cgroup_memory_limit() -> int | None:
            if getattr(_STATE, "bypass", False):
                return orig_limit()
            snap = getattr(_STATE, "snapshot", None)
            if snap is not None:
                return snap.limit_bytes
            try:
                is_v2, snap = read_cgroup_v2_snapshot()
            except _CgroupV2ReadError:
                return orig_limit()
            if not is_v2 or snap is None:
                return orig_limit()
            return snap.limit_bytes

        @wraps(orig_usage)
        def get_cgroup_memory_usage() -> int | None:
            if getattr(_STATE, "bypass", False):
                return orig_usage()
            snap = getattr(_STATE, "snapshot", None)
            if snap is not None:
                return snap.usage_bytes
            try:
                is_v2, snap = read_cgroup_v2_snapshot()
            except _CgroupV2ReadError:
                return orig_usage()
            if not is_v2 or snap is None:
                return orig_usage()
            return snap.usage_bytes

        @wraps(orig_available)
        def get_available_memory() -> int:
            if getattr(_STATE, "bypass", False):
                return orig_available()
            try:
                is_v2, snap = read_cgroup_v2_snapshot()
            except _CgroupV2ReadError:
                return _call_bypassed(orig_available)
            if not is_v2 or snap is None:
                return _call_bypassed(orig_available)
            available = cpu_resource_utils.psutil.virtual_memory().available
            if snap.headroom_bytes is None:
                return available
            return min(available, snap.headroom_bytes)

        @wraps(orig_check)
        def check_cgroup_memory_available(required_bytes: int, allocation_name: str) -> None:
            if getattr(_STATE, "bypass", False):
                return orig_check(required_bytes, allocation_name)
            try:
                is_v2, snap = read_cgroup_v2_snapshot()
            except _CgroupV2ReadError:
                return _call_bypassed(orig_check, required_bytes, allocation_name)
            if not is_v2 or snap is None:
                return _call_bypassed(orig_check, required_bytes, allocation_name)
            return _call_with_snapshot(snap, orig_check, required_bytes, allocation_name)

        @wraps(orig_node_info)
        def get_memory_node_info(node_id: int = 0):
            if getattr(_STATE, "bypass", False):
                return orig_node_info(node_id)
            try:
                is_v2, snap = read_cgroup_v2_snapshot()
            except _CgroupV2ReadError:
                return _call_bypassed(orig_node_info, node_id)
            if not is_v2 or snap is None:
                return _call_bypassed(orig_node_info, node_id)
            return _call_with_snapshot(snap, orig_node_info, node_id)

        for fn in (
            get_cgroup_memory_limit,
            get_cgroup_memory_usage,
            get_available_memory,
            check_cgroup_memory_available,
            get_memory_node_info,
        ):
            fn._prime_rl_cgroup_memory = True

        cpu_resource_utils.get_cgroup_memory_limit = get_cgroup_memory_limit
        cpu_resource_utils.get_cgroup_memory_usage = get_cgroup_memory_usage
        cpu_resource_utils.get_available_memory = get_available_memory
        cpu_resource_utils.check_cgroup_memory_available = check_cgroup_memory_available
        cpu_resource_utils.get_memory_node_info = get_memory_node_info

    for mod_name, attr in _REBIND_TARGETS:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr):
            setattr(mod, attr, getattr(cpu_resource_utils, attr))
