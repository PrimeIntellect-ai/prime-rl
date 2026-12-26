"""Fix vLLM's host free-memory estimate under cgroup v2 containers and Slurm jobs.

vLLM 0.35.0 reads ``/sys/fs/cgroup/memory.max`` and ``/sys/fs/cgroup/memory.current`` at the top of the cgroup mount.
Inside a container cgroup with nested jobs, that reads the container root instead of the process's own cgroup
hierarchy, and counts reclaimable page cache (``inactive_file``) as occupied memory. When clean cache from earlier
jobs sits in the root cgroup, vLLM underestimates available RAM and skips safetensors prefetching.
"""

from __future__ import annotations

import posixpath
import re
import sys
import threading
from collections.abc import Iterator
from functools import wraps
from pathlib import Path

PROC_CGROUP = Path("/proc/self/cgroup")
PROC_MOUNTINFO = Path("/proc/self/mountinfo")

_REBIND_TARGETS = (
    ("vllm.model_executor.model_loader.weight_utils", "get_available_memory"),
    ("vllm.distributed.device_communicators.shm_broadcast", "check_cgroup_memory_available"),
    ("vllm.models.deepseek_v41.common.engram", "get_available_memory"),
)

_BYPASS = threading.local()


class _CgroupV2ReadError(Exception):
    pass


def _unescape_mountinfo(path: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), path)


def _normalize_posix(path: str) -> str:
    norm = posixpath.normpath("/" + path.lstrip("/"))
    return norm if norm == "/" else norm.rstrip("/")


def _read_cgroup_v2_path(proc_cgroup: Path) -> str | None:
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError as exc:
        raise _CgroupV2ReadError from exc
    for line in lines:
        if line.startswith("0::"):
            return _normalize_posix(line[3:] or "/")
    return None


def _cgroup_v2_mounts(proc_mountinfo: Path) -> list[tuple[str, str]]:
    try:
        lines = proc_mountinfo.read_text().splitlines()
    except OSError as exc:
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


def _resolve_cgroup_v2_dirs(cgroup_path: str, mounts: list[tuple[str, str]]) -> tuple[Path, Path] | None:
    # Prefer mounts whose root is a prefix of the process cgroup path (handles containers sharing the host cgroup
    # namespace where /sys/fs/cgroup is mounted at a container sub-root).
    prefix_matches: list[tuple[int, Path, Path]] = []
    fallback: list[tuple[Path, Path]] = []
    for mount_root, mount_point in mounts:
        mount_dir = Path(mount_point)
        if mount_root == "/":
            rel = cgroup_path.lstrip("/")
            prefix_matches.append((0, mount_dir, mount_dir / rel if rel else mount_dir))
        elif cgroup_path == mount_root:
            prefix_matches.append((len(mount_root), mount_dir, mount_dir))
        elif cgroup_path.startswith(mount_root + "/"):
            rel = cgroup_path[len(mount_root) + 1 :]
            prefix_matches.append((len(mount_root), mount_dir, mount_dir / rel))
        else:
            rel = cgroup_path.lstrip("/")
            fallback.append((mount_dir, mount_dir / rel if rel else mount_dir))

    prefix_matches.sort(key=lambda item: item[0], reverse=True)
    for _, mount_dir, proc_dir in prefix_matches:
        if proc_dir.is_dir():
            return mount_dir, proc_dir
    for mount_dir, proc_dir in fallback:
        if proc_dir.is_dir():
            return mount_dir, proc_dir
    return None


def _iter_ancestors(proc_dir: Path, mount_dir: Path) -> Iterator[Path]:
    cur = proc_dir
    while True:
        yield cur
        if cur == mount_dir or cur.parent == cur:
            break
        cur = cur.parent


def _find_limit_dir(proc_dir: Path, mount_dir: Path) -> tuple[Path | None, int | None]:
    best_dir: Path | None = None
    best_limit: int | None = None
    for directory in _iter_ancestors(proc_dir, mount_dir):
        max_path = directory / "memory.max"
        try:
            raw = max_path.read_text().strip()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise _CgroupV2ReadError from exc
        if not raw or raw == "max":
            continue
        try:
            value = int(raw)
        except ValueError as exc:
            raise _CgroupV2ReadError from exc
        if value < 0:
            raise _CgroupV2ReadError
        # On ties, prefer the higher ancestor so usage includes sibling steps under the same limit.
        if best_limit is None or value <= best_limit:
            best_limit = value
            best_dir = directory
    return best_dir, best_limit


def _read_usage_bytes(cgroup_dir: Path) -> int:
    try:
        current = int((cgroup_dir / "memory.current").read_text().strip())
        stat_lines = (cgroup_dir / "memory.stat").read_text().splitlines()
    except (OSError, ValueError) as exc:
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

    # Exclude clean inactive page cache, matching how the kernel's MemAvailable treats reclaimable cache.
    return max(0, current - inactive_file)


def _resolve_limit_dir(
    proc_cgroup: Path | None = None,
    proc_mountinfo: Path | None = None,
) -> tuple[bool, Path | None, int | None]:
    if sys.platform != "linux":
        return False, None, None
    cgroup_path = _read_cgroup_v2_path(proc_cgroup or PROC_CGROUP)
    if cgroup_path is None:
        return False, None, None
    mounts = _cgroup_v2_mounts(proc_mountinfo or PROC_MOUNTINFO)
    if not mounts:
        return False, None, None
    dirs = _resolve_cgroup_v2_dirs(cgroup_path, mounts)
    if dirs is None:
        raise _CgroupV2ReadError
    mount_dir, proc_dir = dirs
    limit_dir, limit_bytes = _find_limit_dir(proc_dir, mount_dir)
    return True, limit_dir, limit_bytes


def read_cgroup_v2_memory(
    proc_cgroup: Path | None = None,
    proc_mountinfo: Path | None = None,
) -> tuple[bool, int | None, int | None]:
    """Return ``(is_cgroup_v2, limit_bytes, usage_bytes)`` for the process's tightest cgroup v2 memory limit."""
    is_v2, limit_dir, limit_bytes = _resolve_limit_dir(proc_cgroup, proc_mountinfo)
    if not is_v2 or limit_dir is None:
        return is_v2, None, None
    return True, limit_bytes, _read_usage_bytes(limit_dir)


def _call_bypassed(fn, *args, **kwargs):
    prev = getattr(_BYPASS, "active", False)
    _BYPASS.active = True
    try:
        return fn(*args, **kwargs)
    finally:
        _BYPASS.active = prev


def patch_cgroup_memory() -> None:
    """Replace vLLM's cgroup v2 memory reads with process-scoped, reclaimable-cache-aware reads."""
    from vllm.utils import cpu_resource_utils

    if not getattr(cpu_resource_utils.get_available_memory, "_prime_rl_cgroup_memory", False):
        orig_limit = cpu_resource_utils.get_cgroup_memory_limit
        orig_usage = cpu_resource_utils.get_cgroup_memory_usage
        orig_available = cpu_resource_utils.get_available_memory
        orig_check = cpu_resource_utils.check_cgroup_memory_available

        @wraps(orig_limit)
        def get_cgroup_memory_limit() -> int | None:
            if getattr(_BYPASS, "active", False):
                return orig_limit()
            try:
                is_v2, _, limit_bytes = _resolve_limit_dir()
            except _CgroupV2ReadError:
                return orig_limit()
            if not is_v2:
                return orig_limit()
            return limit_bytes

        @wraps(orig_usage)
        def get_cgroup_memory_usage() -> int | None:
            if getattr(_BYPASS, "active", False):
                return orig_usage()
            try:
                is_v2, _, usage_bytes = read_cgroup_v2_memory()
            except _CgroupV2ReadError:
                return orig_usage()
            if not is_v2:
                return orig_usage()
            return usage_bytes

        @wraps(orig_available)
        def get_available_memory() -> int:
            if getattr(_BYPASS, "active", False):
                return orig_available()
            try:
                is_v2, limit_bytes, usage_bytes = read_cgroup_v2_memory()
            except _CgroupV2ReadError:
                return _call_bypassed(orig_available)
            if not is_v2:
                return _call_bypassed(orig_available)
            available = cpu_resource_utils.psutil.virtual_memory().available
            if limit_bytes is None:
                return available
            return min(available, max(0, limit_bytes - (usage_bytes or 0)))

        @wraps(orig_check)
        def check_cgroup_memory_available(required_bytes: int, allocation_name: str) -> None:
            if getattr(_BYPASS, "active", False):
                return orig_check(required_bytes, allocation_name)
            try:
                is_v2, _, _ = read_cgroup_v2_memory()
            except _CgroupV2ReadError:
                return _call_bypassed(orig_check, required_bytes, allocation_name)
            if not is_v2:
                return _call_bypassed(orig_check, required_bytes, allocation_name)
            return orig_check(required_bytes, allocation_name)

        for fn in (
            get_cgroup_memory_limit,
            get_cgroup_memory_usage,
            get_available_memory,
            check_cgroup_memory_available,
        ):
            fn._prime_rl_cgroup_memory = True

        cpu_resource_utils.get_cgroup_memory_limit = get_cgroup_memory_limit
        cpu_resource_utils.get_cgroup_memory_usage = get_cgroup_memory_usage
        cpu_resource_utils.get_available_memory = get_available_memory
        cpu_resource_utils.check_cgroup_memory_available = check_cgroup_memory_available

    for mod_name, attr in _REBIND_TARGETS:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr):
            setattr(mod, attr, getattr(cpu_resource_utils, attr))
