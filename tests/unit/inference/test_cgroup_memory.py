import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.utils import cpu_resource_utils

from prime_rl.inference.vllm import cgroup_memory

GIB = 1 << 30


def _write_cgroup_dir(
    path: Path,
    *,
    memory_max: int | str | None = None,
    memory_current: int | str | None = None,
    inactive_file: int | str | None = None,
    extra_stat: str = "",
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if memory_max is not None:
        (path / "memory.max").write_text(f"{memory_max}\n")
    if memory_current is not None:
        (path / "memory.current").write_text(f"{memory_current}\n")
    if inactive_file is not None or extra_stat:
        lines = []
        if extra_stat:
            lines.append(extra_stat.rstrip("\n"))
        if inactive_file is not None:
            lines.append(f"inactive_file {inactive_file}")
        (path / "memory.stat").write_text("\n".join(lines) + "\n")
    return path


def _setup_proc_files(
    tmp_path: Path,
    monkeypatch,
    *,
    cgroup_text: str,
    mount_point: Path | None = None,
    mount_root: str = "/",
    mounts: list[tuple[str, Path]] | None = None,
    mem_available: int = 2000 * GIB,
) -> tuple[Path, Path]:
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text(cgroup_text)
    proc_mountinfo = tmp_path / "proc_mountinfo"
    mount_entries = mounts if mounts is not None else [(mount_root, mount_point)]
    lines = [
        f"{100 + idx} 1 0:30 {m_root} {m_point} rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw"
        for idx, (m_root, m_point) in enumerate(mount_entries)
    ]
    proc_mountinfo.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(cgroup_memory, "PROC_CGROUP", proc_cgroup)
    monkeypatch.setattr(cgroup_memory, "PROC_MOUNTINFO", proc_mountinfo)
    monkeypatch.setattr(
        cpu_resource_utils.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=mem_available, total=mem_available),
    )
    return proc_cgroup, proc_mountinfo


def _mock_numa_node0_meminfo(tmp_path: Path, monkeypatch, *, total_gib: int = 500, available_gib: int = 450) -> None:
    target = "/sys/devices/system/node/node0/meminfo"
    fake_meminfo = tmp_path / "node0_meminfo"
    total_kb = total_gib * (GIB // 1024)
    free_kb = available_gib * (GIB // 1024)
    fake_meminfo.write_text(
        f"Node 0 MemTotal: {total_kb} kB\n"
        f"Node 0 MemFree: {free_kb} kB\n"
        f"Node 0 Active(file): 0 kB\n"
        f"Node 0 Inactive(file): 0 kB\n"
        f"Node 0 SReclaimable: 0 kB\n"
    )
    orig_exists = cpu_resource_utils.os.path.exists
    orig_open = builtins.open

    def fake_exists(path):
        if str(path) == target:
            return True
        return orig_exists(path)

    def fake_open(file, *args, **kwargs):
        if str(file) == target:
            return orig_open(fake_meminfo, *args, **kwargs)
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(cpu_resource_utils.os.path, "exists", fake_exists)
    monkeypatch.setattr(builtins, "open", fake_open)


def _restore_cpu_resource_utils(monkeypatch) -> None:
    for name in (
        "get_cgroup_memory_limit",
        "get_cgroup_memory_usage",
        "get_available_memory",
        "check_cgroup_memory_available",
        "get_memory_node_info",
    ):
        monkeypatch.setattr(cpu_resource_utils, name, getattr(cpu_resource_utils, name))


@pytest.fixture
def patched_cgroup(monkeypatch):
    _restore_cpu_resource_utils(monkeypatch)
    cgroup_memory.patch_cgroup_memory()
    return cpu_resource_utils


def test_job_cgroup_below_container_root(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    # Container root holds stale page cache from earlier jobs that would fool vLLM's root-only read.
    _write_cgroup_dir(
        cg_root,
        memory_max=2000 * GIB,
        memory_current=1950 * GIB,
        inactive_file=1900 * GIB,
    )
    job_dir = cg_root / "system.slice" / "slurmstepd.scope" / "job_42"
    _write_cgroup_dir(
        job_dir,
        memory_max=512 * GIB,
        memory_current=120 * GIB,
        inactive_file=100 * GIB,
        extra_stat="anon 20000000000",
    )
    task_dir = job_dir / "step_0" / "user" / "task_0"
    _write_cgroup_dir(task_dir, memory_max="max", memory_current=4 * GIB, inactive_file=0)
    _write_cgroup_dir(job_dir / "step_0" / "user", memory_max=512 * GIB, memory_current=4 * GIB, inactive_file=0)
    _write_cgroup_dir(job_dir / "step_0", memory_max="max", memory_current=4 * GIB, inactive_file=0)

    pod_root = "/kubepods.slice/pod123.slice/cri-containerd-abc.scope"
    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text=f"0::{pod_root}/system.slice/slurmstepd.scope/job_42/step_0/user/task_0\n",
        mount_point=cg_root,
        mount_root=pod_root,
        mem_available=1900 * GIB,
    )

    assert patched_cgroup.get_cgroup_memory_limit() == 512 * GIB
    # Minimum headroom across equal-limit ancestors picks job_42: 512 - (120 - 100) = 492 GiB.
    assert patched_cgroup.get_cgroup_memory_usage() == 20 * GIB
    assert patched_cgroup.get_available_memory() == 492 * GIB


def test_nearly_full_parent_caps_job_available_memory(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max="max", memory_current=95 * GIB, inactive_file=0)
    parent_dir = cg_root / "parent"
    _write_cgroup_dir(parent_dir, memory_max=100 * GIB, memory_current=95 * GIB, inactive_file=0)
    job_dir = parent_dir / "job"
    _write_cgroup_dir(job_dir, memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/parent/job\n",
        mount_point=cg_root,
        mem_available=500 * GIB,
    )
    _mock_numa_node0_meminfo(tmp_path, monkeypatch, total_gib=500, available_gib=450)

    assert patched_cgroup.get_available_memory() == 5 * GIB
    assert patched_cgroup.get_cgroup_memory_limit() == 64 * GIB
    assert patched_cgroup.get_cgroup_memory_usage() == 59 * GIB

    node_info = patched_cgroup.get_memory_node_info(0)
    assert node_info.total_memory == 64 * GIB
    assert node_info.available_memory == 5 * GIB

    logged: list[tuple[str, tuple]] = []
    monkeypatch.setattr(cpu_resource_utils.logger, "debug", lambda msg, *args: logged.append(("debug", args)))
    monkeypatch.setattr(cpu_resource_utils.logger, "warning", lambda msg, *args: logged.append(("warning", args)))
    patched_cgroup.check_cgroup_memory_available(10 * GIB, "test-shm")
    assert len(logged) == 1
    assert logged[0][0] == "warning"
    assert logged[0][1][3] == pytest.approx(5 * 1024)


def test_parent_reclaimable_cache_credits_parent_headroom(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max="max", memory_current=95 * GIB, inactive_file=40 * GIB)
    parent_dir = cg_root / "parent"
    _write_cgroup_dir(parent_dir, memory_max=100 * GIB, memory_current=95 * GIB, inactive_file=40 * GIB)
    job_dir = parent_dir / "job"
    _write_cgroup_dir(job_dir, memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/parent/job\n",
        mount_point=cg_root,
        mem_available=500 * GIB,
    )

    # Parent headroom is 100 - (95 - 40) = 45 GiB; job headroom is 64 - 4 = 60 GiB.
    assert patched_cgroup.get_available_memory() == 45 * GIB


def test_limit_on_ancestor_subtracts_inactive_file(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(
        cg_root,
        memory_max=1900 * GIB,
        memory_current=1850 * GIB,
        inactive_file=1720 * GIB,
    )
    task_dir = cg_root / "system.slice" / "slurmstepd.scope" / "job_99" / "step_0" / "task_0"
    for anc in (
        cg_root / "system.slice",
        cg_root / "system.slice" / "slurmstepd.scope",
        cg_root / "system.slice" / "slurmstepd.scope" / "job_99",
        cg_root / "system.slice" / "slurmstepd.scope" / "job_99" / "step_0",
        task_dir,
    ):
        _write_cgroup_dir(anc, memory_max="max", memory_current=1 * GIB, inactive_file=0)

    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/system.slice/slurmstepd.scope/job_99/step_0/task_0\n",
        mount_point=cg_root,
        mem_available=1930 * GIB,
    )

    assert patched_cgroup.get_cgroup_memory_limit() == 1900 * GIB
    assert patched_cgroup.get_cgroup_memory_usage() == 130 * GIB
    assert patched_cgroup.get_available_memory() == 1770 * GIB


def test_max_everywhere_falls_back_to_mem_available(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max="max", memory_current=1800 * GIB, inactive_file=0)
    task_dir = cg_root / "user.slice" / "job_1"
    _write_cgroup_dir(cg_root / "user.slice", memory_max="max", memory_current=10 * GIB, inactive_file=0)
    _write_cgroup_dir(task_dir, memory_max="max", memory_current=1 * GIB, inactive_file=0)

    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/user.slice/job_1\n",
        mount_point=cg_root,
        mem_available=1500 * GIB,
    )

    assert patched_cgroup.get_cgroup_memory_limit() is None
    assert patched_cgroup.get_cgroup_memory_usage() is None
    assert patched_cgroup.get_available_memory() == 1500 * GIB


def test_inactive_file_larger_than_current_clamps_to_zero(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=50 * GIB, inactive_file=60 * GIB)
    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/\n",
        mount_point=cg_root,
        mem_available=200 * GIB,
    )

    assert patched_cgroup.get_cgroup_memory_usage() == 0
    assert patched_cgroup.get_available_memory() == 100 * GIB


def test_prefers_most_inclusive_usable_cgroup2_mount(tmp_path, monkeypatch, patched_cgroup):
    full_cg = tmp_path / "full_cg"
    _write_cgroup_dir(full_cg, memory_max="max", memory_current=95 * GIB, inactive_file=0)
    _write_cgroup_dir(full_cg / "parent", memory_max=100 * GIB, memory_current=95 * GIB, inactive_file=0)
    _write_cgroup_dir(full_cg / "parent" / "job", memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    bind_cg = tmp_path / "bind_cg"
    _write_cgroup_dir(bind_cg, memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    # List the bind mount first so mount selection must actively prefer the more inclusive mount.
    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/parent/job\n",
        mounts=[("/parent/job", bind_cg), ("/", full_cg)],
        mem_available=500 * GIB,
    )

    assert patched_cgroup.get_available_memory() == 5 * GIB


def test_inaccessible_inclusive_mount_falls_back_to_usable_bind_mount(tmp_path, monkeypatch, patched_cgroup):
    full_cg = tmp_path / "full_cg"
    blocked_job_dir = full_cg / "parent" / "job"
    _write_cgroup_dir(full_cg / "parent", memory_max=100 * GIB, memory_current=95 * GIB, inactive_file=0)
    _write_cgroup_dir(blocked_job_dir, memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    bind_cg = tmp_path / "bind_cg"
    _write_cgroup_dir(bind_cg, memory_max=64 * GIB, memory_current=4 * GIB, inactive_file=0)

    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/parent/job\n",
        mounts=[("/", full_cg), ("/parent/job", bind_cg)],
        mem_available=500 * GIB,
    )

    orig_is_dir = Path.is_dir

    def fake_is_dir(self: Path) -> bool:
        if self == blocked_job_dir:
            raise PermissionError("denied")
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)

    assert patched_cgroup.get_available_memory() == 60 * GIB


@pytest.mark.parametrize(
    "failure_mode",
    [
        "missing_proc",
        "bad_max",
        "missing_current",
        "missing_stat",
        "cgroup_v1",
        "unicode_cgroup",
        "unicode_mountinfo",
        "unicode_max",
        "unicode_stat",
        "permission_error_is_dir",
    ],
)
def test_unreadable_or_v1_falls_back_to_original(tmp_path, monkeypatch, failure_mode):
    sentinel_limit = 77 * GIB
    sentinel_usage = 11 * GIB
    sentinel_avail = 66 * GIB
    sentinel_node_info = cpu_resource_utils.MemoryNodeInfo(total_memory=77 * GIB, available_memory=66 * GIB)
    orig_calls: list[str] = []

    def fake_orig_limit():
        orig_calls.append("limit")
        return sentinel_limit

    def fake_orig_usage():
        orig_calls.append("usage")
        return sentinel_usage

    def fake_orig_avail():
        orig_calls.append("avail")
        return sentinel_avail

    def fake_orig_node_info(node_id: int = 0):
        orig_calls.append("node_info")
        return sentinel_node_info

    _restore_cpu_resource_utils(monkeypatch)
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_limit", fake_orig_limit)
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_usage", fake_orig_usage)
    monkeypatch.setattr(cpu_resource_utils, "get_available_memory", fake_orig_avail)
    monkeypatch.setattr(cpu_resource_utils, "get_memory_node_info", fake_orig_node_info)
    cgroup_memory.patch_cgroup_memory()

    cg_root = tmp_path / "cgroup"
    if failure_mode == "missing_proc":
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
        monkeypatch.setattr(cgroup_memory, "PROC_CGROUP", tmp_path / "does_not_exist")
    elif failure_mode == "bad_max":
        _write_cgroup_dir(cg_root, memory_max="not-a-number", memory_current=10 * GIB, inactive_file=0)
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
    elif failure_mode == "missing_current":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, inactive_file=0)
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
    elif failure_mode == "missing_stat":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=10 * GIB)
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
    elif failure_mode == "cgroup_v1":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=10 * GIB, inactive_file=0)
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="4:memory:/docker/abc\n", mount_point=cg_root)
    elif failure_mode == "unicode_cgroup":
        proc_cg, _ = _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
        proc_cg.write_bytes(b"\xff\xfe\x00")
    elif failure_mode == "unicode_mountinfo":
        _, proc_mi = _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
        proc_mi.write_bytes(b"\xff\xfe\x00")
    elif failure_mode == "unicode_max":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=10 * GIB, inactive_file=0)
        (cg_root / "memory.max").write_bytes(b"\xff\xfe\x00")
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
    elif failure_mode == "unicode_stat":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=10 * GIB, inactive_file=0)
        (cg_root / "memory.stat").write_bytes(b"\xff\xfe\x00")
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
    elif failure_mode == "permission_error_is_dir":
        _write_cgroup_dir(cg_root, memory_max=100 * GIB, memory_current=10 * GIB, inactive_file=0)
        _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root)
        orig_is_dir = Path.is_dir

        def deny_cg_root(self: Path) -> bool:
            if self == cg_root:
                raise PermissionError("denied")
            return orig_is_dir(self)

        monkeypatch.setattr(Path, "is_dir", deny_cg_root)

    assert cpu_resource_utils.get_available_memory() == sentinel_avail
    assert "avail" in orig_calls
    assert cpu_resource_utils.get_cgroup_memory_limit() == sentinel_limit
    assert "limit" in orig_calls
    assert cpu_resource_utils.get_cgroup_memory_usage() == sentinel_usage
    assert "usage" in orig_calls
    assert cpu_resource_utils.get_memory_node_info(0) == sentinel_node_info
    assert "node_info" in orig_calls


def test_patch_rebinds_weight_utils_shm_broadcast_engram_and_node_info(tmp_path, monkeypatch):
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.model_executor.model_loader import weight_utils
    from vllm.models.deepseek_v41.common import engram
    from vllm.platforms import cpu as cpu_platform

    _restore_cpu_resource_utils(monkeypatch)
    monkeypatch.setattr(weight_utils, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(engram, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(
        shm_broadcast,
        "check_cgroup_memory_available",
        cpu_resource_utils.check_cgroup_memory_available,
    )
    monkeypatch.setattr(cpu_platform, "get_memory_node_info", cpu_resource_utils.get_memory_node_info)

    cgroup_memory.patch_cgroup_memory()
    patched_avail = cpu_resource_utils.get_available_memory
    patched_check = cpu_resource_utils.check_cgroup_memory_available
    patched_node_info = cpu_resource_utils.get_memory_node_info

    # Idempotent on repeated calls.
    cgroup_memory.patch_cgroup_memory()
    assert cpu_resource_utils.get_available_memory is patched_avail
    assert cpu_resource_utils.check_cgroup_memory_available is patched_check
    assert cpu_resource_utils.get_memory_node_info is patched_node_info

    assert weight_utils.get_available_memory is patched_avail
    assert engram.get_available_memory is patched_avail
    assert shm_broadcast.check_cgroup_memory_available is patched_check
    assert cpu_platform.get_memory_node_info is patched_node_info

    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=500 * GIB, memory_current=450 * GIB, inactive_file=400 * GIB)
    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/\n",
        mount_point=cg_root,
        mem_available=600 * GIB,
    )
    _mock_numa_node0_meminfo(tmp_path, monkeypatch, total_gib=600, available_gib=600)

    assert weight_utils.get_available_memory() == 450 * GIB
    assert engram.get_available_memory() == 450 * GIB
    node_info = cpu_platform.get_memory_node_info(0)
    assert node_info.total_memory == 500 * GIB
    assert node_info.available_memory == 450 * GIB

    logged: list[tuple[str, tuple]] = []
    monkeypatch.setattr(cpu_resource_utils.logger, "debug", lambda msg, *args: logged.append(("debug", args)))
    monkeypatch.setattr(cpu_resource_utils.logger, "warning", lambda msg, *args: logged.append(("warning", args)))
    shm_broadcast.check_cgroup_memory_available(100 * GIB, "test-shm")
    assert len(logged) == 1
    assert logged[0][0] == "debug"
    # Args: (name, required_mib, usage_mib, avail_mib, limit_mib, remaining_mib, status)
    assert logged[0][1][2] == pytest.approx(50 * 1024)
    assert logged[0][1][3] == pytest.approx(450 * 1024)


def test_composite_consumers_fallback_does_not_mix_patched_limit_with_host_usage(tmp_path, monkeypatch, patched_cgroup):
    # Fake cgroup tree has a valid memory.max (1 GiB) but missing memory.current:
    # composite consumers must use one complete original fallback, never mixing 1 GiB with host usage.
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=1 * GIB, inactive_file=0)
    _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root, mem_available=500 * GIB)
    _mock_numa_node0_meminfo(tmp_path, monkeypatch, total_gib=500, available_gib=450)

    orig_avail = cpu_resource_utils.get_available_memory.__wrapped__
    expected_avail = cgroup_memory._call_bypassed(orig_avail)
    assert patched_cgroup.get_available_memory() == expected_avail

    orig_node_info = cpu_resource_utils.get_memory_node_info.__wrapped__
    expected_node_info = cgroup_memory._call_bypassed(orig_node_info, 0)
    assert patched_cgroup.get_memory_node_info(0) == expected_node_info


def test_composite_consumers_use_single_snapshot(tmp_path, monkeypatch, patched_cgroup):
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=64 * GIB, memory_current=14 * GIB, inactive_file=4 * GIB)
    _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root, mem_available=500 * GIB)
    _mock_numa_node0_meminfo(tmp_path, monkeypatch, total_gib=500, available_gib=450)

    real_read = cgroup_memory.read_cgroup_v2_snapshot
    calls = 0

    def single_use_snapshot():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise cgroup_memory._CgroupV2ReadError("second read should not happen within one composite call")
        return real_read()

    monkeypatch.setattr(cgroup_memory, "read_cgroup_v2_snapshot", single_use_snapshot)
    node_info = patched_cgroup.get_memory_node_info(0)
    assert calls == 1
    assert node_info.total_memory == 64 * GIB
    assert node_info.available_memory == 54 * GIB

    calls = 0
    logged: list[tuple[str, tuple]] = []
    monkeypatch.setattr(cpu_resource_utils.logger, "debug", lambda msg, *args: logged.append(("debug", args)))
    monkeypatch.setattr(cpu_resource_utils.logger, "warning", lambda msg, *args: logged.append(("warning", args)))
    patched_cgroup.check_cgroup_memory_available(10 * GIB, "single-snap")
    assert calls == 1
    assert len(logged) == 1
    assert logged[0][0] == "debug"
    assert logged[0][1][3] == pytest.approx(54 * 1024)


def test_rebind_updates_already_imported_node_info_modules(monkeypatch):
    _restore_cpu_resource_utils(monkeypatch)
    fake_mod_name = "vllm.v1.worker.cpu.shm"
    fake_mod = SimpleNamespace(get_memory_node_info=cpu_resource_utils.get_memory_node_info)
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    cgroup_memory.patch_cgroup_memory()
    assert fake_mod.get_memory_node_info is cpu_resource_utils.get_memory_node_info
