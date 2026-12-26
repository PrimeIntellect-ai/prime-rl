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
    mount_point: Path,
    mount_root: str = "/",
    mem_available: int = 2000 * GIB,
) -> tuple[Path, Path]:
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text(cgroup_text)
    proc_mountinfo = tmp_path / "proc_mountinfo"
    proc_mountinfo.write_text(
        f"100 1 0:30 {mount_root} {mount_point} rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw\n"
    )
    monkeypatch.setattr(cgroup_memory, "PROC_CGROUP", proc_cgroup)
    monkeypatch.setattr(cgroup_memory, "PROC_MOUNTINFO", proc_mountinfo)
    monkeypatch.setattr(
        cpu_resource_utils.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=mem_available, total=mem_available),
    )
    return proc_cgroup, proc_mountinfo


@pytest.fixture
def patched_cgroup(monkeypatch):
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_limit", cpu_resource_utils.get_cgroup_memory_limit)
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_usage", cpu_resource_utils.get_cgroup_memory_usage)
    monkeypatch.setattr(cpu_resource_utils, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(
        cpu_resource_utils,
        "check_cgroup_memory_available",
        cpu_resource_utils.check_cgroup_memory_available,
    )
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
    # On equal limit between step/user and job_42, job_42 wins: 120 GiB - 100 GiB inactive_file = 20 GiB.
    assert patched_cgroup.get_cgroup_memory_usage() == 20 * GIB
    assert patched_cgroup.get_available_memory() == 492 * GIB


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


@pytest.mark.parametrize("failure_mode", ["missing_proc", "bad_max", "missing_current", "missing_stat", "cgroup_v1"])
def test_unreadable_or_v1_falls_back_to_original(tmp_path, monkeypatch, failure_mode):
    sentinel_limit = 77 * GIB
    sentinel_usage = 11 * GIB
    sentinel_avail = 66 * GIB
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

    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_limit", fake_orig_limit)
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_usage", fake_orig_usage)
    monkeypatch.setattr(cpu_resource_utils, "get_available_memory", fake_orig_avail)
    monkeypatch.setattr(
        cpu_resource_utils,
        "check_cgroup_memory_available",
        cpu_resource_utils.check_cgroup_memory_available,
    )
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

    assert cpu_resource_utils.get_available_memory() == sentinel_avail
    assert "avail" in orig_calls
    assert cpu_resource_utils.get_cgroup_memory_usage() == sentinel_usage
    assert "usage" in orig_calls
    if failure_mode in ("missing_proc", "bad_max", "cgroup_v1"):
        assert cpu_resource_utils.get_cgroup_memory_limit() == sentinel_limit
        assert "limit" in orig_calls


def test_patch_rebinds_weight_utils_shm_broadcast_and_engram(tmp_path, monkeypatch):
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.model_executor.model_loader import weight_utils
    from vllm.models.deepseek_v41.common import engram

    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_limit", cpu_resource_utils.get_cgroup_memory_limit)
    monkeypatch.setattr(cpu_resource_utils, "get_cgroup_memory_usage", cpu_resource_utils.get_cgroup_memory_usage)
    monkeypatch.setattr(cpu_resource_utils, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(
        cpu_resource_utils,
        "check_cgroup_memory_available",
        cpu_resource_utils.check_cgroup_memory_available,
    )
    monkeypatch.setattr(weight_utils, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(engram, "get_available_memory", cpu_resource_utils.get_available_memory)
    monkeypatch.setattr(
        shm_broadcast,
        "check_cgroup_memory_available",
        cpu_resource_utils.check_cgroup_memory_available,
    )

    cgroup_memory.patch_cgroup_memory()
    patched_avail = cpu_resource_utils.get_available_memory
    patched_check = cpu_resource_utils.check_cgroup_memory_available

    # Idempotent on repeated calls.
    cgroup_memory.patch_cgroup_memory()
    assert cpu_resource_utils.get_available_memory is patched_avail
    assert cpu_resource_utils.check_cgroup_memory_available is patched_check

    assert weight_utils.get_available_memory is patched_avail
    assert engram.get_available_memory is patched_avail
    assert shm_broadcast.check_cgroup_memory_available is patched_check

    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=500 * GIB, memory_current=450 * GIB, inactive_file=400 * GIB)
    _setup_proc_files(
        tmp_path,
        monkeypatch,
        cgroup_text="0::/\n",
        mount_point=cg_root,
        mem_available=600 * GIB,
    )

    assert weight_utils.get_available_memory() == 450 * GIB
    assert engram.get_available_memory() == 450 * GIB

    logged: list[tuple[str, tuple]] = []
    monkeypatch.setattr(cpu_resource_utils.logger, "debug", lambda msg, *args: logged.append(("debug", args)))
    monkeypatch.setattr(cpu_resource_utils.logger, "warning", lambda msg, *args: logged.append(("warning", args)))
    shm_broadcast.check_cgroup_memory_available(100 * GIB, "test-shm")
    assert len(logged) == 1
    assert logged[0][0] == "debug"
    # Args: (name, required_mib, usage_mib, avail_mib, limit_mib, remaining_mib, status)
    assert logged[0][1][2] == pytest.approx(50 * 1024)
    assert logged[0][1][3] == pytest.approx(450 * 1024)


def test_real_vllm_fallback_does_not_mix_fake_limit_with_host_usage(tmp_path, monkeypatch, patched_cgroup):
    # Fake cgroup tree has a valid memory.max but missing memory.current: fallback must bypass patched limit too.
    cg_root = tmp_path / "cgroup"
    _write_cgroup_dir(cg_root, memory_max=1 * GIB, inactive_file=0)
    _setup_proc_files(tmp_path, monkeypatch, cgroup_text="0::/\n", mount_point=cg_root, mem_available=500 * GIB)
    orig_avail = cpu_resource_utils.get_available_memory.__wrapped__
    expected = cgroup_memory._call_bypassed(orig_avail)
    assert patched_cgroup.get_available_memory() == expected
