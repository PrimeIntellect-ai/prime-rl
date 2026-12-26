"""Inspect container root cgroup, job cgroup, MemAvailable, and vLLM unpatched vs patched memory estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import psutil
from vllm.utils import cpu_resource_utils

from prime_rl.inference.vllm import cgroup_memory

GIB = 1 << 30


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _read_memstat(cgroup_dir: Path) -> dict[str, int]:
    text = _read_text(cgroup_dir / "memory.stat")
    if text is None:
        return {}
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("anon", "file", "inactive_file", "active_file", "slab_reclaimable"):
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def _describe_dir(directory: Path) -> dict[str, object]:
    stat = _read_memstat(directory)
    return {
        "dir": str(directory),
        "memory_max": _read_text(directory / "memory.max"),
        "memory_current": _read_text(directory / "memory.current"),
        "inactive_file": stat.get("inactive_file"),
        "active_file": stat.get("active_file"),
        "anon": stat.get("anon"),
    }


def _fmt_gib(val: int | str | None) -> str:
    if val is None:
        return "None"
    if isinstance(val, str):
        if val == "max":
            return "max"
        try:
            val = int(val)
        except ValueError:
            return val
    return f"{val / GIB:.2f} GiB"


def _checkpoint_size_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in sorted(model_dir.glob("*.safetensors")))


def collect_probe(model_dir: Path | None = None) -> dict[str, object]:
    vm = psutil.virtual_memory()
    unpatched_limit = cpu_resource_utils.get_cgroup_memory_limit()
    unpatched_usage = cpu_resource_utils.get_cgroup_memory_usage()
    unpatched_avail = cpu_resource_utils.get_available_memory()

    cgroup_memory.patch_cgroup_memory()
    patched_limit = cpu_resource_utils.get_cgroup_memory_limit()
    patched_usage = cpu_resource_utils.get_cgroup_memory_usage()
    patched_avail = cpu_resource_utils.get_available_memory()

    root_info = _describe_dir(Path("/sys/fs/cgroup"))
    hierarchy: list[dict[str, object]] = []
    try:
        cg_path = cgroup_memory._read_cgroup_v2_path(cgroup_memory.PROC_CGROUP)
        mounts = cgroup_memory._cgroup_v2_mounts(cgroup_memory.PROC_MOUNTINFO)
        dirs = cgroup_memory._resolve_cgroup_v2_dirs(cg_path, mounts) if cg_path and mounts else None
        if dirs is not None:
            mount_dir, proc_dir = dirs
            for d in cgroup_memory._iter_ancestors(proc_dir, mount_dir):
                hierarchy.append(_describe_dir(d))
    except cgroup_memory._CgroupV2ReadError:
        pass

    result: dict[str, object] = {
        "mem_total_bytes": vm.total,
        "mem_available_bytes": vm.available,
        "root_cgroup": root_info,
        "job_hierarchy": hierarchy,
        "unpatched": {
            "limit_bytes": unpatched_limit,
            "usage_bytes": unpatched_usage,
            "available_bytes": unpatched_avail,
        },
        "patched": {
            "limit_bytes": patched_limit,
            "usage_bytes": patched_usage,
            "available_bytes": patched_avail,
        },
    }
    if model_dir is not None:
        ckpt_bytes = _checkpoint_size_bytes(model_dir)
        result["checkpoint_bytes"] = ckpt_bytes
        result["unpatched_fits_90pct"] = ckpt_bytes <= 0.90 * unpatched_avail
        result["patched_fits_90pct"] = ckpt_bytes <= 0.90 * patched_avail
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional local model snapshot directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text")
    args = parser.parse_args()

    data = collect_probe(args.model_dir)
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(f"MemTotal:     {_fmt_gib(data['mem_total_bytes'])}")
    print(f"MemAvailable: {_fmt_gib(data['mem_available_bytes'])}")
    root = data["root_cgroup"]
    print(
        f"Container root (/sys/fs/cgroup): max={_fmt_gib(root['memory_max'])}, "
        f"current={_fmt_gib(root['memory_current'])}, inactive_file={_fmt_gib(root['inactive_file'])}, "
        f"active_file={_fmt_gib(root['active_file'])}, anon={_fmt_gib(root['anon'])}"
    )
    print("Process cgroup hierarchy (leaf -> root):")
    for entry in data["job_hierarchy"]:
        print(
            f"  {entry['dir']}: max={_fmt_gib(entry['memory_max'])}, "
            f"current={_fmt_gib(entry['memory_current'])}, inactive_file={_fmt_gib(entry['inactive_file'])}"
        )
    u = data["unpatched"]
    p = data["patched"]
    print(
        f"vLLM unpatched: limit={_fmt_gib(u['limit_bytes'])}, usage={_fmt_gib(u['usage_bytes'])}, "
        f"available={_fmt_gib(u['available_bytes'])}"
    )
    print(
        f"vLLM patched:   limit={_fmt_gib(p['limit_bytes'])}, usage={_fmt_gib(p['usage_bytes'])}, "
        f"available={_fmt_gib(p['available_bytes'])}"
    )
    if "checkpoint_bytes" in data:
        print(
            f"Checkpoint: {_fmt_gib(data['checkpoint_bytes'])} | "
            f"fits 90% unpatched={data['unpatched_fits_90pct']} | "
            f"fits 90% patched={data['patched_fits_90pct']}"
        )


if __name__ == "__main__":
    main()
