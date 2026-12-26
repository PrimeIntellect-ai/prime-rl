"""Reproduce vLLM's cgroup free-memory bug and verify the prime-rl patch on a real checkpoint.

Runs cold-start weight loading for a model (e.g. GLM-4.5-Air at TP=8 with EP) in unpatched and/or patched mode,
recording cgroup probes, mincore residency checks, vLLM prefetch decisions, and weight-load times.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
UNPATCHED_HOOK_DIR = SCRIPT_DIR / "unpatched_hook"

_AVAIL_RE = re.compile(
    r"Filesystem type for checkpoints: (?P<fs>\S+)\. Checkpoint size: (?P<ckpt>[0-9.]+) GiB\. "
    r"Available RAM: (?P<avail>[0-9.]+) GiB\."
)
_LOAD_TIME_RE = re.compile(r"Loading weights took (?P<secs>[0-9.]+) seconds")
_MINCORE_RE = re.compile(r"mincore residency: (?P<resident>\d+)/(?P<total>\d+) pages")
_PREFETCH_START_RE = re.compile(r"Prefetching checkpoint files into page cache started")
_PREFETCH_SKIP_RE = re.compile(r"Skipping auto-prefetch\.")
_PREFETCH_DONE_RE = re.compile(r"Prefetching checkpoint files into page cache finished in (?P<secs>[0-9.]+)s")


def _boot_script(
    model: str,
    tp: int,
    enable_ep: bool,
    gpu_memory_utilization: float,
    max_model_len: int,
    enforce_eager: bool,
) -> str:
    return (
        "import time\n"
        "from vllm import LLM\n"
        "t0 = time.perf_counter()\n"
        f"llm = LLM(\n"
        f"    model={model!r},\n"
        f"    tensor_parallel_size={tp},\n"
        f"    enable_expert_parallel={enable_ep!r},\n"
        f"    gpu_memory_utilization={gpu_memory_utilization},\n"
        f"    max_model_len={max_model_len},\n"
        f"    enforce_eager={enforce_eager!r},\n"
        f")\n"
        "print(f'REPRO_BOOT_DONE total_s={time.perf_counter() - t0:.2f}', flush=True)\n"
        "del llm\n"
    )


def _run_and_tee(cmd: list[str], env: dict[str, str], log_path: Path, timeout_s: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        deadline = time.monotonic() + timeout_s
        for line in proc.stdout:
            log_f.write(line)
            log_f.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                raise TimeoutError(f"Command exceeded {timeout_s}s: {' '.join(cmd)}")
        return proc.wait(timeout=max(1, int(deadline - time.monotonic())))


def _parse_log(log_path: Path) -> dict[str, object]:
    avail_matches: list[tuple[int, str, str, str]] = []
    prefetch_decision: tuple[int, str] | None = None
    prefetch_done: tuple[int, float] | None = None
    load_times: list[tuple[int, float]] = []

    for lineno, line in enumerate(log_path.read_text().splitlines(), start=1):
        if m := _AVAIL_RE.search(line):
            avail_matches.append((lineno, m.group("fs"), m.group("ckpt"), m.group("avail")))
        if prefetch_decision is None:
            if _PREFETCH_START_RE.search(line):
                prefetch_decision = (lineno, "prefetch")
            elif _PREFETCH_SKIP_RE.search(line):
                prefetch_decision = (lineno, "skipped")
        if m := _PREFETCH_DONE_RE.search(line):
            prefetch_done = (lineno, float(m.group("secs")))
        if m := _LOAD_TIME_RE.search(line):
            load_times.append((lineno, float(m.group("secs"))))

    return {
        "log_path": str(log_path),
        "avail_matches": avail_matches,
        "prefetch_decision": prefetch_decision,
        "prefetch_done": prefetch_done,
        "load_times": load_times,
    }


def run_mode(
    mode: str,
    *,
    model: Path,
    output_dir: Path,
    tp: int,
    enable_ep: bool,
    gpu_memory_utilization: float,
    max_model_len: int,
    enforce_eager: bool,
    timeout_s: int,
) -> dict[str, object]:
    env = os.environ.copy()
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if model.exists():
        env.setdefault("HF_HUB_OFFLINE", "1")

    # 1. Evict checkpoint pages and refuse to boot unless mincore residency is strictly zero.
    cold_log = output_dir / f"{mode}_cold_check.log"
    rc = _run_and_tee(
        [
            sys.executable,
            str(SCRIPT_DIR / "cold_cache.py"),
            "--model-dir",
            str(model),
            "--evict",
            "--check",
            "--require-cold",
        ],
        env=env,
        log_path=cold_log,
        timeout_s=120,
    )
    if rc != 0:
        raise RuntimeError(f"cold_cache.py failed with exit code {rc}")
    m = _MINCORE_RE.search(cold_log.read_text())
    if m is None:
        raise RuntimeError(f"Could not parse mincore residency from {cold_log}")
    resident_pages = int(m.group("resident"))
    if resident_pages != 0:
        raise RuntimeError(
            f"Refusing to boot ({mode}): expected 0 resident checkpoint pages, found {resident_pages}/{m.group('total')}"
        )

    # 2. Record cgroup & MemAvailable probe before starting vLLM.
    probe_log = output_dir / f"{mode}_probe.log"
    rc = _run_and_tee(
        [sys.executable, str(SCRIPT_DIR / "cgroup_probe.py"), "--model-dir", str(model)],
        env=env,
        log_path=probe_log,
        timeout_s=60,
    )
    if rc != 0:
        raise RuntimeError(f"cgroup_probe.py failed with exit code {rc}")

    # 3. Run vLLM engine boot.
    run_env = env.copy()
    if mode == "unpatched":
        prev_pp = run_env.get("PYTHONPATH", "")
        run_env["PYTHONPATH"] = f"{UNPATCHED_HOOK_DIR}:{prev_pp}" if prev_pp else str(UNPATCHED_HOOK_DIR)

    boot_log = output_dir / f"{mode}_vllm.log"
    code = _boot_script(
        str(model),
        tp=tp,
        enable_ep=enable_ep,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
    )
    rc = _run_and_tee([sys.executable, "-u", "-c", code], env=run_env, log_path=boot_log, timeout_s=timeout_s)
    if rc != 0:
        raise RuntimeError(f"vLLM boot ({mode}) failed with exit code {rc}; see {boot_log}")

    return _parse_log(boot_log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local model checkpoint snapshot directory")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ["REPRO_OUTPUT_DIR"]) if "REPRO_OUTPUT_DIR" in os.environ else None,
        help="Directory for logs (or set REPRO_OUTPUT_DIR)",
    )
    parser.add_argument("--mode", choices=["unpatched", "patched", "both"], default="both")
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--enable-expert-parallel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    if args.output_dir is None:
        parser.error("Provide --output-dir or set REPRO_OUTPUT_DIR")

    modes = ["unpatched", "patched"] if args.mode == "both" else [args.mode]
    summaries: list[tuple[str, dict[str, object]]] = []
    for mode in modes:
        print(f"\n=== Running mode={mode} ===", flush=True)
        summaries.append(
            (
                mode,
                run_mode(
                    mode,
                    model=args.model,
                    output_dir=args.output_dir,
                    tp=args.tp,
                    enable_ep=args.enable_expert_parallel,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                    enforce_eager=args.enforce_eager,
                    timeout_s=args.timeout,
                ),
            )
        )

    print("\n=== Summary ===")
    for mode, info in summaries:
        avail = info["avail_matches"][0] if info["avail_matches"] else None
        decision = info["prefetch_decision"]
        loads = info["load_times"]
        max_load = max(loads, key=lambda x: x[1]) if loads else None
        print(
            f"mode={mode} | avail={avail} | decision={decision} | "
            f"prefetch_done={info['prefetch_done']} | max_load={max_load} | all_loads={loads}"
        )


if __name__ == "__main__":
    main()
