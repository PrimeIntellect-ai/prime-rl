"""Summarize run_arm.sh runs and compare each run's per-step loss and grad norm bitwise against the first run."""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

INIT_COMPLETE = re.compile(r"Init COMPLETE")


def metrics(run_dir: Path) -> list[dict]:
    steps: dict[int, dict] = {}
    for line in (run_dir / "run/monitors/file/metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("producer") == "trainer" and row["step"] is not None:
            steps.setdefault(row["step"], {}).update(row)
    return [steps[step] for step in sorted(steps)]


def communicators_per_process(run_dir: Path) -> Counter:
    return Counter(
        sum(1 for line in log.read_text(errors="replace").splitlines() if INIT_COMPLETE.search(line))
        for log in (run_dir / "nccl").glob("node_*.log")
    )


def summarize(run_dir: Path, warmup: int) -> dict:
    rows = metrics(run_dir)
    steady = [row for row in rows if row["step"] > warmup]
    times = [row["time/step"] for row in steady]
    last = rows[-1]
    return {
        "run": run_dir.name,
        "steps": len(rows),
        "steady": len(steady),
        "mean_s": statistics.mean(times),
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "tok_s_gpu": statistics.median(row["perf/throughput_per_gpu"] for row in steady),
        "peak_alloc_gib": max(row["perf/peak_allocated_memory"] for row in rows),
        "peak_reserved_gib": max(row["perf/peak_memory"] for row in rows),
        "outside_gib": last["perf/non_torch_memory"],
        "communicators": dict(sorted(communicators_per_process(run_dir).items())),
        "losses": [row["loss/mean"] for row in rows],
        "grad_norms": [row["optim/grad_norm"] for row in rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories; the first is the reference for parity")
    parser.add_argument("--warmup", type=int, default=5, help="steps excluded from the timing statistics")
    args = parser.parse_args()
    summaries = [summarize(run, args.warmup) for run in args.runs]
    reference = summaries[0]
    header = (
        f"{'run':<28} {'steps':>5} {'mean s':>8} {'median s':>9} {'min s':>7} {'max s':>7} {'tok/s/GPU':>10} "
        f"{'peak alloc':>10} {'peak rsv':>9} {'outside':>8}  {'parity':<7} communicators (count: processes)"
    )
    print(
        f"timing over steps > {args.warmup}; memory in GiB, max over ranks; outside = perf/non_torch_memory at the last step"
    )
    print(header)
    for summary in summaries:
        parity = summary["losses"] == reference["losses"] and summary["grad_norms"] == reference["grad_norms"]
        print(
            f"{summary['run']:<28} {summary['steady']:>5} {summary['mean_s']:>8.3f} {summary['median_s']:>9.3f} "
            f"{summary['min_s']:>7.3f} {summary['max_s']:>7.3f} {summary['tok_s_gpu']:>10.0f} "
            f"{summary['peak_alloc_gib']:>10.2f} {summary['peak_reserved_gib']:>9.2f} {summary['outside_gib']:>8.2f}  "
            f"{str(parity):<7} {summary['communicators']}"
        )
    print(f"\nagainst {reference['run']}: steps whose loss or grad norm differ, and the largest relative differences")
    for summary in summaries[1:]:
        pairs = list(zip(reference["losses"], summary["losses"], reference["grad_norms"], summary["grad_norms"]))
        differing = sum(1 for a, b, c, d in pairs if a != b or c != d)
        loss_rel = max(abs(b - a) / abs(a) for a, b, _, _ in pairs)
        grad_rel = max(abs(d - c) / abs(c) for _, _, c, d in pairs)
        print(f"{summary['run']:<28} {differing:>2}/{len(pairs)} steps, loss {loss_rel:.2e}, grad norm {grad_rel:.2e}")


if __name__ == "__main__":
    main()
