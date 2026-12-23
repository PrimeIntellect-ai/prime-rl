"""Sum rank-zero NVFP4 quantization times by caller for one trainer step."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(run: Path, step: int) -> None:
    with (run / "casts.jsonl").open() as file:
        (row,) = (record for record in map(json.loads, file) if record["step"] == step)
    print(f"{run.name} step {step}: {row['step_s']:.3f} s, {row['hits']} hits, {row['misses']} misses")
    by_caller = defaultdict(list)
    for call in row["calls"]:
        by_caller[call["caller"]].append(call)
    for caller in ("cast", "forward", "recompute", "backward"):
        by_caller.setdefault(caller, [])
    for caller, calls in by_caller.items():
        host = sum(call["host_ms"] for call in calls)
        gpu = sum(call["gpu_ms"] for call in calls)
        print(f"  {caller}: {len(calls)} calls, {host:.3f} ms host, {gpu:.3f} ms GPU")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--step", type=int, default=4)
    args = parser.parse_args()
    for run in args.runs:
        summarize(run, args.step)


if __name__ == "__main__":
    main()
