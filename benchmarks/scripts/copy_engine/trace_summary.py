"""Summarize `bench_copy_engine.py --profile-arm` traces: per traced step, the GPU kernel time summed by kind, the time
the GPU had any work, and the GPU's idle time inside the step.

A device event (kernel, memcpy, memset) belongs to the step whose CPU-side ``step`` annotation contains the CUDA call
that launched it, on any thread. The step's GPU window runs from its first device event's start to its last one's end;
"busy" is the union of its device events on all streams, and "idle" is the window minus busy. "host step" is the CPU
annotation's duration, which the profiler itself lengthens. Each value is the median over the traced steps.

Usage: python trace_summary.py <trace.json> [<trace.json> ...]
"""

import argparse
import json
import statistics


def _union(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def summarize(path: str) -> dict[str, float]:
    events = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted(
        (e for e in events if e.get("cat") == "user_annotation" and e["name"] == "step"), key=lambda e: e["ts"]
    )
    launch_ts = {e["args"]["correlation"]: e["ts"] for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")}
    device = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    rows = []
    for step in steps:
        start, stop = step["ts"], step["ts"] + step["dur"]
        inside = [e for e in device if start <= launch_ts.get(e["args"].get("correlation"), -1) < stop]
        kernels = [e for e in inside if e["cat"] == "kernel"]
        nccl = sum(e["dur"] for e in kernels if "nccl" in e["name"].lower())
        window = max(e["ts"] + e["dur"] for e in inside) - min(e["ts"] for e in inside)
        busy = _union([(e["ts"], e["ts"] + e["dur"]) for e in inside])
        rows.append(
            {
                "kernels": len(kernels),
                "compute kernels ms": (sum(e["dur"] for e in kernels) - nccl) / 1e3,
                "nccl kernels ms": nccl / 1e3,
                "memcpy and memset ms": sum(e["dur"] for e in inside if e["cat"] != "kernel") / 1e3,
                "gpu window ms": window / 1e3,
                "busy ms": busy / 1e3,
                "idle ms": (window - busy) / 1e3,
                "host step ms": step["dur"] / 1e3,
            }
        )
    return {key: statistics.median(row[key] for row in rows) for key in rows[0]} | {"steps": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("traces", nargs="+")
    for path in parser.parse_args().traces:
        print(path)
        for key, value in summarize(path).items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
