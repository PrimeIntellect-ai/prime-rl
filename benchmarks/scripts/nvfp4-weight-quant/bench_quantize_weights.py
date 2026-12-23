"""Measure NVFP4 expert weight quantization on a single GPU."""

import argparse
import json
import socket
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from prime_rl.trainer.models.layers.nvfp4_weights import quantize_weights

B200_PEAK_GB_S = 8000
SHAPES = {"gate_up": (4096, 7168), "down": (7168, 2048)}


def benchmark(experts: int, n: int, k: int, warmup: int, repeats: int) -> dict:
    weight = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        quantize_weights(weight)
    torch.cuda.synchronize()

    gpu_ms, host_ms = [], []
    for _ in range(repeats):
        start.record()
        before = perf_counter()
        quantize_weights(weight)
        host_ms.append((perf_counter() - before) * 1000)
        end.record()
        end.synchronize()
        gpu_ms.append(start.elapsed_time(end))

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        outputs = quantize_weights(weight)
        torch.cuda.synchronize()
    kernels = sum(event.activity_type == "kernel" for event in prof.events())
    if not kernels:
        raise RuntimeError("torch.profiler recorded no CUDA kernels")

    moved = 2 * weight.nbytes + sum(output.nbytes for output in outputs)
    gb_s = moved / (median(gpu_ms) * 1e6)
    return {
        "shape": list(weight.shape),
        "gpu_ms": median(gpu_ms),
        "host_ms": median(host_ms),
        "kernels": kernels,
        "bytes": moved,
        "floor_ms": moved / (B200_PEAK_GB_S * 1e6),
        "gb_s": gb_s,
        "peak_percent": 100 * gb_s / B200_PEAK_GB_S,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if min(args.experts, args.warmup, args.repeats) < 1:
        parser.error("experts, warmup and repeats must be positive")

    torch.manual_seed(0)
    results = {name: benchmark(args.experts, n, k, args.warmup, args.repeats) for name, (n, k) in SHAPES.items()}
    report = {
        "node": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(),
        "peak_gb_s": B200_PEAK_GB_S,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    print("| Weight | [E, N, K] | GPU ms | Host ms | Kernels | Bytes | Floor ms | GB/s | B200 peak |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        print(
            f"| {name} | {r['shape']} | {r['gpu_ms']:.3f} | {r['host_ms']:.3f} | {r['kernels']} | "
            f"{r['bytes']} | {r['floor_ms']:.3f} | {r['gb_s']:.0f} | {r['peak_percent']:.1f}% |"
        )


if __name__ == "__main__":
    main()
