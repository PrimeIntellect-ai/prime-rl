"""Trace one NVFP4 gate_up weight quantization on a single GPU."""

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from prime_rl.trainer.models.layers import nvfp4_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    print(f"Tracing {nvfp4_weights.__file__} on {torch.cuda.get_device_name()}")
    torch.manual_seed(0)
    weight = torch.randn(32, 4096, 7168, device="cuda", dtype=torch.bfloat16)
    for _ in range(10):
        nvfp4_weights.quantize_weights(weight)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("quantize_weights"):
            nvfp4_weights.quantize_weights(weight)
        torch.cuda.synchronize()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(args.output_dir / "trace_0.json.gz"))


if __name__ == "__main__":
    main()
