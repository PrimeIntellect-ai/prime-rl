"""Record NVFP4 weight casts on rank zero when this directory is on the RL trainer's PYTHONPATH."""

import os
import sys

if os.getenv("RANK") == "0" and "prime_rl.trainer.rl.train" in sys.orig_argv:
    import json
    from collections import Counter
    from time import perf_counter

    import torch

    import prime_rl._compat  # noqa: F401
    from prime_rl.monitors.file.monitor import FileMonitor
    from prime_rl.trainer.models.layers import nvfp4_experts, nvfp4_weights
    from prime_rl.trainer.models.layers.quantized_weights import QuantizedMaster

    quantize = nvfp4_weights.quantize_weights
    cast_once = QuantizedMaster.cast_once
    log_metrics = FileMonitor.log_metrics
    pending = []
    casts = Counter()

    def caller():
        frame = sys._getframe(2)
        if frame.f_code.co_name == "cast":
            return "cast"
        if frame.f_code.co_name != "_weight_operands":
            return frame.f_code.co_name
        if frame.f_back.f_code.co_name == "_saved":
            return "backward"
        while frame:
            if frame.f_code.co_name == "recompute_fn":
                return "recompute"
            frame = frame.f_back
        return "forward"

    def timed_quantize(weight):
        source = caller()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        before = perf_counter()
        result = quantize(weight)
        host_ms = (perf_counter() - before) * 1000
        end.record()
        pending.append((source, host_ms, start, end))
        return result

    def counted_cast(self, tag, make):
        def on_miss():
            casts["misses"] += 1
            return make()

        casts["requests"] += 1
        return cast_once(self, tag, on_miss)

    async def record_step(self, metrics, step):
        await log_metrics(self, metrics, step)
        if "time/warmup" in metrics:
            pending.clear()
            casts.clear()
        if "time/step" in metrics:
            torch.cuda.synchronize()
            row = {
                "step": step,
                "step_s": metrics["time/step"],
                "hits": casts["requests"] - casts["misses"],
                "misses": casts["misses"],
                "calls": [
                    {"caller": source, "host_ms": host_ms, "gpu_ms": start.elapsed_time(end)}
                    for source, host_ms, start, end in pending
                ],
            }
            with (self.output_dir / "casts.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")
            pending.clear()
            casts.clear()

    nvfp4_weights.quantize_weights = nvfp4_experts.quantize_weights = timed_quantize
    QuantizedMaster.cast_once = counted_cast
    FileMonitor.log_metrics = record_step
