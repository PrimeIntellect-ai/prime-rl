import argparse
import collections
import json
import os
import shutil
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["patched", "upstream"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    quack_home = args.output_dir / f"quack_home_{args.mode}"
    if quack_home.exists():
        shutil.rmtree(quack_home)
    quack_home.mkdir(parents=True, exist_ok=True)
    os.environ["QUACK_HOME"] = str(quack_home)
    os.environ.pop("QUACK_CACHE_DIR", None)

    import quack.autotuner
    import sonicmoe.functional
    import torch

    orig_make_bucketized_key = sonicmoe.functional._make_bucketized_key

    from sonicmoe import moe_general_routing_inputs
    from sonicmoe.enums import ActivationType

    import prime_rl.trainer.models.layers.sonic_moe  # noqa: F401

    if args.mode == "upstream":
        sonicmoe.functional._make_bucketized_key = orig_make_bucketized_key

    active_key_fn = sonicmoe.functional._make_bucketized_key
    is_patched = active_key_fn is not orig_make_bucketized_key
    assert is_patched == (args.mode == "patched"), f"Mode mismatch: mode={args.mode}, is_patched={is_patched}"

    current_sweeps: collections.Counter[str] = collections.Counter()
    current_bench_calls: collections.Counter[str] = collections.Counter()

    orig_prune_configs = quack.autotuner.Autotuner.prune_configs
    orig_check_disk_cache = quack.autotuner.Autotuner.check_disk_cache
    orig_bench = quack.autotuner.Autotuner._bench

    def wrapped_prune_configs(self, kwargs):
        self._ab_in_miss = True
        self._ab_sweep_counted = False
        return orig_prune_configs(self, kwargs)

    def wrapped_check_disk_cache(self, tuning_key, configs, bench_fn):
        def counted_bench_fn():
            self._ab_sweep_counted = True
            current_sweeps[self.fn.__name__] += 1
            return bench_fn()

        return orig_check_disk_cache(self, tuning_key, configs, counted_bench_fn)

    def wrapped_bench(self, *b_args, **b_kwargs):
        if getattr(self, "_ab_in_miss", False) and not getattr(self, "_ab_sweep_counted", False):
            self._ab_sweep_counted = True
            current_sweeps[self.fn.__name__] += 1
        current_bench_calls[self.fn.__name__] += 1
        return orig_bench(self, *b_args, **b_kwargs)

    quack.autotuner.Autotuner.prune_configs = wrapped_prune_configs
    quack.autotuner.Autotuner.check_disk_cache = wrapped_check_disk_cache
    quack.autotuner.Autotuner._bench = wrapped_bench

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    E, H, I = 8, 1024, 512
    gate_up = torch.randn(E, 2 * I, H, device=device, dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn(E, H, I, device=device, dtype=torch.bfloat16, requires_grad=True)

    token_counts = [2048, 2304, 2560, 3072, 5000, 6000]
    results = []

    print(f"=== mode={args.mode} (patched={is_patched}) QUACK_HOME={quack_home} ===", flush=True)
    for T in token_counts:
        gen = torch.Generator(device=device)
        gen.manual_seed(1000 + T)
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16, generator=gen, requires_grad=True)
        raw_experts = torch.randint(0, E, (T,), device=device, dtype=torch.int32, generator=gen)
        num_tokens_per_expert = torch.bincount(raw_experts, minlength=E).to(torch.int32)

        token_indices = torch.arange(T, dtype=torch.int32, device=device)
        offsets = num_tokens_per_expert.cumsum(0, dtype=torch.int32)
        expert_indices = torch.searchsorted(offsets, token_indices, right=True).clamp_max(E - 1).to(torch.int32)
        router_scores = torch.ones(T, dtype=torch.float32, device=device)
        grad_out = torch.ones(T, H, dtype=torch.bfloat16, device=device)

        gate_up.grad = None
        down.grad = None
        current_sweeps.clear()
        current_bench_calls.clear()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        output, _ = moe_general_routing_inputs(
            x=x,
            router_scores=router_scores,
            token_indices=token_indices,
            expert_indices=expert_indices,
            w1=gate_up.permute(1, 2, 0),
            b1=None,
            w2=down.permute(1, 2, 0),
            b2=None,
            E=E,
            stream_id=0,
            activation_type=ActivationType.SWIGLU,
            concat_layout=True,
        )
        output.backward(grad_out)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        row = {
            "mode": args.mode,
            "T": T,
            "wall_s": round(wall_s, 4),
            "sweeps": dict(sorted(current_sweeps.items())),
            "bench_calls": dict(sorted(current_bench_calls.items())),
            "counts": num_tokens_per_expert.tolist(),
        }
        results.append(row)
        print(
            f"T={T:4d}  wall={wall_s:8.3f}s  sweeps={row['sweeps']}  bench_calls={row['bench_calls']}",
            flush=True,
        )

    out_json = args.output_dir / f"autotune_ab_{args.mode}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
