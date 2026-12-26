# Cgroup Free-Memory Patch Reproducer Results

## Environment and Workload

- Hardware: single exclusive 8x H100 Slurm node running inside a cgroup v2 container (~2,015 GiB host RAM, container root `memory.max` = 1,893.00 GiB, job cgroup `memory.max` = 1,855.14 GiB).
- Storage: NFS-mounted Hugging Face cache.
- Model: `zai-org/GLM-4.5-Air` (47 safetensors files, 205.77 GiB total).
- vLLM config: `tensor_parallel_size=8`, `enable_expert_parallel=True`, `gpu_memory_utilization=0.85`, `max_model_len=8192`, `enforce_eager=True`.
- Cold-start verification: before each run, `cold_cache.py --evict --check` evicted all 47 safetensors files via `posix_fadvise(POSIX_FADV_DONTNEED)` and verified `0/53940452` pages (`0.00 MiB`, `0.0000%`) resident via `mincore`.

## Reproducing Root Cgroup Page-Cache Pressure

Before the reproducer started, the node's container root cgroup held `777.97 GiB` (`inactive_file = 740.51 GiB`). To push unpatched vLLM's estimate (`memory.max - memory.current`) below the 90% auto-prefetch threshold (`205.77 / 0.90 = 228.63 GiB`), separate Slurm steps wrote temporary files to local scratch (`cold_cache.py --fill-dir ... --fill-gib ...`) and exited, leaving clean `inactive_file` cache charged to the job and container root cgroups. Temporary files were deleted when the run completed.

## Results (Same 8x H100 Node, Cold Starts)

| Run | Node | Pre-boot `MemAvailable` | Pre-boot root `current` / `inactive_file` | Pre-boot unpatched vs patched estimate | vLLM logged `Available RAM` | Prefetch decision | Weight-load time |
|---|---|---:|---:|---:|---:|---|---:|
| Unpatched | node-1 | 1,959.22 GiB | 1,742.80 / 1,681.32 GiB | 150.20 vs 1,823.64 GiB | 134.72 GiB | Skipped (`exceeds 90% of available RAM`) | 157.23 s |
| Patched (matched `< 228 GiB` root pressure) | node-1 | 1,959.19 GiB | 1,676.87 / 1,586.09 GiB | 216.13 vs 1,819.77 GiB | 1,804.88 GiB | Prefetched (finished in 38.43 s max across ranks) | 40.11 s |
| Patched (additional cold run 1) | node-1 | 1,959.17 GiB | 1,640.83 / 1,555.58 GiB | 252.17 vs 1,823.35 GiB | 1,807.94 GiB | Prefetched (finished in 38.68 s max across ranks) | 39.56 s |
| Patched (additional cold run 2) | node-1 | 1,959.40 GiB | 1,614.45 / 1,529.43 GiB | 278.55 vs 1,823.36 GiB | 1,807.36 GiB | Prefetched (finished in 38.70 s max across ranks) | 40.14 s |

Cold weight loading sped up from **157.23 s** (unpatched, auto-prefetch skipped) to **39.56 - 40.14 s** (patched, auto-prefetch enabled), a **3.92x - 3.97x** speedup on the same node under identical cold-cache conditions.

## Reproducing

```bash
uv run --no-sync python benchmarks/scripts/cgroup-prefetch/cgroup_probe.py --model-dir "$MODEL_DIR"
uv run --no-sync python benchmarks/scripts/cgroup-prefetch/run_repro.py \
  --model "$MODEL_DIR" \
  --output-dir "$REPRO_OUTPUT_DIR" \
  --mode both \
  --tp 8 \
  --enable-expert-parallel \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --enforce-eager
```
