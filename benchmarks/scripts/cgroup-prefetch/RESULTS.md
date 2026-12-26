# Cgroup Free-Memory Patch Reproducer Results

> **Safety warning:** Large local-disk writes combined with cancelling a Slurm step mid-write can leave writers blocked in uninterruptible `fsync` I/O and cause Slurm to drain the node. Prefer the read-based fill (`cold_cache.py --fill-from ...`, which populates clean page cache with zero disk writes). If you must fall back to `--fill-dir`, keep writes bounded (`<= 256 GiB`, ~1 GiB per file), never cancel the fill step mid-write, and clean up any kept files afterward.

## Environment and Workload

- Hardware: single exclusive 8x H100 Slurm node running inside a cgroup v2 container (~2,015 GiB host RAM, container root `memory.max` = 1,893.00 GiB, job cgroup `memory.max` = 1,855.14 GiB).
- Storage: NFS-mounted Hugging Face cache. Client-side checkpoint residency was evicted and verified before every run, while NFS server-side caching was uncontrolled.
- Model: `zai-org/GLM-4.5-Air` (47 safetensors files, 205.77 GiB total).
- vLLM config: `tensor_parallel_size=8`, `enable_expert_parallel=True`, `gpu_memory_utilization=0.85`, `max_model_len=8192`, `enforce_eager=True`.
- Cold-start verification: before each run, `cold_cache.py --evict --check --require-cold` evicted all 47 safetensors files via `posix_fadvise(POSIX_FADV_DONTNEED)` and verified `0/53940452` pages (`0.00 MiB`, `0.0000%`) resident via `mincore`. `run_repro.py` refuses to boot unless resident pages equal zero.

## Reproducing Root Cgroup Page-Cache Pressure

vLLM skips auto-prefetch when the checkpoint (`205.77 GiB`) exceeds 90% of its available-memory estimate (`205.77 / 0.90 = 228.63 GiB`). The recorded runs below followed this sanitized historical sequence on one exclusive 8x H100 node (for reruns, use the safe read-based `--fill-from` workflow in `## Reproducing` instead of large disk writes):

1. **Initial state**: container root cgroup held `777.97 GiB` (`inactive_file = 740.51 GiB`), so unpatched vLLM estimated `1,115.03 GiB` available (`unpatched_fits_90pct = True`).
2. **Fill step 1 (historical, not recommended)**: an earlier version of `cold_cache.py` wrote `980 GiB` into 8 large files on local scratch (`--fill-dir "$SCRATCH/fill-1" --fill-gib 980`). That step timed out during `fsync` after caching ~725 GiB and caused Slurm to drain the node on kill; `cold_cache.py` now caps `--fill-dir` at `256 GiB`, splits writes into ~1 GiB files, and self-cleans on exit.
3. **Fill step 2**: read `400 GiB` of unrelated files into page cache (`cold_cache.py --fill-from "$UNRELATED_DIR" "$SCRATCH/fill-1" --fill-gib 400`), raising container root usage to `1,584.73 GiB` (`inactive_file = 1,528.97 GiB`, unpatched estimate `308.27 GiB`, `unpatched_fits_90pct = True`).
4. **Fill step 3**: wrote `200 GiB` of temporary filler files (`cold_cache.py --fill-dir "$SCRATCH/fill-2" --fill-gib 200 --keep-fill`), raising container root usage to `1,742.79 GiB` (`inactive_file = 1,681.32 GiB`, unpatched estimate `150.21 GiB`).
5. **Pre-boot gate (unpatched)**: ran `cgroup_probe.py --model-dir "$MODEL_DIR"` and confirmed `unpatched_fits_90pct = False` (`150.20 GiB`) and `patched_fits_90pct = True` (`1,823.64 GiB`).
6. **Unpatched cold start**: ran `run_repro.py --mode unpatched` (`mincore` 0 pages); vLLM logged `134.72 GiB`, skipped auto-prefetch, and loaded weights in `157.23 s`.
7. **Additional patched cold starts (repeatability)**: ran `run_repro.py --mode patched` twice after background reclaim had reduced container root usage to `1,640.83 GiB` (`unpatched = 252.17 GiB`) and `1,614.45 GiB` (`unpatched = 278.55 GiB`). Because those two runs started above `228.63 GiB`, they measure repeatable patched timing (`39.56 s`, `40.14 s`) rather than matched bug-triggering pressure.
8. **Fill step 4 + matched patched cold start**: wrote `180 GiB` of temporary filler files (`cold_cache.py --fill-dir "$SCRATCH/fill-3" --fill-gib 180 --keep-fill`), raising container root usage back to `1,676.87 GiB` (`inactive_file = 1,586.09 GiB`, unpatched estimate `216.13 GiB`), confirmed `unpatched_fits_90pct = False`, and ran `run_repro.py --mode patched` (`mincore` 0 pages); vLLM logged `1,804.88 GiB`, prefetched in `38.43 s`, and loaded weights in `40.11 s`.
9. **Cleanup**: removed temporary filler files (`cold_cache.py --cleanup-fill-dir ...`).

## Results (Same 8x H100 Node, Cold Starts)

| Run | Node | Pre-boot `MemAvailable` | Pre-boot root `current` / `inactive_file` | Pre-boot unpatched vs patched estimate | vLLM logged `Available RAM` | Prefetch decision | Weight-load time |
|---|---|---:|---:|---:|---:|---|---:|
| Unpatched | node-1 | 1,959.22 GiB | 1,742.80 / 1,681.32 GiB | 150.20 vs 1,823.64 GiB | 134.72 GiB | Skipped (`exceeds 90% of available RAM`) | 157.23 s |
| Patched (matched `< 228 GiB` root pressure) | node-1 | 1,959.19 GiB | 1,676.87 / 1,586.09 GiB | 216.13 vs 1,819.77 GiB | 1,804.88 GiB | Prefetched (finished in 38.43 s max across ranks) | 40.11 s |
| Patched (additional cold run 1, above skip threshold) | node-1 | 1,959.17 GiB | 1,640.83 / 1,555.58 GiB | 252.17 vs 1,823.35 GiB | 1,807.94 GiB | Prefetched (finished in 38.68 s max across ranks) | 39.56 s |
| Patched (additional cold run 2, above skip threshold) | node-1 | 1,959.40 GiB | 1,614.45 / 1,529.43 GiB | 278.55 vs 1,823.36 GiB | 1,807.36 GiB | Prefetched (finished in 38.70 s max across ranks) | 40.14 s |

Cold weight loading sped up from **157.23 s** (unpatched, auto-prefetch skipped) to **40.11 s** under matched bug-triggering pressure (**39.56 - 40.14 s** across all three patched cold runs), a **3.92x** matched speedup on the same node under zero client-side checkpoint residency.

Note: the pre-boot patched estimates above were recorded before the ancestor-headroom refinement in `read_cgroup_v2_snapshot()`; on the matched run, container-root headroom (`1,893.00 - (1,676.87 - 1,586.09) = 1,802.22 GiB`) is `17.55 GiB` below job headroom (`1,819.77 GiB`), still ~8x above the `228.63 GiB` threshold, so the prefetch decision and weight-loading path are unchanged.

## Reproducing

Run on an exclusive 8-GPU Slurm node inside a cgroup v2 container. Use the read-based `--fill-from` method (reading existing unrelated large files such as other checkpoints or datasets) to populate clean `inactive_file` cache without writing to local disk until `unpatched_fits_90pct` is `False`, verify the gate before each mode, and run unpatched and patched cold starts:

```bash
# 1. Preferred: populate clean inactive_file cache by reading existing unrelated files (no disk writes).
#    Point UNRELATED_CACHE_DIRS at existing large files other than MODEL_DIR.
uv run --no-sync python benchmarks/scripts/cgroup-prefetch/cold_cache.py \
  --fill-from "$UNRELATED_CACHE_DIRS" \
  --fill-gib 400

# 2. Assert that the triggering condition holds (unpatched_fits_90pct == False, patched_fits_90pct == True).
uv run --no-sync python -c '
import json, subprocess, sys
out = subprocess.check_output(
    [sys.executable, "benchmarks/scripts/cgroup-prefetch/cgroup_probe.py", "--model-dir", sys.argv[1], "--json"],
    text=True,
)
data = json.loads(out)
assert data["unpatched_fits_90pct"] is False, data["unpatched"]
assert data["patched_fits_90pct"] is True, data["patched"]
' "$MODEL_DIR"

# 3. Run unpatched cold start (evicts checkpoint and refuses to boot unless mincore residency == 0).
uv run --no-sync python benchmarks/scripts/cgroup-prefetch/run_repro.py \
  --model "$MODEL_DIR" \
  --output-dir "$REPRO_OUTPUT_DIR" \
  --mode unpatched \
  --tp 8 \
  --enable-expert-parallel \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --enforce-eager

# 4. Re-verify unpatched_fits_90pct == False (re-run --fill-from if reclaim dropped cache below threshold),
#    then run the matched patched cold start.
uv run --no-sync python benchmarks/scripts/cgroup-prefetch/run_repro.py \
  --model "$MODEL_DIR" \
  --output-dir "$REPRO_OUTPUT_DIR" \
  --mode patched \
  --tp 8 \
  --enable-expert-parallel \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --enforce-eager
```

If no large readable files exist for `--fill-from`, you can fall back to bounded local writes (`--fill-dir "$SCRATCH_FILL_DIR" --fill-gib 200 --keep-fill`), which writes ~1 GiB files capped at 256 GiB per run; never cancel the fill step mid-write, and clean up afterward with `cold_cache.py --cleanup-fill-dir "$SCRATCH_FILL_DIR"`. Without `--keep-fill`, `cold_cache.py` removes its temporary files automatically on exit (including on `SIGTERM` and `KeyboardInterrupt`).
