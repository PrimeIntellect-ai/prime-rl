# FP8 fused_gather over copy_engine: measurements

All runs used one node of 8 H100 GPUs (SM90, NVLink) with EP8, from a scratch copy of commit 993e0f1b0 (the final code) unless noted. Speed is given as baseline/arm, so a value below 1 means the arm is slower than the baseline. The FP8 arm is `compute = {type = "deepgemm_fp8", backend = "fused_gather", fp8_all_gather = true}` with `dispatch.type = "copy_engine"`.

## Layer bench

`bench_copy_engine.py` through `sweep.sh` with `--fsdp`. Each point is one compiled MoE layer with Qwen3-30B-A3B shapes (hidden 2048, expert width 768, 128 experts, top-8), timed forward plus backward, with a shared expert of width 2048 where noted. Unlike the layer bench in `results.md`, every arm runs under FSDP as the trainer applies it (fp32 master weights, bf16 compute), which the FP8 arm needs for its FP8 weight all-gather, so the times include the all-gathers and reduce-scatters. Every arm runs 5 interleaved rounds of 20 iterations in one process; a step's time is the max over ranks, and the table gives the median step. "default" is main's default path, "bf16" is `backend = "fused_gather"` over `copy_engine`, and "FP8" is the FP8 arm. The last column is the step's peak memory above its starting allocation (not an absolute peak), FP8 minus bf16, max over ranks. End to end the absolute peak of the FP8 arm is 0.215 GiB below bf16's (45.038 against 45.253 GiB with spread routing, 44.595 against 44.810 GiB with one-rank routing).

| shared | tokens/GPU | AC | default ms | bf16 ms | FP8 ms | default / FP8 | bf16 / FP8 | peak above start, FP8 - bf16 MiB |
|---|---|---|---|---|---|---|---|---|
| none | 8192 | none | 9.492 | 7.239 | 8.089 | 1.173 | 0.895 | +152 |
| none | 8192 | full | 12.927 | 8.343 | 9.504 | 1.360 | 0.878 | +152 |
| none | 16384 | none | 19.436 | 11.737 | 11.301 | 1.720 | 1.039 | +378 |
| none | 16384 | full | 26.962 | 13.230 | 12.830 | 2.101 | 1.031 | +390 |
| 2048 | 8192 | none | 10.773 | 7.971 | 9.001 | 1.197 | 0.886 | +156 |
| 2048 | 8192 | full | 14.436 | 9.526 | 10.666 | 1.353 | 0.893 | +155 |
| 2048 | 16384 | none | 21.551 | 12.844 | 12.343 | 1.746 | 1.041 | +392 |
| 2048 | 16384 | full | 29.454 | 14.989 | 14.479 | 2.034 | 1.035 | +392 |

At 8192 tokens per GPU the FP8 layer has 10 to 12% lower throughput than bf16 (each step takes 12 to 14% longer); at 16384 it is 3 to 4% faster. Each arm compiled once, during its warm-up: the logs show three recompiles per rank, the later arms compiling the same `forward` again, and none during the timed rounds. In 1.6% of the clock samples a GPU was held back by its software power cap. The peak column is measured above the step's starting allocation, so it rose by 72 MiB at commit 763829887, which removed a cache of transposed FP8 blocks: the cache held one layer's transposed weights (48 MiB gate_up, 24 MiB down per rank) from each backward until the next forward's all-gather, across the step's start, without being live at the step's peak.

### Where the 8192-token loss goes

`--profile-arm` traces of the bf16 and FP8 arms at 8192 tokens per GPU (no shared expert, no AC), 5 steps each, summarized by `trace_summary.py` (`trace_summary_output.txt`, all 8 ranks). The FP8 layer's compute kernels (everything but NCCL) sum to 4.11 to 4.19 ms per step against 4.28 to 4.39 ms for bf16, so the FP8 GEMMs save more than the FP8 cast and SwiGLU kernels cost, and the longer FP8 step is not kernel time. The profiler lengthens the host side of both arms: the GPU is idle for 3.2 to 4.3 ms (bf16) and 3.7 to 5.5 ms (FP8) of each traced step, and the FP8 step's CPU-side annotation is 10.9 to 12.0 ms against 9.4 to 9.7 ms. The FP8 arm's NCCL kernels also run longer (1.0 to 3.3 ms against 0.1 to 1.4 ms) although its all-gathers move half the bytes, so they include waiting for other ranks.

## End-to-end SFT

The setup of `results.md`: Qwen3-30B-A3B-Instruct-2507 truncated to 24 layers, fake data, sequence length 8192, batch 16, compiled, full AC, constant LR 1e-6, 20 steps (`e2e/qwen3_30b_a3b.toml`, `e2e/run_e2e.sh`), run from a scratch copy of the named commit. Step time and MFU are medians over steps 3 to 20, the loss gap is taken against the first bf16 copy_engine run of the same table, step by step, and the arms ran interleaved, twice each.

### Spread routing (headline)

`SPREAD_ROUTING=1` and `--data.length fixed`, as in `results.md`. The default arm runs main (d18940c2e) with this branch's `e2e/` directory.

| arm | commit | step s (run 1, run 2) | MFU % | peak GiB | max loss gap | mean loss gap |
|---|---|---|---|---|---|---|
| default | d18940c2e + spread routing | 1.091, 1.091 | 29.95, 29.95 | 44.55 | 0.015, 0.008 | 0.005, 0.003 |
| bf16 copy_engine | 993e0f1b0 + spread routing | 0.876, 0.879 | 37.30, 37.19 | 45.25 | 0, 0.012 | 0, 0.003 |
| FP8 copy_engine | 993e0f1b0 + spread routing | 0.881, 0.889 | 37.10, 36.76 | 45.04 | 0.111, 0.111 | 0.028, 0.031 |

Run by run, from the unrounded medians, bf16 copy_engine / FP8 is 0.995 and 0.988, and default / FP8 is 1.239 and 1.227. The FP8 arm's largest loss gap is at step 1, before any update, where it is the FP8 quantization of the forward. No run recompiled.

### FP8 rounding ties

SFT starts from a bf16 checkpoint, so the fp32 master weights are BF16-exact. `fp8_ties.py` counts, in Qwen3-30B-A3B-Instruct-2507's expert weights (layers 0, 12 and 47, `fp8_ties_output.txt`), the elements whose scaled value sits exactly on an FP8 rounding midpoint: 0.22 to 0.32% of them, in 17 to 21% of the 128 x 128 blocks. Casting the fp32 master directly, an update of 1e-9 flips 0.15 to 0.19% of the FP8 codes and moves the quantized weight 1485 to 1739x lr along the update. The shipped cast rounds the master to BF16 first and flips at most 0.0001% of the codes there.

With the shipped one-rank `force_balanced_routing` and variable-length samples (the `run_e2e.sh` defaults), 20 steps at LR 1e-6. `FP32_CAST=1` applies `e2e/fp32_cast.diff`, the cast from the fp32 master:

| arm | step s (run 1, run 2) | max loss gap | mean loss gap |
|---|---|---|---|
| bf16 copy_engine | 0.796, 0.793 | 0, 0.006 | 0, 0.002 |
| FP8 copy_engine | 0.809, 0.805 | 0.100, 0.104 | 0.039, 0.038 |
| FP8 copy_engine, `FP32_CAST=1` | 0.807, 0.801 | 2.799, 2.801 | 1.795, 1.794 |

Both FP8 arms are 0.079 from bf16 at step 1, before any update. From step 2 the fp32 cast runs about 2 below bf16, while the shipped cast stays within 0.104 (largest at step 13).

## Reproduce

- Layer bench: `BENCH_ARGS="--fsdp --arms default torch+fused_gather copy_engine+fused_gather copy_engine+fp8_fused_gather" bash benchmarks/scripts/copy_engine/sweep.sh <out dir> none full`.
- Traces: `torchrun --nproc-per-node=8 benchmarks/scripts/copy_engine/bench_copy_engine.py --fsdp --tokens-per-rank 8192 --ac none --profile-arm <copy_engine+fused_gather | copy_engine+fp8_fused_gather> --profile-dir <dir>`, then `python benchmarks/scripts/copy_engine/trace_summary.py <dir>/*.json`.
- Ties: `python benchmarks/scripts/copy_engine/fp8_ties.py <checkpoint dir> --layers 0 12 47`.
- End-to-end, on a scratch copy of the checkout: `[SPREAD_ROUTING=1] [FP32_CAST=1] bash benchmarks/scripts/copy_engine/e2e/run_e2e.sh <copy_engine | copy_engine_fp8> <run name> <out dir> [--data.length fixed]`, adding `--no-monitors.prime` where no Prime account is configured.
