# FP8 fused_gather over copy_engine: measurements

All runs used one node of 8 H100 GPUs (SM90, NVLink) with EP8. Speed is given as baseline/arm, so a value below 1 means the arm is slower than the baseline. The FP8 arm is `compute = {type = "deepgemm_fp8", backend = "fused_gather", fp8_all_gather = true}` with `dispatch.type = "copy_engine"`.

## Layer bench

`bench_copy_engine.py` through `sweep.sh` with `--fsdp`, run from commit 18cd8c6bc (the final code). Each point is one compiled MoE layer with Qwen3-30B-A3B shapes (hidden 2048, expert width 768, 128 experts, top-8), timed forward plus backward, with a shared expert of width 2048 where noted. Unlike the layer bench in `results.md`, every arm runs under FSDP as the trainer applies it (fp32 master weights, bf16 compute), which the FP8 arm needs for its FP8 weight all-gather, so the times include the all-gathers and reduce-scatters. Every arm runs 5 interleaved rounds of 20 iterations in one process; a step's time is the max over ranks, and the table gives the median step. "default" is main's default path, "bf16" is `backend = "fused_gather"` over `copy_engine`, and "FP8" is the FP8 arm. The last column is the step's peak memory above its starting allocation, FP8 minus bf16, max over ranks.

| shared | tokens/GPU | AC | default ms | bf16 ms | FP8 ms | default / FP8 | bf16 / FP8 | peak FP8 - bf16 MiB |
|---|---|---|---|---|---|---|---|---|
| none | 8192 | none | 9.495 | 7.507 | 8.475 | 1.120 | 0.886 | +80 |
| none | 8192 | full | 12.928 | 8.445 | 9.592 | 1.348 | 0.880 | +80 |
| none | 16384 | none | 19.441 | 11.691 | 11.266 | 1.726 | 1.038 | +306 |
| none | 16384 | full | 26.970 | 13.218 | 12.798 | 2.107 | 1.033 | +318 |
| 2048 | 8192 | none | 10.774 | 8.348 | 9.288 | 1.160 | 0.899 | +84 |
| 2048 | 8192 | full | 14.451 | 9.409 | 10.483 | 1.379 | 0.898 | +84 |
| 2048 | 16384 | none | 21.559 | 12.872 | 12.375 | 1.742 | 1.040 | +320 |
| 2048 | 16384 | full | 29.468 | 14.956 | 14.369 | 2.051 | 1.041 | +320 |

FP8 is 10 to 12% slower than bf16 at 8192 tokens per GPU and 3 to 4% faster at 16384. Each arm compiled once, during its warm-up: the logs show three recompiles per rank, the later arms compiling the same `forward` again, and none during the timed rounds. In earlier profiling of this branch at 8192 tokens per GPU (no shared expert, no AC), the FP8 layer's kernels summed to 6.65 ms per iteration against 6.69 ms for bf16: DeepGEMM saved 0.80 ms and the FP8 cast and SwiGLU kernels cost 0.89 ms. Its forward spent 0.8 to 1.0 ms more on the host (FSDP's tensor-subclass parameter handling including the cast, extra Triton launches, DeepGEMM's Python wrapper), and the GPU waited for it.

## End-to-end SFT

The setup of `results.md`: Qwen3-30B-A3B-Instruct-2507 truncated to 24 layers, fake data, sequence length 8192, batch 16, compiled, full AC, constant LR 1e-6, 20 steps (`e2e/qwen3_30b_a3b.toml`, `e2e/run_e2e.sh`), run from a scratch copy of the named commit. Step time and MFU are medians over steps 3 to 20, the loss gap is taken against the first bf16 copy_engine run, step by step, and the arms ran interleaved, twice each.

### Spread routing (headline)

`SPREAD_ROUTING=1` and `--data.length fixed`, as in `results.md`. The default arm runs main (d18940c2e) with this branch's `e2e/` directory.

| arm | commit | step s (run 1, run 2) | MFU % | peak GiB | max loss gap | mean loss gap |
|---|---|---|---|---|---|---|
| default | d18940c2e + spread routing | 1.091, 1.091 | 29.95, 29.95 | 44.55 | 0.015, 0.015 | 0.006, 0.006 |
| bf16 copy_engine | 18cd8c6bc + spread routing | 0.869, 0.876 | 37.58, 37.29 | 45.25 | 0, 0.010 | 0, 0.003 |
| FP8 copy_engine | 18cd8c6bc + spread routing | 0.878, 0.876 | 37.23, 37.29 | 45.06 | 0.111, 0.111 | 0.031, 0.026 |

bf16 copy_engine / FP8 copy_engine is 0.995 and default / FP8 copy_engine is 1.244. The FP8 arm's largest loss gap is at step 1, before any update, where it is the FP8 quantization of the forward; over the 20 steps it does not grow. No run recompiled.

### FP8 rounding ties

SFT starts from a BF16 checkpoint, so the fp32 master weights are BF16-exact, and 0.22 to 0.30% of Qwen3-30B-A3B's expert weights (in 17 to 21% of the 128 x 128 blocks) then sit exactly on an FP8 rounding midpoint. Before commit 68bed2d4b the FP8 all-gather cast the fp32 master straight to FP8, so the first update of any size broke those ties toward the update, a one-time step of about 1500 to 1700x lr along it. With the shipped one-rank `force_balanced_routing` and variable-length samples (the `run_e2e.sh` defaults), 20 steps at LR 1e-6:

| arm | commit | max loss gap | mean loss gap |
|---|---|---|---|
| bf16 copy_engine, rerun | 2154cd639 | 0.008 | 0.002 |
| FP8 copy_engine, cast from the fp32 master | 2154cd639 | 2.811 | 1.796 |
| FP8 copy_engine, cast from the BF16-rounded master | 68bed2d4b's code | 0.117, 0.102 | 0.041, 0.038 |

The last row ran from a tree whose `src/` equals 18cd8c6bc's. Its step times were 0.812 and 0.806 s, against 0.800 and 0.794 s for bf16 copy_engine beside it; the cast change leaves the FP8 step time unchanged (0.805 s with and without it on top of 2154cd639, median of steps 6 to 20).

### Trained routing

With `--model.debug.force_balanced_routing false` (the checkpoint's own router on fake data, variable-length samples), the same tree as the last row above: bf16 copy_engine 0.986 and 0.987 s, FP8 copy_engine 0.993 and 0.973 s, MFU 21.5 / 21.3% and 21.1 / 21.8%, peak 45.27 and 45.03 GiB, max loss gap 0.004 (bf16 rerun), 0.033 and 0.066 (FP8). The first FP8 run stalled for 5 to 28 s at steps 2 to 5, 8, 9 and 19 and the identical rerun did not. A cache that the first run filled is the likely cause, but it was not identified; the medians above still include those steps.

## Reproduce

- Layer bench: `BENCH_ARGS="--fsdp --arms default torch+fused_gather copy_engine+fused_gather copy_engine+fp8_fused_gather" bash benchmarks/scripts/copy_engine/sweep.sh <out dir> none full`.
- End-to-end, on a scratch copy of the checkout: `SPREAD_ROUTING=1 bash benchmarks/scripts/copy_engine/e2e/run_e2e.sh <copy_engine | copy_engine_fp8> <run name> <out dir> --data.length fixed`, adding `--no-monitors.prime` where no Prime account is configured.
