# fused_gather and copy_engine: measurements

All runs used one node of 8 H100 GPUs (SM90, NVLink) with EP8. Speed is given as baseline/arm, so a value below 1 means the arm is slower than the baseline.

## Layer bench

`bench_copy_engine.py` through `sweep.sh`, run from commit 0dfce167c. Each point is one compiled MoE layer with Qwen3-30B-A3B shapes (hidden 2048, expert width 768, 128 experts, top-8), timed forward plus backward. A shared expert of width 2048 is added where noted. The layer is built through `configure_moe_runtime`, as the trainer builds it, but with no FSDP: expert weights are sharded only by EP, and no all-gather or reduce-scatter runs beside the layer. Routing comes from a randomly initialized router on random inputs, so it is close to balanced. Every arm runs 5 interleaved rounds of 20 iterations in one process; a step's time is the max over ranks, and the table gives the median step. The arms:

- **default**: `dispatch.type = "torch"`, `backend = "torch"` (main's default).
- **NCCL**: `dispatch.type = "torch"`, `backend = "fused_gather"`.
- **copy_engine**: `dispatch.type = "copy_engine"`, `backend = "fused_gather"`.

| shared | tokens/GPU | AC | default ms | NCCL ms | copy_engine ms | default / copy_engine | NCCL / copy_engine |
|---|---|---|---|---|---|---|---|
| none | 8192 | none | 8.644 | 6.399 | 6.002 | 1.440 | 1.066 |
| none | 8192 | full | 12.077 | 7.815 | 6.903 | 1.750 | 1.132 |
| none | 8192 | selective | 9.264 | 6.511 | 6.274 | 1.477 | 1.038 |
| none | 16384 | none | 18.693 | 11.906 | 10.878 | 1.718 | 1.095 |
| none | 16384 | full | 26.176 | 14.498 | 12.383 | 2.114 | 1.171 |
| none | 16384 | selective | 19.798 | 11.979 | 10.891 | 1.818 | 1.100 |
| 2048 | 8192 | none | 9.599 | 7.372 | 6.539 | 1.468 | 1.127 |
| 2048 | 8192 | full | 13.229 | 9.155 | 7.717 | 1.714 | 1.186 |
| 2048 | 8192 | selective | 10.228 | 7.432 | 6.602 | 1.549 | 1.126 |
| 2048 | 16384 | none | 20.457 | 13.753 | 11.722 | 1.745 | 1.173 |
| 2048 | 16384 | full | 28.241 | 16.871 | 13.953 | 2.024 | 1.209 |
| 2048 | 16384 | selective | 21.561 | 13.844 | 11.784 | 1.830 | 1.175 |

Each arm compiled once, during its warm-up. With `TORCH_LOGS=recompiles` the logs show three recompiles per rank: the later arms compile the same `forward` again. None occurs during the timed rounds.

### Shared expert placement in the NCCL dispatch

The NCCL fused_gather dispatch runs the shared expert between the experts and the combine, where the copy-engine dispatch runs it beside the combine's transfer. With this placement both arms sum the input gradient in the same order. A fourth arm queues the shared expert before the dispatch instead, so that it runs while the host waits for the split sizes. The table gives NCCL (between) / NCCL (before) - 1, so a positive value means the placement this PR uses is slower.

| shared | tokens/GPU | none | full | selective |
|---|---|---|---|---|
| 2048 | 8192 | +3.1% | +0.1% | +2.3% |
| 2048 | 16384 | +1.1% | -0.3% | +0.6% |
| none | both | at most 0.2% (same code; noise floor) | | |

## Selective activation checkpointing

Before commit b29bc94b6, selective AC saved none of the fused-gather or copy-engine ops. It therefore recomputed the gate_up GEMM and, with copy engines, sent the dispatch again. From that commit on it keeps the gate_up outputs, as it keeps the default path's grouped GEMMs.

These runs used `bench_copy_engine.py` at commit e0d3ed3c9, without a shared expert, in 3 rounds of 10 iterations. "Before" is the same tree with `activation_checkpointing.py` taken from afd4966ce. "Kept" is the memory a layer holds from its forward until its backward, measured above the step's starting allocation; it scales with the number of layers. "Peak" is the step's peak above the same baseline. Both are the max over ranks, in MiB.

| tokens/GPU | arm | ms before | ms after | kept before | kept after | peak before | peak after |
|---|---|---|---|---|---|---|---|
| 8192 | default | 9.259 | 9.255 | 1000.5 | 1000.5 | 1512.5 | 1512.5 |
| 8192 | NCCL | 7.110 | 6.471 | 207.9 | 401.4 | 943.3 | 943.3 |
| 8192 | copy_engine | 7.029 | 6.317 | 32.5 | 401.4 | 919.1 | 914.8 |
| 16384 | default | 19.829 | 19.825 | 2000.1 | 2000.1 | 3024.1 | 3024.1 |
| 16384 | NCCL | 13.199 | 11.962 | 415.7 | 802.9 | 1799.3 | 1799.3 |
| 16384 | copy_engine | 12.445 | 10.920 | 65.0 | 802.9 | 1790.7 | 1796.8 |

Saving the gate_up outputs makes the fused-gather arms 9 to 14% faster under selective AC. The memory they keep per layer roughly doubles for NCCL (+194 MiB at 8192 tokens per GPU) and grows by 369 MiB for copy_engine (before, it recomputed even the dispatch). Both stay well below the default path's 1000 MiB.

## Trace

A torch-profiler trace of the copy_engine arm at commit b29bc94b6 (shared expert 2048, 8192 tokens per GPU, no AC, rank 0, `--profile-arm`) shows where the transfers overlap. The table lists each copy-engine transfer per layer step and how much of it compute on the main stream covered.

| transfer | ms | covered by compute ms | main stream waited for it |
|---|---|---|---|
| dispatch (forward) | 0.56 | 0.01 | yes (nothing to overlap) |
| combine (forward, beside the shared expert) | 0.50 | 0.14 | 0.26 to 0.48 ms |
| combine gradient (beside the shared expert's backward) | 0.49 | 0.46 | no |
| dispatch gradient (beside the gate_up weight-gradient GEMM) | 0.45 | 0.45 | no |

The backward transfers are hidden. The forward combine is longer than the shared expert at this shape, so part of it stays exposed.

## End-to-end SFT

Qwen3-30B-A3B-Instruct-2507 truncated to 24 layers (`model.debug.num_layers`), fake variable-length data with `model.debug.force_balanced_routing = true`, sequence length 8192, batch 16 (two micro-batches per GPU per step), compiled, full AC, no offloading, constant LR 1e-6, 20 steps (`e2e/qwen3_30b_a3b.toml`, `e2e/run_e2e.sh`). Each arm ran twice. Step time is the median over steps 3 to 20.

| arm | commit | step s (run 1, run 2) | MFU % | peak GiB |
|---|---|---|---|---|
| default | d18940c2e (main) | 1.020, 1.014 | 20.7, 20.6 | 44.57 |
| NCCL fused_gather | f96deca6b | 0.804, 0.801 | 26.1, 26.3 | 44.75 |
| copy_engine | 937fdf26a | 0.793, 0.795 | 26.4, 26.6 | 44.81 |

Default / copy_engine is 1.28 and default / NCCL fused_gather is 1.27, so here almost all of the end-to-end gain comes from the fused-gather compute. NCCL fused_gather / copy_engine is 1.01, far below the layer bench's 1.13 at the same shape with full AC. The layer bench runs no FSDP, while training overlaps FSDP's collectives with the layers; that difference is not yet measured. The copy_engine arm also runs with Inductor's `reorder_for_peak_memory = False`, which the dispatch sets for the whole process. Every run recompiled once per rank at step 1 (automatic dynamic shapes) and never after.

Over the 20 steps, the loss of the two fused-gather arms stays within 0.0044 to 0.0062 of each other (reruns of one arm: 0.0040 to 0.0047), and within 0.011 to 0.021 of the default path (default rerun: 0.0061). With fake data, balanced routing and a tiny learning rate, this is a weak numerics check; the correctness test is the numerics evidence.

## Reproduce

Run each command from the root of the checkout at the commit named above, on one node of 8 H100 GPUs.

- Layer bench: `bash benchmarks/scripts/copy_engine/sweep.sh <out dir>`. For the selective memory table: `ROUNDS=3 ITERS=10 SHARED=0 bash benchmarks/scripts/copy_engine/sweep.sh <out dir> selective`.
- Trace: `torchrun --nproc-per-node=8 benchmarks/scripts/copy_engine/bench_copy_engine.py --shared-intermediate 2048 --tokens-per-rank 8192 --ac none --profile-arm copy_engine+fused_gather --profile-dir <dir>`.
- End-to-end: `bash benchmarks/scripts/copy_engine/e2e/run_e2e.sh <default | fused_gather | copy_engine> <run name> <out dir>`, adding `--no-monitors.prime` where no Prime account is configured.
