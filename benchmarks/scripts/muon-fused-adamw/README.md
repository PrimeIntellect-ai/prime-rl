# Muon AdamW groups: compiled foreach against torch's fused AdamW

Muon's AdamW groups (norms, biases, embeddings, LM head) moved from a `torch.compile`d foreach AdamW to `torch.optim.adamw.adamw(fused=True)`. On a full-depth Qwen3.8-27B SFT run on one 8x H100 node, the first optimizer step costs 71 s less with a cold compile cache and 6.5 s less with a warm one, each steady step is 6.7 ms faster, and the optimizer issues 390 ms less host work per step. Peak memory is unchanged.

```
main:    Muon.step -> ... -> _adamw_(X, G, M, V, lr, ...)   @torch.compile(dynamic=True), one graph over
                                                             307 x 4 tensor inputs: traced at every process
                                                             start, guards checked at every call
branch:  Muon.step -> ... -> adamw(X, G, M, V, [], steps, fused=True, lr=..., ...)
                                                             torch's multi-tensor kernel, nothing to compile
```

## Workload

`sft.toml`: Qwen3.8-27B at full depth (64 layers), a Muon recipe that fits one H100 node, scratch init, fake data, `seq_len` 16384, one sequence per GPU, FSDP over 8 GPUs, full activation checkpointing, no offloading, no checkpoints, 50 steps. Each rank's AdamW group holds 307 fp32 tensors (318M elements, mostly the embedding and LM head shards). Among the Muon recipes, it has the most AdamW tensors of those that fit 1 to 4 H100 nodes at full depth: Qwen3.6-35B-A3B has 193, GLM-4.5-Air 233 (more nodes), DeepSeek-V4-Flash 454 (does not fit).

## Method

- Arms: base `main` at 940e0ccec, branch at fed800e97 (source identical to 1b1b913fc), each in its own worktree and venv.
- `rounds.sh`: 3 rounds on one node, each a cold run (compile caches emptied) and a warm run (caches from that arm's cold run) of both arms, in the order base, branch, branch, base, mirrored in the next round.
- `run.sh` times every `Muon.step` call on every rank with CUDA events on the current stream plus its host wall time (`cuda_phases` hook), and logs SM clocks and each run's wall time. Values below are rank 0.
- Steady state: steps 11 to 50, 240 steps per arm. Differences are paired by round (the mean of each run, branch minus base), averaged over rounds, with a 95% Student t interval: 6 pairs for steady metrics, 3 for cold and 3 for warm.
- All runs sat at the same SM clocks (median 1455 MHz, power capped) in the steady window.

## Startup

| quantity (base mean) | branch minus base, 95% interval | branch / base |
|---|---|---|
| first `Muon.step`, cold (76.5 s) | -71.3 s (-72.6, -70.1) | 0.068 |
| first `Muon.step`, warm (8.77 s) | -6.52 s (-7.40, -5.65) | 0.26 |
| first training step, cold (249.0 s) | -71.1 s (-77.1, -65.1) | 0.71 |
| first training step, warm (24.2 s) | -6.36 s (-7.42, -5.30) | 0.74 |
| whole run, cold (691.1 s) | -47.5 s (-135.7, +40.8) | 0.93 |
| whole run, warm (457.7 s) | -6.9 s (-14.7, +1.0) | 0.985 |

The cold whole-run differences per round are -7.0, -62.0 and -73.5 s: in round 1 the branch's first launch on the node took 123 s from launch to trainer start, against 45 to 65 s for every other launch, likely reading its venv from network storage for the first time. Rounds 2 and 3 match the first-step savings.

## Steady state

| per step, steps 11 to 50 | base median (IQR) | branch median (IQR) | paired difference, 95% interval | branch / base |
|---|---|---|---|---|
| `Muon.step` GPU time | 949.3 (947.5-951.1) ms | 942.0 (940.2-943.6) ms | -7.39 ms (-7.93, -6.86) | 0.9922 |
| `Muon.step` host time | 1481 (1479-1484) ms | 1091 (1090-1093) ms | -390 ms (-392, -388) | 0.737 |
| training step | 7309 (7303-7314) ms | 7302 (7297-7307) ms | -6.73 ms (-9.84, -3.62) | 0.9991 |
| peak allocated memory | 59.22 GiB | 59.22 GiB | 0 | 1 |

The step gains what the optimizer's GPU time loses. The host time saved does not show in this step: the host reaches the optimizer while the GPU is still running the backward, so the host's lead absorbs it. It counts where the step is host-bound.

## AdamW alone

`adamw_cases.py`: rank 0's AdamW tensor list from a base run (shapes, strides, offsets, gradients as views into shared reduce-scatter buffers), random values, 5 alternating rounds of CUDA-event timing with the L2 cache flushed: main's compiled foreach 9.95 ms (895 GB/s), fused 3.13 ms (2844 GB/s), 3.18x. The 6.8 ms gap matches the 7.4 ms measured in training.

## Tests

`tests.sh` on one H100: `tests/unit/train/test_muon.py` passes on both arms (23 tests), and on the branch with `test_muon_fused_adamw.py` (27 tests), which checks the AdamW groups against `torch.optim.AdamW(fused=True)` bitwise and a state dict in the existing layout loading and stepping like the equivalent torch state. `dtype_check.py`, fp32 params with bf16 gradients: main steps (it casts the gradients), the branch raises `params, grads, exp_avgs, and exp_avg_sqs must have same dtype, device, and layout`.
