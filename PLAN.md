# Handoff: fused-gather MoE experts and the copy-engine EP dispatch

This file hands the work on these two branches to whoever finishes it. Delete it (with `benchmarks/scripts/copy_engine/`, see Constraints) in the final commit before review.

## Goal

Land two stacked PRs:

1. `feat/moe-copy-engine-ep` (this branch, on `main`): a bf16 routed-expert compute and an expert-parallel (EP) dispatch inside one node that moves tokens with the GPU copy engines.
2. `feat/moe-copy-engine-ep-fp8` (on branch 1): the blockwise FP8 version of the same compute over the same dispatch, with FSDP all-gathering the expert weights as FP8 blocks.

```toml
[trainer.model.moe.compute]
type = "bf16"              # PR 2: "deepgemm_fp8"
backend = "fused_gather"

[trainer.model.moe.dispatch]
type = "copy_engine"
```

**fused_gather** stores each token a rank receives once instead of once per local expert it routes to. The gate_up grouped GEMM gathers its rows from the received tokens through an index, `h[r,i] = x[token_of_row[r], d] W1[e(r), i, d]`, and applies the SwiGLU in its epilogue (SonicMoE's dataflow, arXiv 2512.14080, on quack's grouped GEMMs). It also runs over the existing NCCL dispatch (`dispatch.type = "torch"`) and without EP. **copy_engine** writes each rank's outgoing rows into symmetric memory, and each peer pulls its rows with peer-to-peer copies (`cuMemcpyBatchAsync_v2`) on a side stream. Its raw throughput is about NCCL's; the gain is that the copies keep running beside the persistent expert GEMMs and the shared expert, which hold every SM.

## Status

Both branches are implemented, reviewed, tested and benchmarked, and `main` was merged into both on 2026-12-01. What is left is in "Remaining work".

- **bf16 correctness**: a torchrun test on 8 H100s compares `copy_engine` with `fused_gather` over the NCCL dispatch on one MoE layer with a shared expert: output, input gradient and every parameter gradient are bit-equal in eager and compiled mode, under AC none, full and selective, including slot growth, a rank that receives no rows and a rank with no tokens. It also checks `fused_gather` against the default path within a bf16 tolerance. Added in 879fa8db7, extended in b0320a584 and afd4966ce, run against the pre-merge final code in 6992fa258 (15/15), deleted in 231db37ec. After merging `main`: restored in 51ee39f47, 15/15, deleted in ee38f6adf.
- **FP8 correctness**: the FP8 layer under FSDP with the FP8 all-gather against an fp32 reference, at EP8 and EP4 (where two FSDP ranks share each EP rank's experts and the gathered FP8 blocks and scales equal the cast of the whole weight bit for bit), eager and compiled, all AC modes. Added in ef5948e57, extended in 970cb8c8b, final pre-merge run in b8021b29f (12/12). After merging: restored with the bf16 test in 3f7109d7a (FP8 12/12, bf16 15/15 on the FP8 tip), deleted in 7ed8bc378.
- **Unit tests** at the merged tips: `tests/unit/test_configs.py`, `tests/unit/train/test_fused_gather_dispatch.py`, `tests/unit/train/models/test_checkpointing.py` (503 passed), plus `test_fp8_blocks.py` and `test_fp8_expert_weights.py` on the FP8 tip (517 passed). The environment needs `uv sync --all-extras --all-packages`, as CI does; without `--all-packages` about 136 unrelated config tests fail on missing environment packages.
- **Speed, before the merge** (`benchmarks/scripts/copy_engine/results.md` as of 1edc14171, `results_fp8.md` as of 842f85fb7): one Qwen3-30B-A3B-shaped MoE layer at EP8 is 1.4 to 2.1x faster than the default path; Qwen3-30B-A3B SFT (24 layers, EP8, one node) is 1.25x faster, of which `fused_gather` gives 1.20x and copy engines 1.04x on top. FP8 SFT runs within about 1% of bf16 `copy_engine`; its layer is 10 to 12% slower at 8192 tokens/GPU and 3 to 4% faster at 16384.
- **Speed, after the merge** (one run per arm, a sanity check only): default/`copy_engine` SFT 1.20 to 1.28x, FP8 about at parity with bf16 `copy_engine`, loss within 0.010 of default (bf16) and largest FP8 gap 0.114 at step 1, no recompiles after step 1.

## Requirements

SM90 (the quack tile configs are pinned for it), the `quack` extra, a CUDA 13 driver (`cuMemcpyBatchAsync_v2`, checked at setup), all EP ranks on one host with peer-to-peer access (NVLink), SwiGLU experts without biases and with `score_before_experts = false`, no LoRA. FP8 also needs `vllm.third_party.deep_gemm`, hidden size and expert width that are multiples of 128, and equal FSDP shards of whole experts. `docs/advanced.md` lists the eligible models.

## Code map

- `src/prime_rl/trainer/distributed/copy_engine.py`: the copy-engine all-to-all (symmetric memory, transfers, signals, tickets).
- `src/prime_rl/trainer/distributed/host_copy.py`: the `prime_rl::host_copy_start` / `host_copy_wait` ops that move the split sizes to the host early.
- `src/prime_rl/trainer/distributed/per_rank/`: `dispatcher.py` (local and NCCL fused-gather dispatchers), `fused_gather.py` (the bf16 compute and its pinned quack launches), `overlapped.py` (copy-engine dispatcher and its `prime_rl_ep::*` ops), `kernels.py` and `ops.py` (slot scatter and sum). PR 2 adds `fused_gather_fp8.py` and `overlapped_fp8.py`.
- PR 2 also adds `src/prime_rl/trainer/models/kernels/fp8_blocks.py` (128 x 128 weight casts) and `src/prime_rl/trainer/models/layers/fp8_expert_weights.py` (the FSDP tensor subclass that all-gathers FP8 blocks).
- Integration: `models/layers/moe.py` (the dispatcher's `plan()` runs right after routing; a dispatcher with `overlaps_shared_expert` runs the shared expert as `between`), `distributed/token_dispatcher.py` (`plan`, `overlaps_shared_expert`), `moe_runtime.py` (dispatcher selection, setup checks, Inductor setting), `activation_checkpointing.py`, and the validators in `packages/prime-rl-configs/src/prime_rl/configs/trainer.py`.

## Design sketch

Opting in sets two existing knobs to new values, and validators enforce that they agree:

| compute | `torch` (NCCL) | `copy_engine` | `deepep` / `mega_moe` | EP = 1 |
|---|---|---|---|---|
| bf16 `torch` / `sonicmoe` (main) | ok | error | ok | ok |
| bf16 `fused_gather` | ok, the reference arm | ok | error | ok |
| `deepgemm_fp8` `grouped` (main) | ok | error | ok | ok |
| `deepgemm_fp8` `fused_gather` | error | ok, needs `fp8_all_gather` | error | error |
| `mxfp8`, `nvfp4` (main) | ok | error | ok | ok |

Setup (`configure_moe_runtime`) picks the pieces once:

```python
compute = FusedGatherExpertCompute()          # FP8: FusedGatherFp8ExpertCompute (a subclass)
dispatcher = (FusedGatherLocalTokenDispatcher    if ep == 1 else
              FusedGatherPerRankTokenDispatcher  if dispatch == "torch" else    # NCCL
              CopyEngineFusedGatherTokenDispatcher)                           # FP8: ...Fp8TokenDispatcher
if copy_engine: torch._inductor.config.reorder_for_peak_memory = False
if fp8_all_gather: wrap each expert weight in Fp8ExpertMaster before fully_shard
```

`MoE.forward` gains a hook and a branch; every other dispatcher behaves as before:

```python
scores, idx = router(x)
plan = dispatcher.plan(idx)        # per-rank counts from the routing; starts their device-to-host copy now
if dispatcher.overlaps_shared_expert:
    routed, shared = dispatcher.run(x, scores, idx, experts, plan=plan, between=lambda: shared_expert(x))
else:
    routed = dispatcher.run(x, scores, idx, experts, plan=plan); shared = shared_expert(x)
```

The copy-engine `run` is a chain of custom ops; each transfer starts in one op and is waited for in a later one:

```python
host = host_copy_wait(plan.host)        # split sizes
t = dispatch(x, scores, routes)         # start: rows into symmetric memory, peers pull them with copy engines
r = dispatch_routes(t)                  # routes arrive first, so the expert slot maps are built while tokens travel
tokens, h, act = gate_up(t, W1, token_of_row)   # waits for tokens; gathered gate_up GEMM, SwiGLU in its epilogue
t2 = down(act, W2, scores)              # down GEMM writes each token's weighted sum into the send slot, starts combine
shared = between()                      # shared expert runs while the combine travels
out = combine(t2)                       # wait
# backward: combine grad starts, shared expert backward beside it, down_grad waits;
# gate_up_dgrad runs the input-grad GEMM, starts the dispatch grad, then the weight-grad GEMM beside it.
```

The NCCL fused-gather dispatcher runs the same steps with blocking all-to-alls and gives bit-identical results. The FP8 compute keeps this skeleton (its dispatcher and compute subclass the bf16 ones) with three differences: the forward and input-gradient GEMMs run on DeepGEMM in blockwise FP8 (1x128 activation, 128 x 128 weight scales) while the weight gradients stay on quack's bf16 GEMMs; each expert's rows are padded to a multiple of 128; and the weights arrive as FP8 blocks, cast from each rank's shard in `Fp8ExpertMaster.fsdp_pre_all_gather` before the FSDP all-gather (half the bytes, one cast per all-gather). Main's `deepgemm_fp8` `grouped` instead all-gathers bf16 weights and casts them in every GEMM call.

## Constraints

These protect correctness or the evidence trail; change them only with a strong reason.

- **Merge `main` in; never rebase.** The PR descriptions and `results*.md` link commits by SHA (the deleted correctness tests live only in those commits), so rewriting history breaks them. That includes stacked-branch tools that rebase.
- **Keep every file behind a reported number in the branch history** (`benchmarks/scripts/copy_engine/`, see "Benchmark scripts"), link those commits from the PR descriptions, and delete the directory in a final commit rather than rewriting it away.
- **FP8 casts from the bf16-rounded master** (68bed2d4b, test ddc280acd). Casting the fp32 master straight to FP8 let the first tiny update flip the FP8 weights that sit exactly on a rounding midpoint, which a bf16 checkpoint makes common; SFT at lr 1e-6 drifted 2.8 in loss within 20 steps. Rounding to bf16 first makes the FP8 blocks equal the cast of the bf16 weight, the order main's FP8 computes already use.
- **Transfers and Inductor.** Activation checkpointing must keep or recompute each transfer's start and wait ops together (each transfer is waited for exactly once). The copy-engine ops are registered with `has_side_effect`, because otherwise Inductor drops ops with empty outputs and a compiled rank with no tokens skips a transfer its peers wait for. `copy_engine` sets Inductor's `reorder_for_peak_memory = False`; with it on, Inductor moved the shared expert's backward ahead of the combine gradient's transfer.

## Recommendations

Reasoned positions from the review of this work. They are the suggested direction, not requirements.

- **Quantize gate and up independently in PR 2.** The FP8 compute interleaves the gate_up rows one by one (gate row `j` at `2j`, up row `j` at `2j + 1`, in `fp8_blocks.py`, `fp8_expert_weights.py` and the SwiGLU kernels in `fused_gather_fp8.py`), so every 128 x 128 weight block and every 1x128 activation block mixes gate and up channels under one scale. Packing them into one tensor is an efficiency choice and should not change the numerics; main's `deepgemm_fp8` and vLLM (which blocks the fused `w13` weight as separate gate and up shards) quantize them separately, and in RL the trainer's FP8 numerics should match the engine's. One way: interleave in 128-row blocks, so every block holds only gate or only up channels, with the SwiGLU pairing 128 columns apart; the weight-gradient GEMM then produces `dW` in block-interleaved row order, which needs reordering to `[gate; up]` (or an FP8 weight-gradient GEMM). Rerun the FP8 correctness test and speed numbers afterwards.
- **Drop `fp8_all_gather`.** It is required with FP8 `fused_gather` and valid only there, so the backend could imply it.
- **Keep the names** `backend = "fused_gather"` and `dispatch.type = "copy_engine"`. "gathered" and "quack" were considered; `fused_gather` names the compute's dataflow rather than a transport or a kernel library, and it also fits the FP8 compute, whose forward GEMMs are DeepGEMM.

## Open questions

Left to whoever takes this over.

- **Two knobs or one?** `copy_engine` is a dispatch type that works with exactly one compute backend, so the coupling lives in validators and the compatibility table above is sparse. The alternative is the Mega MoE pattern, one option that owns both dispatch and compute. Two knobs were chosen because `fused_gather` is useful on its own (over NCCL, or without EP).
- **FP8 asymmetry.** FP8 `fused_gather` only exists over copy engines: it has no NCCL reference arm and does not run without EP, unlike bf16.
- **Should copy engines serve other computes?** Today they pair only with `fused_gather`, because the gain comes from starting and waiting for transfers inside the expert GEMM ops. A generic copy-engine dispatcher for main's other computes, and sending the split sizes over copy engines too, were left out; their gain is unmeasured.
- **The dispatcher protocol.** Every dispatcher now has `plan()` and `overlaps_shared_expert`, and `MoE.forward` has a second branch. Is that the right shape for the shared interface?
- **Does the FP8 PR ship?** Before the recommended changes it was about at parity with bf16 `copy_engine` end to end, faster per layer at 16384 tokens/GPU and slower at 8192.
- **Pinned quack tile configs.** They were chosen at other model shapes and never swept at Qwen3-30B-A3B's (hidden 2048, expert width 768, 128 experts, top-8).
- **Two step-time levels.** The copy-engine arms' SFT step times switch between two levels about 55 ms apart within one run (for example 0.853 and 0.909 s), while the default arm stays flat. This is why the post-merge speedup is a range.
- **Remaining overlap.** The forward transfers are fully exposed without a shared expert; under full AC the recomputed dispatch waits about 22 ms per step; the dispatch's host path could save up to about 10 ms per step.
- **Untested with `fp8_all_gather`:** `model.offload = "full"` and HSDP (`dp_replicate > 1`).
- **Two bugs on `main`, to fix separately:** `model.debug.force_balanced_routing` puts all of a token's experts on one EP rank, so it moves about a fifth of the bytes real routing does (the e2e driver applies `e2e/spread_routing.diff` as a workaround); and with torch.compile, a rank with no tokens drops main's NCCL all-to-alls and its peers hang (reproduced at d18940c2e, the fork point).

## Remaining work

1. Decide what to take from "Recommendations" and "Open questions", and make the changes (on PR 2, rerun both correctness tests and the FP8 benchmarks afterwards).
2. Merge `main` again if it moved, and rerun the checks under "How to verify".
3. Open the PRs as stacked drafts (PR 1 on `main`, PR 2 on PR 1) from the drafts in the appendix, updating the numbers that changed. Ask for the `gpu-ci` label when ready, and keep each description in sync with every push.
4. Address review. When PR 1 is squash-merged, retarget PR 2 to `main`, merge `main` into it, and resolve the `docs/scaling.md` copy_engine paragraph again.
5. In each branch's final commit, delete `PLAN.md` and `benchmarks/scripts/copy_engine/`.

## How to verify

All on one 8-GPU H100 node, inside the node's allocation:

```bash
uv sync --all-extras --all-packages
uv run pytest tests/unit/test_configs.py tests/unit/train/test_fused_gather_dispatch.py tests/unit/train/models/test_checkpointing.py
# FP8 branch also: tests/unit/train/models/test_fp8_blocks.py tests/unit/train/models/test_fp8_expert_weights.py

# Correctness: restore, commit, run, then commit the deletion.
git checkout 6992fa258 -- tests/unit/train/models/test_copy_engine_moe.py      # bf16, expect 15/15
git checkout b8021b29f -- tests/unit/train/models/test_copy_engine_moe_fp8.py  # FP8, expect 12/12
uv run torchrun --nproc-per-node=8 -m pytest tests/unit/train/models/test_copy_engine_moe.py
```

For the end-to-end A/B, use a separate checkout (`git worktree add --detach <path> <commit>` plus its own `uv sync`), because `SPREAD_ROUTING=1` patches the checkout and an editable install of another checkout would ignore the patch. Then run `SPREAD_ROUTING=1 bash benchmarks/scripts/copy_engine/e2e/run_e2e.sh <default | fused_gather | copy_engine | copy_engine_fp8> <run name> <out dir> --data.fake.length fixed`, and compare the median `time/step` after step 2 in `<out dir>/<run name>/monitors/file/metrics.jsonl`. The layer bench is `benchmarks/scripts/copy_engine/sweep.sh` around `bench_copy_engine.py`.

## Benchmark scripts

Every file behind a reported number is under `benchmarks/scripts/copy_engine/`: `bench_copy_engine.py` and `sweep.sh` (layer bench), `e2e/` (SFT config, driver, `spread_routing.diff`, `fp32_cast.diff`), `fp8_ties.py` (tie counter), `trace_summary.py`, the committed outputs, and the result tables `results.md` and `results_fp8.md`. Link these commits from the PR descriptions before deleting the directory:

| branch | commits |
| --- | --- |
| PR 1 | 7572249f3 bench, b82f09c21 e2e configs, f96deca6b sweep, 2f481a841 first results, 9f0054143 spread routing |
| PR 1 | 1edc14171 final results, 2b1ac2616 config syntax after merging `main` |
| PR 2 | fda7d9bf6 FP8 bench arm, 29fead1fc FP8 e2e arm, fd0ae00e7 first FP8 results, 993e0f1b0 tie counter |
| PR 2 | a38345cbb results at the reviewed code, 842f85fb7 final text, 32fd5549e config syntax after merging `main` |

## Contact

Questions about the reasoning above: ask Garrett Goon.

## Appendix A: draft description for PR 1

Written before the merge of `main`; the numbers are the pre-merge ones.

> This PR adds a bf16 MoE expert compute, `model.moe.compute = {type = "bf16", backend = "fused_gather"}`, and an expert-parallel dispatch inside one node that moves tokens with the GPU copy engines, `model.moe.dispatch = {type = "copy_engine"}`. One MoE layer runs 1.4 to 2.1x faster than on the default MoE path. Qwen3-30B-A3B SFT steps at EP8 on one node are 1.25x faster with routing spread over the EP ranks: the `fused_gather` compute gives 1.20x, and the copy engines add 1.04x on top.
>
> **Correctness.** A correctness test ran on 8 H100s, passed, and was then deleted from the branch. It was added in [879fa8d](https://github.com/PrimeIntellect-ai/prime-rl/commit/879fa8db7199d9e7c83e846ed5e5643677efd92d) and extended in [b0320a5](https://github.com/PrimeIntellect-ai/prime-rl/commit/b0320a58491903431083b68bbec7a79d8f27026f) and [afd4966](https://github.com/PrimeIntellect-ai/prime-rl/commit/afd4966ced34b94c94aa6828b7ec60f54a18310a). It ran against the final code in [6992fa2](https://github.com/PrimeIntellect-ai/prime-rl/commit/6992fa258e3a3a1bc1943c4a5440fde67b0a0ae2), where all 15 cases pass. It compares `copy_engine` with `fused_gather` over the NCCL dispatch (`dispatch.type = "torch"`) on one MoE layer with a shared expert. Output, input gradient and every parameter gradient match bit for bit in eager and compiled mode, under AC none, full and selective, and across slot growth, a rank that receives no rows and (eager) a rank with no tokens. With a compiled softmax + `route_norm` router, Inductor computes the routing weights a few fp32 ulps apart in the two arms' graphs (about 25% of them), so that case is compared within a 1e-3 relative tolerance; with the router run eagerly it is bit-equal too. The test also checks `fused_gather` against the default path within a bf16 tolerance.
>
> - `fused_gather` stores each received token once. The gate_up grouped GEMM gathers its rows through an index and applies SwiGLU in its epilogue (SonicMoE's dataflow on quack GEMMs with pinned tile configs). It needs SM90, SwiGLU experts without biases and no LoRA.
> - `copy_engine` puts the rows in symmetric memory, and each peer pulls its rows with `cuMemcpyBatchAsync` on a side stream, so the transfers overlap with the persistent GEMMs and the shared expert. It needs the EP group inside one node, and it sets Inductor's `reorder_for_peak_memory = False` for the whole process.
> - Dispatchers gain `plan()`, which starts the counts' device-to-host copy from the routing alone. Selective AC keeps or recomputes the ops of each copy-engine transfer together.
> - Selective AC now keeps the gate_up outputs, so the fused-gather path is 10 to 14% faster under it. Each layer keeps more memory: +194 MiB with the NCCL dispatch and +369 MiB with copy engines, at 8192 tokens/GPU.
> - The copy-engine ops are registered with `has_side_effect`. Without it, Inductor dropped the ops whose outputs were empty, and a compiled rank with no tokens skipped a transfer its peers waited for. Main's NCCL all-to-alls have the same hazard, so the compiled empty-rank case hangs on the default path too; this PR does not change them.
> - The permanent CPU tests cover the slot and routing logic through its CPU fallback math, not quack.
>
> Speed is baseline/arm; below 1 is slower.
> - Layer rows: one compiled Qwen3-30B-A3B-shaped MoE layer, forward plus backward, EP8, at commit 231db37ec. The layer bench runs without FSDP.
> - SFT row: 24 layers, fake data with fixed length 8192, full AC, median of two interleaved runs per arm. Routing is main's `force_balanced_routing` with the expert ids permuted by `e2e/spread_routing.diff`. Unpermuted, it puts all of a token's experts on one EP rank, which moves about a fifth of the bytes; the copy-engine gain then drops to 1.01x (variable-length runs, default / copy_engine 1.28x). Spreading that debug router's experts in main is a separate change, left open here.
>
> | measurement | default / NCCL fused_gather | NCCL fused_gather / copy_engine | default / copy_engine |
> |---|---|---|---|
> | layer, 8192 tokens/GPU, no AC | 1.35 | 1.05 | 1.43 |
> | layer, 8192 tokens/GPU, full AC | 1.55 | 1.16 | 1.79 |
> | layer, 16384 tokens/GPU, shared expert, full AC | 1.66 | 1.21 | 2.00 |
> | SFT step (1.092 s, 0.911 s, 0.874 s) | 1.20 | 1.04 | 1.25 |
>
> All tables (12 bench points, the selective-AC memory cost, the overlap trace, the end-to-end runs) and the commands to reproduce them are in `benchmarks/scripts/copy_engine/results.md`, as of [1edc141](https://github.com/PrimeIntellect-ai/prime-rl/commit/1edc141715489778b652e3048972bc4d60109329).

## Appendix B: draft description for PR 2

Written before the merge of `main` and before any of the PR 2 recommendations above; update it after the changes.

> This PR adds an FP8 version of the fused-gather MoE experts over the copy-engine dispatch, `model.moe.compute = {type = "deepgemm_fp8", backend = "fused_gather", fp8_all_gather = true}` with `model.moe.dispatch = {type = "copy_engine"}`. The forward and input-gradient grouped GEMMs run in blockwise FP8 on DeepGEMM and FSDP all-gathers the expert weights as FP8 blocks; at Qwen3-30B-A3B's shapes one MoE layer is 3 to 4% faster than the bf16 copy engine at 16384 tokens/GPU and has 10 to 12% lower throughput (12 to 14% longer per step) at 8192, and SFT steps run within about 1% of the bf16 copy engine (1.23x faster than main's default path).
>
> **Correctness.** A correctness test ran on 8 H100s, passed, and was then deleted from the branch. It was added in [ef5948e](https://github.com/PrimeIntellect-ai/prime-rl/commit/ef5948e57725dd299db6420a056d8fc0e866305e) and extended to EP4 in [970cb8c](https://github.com/PrimeIntellect-ai/prime-rl/commit/970cb8c8b1bf80ad99097da5270a42af6b8be9cd). For the final code it was restored in [580c780](https://github.com/PrimeIntellect-ai/prime-rl/commit/580c7805f683e69ce7ded312ec5c603c93be3fae) and ran in [b8021b2](https://github.com/PrimeIntellect-ai/prime-rl/commit/b8021b29fa01a0d185a0dec670711b1f68c328fe), where all 12 cases pass. It runs one MoE layer with a shared expert under FSDP with the FP8 all-gather against an fp32 reference of the same layer, at EP8 and at EP4 (two FSDP ranks shard each EP rank's experts, and their gathered FP8 blocks and scales equal the cast of the whole weight bit for bit), in eager and compiled mode, under AC none, full and selective, including a rank with no tokens and a rank that receives no rows. The largest relative errors are 2.4e-2 (output), 3.0e-2 (input gradient), 7.7e-2 (router), 6.2e-2 and 6.7e-2 (expert weights) and 4.6e-3 (bf16 shared expert), and each tensor must stay within 1.5x of its largest measured error.
>
> **FP8 rounding ties.** A bf16 checkpoint makes the fp32 masters bf16-exact, and 0.22 to 0.32% of Qwen3-30B-A3B's expert weights (in 17 to 21% of the 128 x 128 blocks) then sit exactly on an FP8 rounding midpoint. Cast straight from the fp32 master, any nonzero update breaks those ties toward the update: at an update of 1e-9, 0.15 to 0.19% of the FP8 codes flip and the quantized weight moves 1485 to 1739x lr along the update, and SFT at lr 1e-6 drifted up to 2.80 in loss from bf16 within 20 steps. [68bed2d](https://github.com/PrimeIntellect-ai/prime-rl/commit/68bed2d4bc532acf8652a151bdf525cc887e9dbd) rounds the master to bf16 inside the cast kernel, so the FP8 blocks are the cast of the bf16 weight that the bf16 path all-gathers. With the shipped one-rank balanced routing the FP8 loss is then 0.079 from bf16 at step 1 (before any update) and about 0.10 from it over 20 steps (at step 13); with spread routing the largest gap, 0.111, is at step 1. A permanent GPU test pins that the cast of an fp32 master equals the cast of its bf16 rounding and that a 1e-9 update flips no FP8 code.
>
> - `fp8_all_gather = true` is required with `backend = "fused_gather"` and only valid with it. The flag is redundant but keeps the FP8 weight all-gather visible in the config.
> - The FP8 compute requires `dispatch.type = "copy_engine"` (so EP > 1), SM90, hidden size and expert width that are multiples of 128, equal shards of whole experts and no expert LoRA.
> - `model.offload = "full"` and HSDP (`dp_replicate > 1`) have not been tested with `fp8_all_gather`.
>
> Speed is baseline/arm; below 1 is slower. Layer rows: one compiled Qwen3-30B-A3B-shaped MoE layer under FSDP, forward plus backward, EP8, 5 interleaved rounds of 20 iterations. SFT row: 24 layers, spread routing, fixed length 8192, full AC, per-run medians of steps 3 to 20 (bf16 copy_engine 0.876 and 0.879 s, FP8 0.881 and 0.889 s, default 1.091 and 1.091 s).
>
> | measurement | bf16 copy_engine / FP8 | default / FP8 |
> |---|---|---|
> | layer, 8192 tokens/GPU, no AC | 0.895 | 1.173 |
> | layer, 8192 tokens/GPU, shared expert, full AC | 0.893 | 1.353 |
> | layer, 16384 tokens/GPU, no AC | 1.039 | 1.720 |
> | layer, 16384 tokens/GPU, shared expert, full AC | 1.035 | 2.034 |
> | SFT step (run 1, run 2) | 0.995, 0.988 | 1.239, 1.227 |
>
> At 8192 tokens/GPU the FP8 layer's compute kernels sum to less than bf16's in traces of both arms (4.11 to 4.19 ms against 4.28 to 4.39 ms per step), so its longer step is not kernel time. Under the profiler the FP8 step's CPU-side span is also longer (10.9 to 12.0 ms against 9.4 to 9.7 ms) and its NCCL kernels wait longer; how much of the untraced 1 ms gap each accounts for was not separated.
>
> The tables, the traces' summary, the tie counts and the commands are in `benchmarks/scripts/copy_engine/results_fp8.md`, added in [a38345c](https://github.com/PrimeIntellect-ai/prime-rl/commit/a38345cbb43d9b6ce30da892878bcbaeee21451c) and updated in [842f85f](https://github.com/PrimeIntellect-ai/prime-rl/commit/842f85fb744108448653dc67637eaf099451ac99).
