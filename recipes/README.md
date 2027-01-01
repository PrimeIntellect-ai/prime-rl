# Recipes

Configs for frontier models, one folder per model. Every recipe composes a model config, a compute
overlay and a data overlay:

```
recipes/
├── <model>/
│   ├── rl.toml              # RL model layer
│   ├── sft.toml             # SFT model layer
│   ├── infer.toml           # inference model layer (some models)
│   ├── gpu/rl/<hw>.toml     # RL compute overlay
│   ├── gpu/sft/<hw>.toml    # SFT compute overlay
│   └── gpu/infer/<hw>.toml  # inference compute overlay
└── data/
    ├── rl/<domain>.toml
    └── sft/<domain>.toml
```

The RL recipes have three layers:

1. `<model>/rl.toml`: the model definition: the model and its inference engine settings that do
   not depend on hardware (context length, parsers, prefix caching), and its optimizer.
2. `<model>/gpu/rl/h200.toml`: the compute overlay (`b300.toml` for B300, `h100.toml` for H100 80GB;
   its header gives the node counts): trainer nodes and parallelism, and the inference layout.
3. `data/rl/<domain>.toml`: one representative data overlay per domain, updated as models get
   stronger:
   - `swe.toml`: ScaleSWE with the bash harness, eval on SWE-bench Verified.
   - `tool-use.toml`: general-agent tiers 3-4 with native tool calls, eval on 128 held-out tasks.
   - `math.toml`: INTELLECT-3 math, eval on AIME 2025, for functional tests.
   - `fake.toml`: no data; runs the trainer alone (see [Fit a trainer](#fit-a-trainer)).

```bash
uv run rl @ recipes/<model>/rl.toml @ recipes/<model>/gpu/rl/h200.toml @ recipes/data/rl/swe.toml \
    --slurm.partition <partition> --output-dir <shared-dir>
```

Every recipe runs at 256k context, or at the model's native maximum when that is shorter:
GLM-4.5-Air, INTELLECT-3.1 and Muse Glimmer 30B run at 128k, and MiniMax-M2.5 at 192k. GLM-5.3 runs
at 128k because its overlays do not fit 256k yet.

Trainer fits: trainer only, fake 256k samples, random weights, balanced MoE routing, 8x H200 nodes.
Every fit uses Muon, ep 8 (MoE models), cp 8, and the default optimizer offload, full activation
checkpointing and activation offloading.

| Model | Trainer nodes | Throughput | Throughput per GPU | Peak memory | Notes |
|---|---|---|---|---|---|
| [Muse Glimmer 30B](muse-glimmer-30b/rl.toml) | 1 | 12.5k tok/s | 1,569 tok/s | 52.2 GiB (reserved) | lots of headroom |
| [Qwen3.8 27B](qwen3.8-27b/rl.toml) | 1 | 8.7k tok/s | 1,084 tok/s | 73.2 GiB (reserved) | |
| [Qwen3.8 Flash Next](qwen3.8-flash-next/rl.toml) | 3 | 39.1k tok/s | 1,629 tok/s | 109.3 GiB allocated | 2 nodes ran out of memory |
| [Qwen4-35B-A3B](qwen4-35b-a3b/rl.toml) | 1 | 21.3k tok/s | 2,668 tok/s | 77.0 GiB allocated | |
| [GLM-5.3 Flash](glm-5.3-flash/rl.toml) | 6 | 61.0k tok/s | 1,270 tok/s | 94.6 GiB allocated | 4 and 5 nodes ran out of memory |
| [GLM-5.3](glm-5.3/rl.toml) | 6 | 29.0k tok/s | 604 tok/s | 83.0 GiB allocated | `gpu/rl/h200_10nodes.toml`: fake 128k samples, FP8 dense layers and experts, full offload, no activation offloading, Sign-SGD; with real weights and 4 micro batches per rank 38.0k tok/s, 83.8 GiB |
| [Qwen3.6-35B-A3B](qwen3.6-35b-a3b/rl.toml) | 1 | 25.9k tok/s | 3,240 tok/s | 65.4 GiB allocated | cp 4, as set in this model's overlay |
| [DeepSeek-V4-Flash](deepseek-v4-flash-0731/rl.toml) | 4 | 56.7k tok/s | 1,772 tok/s | 109.1 GiB allocated | FP8 trainer and inference, also on B300 (MXFP8); `gpu/rl/b200.toml` is 8 + 8 nodes, scaled down from a long B200 run |
| [DeepSeek-V4.1-Flash](deepseek-v4.1-flash/rl.toml) | 7 | 59.8k tok/s | 1,068 tok/s | 130.8 GiB allocated | FP8 routed experts, bf16 dense layers, Sign-SGD, cp 8, frozen Engram tables; 139.9 GiB reserved, so little headroom |
| [Nemotron 3.5 Super](nemotron-3.5-super/rl.toml) | 4 | | | | verified on Model Factory H100 (`general-agent` RL + `math` SFT) and dedicated clusters |
| [Inkling 2 Small](inkling-2-small/rl.toml) | 6 | 20.3k tok/s | 424 tok/s | 107.6 GiB allocated | real weights, FP8 routed experts, full offload, Sign-SGD, no activation offloading; verified on `i3_math` and `prebuilt-harbor` RL |
| [Inkling 2 Mini](inkling-2-mini/rl.toml) | 1 | 7.0k tok/s | 873 tok/s | 59.8 GiB allocated | real weights, AdamW, no activation offloading |

"Reserved" includes PyTorch's allocator cache, so real use is lower; "allocated" is the peak of
live tensors (`perf/peak_allocated_memory`). Both include memory outside the allocator (NCCL, CUDA
context). The inference configs are not fitted yet. [ScaleSWE RL](#scaleswe-rl) lists the recipes that
ran on real weights and data.
The models not tested in this layout take their settings from the configs named in their overlay
headers.

GLM-5.3 Flash also has H100 overlays, on 4 trainer nodes with full CPU offload and Muon (~1.2 TiB of
host RAM per trainer node). Its trainer fit ran on H200 with PyTorch capped at 72 GiB: 39.9k tok/s
(1,247 per GPU), 78.9 GiB peak reserved. Its inference serves online FP8, since the bf16 checkpoint
does not fit on one H100 node, and is not fitted yet.

H100 80GB RL and SFT overlays exist for Qwen3.6-35B-A3B, Muse Glimmer 30B, Qwen3.8 27B and Inkling 2
Mini; the SFT overlays reuse the RL trainer layout and are not tested as SFT.
They keep the 1+1 node count, use cp 8 on the trainer (with activation offloading except Inkling 2
Mini, which keeps it off), and fit inference in 80 GB (Inkling 2 Mini uses TP2 × DP4 instead of DP8
to leave KV headroom). Measured runs: Qwen3.6-35B-A3B (math, 5 steps, Model Factory): 61.9 GiB peak
allocated, 2.0-2.3k tok/s per GPU; Inkling 2 Mini (math, H200 SM90 with inference capped at
`gpu_memory_utilization = 0.50` to simulate 80 GB): 71.2 GiB peak allocated (77.8 GiB reserved),
17.1k tok/s (2.1k per GPU), mismatch KL 0.0012 without router replay, ~5.1-5.5k decode tok/s per
inference node.

## Verified Platform Runs

Representative completed or long-running production runs on Model Factory / Prime Research clusters:

| Recipe | Workload | Hardware | Steps | Run |
|---|---|---|---|---|
| `qwen3.6-35b-a3b` | `scaleswe` RL | H100 (On-Demand) | 12/12 | [sfcfywchzd82nf04i099h11w](https://app.primeintellect.ai/dashboard/training/sfcfywchzd82nf04i099h11w/overview) |
| `qwen3.6-35b-a3b` | `scaleswe` RL | Dedicated | 2000/2000 | [tcp4o22q6ufrpfqkeb0cjp6c](https://app.primeintellect.ai/dashboard/training/tcp4o22q6ufrpfqkeb0cjp6c/overview) |
| `qwen3.6-35b-a3b` | `general-agent` RL | Dedicated | 500/500 | [qzseid0jrc72j1pk5qgcxqmq](https://app.primeintellect.ai/dashboard/training/qzseid0jrc72j1pk5qgcxqmq/overview) |
| `inkling-2-mini` | `scaleswe` RL | H100 (On-Demand) | 5/5 | [llbf88rk4b6xvof3nrn5vwu0](https://app.primeintellect.ai/dashboard/training/llbf88rk4b6xvof3nrn5vwu0/overview) |
| `qwen3.8-27b` | `general-agent` RL | Dedicated | 260/500 | [hvadghmjnsyaae6w26n3km6l](https://app.primeintellect.ai/dashboard/training/hvadghmjnsyaae6w26n3km6l/overview) |
| `qwen3.8-27b` | `math` RL | Dedicated | 5/5 | [x5unx9xl7ke7o8gt33ap4mv7](https://app.primeintellect.ai/dashboard/training/x5unx9xl7ke7o8gt33ap4mv7/overview) |
| `qwen3.8-flash-next` | `scaleswe` RL | H200 | 899/1000 | [wipi6lp4s3bb5ozdkr9ejw17](https://app.primeintellect.ai/dashboard/training/wipi6lp4s3bb5ozdkr9ejw17/overview) |
| `muse-glimmer-30b` | `math` RL | Dedicated | 5/5 | [wwbbyzndpywiic45l14wuvxc](https://app.primeintellect.ai/dashboard/training/wwbbyzndpywiic45l14wuvxc/overview) |
| `nemotron-3.5-super` | `math` SFT | H100 (On-Demand) | 5/5 | [zedgkux052taojjt52f7mf3r](https://app.primeintellect.ai/dashboard/training/zedgkux052taojjt52f7mf3r/overview) |
| `nemotron-3.5-super` | `general-agent` RL | H100 (On-Demand) | 5/5 | [nlhst8lb1svujiapngq1jd2t](https://app.primeintellect.ai/dashboard/training/nlhst8lb1svujiapngq1jd2t/overview) |
| `nemotron-3.5-super` | Dedicated SFT/RL | Dedicated | 2768/2768 | [wq2yb00um9j5s6u5k211hbnq](https://app.primeintellect.ai/dashboard/training/wq2yb00um9j5s6u5k211hbnq/overview) |
| `glm-5.3-flash` | `prebuilt-harbor` RL | H200 | 196/300 | [b4dze1p706plgf3wrq9hqtrp](https://app.primeintellect.ai/dashboard/training/b4dze1p706plgf3wrq9hqtrp/overview) |
| `glm-4.5-air` | `scaleswe` RL | H200 | 40/40 | [ltn1722o0kl2kki0yig9fp4h](https://app.primeintellect.ai/dashboard/training/ltn1722o0kl2kki0yig9fp4h/overview) |
| `inkling-2-small` | `i3_math` RL | H200 | 20/20 | [p8vn4zz36rj7rvtzibeaark4](https://app.primeintellect.ai/dashboard/training/p8vn4zz36rj7rvtzibeaark4/overview) |
| `deepseek-v4-flash-0731` | `terminal-lego` / `swelego` | H200 | 5/5 | [eahecw26wsk088d6oahw7fv0](https://app.primeintellect.ai/dashboard/training/eahecw26wsk088d6oahw7fv0/overview) |
| `minimax-m2.5` | `math` SFT | H100 (On-Demand) | 5/5 | [hvrwo3yn9d93l5pm7i4xzbv1](https://app.primeintellect.ai/dashboard/training/hvrwo3yn9d93l5pm7i4xzbv1/overview) |
| `nemotron-3.5-lightning` | `koa-lightning` / `tmax` RL | Dedicated (16–64 GPUs) | 200/200 | [l6ncanfox32yv2eqwiz2zjvn](https://app.primeintellect.ai/dashboard/training/l6ncanfox32yv2eqwiz2zjvn/overview) |
| `qwen3.5-9b` | Robotics RL & SFT | H100 (On-Demand) | 100/100 | [eovefpbh6f1wuqz6j9bxpi1i](https://app.primeintellect.ai/dashboard/training/eovefpbh6f1wuqz6j9bxpi1i/overview) |
| `qwen3.5-4b` | `swesmith-py-train` RL | Dedicated (2 GPUs) | 60/60 | [d6lk1rr84hw76a74tg0u78bz](https://app.primeintellect.ai/dashboard/training/d6lk1rr84hw76a74tg0u78bz/overview) |
| `qwen3.5-2b` | `procworld-train` RL | Dedicated (2 GPUs) | 40/40 | [bpo416cfsurx79owok91nxhi](https://app.primeintellect.ai/dashboard/training/bpo416cfsurx79owok91nxhi/overview) |
| `qwen3.5-0.8b` | `gsm8k` RL | H100 (On-Demand, 2 GPUs) | 10/10 | [pz0fw691nk0ykhojnybpqh25](https://app.primeintellect.ai/dashboard/training/pz0fw691nk0ykhojnybpqh25/overview) |
| `gpt-oss-20b` | `point` RL (LoRA) | Dedicated (2 GPUs) | 100/100 | [yflzxj2r1ktskka5cfxbfvt4](https://app.primeintellect.ai/dashboard/training/yflzxj2r1ktskka5cfxbfvt4/overview) |

## Coverage

Each mark links the compute overlay for that model, entrypoint and GPU:

| Model | SFT H100 | SFT H200 | SFT B200 | SFT B300 | RL H100 | RL H200 | RL B200 | RL B300 | Inference H100 | Inference H200 | Inference B200 | Inference B300 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `deepseek-v4-flash-0731` |  | [✓](deepseek-v4-flash-0731/gpu/sft/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/sft/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/sft/b300.toml) |  | [✓](deepseek-v4-flash-0731/gpu/rl/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/rl/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/rl/b300.toml) |  | [✓](deepseek-v4-flash-0731/gpu/infer/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/infer/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/infer/b300.toml) |
| `deepseek-v4.1-flash` |  | [✓](deepseek-v4.1-flash/gpu/sft/h200.toml) |  |  |  | [✓](deepseek-v4.1-flash/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `glm-4.5-air` |  | [✓](glm-4.5-air/gpu/sft/h200.toml) |  |  |  | [✓](glm-4.5-air/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `glm-5.3` |  | [✓](glm-5.3/gpu/sft/h200.toml) |  |  |  | [✓](glm-5.3/gpu/rl/h200.toml), [10 nodes](glm-5.3/gpu/rl/h200_10nodes.toml) |  |  |  | [✓](glm-5.3/gpu/infer/h200.toml) |  | [✓](glm-5.3/gpu/infer/b300.toml), [1 node](glm-5.3/gpu/infer/b300_1node.toml) |
| `glm-5.3-flash` | [✓](glm-5.3-flash/gpu/sft/h100.toml) | [✓](glm-5.3-flash/gpu/sft/h200.toml) |  |  | [✓](glm-5.3-flash/gpu/rl/h100.toml) | [✓](glm-5.3-flash/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `gpt-oss-20b` |  |  |  |  |  | [✓](gpt-oss-20b/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `inkling-2-mini` | [✓](inkling-2-mini/gpu/sft/h100.toml) | [✓](inkling-2-mini/gpu/sft/h200.toml) |  |  | [✓](inkling-2-mini/gpu/rl/h100.toml) | [✓](inkling-2-mini/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `inkling-2-small` |  | [✓](inkling-2-small/gpu/sft/h200.toml) |  |  |  | [✓](inkling-2-small/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `intellect-3.1` |  |  |  |  |  | [✓](intellect-3.1/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `intellect-4` |  | [✓](deepseek-v4-flash-0731/gpu/sft/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/sft/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/sft/b300.toml) |  | [✓](deepseek-v4-flash-0731/gpu/rl/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/rl/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/rl/b300.toml) |  | [✓](deepseek-v4-flash-0731/gpu/infer/h200.toml) | [✓](deepseek-v4-flash-0731/gpu/infer/b200.toml) | [✓](deepseek-v4-flash-0731/gpu/infer/b300.toml) |
| `minimax-m2.5` |  | [✓](minimax-m2.5/gpu/sft/h200.toml) |  |  |  | [✓](minimax-m2.5/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `muse-glimmer-30b` | [✓](muse-glimmer-30b/gpu/sft/h100.toml) | [✓](muse-glimmer-30b/gpu/sft/h200.toml) |  |  | [✓](muse-glimmer-30b/gpu/rl/h100.toml) | [✓](muse-glimmer-30b/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `nemotron-3.5-lightning` |  |  |  |  |  | [✓](nemotron-3.5-lightning/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `nemotron-3.5-super` |  | [✓](nemotron-3.5-super/gpu/sft/h200.toml) |  |  |  | [✓](nemotron-3.5-super/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `qwen3-235b-a22b` |  |  |  | [✓](qwen3-235b-a22b/gpu/sft/b300.toml) |  |  |  |  |  |  |  |  |
| `qwen3.5-0.8b` |  |  |  |  | [✓](qwen3.5-0.8b/gpu/rl/h100.toml) |  |  |  |  |  |  |  |
| `qwen3.5-2b` |  |  |  |  | [✓](qwen3.5-2b/gpu/rl/h100.toml) |  |  |  |  |  |  |  |
| `qwen3.5-4b` |  |  |  |  | [✓](qwen3.5-4b/gpu/rl/h100.toml) |  |  |  |  |  |  |  |
| `qwen3.5-9b` | [✓](qwen3.5-9b/gpu/sft/h100.toml) |  |  |  | [✓](qwen3.5-9b/gpu/rl/h100.toml) |  |  |  |  |  |  |  |
| `qwen3.6-35b-a3b` | [✓](qwen3.6-35b-a3b/gpu/sft/h100.toml) | [✓](qwen3.6-35b-a3b/gpu/sft/h200.toml) |  |  | [✓](qwen3.6-35b-a3b/gpu/rl/h100.toml) | [✓](qwen3.6-35b-a3b/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `qwen3.8-27b` | [✓](qwen3.8-27b/gpu/sft/h100.toml) | [✓](qwen3.8-27b/gpu/sft/h200.toml) |  |  | [✓](qwen3.8-27b/gpu/rl/h100.toml) | [✓](qwen3.8-27b/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `qwen3.8-flash-next` |  | [✓](qwen3.8-flash-next/gpu/sft/h200.toml) |  |  |  | [✓](qwen3.8-flash-next/gpu/rl/h200.toml) |  |  |  |  |  |  |
| `qwen4-35b-a3b` | [✓](qwen4-35b-a3b/gpu/sft/h100.toml) | [✓](qwen4-35b-a3b/gpu/sft/h200.toml) |  |  | [✓](qwen4-35b-a3b/gpu/rl/h100.toml), [2 nodes](qwen4-35b-a3b/gpu/rl/h100_2nodes.toml) | [✓](qwen4-35b-a3b/gpu/rl/h200.toml) |  |  |  |  |  |  |

[INTELLECT-4](intellect-4/) shares the DeepSeek V4 Flash GPU overlays. Its `intellect-4` renderer
accepts `depth` values of `low`, `high`, `max` (default) or a positive number. For chat requests,
set `chat_template_kwargs.depth`.

GLM-5.3 and Qwen4-35B-A3B each have a second RL overlay as an exception to rule 5 until full offload
runs Muon (#4834): GLM-5.3 has `gpu/rl/h200.toml` (16 trainer, 16 inference) and
`gpu/rl/h200_10nodes.toml` (6 trainer, 4 inference, Sign-SGD); Qwen4-35B-A3B has `gpu/rl/h100.toml`
(2 trainer, 2 inference, Muon) and `gpu/rl/h100_2nodes.toml` (1 trainer, 1 inference, full offload +
AdamW).

GLM-5.3 also has a second B300 inference overlay, another exception to rule 5: `gpu/infer/b300.toml` (1 prefill, 1
decode node) is the default, and `gpu/infer/b300_1node.toml` serves from a single node.

## Design rules

Every recipe follows these rules:

1. **Minimal and balanced.** An RL compute overlay uses the fewest nodes of its GPU type that fit
   the model at its context, and enough inference nodes that a trainer step and an inference step
   take about the same time (1:1). For example, the DeepSeek-V4-Flash B200 trainer is one 8-node
   FSDP island. To scale up, add replicas: trainer islands (`trainer.model.dp_replicate`) and
   inference replicas. An SFT overlay uses the fewest nodes that fit.
2. **One model per family and size.** When a newer model of a family arrives at the same size (for
   example Qwen3.6-35B-A3B after Qwen3-30B-A3B), add its recipe and remove the older recipe in the
   same PR. Also remove the older model from the Models & Recipes table in the top-level `README.md`.
3. **Tested optimizers, Muon where pretrained.** Model layers keep the optimizer settings they were
   tested with, and leave router replay at the trainer default (off). Use Muon for a model that is
   known to be pretrained with Muon: DeepSeek-V4-Flash, GLM-4.5-Air, INTELLECT-3.1 (GLM-4.5-Air
   base), GLM-5.3, GLM-5.3 Flash, Qwen3.8 Flash Next and Qwen4-35B-A3B. Muon also keeps less optimizer state than
   AdamW. Sign-SGD (Inkling 2 Small, GLM-5.3 SFT and the GLM-5.3 10-node RL overlay) only saves
   memory; replace it when an overlay fits without it.
4. **256k context.** Every recipe runs at 256k, or at the model's native maximum when that is
   shorter. A model whose overlays do not fit 256k yet runs at the longest context that fits
   (GLM-5.3: 128k). Compute overlays do not change the context length.
5. **One config per role and GPU type.** Each model has at most one model layer per entrypoint
   (`rl.toml`, `sft.toml`, `infer.toml`) and one compute overlay per entrypoint and GPU type. Update
   the [coverage grid](#coverage) when you add one. GLM-5.3 is an exception for now (see the note
   under the grid).

## Inference pre-flights

An inference recipe composes `<model>/infer.toml` (the model, context length, KV cache and
parsers) with a compute overlay from `<model>/gpu/infer/`. It checks that a cluster can serve the
model before a run:

```bash
uv run inference @ recipes/<model>/infer.toml @ recipes/<model>/gpu/infer/h200.toml
```

- [`deepseek-v4-flash-0731`](deepseek-v4-flash-0731/gpu/infer): one DEP8 node with online FP8 on
  H200, and P/D inference on 4 DEP8 nodes with online MXFP8 on B200 and B300.
- [`glm-5.3`](glm-5.3/gpu/infer): P/D-disaggregated GLM-5.3, FP8 on 6 H200 nodes, and online NVFP4 experts on 2 B300
  nodes (one DEP8 prefill, one DEP8 decode) or, with `b300_1node.toml`, on one DEP8 node.

## ScaleSWE RL

Real weights, `data/rl/swe.toml` (batch 128, group 8), steady steps after warm-up:

| Model | Trainer + inference | Step time | Trainer waiting | Decode per inference node | Peak allocated | Mismatch KL |
|---|---|---|---|---|---|---|
| Muse Glimmer 30B | 1 (cp 4) + 1 (TP2 × DP4) | 12-14 min | ~65% | 13.5k tok/s | 48 GiB | 0.0003 |
| Muse Glimmer 30B | 1 (cp 4) + 2 (TP2 × DP4) | ~7 min (3-16) | 0-60% | 14k tok/s | 60 GiB | 0.0003 |
| GLM-5.3 Flash (previous overlay, before P/D) | 6 (cp 8) + 6 (DEP8), 600 episodes in flight | 12.5-17 min | ~80% | 1.2-1.5k tok/s | 91 GiB | 0.006 (run without router replay; ~0.0004 with it, offline on the same rollouts) |
| Qwen3.8 Flash Next | 3 (cp 8) + 3 (DEP8), 768 episodes in flight | 15-35 min (median ~21) | ~85% | 1.5-4k tok/s | 98 GiB | 0.0035 |
| Qwen4-35B-A3B | 1 (cp 8) + 1 (DEP8, FI1S + CuteDSL + MTP=2 + CUDA GDN) | 4-7.5 min | 66-85% | 12-24k tok/s (SWE) / 55-71k (Math) | 87.0 GiB | 0.0014-0.0017 (run with router replay) |
| GLM-5.3 | 6 (cp 8) + 4 (P/D: 2 prefill + 2 decode nodes), 64 episodes in flight | 1-1.6 h | 91-95% | 0.8-1k tok/s per decode node | 85 GiB | 0.0032-0.0035 (run with router replay) |
| Qwen3.8 27B | 1 (cp 8, no AC offload) + 1 (TP2 × DP4) | 1-2.5 h | 85-90% | 3k tok/s | 52 GiB | 0.0001 |
| Inkling 2 Mini | 1 (cp 8, no AC offload) + 1 (DP8) | 4.5-6 min | 64-80% | 3.5k tok/s | 67 GiB | 0.0005 (run with router replay) |

The hybrid linear-attention and Mamba models decode several times slower per inference node than
Muse, so their trainers wait for rollouts most of each step; they need more inference nodes per
trainer node. GLM-5.3 Flash needs a cap on episodes in flight (600 here): at 1,536 its small KV cache
(0.9M tokens per DP rank) filled, preempted ~17k requests and doubled the step time.
GLM-5.3 (`gpu/rl/h200_10nodes.toml`) is bound by inference too: its 4 inference nodes finish about 2
episodes a minute (43-60 turns and 43-70k tokens each), so a second P/D replica should roughly halve the
step time. Its mismatch KL was 0.0137 without router replay and 0.0051 with it; keeping the attention
projections that one side cannot run in FP8 in BF16 on both sides brought it to 0.0032-0.0035. The recipe
leaves router replay off; pass `--trainer.enable-router-replay` to turn it on.

## Inference layout

Muse Glimmer 30B on math (real weights, ~170 prompt and ~14k output tokens per sample), one 8x H200
inference node, decode throughput in the first minutes of decode, no preemptions:

| Layout | Requests in flight | Decode per node | Decode per GPU | Peak KV cache use |
|---|---|---|---|---|
| TP8 | ~270 (adaptive) | 12.6k tok/s | 1,580 tok/s | 56% |
| TP8 | 512 | 16.0k tok/s | 2,000 tok/s | 49% |
| TP2 × DP4 | 2,048 | 44.7k tok/s | 5,590 tok/s | 49% |

Decode reads every sequence's KV cache each step, and Muse has 2 KV heads: TP above 2 makes several
GPUs read the same heads, and TP8 adds two 8-way all-reduces per layer. More, smaller engines with
many requests in flight decode much faster per GPU.


Inkling 2 Small (TP8 + EP, online FP8 experts, 32k window, one node, synthetic agentic load):

| max_num_seqs / batched tokens / GPU memory | KV cache | 128 sessions | 192 sessions |
|---|---|---|---|
| 32 / 2,048 / 0.72 (source config) | 242k tokens | 1.4k tok/s, 23 s | – |
| 256 / 8,192 / 0.85 | 97k tokens | 2.4k tok/s, 10 s | collapses (1.0k at 256) |
| **128 / 4,096 / 0.85** | 201k tokens | 2.5k tok/s, 10 s | 2.5k tok/s, 16 s |

Inkling 2 Mini (bf16 experts, 270k window, 128 seqs / 4,096 batched tokens / 0.85, routed experts
returned as for router replay, one node, synthetic agentic load):

| Layout | KV cache per node | 256 sessions | 512 sessions |
|---|---|---|---|
| **DP8 (8 engines of 1 GPU)** | 9.2M tokens | 5.8k tok/s, 8 s | 4.3k tok/s, 20 s |
| TP2 × DP4 | 9.0M tokens | 5.3k tok/s, 9 s | 4.7k tok/s, 18 s |
| DEP8 | 14.4M tokens | 3.5k tok/s, 15 s | 5.0k tok/s, 22 s |

At 512 sessions the DP8 and TP2 caches fill: prefix-cache hits fall and the engines re-prefill whole
contexts. TP2 holds about as much KV per node as DP8, since its short-convolution pages outgrow the
attention pages. Loading Mini at TP above 1 needs the fused `qkvr` alignment-shard fix (#4819, merged).

GLM-5.3 (online FP8 from the BF16 weights, 128k window, synthetic multi-turn agentic load with sessions up to
128k tokens), decode throughput per replica:

| Layout | Nodes | KV cache per rank | 32 sessions | 64 sessions |
|---|---|---|---|---|
| DEP16 | 2 | 335k tokens | 564 tok/s, 2.0 turns/s | 507 tok/s, 1.8 turns/s |
| **P/D: prefill DEP16 + decode DEP16** | 2 + 2 | 328k (prefill), 349k (decode) | 908 tok/s, 3.2 turns/s | 1,189 tok/s, 4.5 turns/s |

In DEP16 every prefill stalls the decode of all 16 ranks. P/D decodes about as much per node with 2-4x lower
inter-token latency. Both collapse once the KV cache or the prefill prefix cache overflows: DEP16 fell to 173 tok/s at
128 sessions, and P/D degrades above ~80 sessions, so `gpu/rl/h200_10nodes.toml` caps episodes in flight at 64.

GLM-5.3 on B300 (online quantization from the BF16 weights, 128k window, recorded multi-turn agentic sessions with
about 65k prompt tokens per turn), output tok/s per GPU in a first run and a repeat on fresh engines:

| Layout | Nodes | Experts | GPU memory utilization | 10 sessions per GPU | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|
| DEP8 | 1 | MXFP8 | 0.74 | 337 / 338 | 85 / 65 | | |
| DEP8 (`gpu/infer/b300_1node.toml`) | 1 | NVFP4 | 0.74 | 396 / 397 | 634 / 636 | | 131 |
| P/D: prefill DEP8 + decode DEP8 | 1 + 1 | MXFP8 | 0.74 + 0.78 | 304 / 321 | 46 / 48 | | |
| P/D, KV read-back | 1 + 1 | NVFP4 | 0.74 + 0.78 | 406 / 405 | 358 / 241 | | |
| P/D, KV read-back | 1 + 1 | NVFP4 | 0.90 | | 724 / 722 | | 168 |
| P/D, KV read-back, Mooncake on prefill | 1 + 1 | NVFP4 | 0.90 | | | 757 | 603 / 494 |
| The same with the BLHNC KV layout | 1 + 1 | NVFP4 | 0.90 | | | 808 / 813 | 751 / 757 |
| **The same with 2% of decode's cache kept free** (`gpu/infer/b300.toml`) | 1 + 1 | NVFP4 | 0.90 | 404 | 720 | 820 / 819 | 845 / 839 |

The KV cache decides. Prefill's prefix cache overflows at 20 sessions per GPU at 0.74 and at 30 at 0.90, where turns
then wait over a minute for prefill; the Mooncake store brings that below 1 s. Decode's cache is full from 25 on, and
it fetches dropped sessions from prefill again. In vLLM's default layout here a fetch has a piece per layer and block,
and starting it stalls all eight GPUs for 25 ms on average at 30 sessions per GPU; `VLLM_KV_CACHE_LAYOUT=BLHNC` makes
that 1 ms. Decode also evicts running turns and computes them again; `watermark = 0.02` stops that. One node holds 20
sessions per GPU at 0.74 and overflows at 30; returning the routed experts for router replay costs it 1-2%, with
vLLM's own return or with `routed_experts_in_kv_cache`. On two nodes the latter costs 2-3%.

GLM-5.3 Flash (BF16, ScaleSWE-like multi-turn load: ~40 turns, contexts of 38k tokens on average,
tool waits), per GPU with prefill GPUs included:

| Layout | Router replay | Sessions per GPU | Turns/s | Decode tok/s | Turn p50 / p90 | ITL |
|---|---|---|---|---|---|---|
| DEP8 per node, 0.85 (previous overlay) | on | 12.5 | 0.33 | 155 | 28 / 64 s | 71 ms |
| DEP8 per node, 0.90 | off | 20 | 0.46 | 222 | 31 / 76 s | 81 ms |
| **P/D, 1 prefill + 2 decode nodes, 0.90, bidirectional KV** | off | 25 | **1.14** | 560 | 14 / 33 s | 34 ms |
| P/D, 1 prefill + 2 decode nodes, 0.90, bidirectional KV | off | 30 | 1.26 | 625 | 16 / 37 s | 36 ms |

DEP8 runs out of KV cache above ~13 sessions per GPU, because sessions waiting on tools keep their
prefix caches. With P/D, prefill reads each session's previous turn back from decode instead of
recomputing it, and decode KV becomes the limit. Those reads don't work with router replay, so the
P/D overlay runs without it.

## SFT

SFT recipes have the same three layers: `<model>/sft.toml` (model, renderer, optimizer, sequence
length), `<model>/gpu/sft/<hw>.toml` (trainer nodes, parallelism, offload, precision, batch) and a
data overlay from `data/sft/`:

```bash
uv run sft @ recipes/<model>/sft.toml @ recipes/<model>/gpu/sft/h200.toml @ recipes/data/sft/math.toml --slurm.partition <partition> --output-dir <shared-dir>
```

`data/sft/math.toml` trains on the math split of `PrimeIntellect/INTELLECT-3-SFT-10K`, and
`data/sft/fake.toml` runs 3 steps on fake samples of the model's sequence length.

Most SFT overlays reuse the trainer setups fitted for RL and are not tested as SFT. These ran:

- `deepseek-v4-flash-0731/gpu/sft/h200.toml`: the 32 H200 node layout (cp 8, ep 16) of a 256k Muon
  SFT run. `gpu/sft/b200.toml` and `gpu/sft/b300.toml` use the trainer of `gpu/rl/b200.toml` (one
  8-node island, MXFP8) and are not tested as SFT.
- `glm-5.3/gpu/sft/h200.toml`: 8 H200 nodes at 128k.
- `qwen3-235b-a22b/gpu/sft/b300.toml`: 4 B300 nodes at 16k, around 46% MFU on balanced routing (the
  [Max Trainer Throughput Recipe](../docs/scaling.md#max-trainer-throughput-recipe)).

## Fit a trainer

`data/rl/fake.toml` runs the trainer alone on fake 256k samples with random weights and balanced routing:

```bash
uv run rl @ recipes/<model>/rl.toml @ recipes/<model>/gpu/rl/h200.toml @ recipes/data/rl/fake.toml \
    --slurm.partition <partition> --output-dir <shared-dir>
```

MoE models add `--trainer.model.debug.force-balanced-routing`. Multi-node overlays add
`--trainer.data.fake.batch-size <N>` (one micro batch per data-parallel rank); each overlay's header
has the full command. Read tok/s and `perf/peak_allocated_memory` of steps 2+ in the trainer's `metrics.jsonl`; step 1
includes `torch.compile`. `perf/peak_memory` counts the allocator's cache and reads near-full whenever
memory is tight. Keep about 10% of GPU memory free: real routing is uneven and peaks higher than
balanced routing.
