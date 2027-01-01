# Scaling

This page covers how to scale `prime-rl` from a single GPU to a 1000-GPU cluster: single-node and multi-node deployments, FSDP / expert parallelism / context parallelism, and throughput benchmarking. See [Training](training.md) for detailed documentation of the trainer configuration and [Inference](inference.md) for the inference configuration.

## Table of Contents

- [Single-Node vs. Multi-Node Deployment](#single-node-vs-multi-node-deployment)
  - [Single-Node](#single-node)
    - [RL Placement](#rl-placement)
    - [SFT and Torchrun](#sft-and-torchrun)
  - [Multi-Node](#multi-node)
- [Parallelism Knobs](#parallelism-knobs)
  - [FSDP](#fsdp)
  - [Expert Parallelism](#expert-parallelism)
  - [Context Parallelism](#context-parallelism)
  - [Activation Checkpointing and Offloading](#activation-checkpointing-and-offloading)
  - [Optimizer Offloading](#optimizer-offloading)
  - [Muon](#muon)
  - [LM Head Chunking](#lm-head-chunking)
- [Memory-Tight Recipe](#memory-tight-recipe)
- [Max Trainer Throughput Recipe](#max-trainer-throughput-recipe)
- [SLURM](#slurm)
  - [Activation](#activation)
  - [`[deployment]` Block](#deployment-block)
  - [Examples](#examples)
  - [Custom Templates](#custom-templates)
- [Benchmarking](#benchmarking)

## Single-Node vs. Multi-Node Deployment

The `rl`, `sft`, and `inference` entrypoints all accept a `[deployment]` block (`type = "single_node"` or `"multi_node"`) that picks how the trainer / orchestrator / inference processes are placed across hardware. **Single-node** runs locally; **multi-node** currently goes through [SLURM](#slurm) — the launcher writes an sbatch script that places inference replicas, the orchestrator, and the trainer with the right rendezvous endpoints, IPs, ports, and shared-filesystem paths wired in.

### Single-Node

#### RL Placement

`rl` defaults to 1 trainer GPU and 1 inference GPU. To give inference 6 GPUs with data parallelism and the trainer the remaining 2 on an 8-GPU node:

```bash
uv run rl @ rl.toml \
  --deployment.num-infer-gpus 6 \
  --deployment.num-train-gpus 2 \
  --inference.vllm.data-parallel-size 6
```

The launcher allocates GPUs in order from `CUDA_VISIBLE_DEVICES` (or all visible GPUs): inference first, trainer next. To target a specific physical subset, pin `CUDA_VISIBLE_DEVICES` before launching.

For quick A/B ablations on the same node, run two RL instances side-by-side in separate shells, each pinned to half the GPUs and its own ports, and track both in one dashboard:

```bash
# shell 1, GPUs 0–1, default ports
CUDA_VISIBLE_DEVICES=0,1 uv run rl @ rl.toml --run.name exp1

# shell 2, GPUs 2–3, its own inference, env worker pool, rollout and weight broadcast ports
CUDA_VISIBLE_DEVICES=2,3 uv run rl @ rl.toml \
  --inference.server.port 8200 \
  --env-worker-pool-port 7500 \
  --rollout-transport.port 5556 \
  --weight-broadcast.port 8002 \
  --weight-broadcast.metadata-port 5755 \
  --weight-broadcast.manifest-port 6655 \
  --run.name exp2

# watch both side by side
uv run dashboard outputs
```

#### SFT and Torchrun

`uv run sft` handles distributed launch internally. To scale from 1 to N GPUs, set the deployment GPU count (or just let it pick up `WORLD_SIZE`). For non-default layouts, the manual equivalent is:

```bash
uv run torchrun \
  --nproc-per-node 8 \
  --local-ranks-filter 0 \
  src/prime_rl/trainer/sft/train.py @ sft.toml
```

`--local-ranks-filter 0` keeps console output to rank 0 only; per-rank stdout/stderr is still captured in `<run_dir>/logs/latest/trainer/torchrun/`.

### Multi-Node

Multi-node deployments (RL or SFT) are launched via [SLURM](#slurm) — set `[deployment] type = "multi_node"` plus the matching `[slurm]` block, and the launcher writes the sbatch script that places inference, orchestrator, and trainer across the requested nodes with the inter-process wiring set up correctly. See [SLURM § Examples](#examples) for full configs.

## Parallelism Knobs

### FSDP

FSDP2 is the default model sharding strategy. By default the trainer fully shards parameters, gradients, and optimizer state across the data-parallel mesh. Tweakable knobs:

| Knob | Effect |
|---|---|
| `trainer.model.dp_replicate` | Number of dimensions to **replicate** instead of shard. Set to 2 to run 2-way DP replication × FSDP sharding within each replica — useful for very large clusters where pure FSDP communication dominates. |
| `trainer.model.reshard_after_forward` | If `true` (default), parameters are resharded after the forward pass to free memory; the backward pass re-gathers. Set `false` to keep params resident — faster but more memory. |
| `trainer.model.offload` | CPU offloading: `optimizer` (default) offloads optimizer state between steps; `full` offloads gradients, FP32 masters, and optimizer state and runs the optimizer (AdamW or SignSGD) on CPU during backward; `none` disables offloading. |

### Expert Parallelism

EP shards MoE expert weights across the EP mesh, dramatically reducing the FSDP communication volume per layer and improving the training throughput.

`ep` defaults to `"auto"`. At startup it loads the model config to check whether the model is MoE. For MoE models it resolves to the largest degree up to 8 that divides both the FSDP island size (`world_size // dp_replicate`) and `num_experts` and is a multiple of `cp` (1 if none is). For example, 6 GPUs with 128 experts resolve to `ep=2`. For non-MoE models it resolves to 1 (no-op). Set `ep` to an explicit integer to override:

```toml
[trainer.model]
ep = 8  # explicit EP degree; must divide num_experts

[trainer.model.moe.dispatch]
type = "torch"
transport = "bf16"
```

For DeepEP, set `type = "deepep"` and tune `num_sms` in the same dispatch table. Routed-expert precision is selected separately with `[trainer.model.moe.compute]` (`bf16`, `deepgemm_fp8`, or `mxfp8`).

Mega MoE (`type = "mega_moe"`) fuses dispatch, the SwiGLU expert MLP, and combine into one persistent kernel per direction, overlapping the expert-parallel communication with the GEMMs. `precision` selects the expert GEMMs: `bf16` (default, SM90+), `mxfp8` (SM100), `mxfp8_qat` (MXFP8 forward, BF16 backward on the forward's dequantized weights: quantization-aware training, SM100), `fp8` (blockwise FP8 forward and backward, SM90), `fp8_bwd` (BF16 forward, blockwise FP8 backward, SM90), or `nvfp4` (NVFP4 forward with the numerics of vLLM's online `nvfp4_per_token` MoE, MXFP8 backward on the forward's NVFP4 operands, SM100; `four_over_six = true` picks activation block scales with 4/6, and in RL the engines must run that MoE quantization with the same setting), `mxfp4` (MXFP4 expert weights, E8M0 scales per 32 along the input dim rounded up so no value clips, with FP8 activations scaled by a power of two per 128, blockwise FP8 backward on the forward's MXFP4 weights, SM90) or `mxfp4_a16` (the same MXFP4 weights with BF16 activations, BF16 forward and backward); `[trainer.model.moe.compute]` does not apply to those layers. With `precision = "mxfp8"`, `quantized_all_gather = true` makes FSDP all-gather the experts' weights as the MXFP8 operands the kernels read, cast on every all-gather (about as many bytes as BF16); it needs the `gate_up` fusion, and a one-rank FSDP mesh keeps the BF16 all-gather. The kernels come from prime-mega-moe, Prime Intellect's closed-source DeepGEMM fork, built as a `deep_gemm` wheel that replaces the public one (`uv pip install --no-deps <wheel>` after syncing). Without it, selecting `mega_moe` fails at startup with a message naming the missing kernels. Mega MoE needs EP > 1, nvcc 13 on `CUDA_HOME` for the runtime JIT, gated experts without biases, `hidden_size` divisible by 256 and `moe_intermediate_size` by 128 (by 256 with `nvfp4`).

The kernels are persistent grids that synchronize across ranks, so an NCCL kernel on another stream (FSDP all-gathers, gradient reductions) has to fit in the SMs they leave free, or the two deadlock. `num_reserved_sms` is how many SMs they leave free. `NCCL_MAX_CTAS` caps the CTAs (one per SM) a NCCL kernel launches. In the worst case each NCCL kernel uses all `NCCL_MAX_CTAS`, so at most `num_reserved_sms // NCCL_MAX_CTAS` NCCL kernels can run concurrently. FSDP overlaps an all-gather and a reduce-scatter, and HSDP (`dp_replicate > 1`) adds an all-reduce, so the trainer sets `NCCL_MAX_CTAS` to `num_reserved_sms // 2` (`// 3` under HSDP) when it is unset, and refuses to start if it is set higher than that. The default 16 reserved SMs (8 CTAs, 5 under HSDP) are enough for FSDP's collectives; every reserved SM is taken from the GEMMs, so raise `num_reserved_sms` only if NCCL needs more. The symmetric buffer is sized once at startup from `max_tokens_per_rank`, which defaults to a rank's share of the micro batch under context parallelism (`model.seq_len / model.cp` for RL, `data.micro_batch_size * data.seq_len / model.cp` for SFT); a smaller value is rejected at startup.

```toml
[trainer.model.moe.dispatch]
type = "mega_moe"
precision = "bf16"     # or "mxfp8" / "mxfp8_qat" / "nvfp4" (SM100), "fp8" / "fp8_bwd" / "mxfp4" / "mxfp4_a16" (SM90)
num_reserved_sms = 16  # SMs left free for NCCL; NCCL_MAX_CTAS defaults to this // 2 (// 3 under HSDP)

[trainer.env_vars]
CUDA_HOME = "/usr/local/cuda-13.0"
PATH = "/usr/local/cuda-13.0/bin:${PATH}"
```

With `[trainer.model.moe.dispatch.llep]`, Mega MoE (`precision = "bf16"`, `"mxfp4"` or `"mxfp4_a16"` on SM90, `"mxfp8"`, `"mxfp8_qat"` or `"nvfp4"` on SM100) runs least-loaded expert parallelism ([LLEP](https://arxiv.org/abs/2601.17111)): when routing overloads a rank's experts, some of their routes are computed on the least-loaded ranks, which receive a copy of those experts' weights over NVLink (with MXFP4, MXFP8 or NVFP4, the owner's quantized weights and scales). Every rank plans on the GPU from all ranks' per-expert counts (no host sync, no recompiles as the routing changes), and the weight copies overlap with the expert computation. Outputs are bitwise identical to plain Mega MoE and expert gradients are as accurate. Because the plan bounds what a rank receives, the symmetric buffers are several times smaller than plain Mega MoE's; `chunk_tokens` runs long sequences in several calls over a buffer sized for one chunk. With LLEP, `num_reserved_sms` defaults to 32, since the weight copies run next to the grid. It needs the prime-mega-moe build with LLEP support.

```toml
[trainer.model.moe.dispatch.llep]
alpha = 1.05       # a rank is full at alpha x the mean routes per rank
min_chunk = 1024   # fewest routes worth copying an expert's weights for
lam = 1.1          # below this busiest/mean rank load, nothing moves
max_foreign = 8    # experts a rank can compute for others (weights + fp32 gradients of memory each)
max_recv = 1.3     # routes a rank's buffers hold, as a multiple of its own routes
chunk_tokens = 16384  # optional: tokens per rank per kernel call (long sequences)
```

The `torch` dispatch runs LLEP on the gathered experts too: with `model.moe.compute.backend = "gathered"` (BF16) on every MoE layer and the expert-parallel group inside one node, `[trainer.model.moe.dispatch.llep]` plans the same way, dispatches every route to the rank that computes it, and pushes the moved experts' weights to their helpers on the copy engines (no SMs) as the layer starts; each grouped GEMM runs once on the rank's own experts and once on the experts it holds for others. Outputs and gradients are those of the same routes computed on the experts' own ranks, and a moved expert's weight gradient is summed in fp32 and rounded once. It runs with or without `copy_engine = true`, and needs the prime-mega-moe build with LLEP support and a CUDA 13.0 driver. `alpha` defaults to 1.0 here, since the busiest rank's GEMMs set the layer time; `max_recv` and `chunk_tokens` are Mega MoE's.

```toml
[trainer.model.moe.dispatch]
type = "torch"
token_copies = "per_rank"
copy_engine = true

[trainer.model.moe.dispatch.llep]
max_foreign = 8    # experts a rank can compute for others (bf16 weights + fp32 gradients of memory each)
```

### Context Parallelism

CP shards a single sequence across multiple GPUs along the token dimension, for long-context sequences. It uses Ulysses: an all-to-all turns sequence-sharded Q/K/V into head-sharded Q/K/V over the full sequence, attention runs locally, and a second all-to-all shards the output back. Hybrid linear-attention/Mamba models (Qwen3.5, NemotronH) redistribute their recurrent layers the same way. Inkling 2 runs its relative-bias flex attention head-sharded like that, and its short convolutions read the three tokens before a shard from the rank that holds them. The sparse-attention models (DeepSeek-V4, DeepSeek-V4.1, GLM-5 DSA) keep queries sequence-sharded instead, which needs no head sharding. GLM-5 DSA and DeepSeek-V4.1 all-gather their keys. DeepSeek-V4 receives from the ranks before it only the tokens its sliding windows and compressors reach back into, pools the compressed entries that end in its own shard, and all-gathers those entries.

Ulysses head-shards Q/K/V, so the CP degree must divide `num_attention_heads`. GQA models with fewer KV heads than the CP degree (e.g. NemotronH: 32 query heads, 2 KV heads) are supported via KV-head replication; the CP degree must then be a multiple of `num_key_value_heads`. Nemotron-H redistributes its Mamba activations between sequence- and head-parallel layouts in the model-owned Mamba path; the CP degree must divide `mamba_num_heads` and `n_groups`.

```toml
[trainer.model]
attn = "auto"                # auto = FA3 on Hopper, FA4 on datacenter Blackwell, FA2 otherwise; or flash_attention_2/3/4
cp = 2                       # CP degree
```

A contiguous split gives rank `r` the `r`-th of `cp` chunks of a row, so under causal attention the last rank does the most work. With `cp_layout = "zigzag"` a row is cut into `2 * cp` chunks and rank `r` holds chunks `r` and `2 * cp - 1 - r`, which evens out rows that are one long document. Rows packed with several documents can come out less even than under the contiguous layout. Rows are padded to a multiple of `2 * cp`. DeepSeek-V4.1 supports it in SFT and pretraining, not RL.

```toml
[model]
cp = 8
cp_layout = "zigzag"
```

### Activation Checkpointing and Offloading

| Knob | Memory ↓ | Throughput ↓ |
|---|---|---|
| `trainer.model.ac` | large | ~25% |
| `trainer.model.ac.mode = "selective"` | medium | small | 
| `trainer.model.ac_offloading` | extra | a bit more |

AC and AC offloading are enabled by default (full mode). Both AC modes retain stateful MoE routing updates that cannot safely replay; full AC recomputes MoE dispatch communication. Selective AC uses the same transformer-block boundaries and additionally retains distributed communication, expensive matrix multiplications, grouped GEMMs, and supported attention kernels:

```toml
[trainer.model.ac]
mode = "selective"
```

Set `targets` to operator names (for example, `"aten::mm"`) or namespaces (for example, `"prime_rl_collectives"`) to replace the default selective targets. Correctness-required operations remain retained.

To retain an operator only at some call sites, append `@` and a module path pattern relative to the transformer block. The pattern is an `fnmatch` glob, and it also matches inside the modules it names. Module-qualified targets require `trainer.model.compile`, whose module metadata identifies each call site. The trainer raises if a pattern matches no module, and after the first training forward if a target matched no traced operation, for example because the named module runs a different operator. This example names the FP8 GEMM, which runs only under `trainer.model.quantization.type = "fp8"`:

```toml
[trainer.model.ac]
mode = "selective"
targets = [
  "prime_rl::fp8_blockwise_mm@self_attn.o_b_proj",
  "prime_rl::fp8_blockwise_mm@mlp.shared_expert",
]
```

Activation offloading still applies to tensors saved by autograd, but tensors retained by the checkpoint policy remain on the accelerator.

For long sequences, a MoE layer's routed-expert activations (tokens × `top_k` × expert hidden size) dominate the recompute and backward peak. Token-chunked checkpointing checkpoints a block in token chunks, so recompute and backward hold one chunk at a time. It is experimental and only supported for Nemotron-H, whose MoE layers are the only blocks it chunks; it has no effect on other models:

```toml
[trainer.model.ac]
token_chunk_size = 8192      # tokens per rank per chunk
```

Every chunk runs the MoE's EP all-to-alls, so all ranks of an EP group must run the same number of chunks: chunking requires `ep == 1` or `ep == cp` (the EP group is then the CP group, whose ranks hold slices of the same row). Other blocks keep whole-block checkpointing.

`ac_offloading` is also on by default with `max_inflight_activations = 5`. We've observed this feature to be very effective, lowering the peak memory usage by 30-40% in some cases, while only losing ~3-5% of throughput. To disable either, set `model.ac = "None"` or `model.ac_offloading = "None"`.

### Optimizer Offloading

State-only optimizer offload is enabled by default (`model.offload = "optimizer"`). For full offload, set `model.offload = "full"`; this keeps BF16 compute weights on GPU and runs CPU optimizer chunks as gradients become ready during backward. With AdamW and SignSGD (`optim.type = "sign_sgd"`), full offload disables gradient clipping. SignSGD is stateless, so it halves the host RAM footprint versus AdamW (8 instead of 16 bytes per parameter: FP32 master + FP32 accumulated gradient, no moments).

With full offload, `optim.offload_grad_budget_mib` limits how many MiB of gradient data each rank can queue for CPU accumulation (default 4096). Backward waits if the next gradient would exceed the budget. A larger gradient can proceed alone once the queue drains. The budget excludes the gradient being produced and Muon staging buffers. Set it to 0 to disable the limit.

With Muon, gradient clipping stays available. A Muon matrix takes 10 bytes per parameter of host RAM: each micro-batch's gradient goes straight into the FP32 momentum, next to the FP32 master and a BF16 sum of the step's gradients for the Nesterov term and clipping. Only the BF16 Newton-Schulz inputs and updates cross PCIe. The step runs during the final backward, bucket by bucket of Muon's plan (see below) as their gradients complete: the final gradient accumulation also forms each matrix's BF16 Newton-Schulz input, the backward launches each bucket's all-to-alls and Newton-Schulz on a side stream at fixed points, so that every rank issues them in the same order relative to FSDP's collectives, and a worker thread applies the updates to the masters on the CPU. The first step runs after backward, to compile and load every kernel of the step outside the backward. The step assumes that clipping leaves the gradients unscaled; when clipping does scale them, the step recomputes each update exactly, takes it back and applies the clipped one, and corrects the momentum with the BF16 sum. The non-matrix parameters (embeddings, norms) take AdamW's 16 bytes and step after backward.

With expert parallelism, FSDP shards each rank's experts over the remaining data-parallel ranks. Under full offload, when the expert count does not divide evenly (e.g. 32 experts over 6 ranks would shard 6/6/6/6/6/2), the expert weights are sharded on their last dimension that does, other than a fused parameter's packing dimension, so every rank holds an even share of the host RAM. The other offload modes keep FSDP's dim-0 layout.

### Muon and Dimuon

`optim.type = "muon"` updates weight matrices with orthogonalized (Newton-Schulz) Nesterov momentum and remaining parameters with AdamW. `optim.type = "dimuon"` implements [Dimuon](https://github.com/anpaure/dimuon) with EMA momentum (`mu = 0.9`, no Nesterov), diagonal row/column conditioners from the previous momentum around Newton-Schulz (`damping = 1e-4`), and a fixed per-matrix Frobenius update norm.

Both optimizers use `optim.update_rms` (default `0.18`) to scale matrix and Sinkhorn updates before applying the learning rate. Changing it leaves AdamW updates unchanged.

- Expert stacks sharded only along the expert dim orthogonalize in place; FSDP-sharded matrices gather/scatter in FLOP-balanced buckets on dedicated NCCL communicators, with batched Newton-Schulz (QuACK symmetric GEMM on SM80+ where available).
- Packed parameters (runtime fusions, `GroupedLinear`) orthogonalize per logical matrix, prime-rl attention modules always orthogonalize Q, K, and output gates per head while keeping V and O whole (DeepSeek-V4.1; HuggingFace models and LoRA adapters stay whole), vision encoders (`visual`, `vision_tower`, `vision_model`) stay on AdamW, and biases / 1-D non-norm scales always get zero weight decay.

Options (no model-named presets — set the knobs directly):

- **`[optim.newton_schulz]`**: `method = "default" | "quintic" | "polar_express"`, `steps`, `refine_steps` (trailing `(2.0, -1.5, 0.5)` steps), `dtype = "bf16" | "fp16"`.
  - Default Muon: `default`, `steps = 5`, `dtype = "bf16"` · DeepSeek-V4.1: `quintic`, `steps = 8`, `refine_steps = 2`, `dtype = "bf16"` · Polar Express: `polar_express`, `steps = 5`, `dtype = "bf16"` · Step 3.5 Flash: `polar_express`, `steps = 6`, `dtype = "fp16"` · Dimuon default: `polar_express`, `steps = 5`, `dtype = "fp16"`.
- **`optim.decay_norms`**: apply weight decay to normalization weights (default `true`, matching DeepSeek-V4.1; set `false` for no weight decay on norms).
- **`optim.sinkhorn_embeddings`**: use Sinkhorn-balanced momentum (DeepSeek-V4.1, Algorithm 1: 11 iterations, `tau = 1e-3`, `5x` LR on n-gram tables) instead of AdamW for embeddings, LM head, and n-gram tables.
- **`optim.bf16_momentum`**: store matrix (and Sinkhorn) momentum buffers in BF16 between steps while accumulating in FP32 during the step.

```toml
# DeepSeek-V4.1 Muon recipe
[optim]
type = "muon"
sinkhorn_embeddings = true

[optim.newton_schulz]
method = "quintic"
steps = 8
refine_steps = 2
dtype = "bf16"
```

```toml
# Dimuon (defaults to Tinker's mu = 0.9, nesterov = false, 5-step fp16 Polar Express, damping = 1e-4)
[optim]
type = "dimuon"
bf16_momentum = true
```

### LM Head Chunking

The vanilla LM head materializes a `[batch * seq, vocab]` logits tensor on every step — a major memory tax when the vocabulary is large (often >100K). `fused_lm_head_token_chunk_size` swaps in a custom fused linear + logprob/entropy kernel that streams through `chunk_size` tokens at a time, avoiding the materialization. It defaults to `8192` for RL training:

```toml
[trainer.model]
fused_lm_head_token_chunk_size = 8192       # default
# fused_lm_head_token_chunk_size = "disabled"  # vanilla LM head
```

Drop the chunk size further when peak memory is still tight (e.g. with very long sequences); raise it to amortize kernel-launch overhead. In SFT the head returns the summed cross-entropy and computes its gradients chunk by chunk during the forward pass.

## Memory-Tight Recipe

The kitchen-sink config for fitting large MoE on limited GPUs at acceptable throughput. AC, AC offloading, compile, fused LM head chunking, optimizer offload, and EP auto-resolution are on by default — only CP needs to be set explicitly (and EP overridden if auto-resolution is not desired):

```toml
[trainer.model]
ep = 8
cp = 2

[trainer.model.ac]
freq = 1

[trainer.model.ac_offloading]
max_inflight_activations = 1
```

The defaults already cover: fused LM head chunking (`8192`), `torch.compile` (fullgraph=False), AC (full mode), AC offloading (`max_inflight_activations=5`), and optimizer CPU offload. Walks through every memory lever in order: FSDP+EP shard the weights, CP shards the activations along the token dim, AC + AC offloading shrink the activation footprint, fused LM head chunks the loss, `torch.compile` reduces fragmentation, optim offload moves Adam state off GPU. Apply selectively — each knob has a throughput cost.

## Max Trainer Throughput Recipe

The trainer defaults are tuned for memory, not speed: optimizer CPU offload, AC offloading, and `torch.compile` without `fullgraph` let large models fit on few GPUs, at a throughput cost. When you have enough GPUs to keep the model state and activations on GPU, turn them off:

```toml
[model]
offload = "none"            # optimizer states stay on GPU
ac_offloading = "None"      # activations stay on GPU

[model.compile]
fullgraph = true            # compile each block as a single graph
```

Then add nodes instead of CP (`cp = 1`) and run one full-length sequence per GPU (`micro_batch_size = 1`). Keep full AC unless selective AC fits. Router gates share the block's FSDP unit and use BF16 operands with FP32 logits.

Examples:

- [`recipes/qwen3-235b-a22b/gpu/sft/b300.toml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/recipes/qwen3-235b-a22b/gpu/sft/b300.toml): Qwen3-235B-A22B SFT on 4 x 8 B300 at 16k, around 46% MFU.

## SLURM

The `rl`, `sft`, and `inference` entrypoints all submit to SLURM when a `[slurm]` table is present — there's no separate entrypoint.

> **The prime-rl checkout and its `uv` venv must live on a shared filesystem** visible to every node. The generated sbatch script runs a single `uv sync` on the batch node (not once per node), so all ranks share that one environment — a node-local venv would leave the other nodes stale.

The sync installs every extra and every environment package by default. Set `[slurm] sync_args` to narrow it, e.g. `sync_args = "--extra train"` for an SFT job without online evals.

Compile and JIT caches are node-local by default: the launcher sets `TRITON_CACHE_DIR=/tmp/triton-<uid>` for every component, and `VLLM_CACHE_ROOT=/tmp/.vllm-cache-<uid>` and `FLASHINFER_WORKSPACE_BASE=/tmp/.flashinfer-cache-<uid>` for inference. Ranks writing one cache on a shared filesystem can crash or hang. Override them in `[env_vars]` or a component's `env_vars`.

FlashInfer autotune results are the exception. They are small per-rank JSON files, written atomically, and re-tuning them takes minutes on every engine boot. So each engine node of a multi-node run keeps them on shared storage, by default in `<run_dir>/flashinfer-autotune/<engine>/node_<k>`, where `<engine>` is the engine component (`engine`, `engine-prefill` or `engine-decode`) and `k` is the node's index in it. A restart reuses them wherever that node index lands. Each file has one writer: a rank of the engine on that node index. Set `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` to move the base, e.g. to share results across runs; the engine still appends `<engine>/node_<k>`. Below that, prime-rl keeps one directory per FlashInfer environment: library versions, GPU, and the venv's location. FlashInfer neither loads nor overwrites a file from another environment, so without that directory an older environment's files would block a new one for good.

### Activation

A SLURM config is usually a thin overlay that adds `[slurm]` (and `[deployment]` for multi-node) on top of a base config. Configs are composed left-to-right via the `@` CLI syntax — see [Configuration § TOML Composition](configuration.md#toml-composition):

```toml
# my_slurm.toml
output_dir = "/shared/outputs/my-rl"

[slurm]
job_name = "my-rl-run"
```

Launch:

```bash
uv run rl @ base_rl.toml @ my_slurm.toml             # submits via sbatch
uv run rl @ base_rl.toml @ my_slurm.toml --dry-run   # writes launcher/rl.sbatch + launch files, exits
```

Every launch writes its launch files (`launch.json` and the resolved configs) under `<run_dir>/launcher/`. SLURM launches also keep their generated script and coordination files there, with stdout and stderr in `launcher/logs/`.

### `[deployment]` Block

`[deployment]` is a discriminated union picked by `type` — `single_node` or `multi_node` for RL/SFT, with an extra disaggregated variant for inference. RL multi-node:

```toml
[deployment]
type = "multi_node"
num_train_nodes = 2
num_infer_nodes = 1              # optional when inference.deployment defines the node topology
gpus_per_node = 8                # default
```

SFT multi-node:

```toml
[deployment]
type = "multi_node"
num_train_nodes = 2
num_infer_nodes = 1  # required only for online evals
gpus_per_node = 8
```

### Examples

Full multi-node configs ship under [`recipes/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/recipes):

- [`nemotron-3.5-super/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/recipes/nemotron-3.5-super) — 4 trainer + 4 inference node RL on a 120B hybrid-Mamba MoE at 256k context.
- [`glm-5.3/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/recipes/glm-5.3) — RL, SFT and P/D-disaggregated FP8 inference for GLM-5.3.

For inference-only multi-node, set `[deployment] type = "multi_node"` on an inference TOML — each node runs an independent vLLM replica (TP and DP must fit within one node), fronted by a single global router on node 0. With `vllm.enable_expert_parallel`, one engine spans all `num_nodes` nodes instead ([Wide-EP](inference.md#wide-ep)). `num_replicas` runs several such replicas of `num_nodes` nodes in one job. Point clients at the router URL the launcher prints.

### ModelExpress weight broadcast

See [ModelExpress](model-express.md) for the `modelexpress` weight transport.

### Custom Templates

For unusual partitions, module loads, or environment setup, supply your own Jinja2 template:

```bash
uv run rl @ my_config.toml --slurm.template-path path/to/my_template.sbatch.j2
```

Every entrypoint renders the default template, [`src/prime_rl/templates/job.sbatch.j2`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/src/prime_rl/templates/job.sbatch.j2). Copy it as a starting point. A template gets `num_nodes`, the nodes of the job, and `entrypoint`. `rl`, `sft` and `pretrain` also pass `prl_run_id`, and `inference` passes `router_port`.

## Benchmarking

To benchmark a parallelism config before committing a multi-day run, run a short training with fake data and a step cap, and read throughput / MFU / step time / peak memory from the logs:

```bash
# SFT trainer alone
uv run sft @ sft.toml --data.fake --max-steps 4

# RL trainer alone (no inference involved) -- launch it under torchrun, like the `rl` launcher does
uv run torchrun --nproc-per-node=8 src/prime_rl/trainer/rl/train.py @ train.toml --data.fake --max-steps 4
```

With `--data.fake.generate-samples`, fake RL data packs random-length samples into each row; add `--data.fake.doc-len N` to make every sample N tokens instead (the last one cut to fill the row), e.g. two 262k-token rollouts in a 524k-token row.

Every step logs `Throughput`, `MFU`, and `Peak Mem.` to the console. For machine-readable numbers, the file monitor writes `monitors/file/metrics.jsonl` under the run's output directory by default (`monitors.file`); aggregate `perf/throughput`, `perf/mfu`, `time/step`, and `perf/peak_memory` from the run's `metrics.jsonl` — skip the first step, it is warmup.
