# Advanced

This page covers the specialized features layered on top of the core training stack: our custom model implementations (with EP for MoE families and CP for long-context training), multimodal training, LoRA training, and disaggregated prefill/decode inference. For developer-side workflows (adding new model architectures, debugging modeling code at small scale), see [Development](development.md).

## Table of Contents

- [Custom Modeling](#custom-modeling)
  - [Router Precision](#router-precision)
  - [LM Head Precision](#lm-head-precision)
  - [Expert Parallelism Backends](#expert-parallelism-backends)
  - [Runtime Fusions](#runtime-fusions)
- [Multimodal Training](#multimodal-training)
  - [Supported Families](#supported-families)
  - [Enabling VLM Mode](#enabling-vlm-mode)
  - [Limitations](#limitations)
- [LoRA Training](#lora-training)
- [Disaggregated Prefill/Decode Inference](#disaggregated-prefilldecode-inference)

## Custom Modeling

The trainer only runs `prime-rl`'s own model implementations, selected from the HF config type. Besides dense Llama, Qwen3 and Qwen3.5, these cover the families below. Other architectures fail at trainer setup.

| Family | HF config types | EP | CP |
|---|---|---|---|
| GLM-5 / GLM-5.2 (`glm_moe_dsa`) | `zai-org/GLM-5`, `zai-org/GLM-5-FP8`, `zai-org/GLM-5.2`, `zai-org/GLM-5.2-FP8` | ✅ | ✅ |
| GLM-5.3 Flash, text only (`glm5_next`) | `zai-org/GLM-5.3-Flash-BF16` | ✅ | ✅ |
| Qwen3 MoE | `Qwen/Qwen3-30B-A3B`, … | ✅ | ✅ |
| Qwen3.5 MoE | `Qwen/Qwen3.5-35B-A3B`, … | ✅ | ✅ |
| Qwen3.5 VLMs | see [Multimodal training](#multimodal-training) | MoE only | ✅ |
| Qwen3.8 Flash Next VLM | `Qwen/Qwen3.8-Flash-Next` | ✅ | ✅ |
| Qwen4 MoE VLM | `Qwen/Qwen4-35B-A3B` | ✅ | ✅ |
| Laguna | `poolside/Laguna-XS.2` | ✅ | ✅ |
| MiniMax M2 | `MiniMax/MiniMax-M2` | ✅ | ✅ |
| Muse Glimmer (text only) | `meta-models/Muse-Glimmer-30B` | — | ✅ |
| Nemotron H | `nvidia/Nemotron-3-Nano-30B-A3B`, … | ✅ | ✅ |
| Trinity (AFMoE) | `arcee-ai/Trinity-Mini`, … | ✅ | ✅ |
| GLM-4 / GLM-4.5 / INTELLECT-3 | `THUDM/GLM-4-9B-0414`, `zai-org/GLM-4.5`, `PrimeIntellect/INTELLECT-3`, … | ✅ | ✅ |
| GPT-OSS | `unsloth/gpt-oss-20b-BF16`, … | ✅ | ✅ |
| DeepSeek V4 | `deepseek-ai/DeepSeek-V4-Flash-0731` | ✅ | ✅ |
| DeepSeek V4.1 (`deepseek_v41`) | `deepseek-ai/DeepSeek-V4.1-Flash` (text model) | ✅ | ✅ |
| Inkling 2 (text only) | `thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Mini` | ✅ | ✅ |

GPT-OSS uses FlashAttention 4 with learned attention sinks. Training requires SM90 or SM100/SM110 GPUs
and a BF16 checkpoint such as `unsloth/gpt-oss-20b-BF16`; the original MXFP4 checkpoints are not supported.

Inkling 2 releases store their routed experts in NVFP4 or MXFP8. Convert a release to BF16 once and point
`model.name` and `inference.vllm.model` at the output:

```bash
uv run python tools/convert_inkling2_to_bf16.py <release_dir> [<output_dir>]
```

Training covers the text tower; the vision tower and the DSpark drafter are not loaded. Rollouts use the
`inkling2` vLLM plugin that ships with `prime-rl`, which serves BF16 experts and takes weight updates from the
trainer.

Inkling 2 Mini (`inkling2_loop`) runs layers 6 to 17 three times with shared weights, so a token goes through
48 layer visits and is routed 48 times: router replay carries one slot per layer visit. `debug.num_layers` must
keep the whole loop (18 layers or more), and so must a truncated vLLM model
(`inference.vllm.hf_overrides = { text_config = { num_hidden_layers = 18 } }`).

### Low-precision training

Dense linear precision and routed-expert precision are configured independently. `[trainer.model.quantization]` applies only to dense `Linear` modules:

- `type = "fp8"` — DeepGEMM FP8 blockwise linears (requires SM90 or SM100). `quantized_all_gather = true` makes FSDP all-gather their weights as the GEMM's 128 x 128-block FP8 casts, as `quantized_all_gather` does for the routed experts below; linears whose rows do not split into whole 128-row blocks per FSDP rank keep the BF16 all-gather (a warning names them), as do those matching `all_gather_ignore_patterns` (by default GLM's `kv_b_proj`, whose weight the model reads directly). Neither flag supports LoRA or `offload = "full"`.
- `type = "mxfp8"` — torchao MXFP8 linears (requires SM100). `recipe` is `mxfp8_rceil` or `mxfp8_rceil_wgrad_with_hp`. `quantized_all_gather = true` makes FSDP all-gather their weights as their two MXFP8 casts: MXFP8's 1 x 32 scales differ between a weight and its transpose, so each all-gather sends both the cast the forward GEMM reads and the one the input gradient reads (about as many bytes as BF16), and the GEMMs read them instead of casting the weight themselves. Linears whose rows do not split into whole 32-row blocks per FSDP rank, or that match `all_gather_ignore_patterns`, keep the BF16 all-gather, as do all of them on a one-rank FSDP mesh.

- `type = "nvfp4"` — the numerics of the engines' online NVFP4 per-token linears (SM100; `quantization_config.linear = {weight = "nvfp4", activation = "nvfp4_per_token"}` on the engines, a prime-rl vLLM patch): activations through FlashInfer's per-token NVFP4 quantizer, weights through vLLM's load-time NVFP4 quantizer, GEMMs on the FP4 tensor cores with FP32 output, MXFP8 backward on the forward's NVFP4 operands. `four_over_six` as for the NVFP4 experts below. vLLM fuses q/k/v, gate/up and a Gated DeltaNet's qkv/z into one linear with one weight scale, so `scale_groups` makes those siblings share theirs. Its default `ignore_patterns` also keep hyper-connections, n-gram position learning, sparse-attention indexers and vision in BF16; keep them in step with the engines' `quantization_config.ignore`.

All skip `lm_head`, the router and a few gate/projection modules by default (`ignore_patterns`). Add model-specific modules with `extra_ignore_patterns`, which keeps the defaults; setting `ignore_patterns` replaces them.

`[trainer.model.moe.compute]` selects routed-expert compute independently:

- `type = "bf16"` (default), with `backend = "torch"` (default), `"sonicmoe"` or `"gathered"`. `gathered` runs SwiGLU experts (with the gate_up fusion, no biases, `score_before_experts = false`) on the per-rank dispatch's received tokens in place, on quack's grouped GEMMs: the gate_up GEMM gathers its rows from the received tokens and applies the SwiGLU in its epilogue, the routing-weighted sum follows the down GEMM, and the backward keeps only the gate_up pre-activation besides the received tokens. It needs SM90 and `[trainer.model.moe.dispatch]` with `token_copies = "per_rank"`.
- `type = "deepgemm_fp8"` (uses the DeepGEMM bundled with vLLM, `vllm.third_party.deep_gemm`; requires SM90 or SM100). `quantized_all_gather = true` makes FSDP all-gather the routed experts' weights as the GEMM's 128 x 128-block FP8 casts (half the all-gather bytes, one cast per all-gather shared by the forward, the recompute and the backward; cast from the bf16 rounding of the master weight, as the grouped GEMMs cast a bf16 weight); it needs the experts to split evenly over the FSDP ranks that shard them, no `fusions.shard_fused_on_dim1` and no LoRA, and checkpoints hold plain tensors either way. `backend` picks the dataflow:
  - `backend = "grouped"` (default) runs the expert GEMMs, weight gradients included, in blockwise FP8 on the dispatch's BF16 expert input and keeps BF16 activations for the backward. Every switch below is off unless set.
  - `backend = "gathered"` keeps the BF16 gathered dataflow (rows read in place from the received tokens, the routing-weighted sum after the down GEMM) with every GEMM in blockwise FP8, keeps the pre-activation in FP8 for the backward, and the combine sends the gradient before the down projection in FP8. It needs SM90, expert weight dims that are multiples of 128, and `[trainer.model.moe.dispatch]` with `token_copies = "per_rank"`; it runs on every transport of that dispatch (one rank, NCCL, `copy_engine`). Both FP8 switches are on unless set false: `quantized_all_gather` (required here) and `fp8_dispatch` (the dispatch sends the tokens in FP8, and the gate_up weight gradient re-casts them instead of casting the BF16 tokens).
- `type = "mxfp8"` (requires `prime-kernels`, torchao, and SM100). `quantized_all_gather = true` all-gathers the routed experts' weights as their two MXFP8 casts, as for the MXFP8 linears above.
- `type = "nvfp4"`: the numerics of vLLM's online `nvfp4_per_token` experts (SM100). The forward quantizes with the engines' own quantizers (FlashInfer's per-token activation quantizer, vLLM's load-time weight quantizer) and runs the GEMMs on the FP4 tensor cores with FP32 output; the backward requantizes the NVFP4 operands to MXFP8 and runs MXFP8 gradient GEMMs. `four_over_six` picks each activation block's scale with 4/6, on the trainer and, in `rl`, on the engines. `rl` requires engines with `quantization = "online"`, `quantization_config.moe = "nvfp4_per_token"` and the `flashinfer_trtllm` MoE backend. `quantized_all_gather = true` makes FSDP all-gather the routed experts' weights as that NVFP4 quantization (about 0.56 bytes per element instead of 2); it needs the `gate_up` fusion, and a one-rank FSDP mesh keeps the BF16 all-gather.

SonicMoE uses the upstream `sonic-moe` package (`uv sync --extra sonic-moe`) for fused BF16 expert computation. The supported model is Qwen3 MoE with the `gate_up` model fusion enabled. Backend selection requires fused gate/up weights, standard SwiGLU, and bias-free experts; incompatible expert structures raise an error during setup. It uses the same router and local, torch EP, or DeepEP dispatch as other compute backends:

```toml
[trainer.model]
name = "Qwen/Qwen3-30B-A3B"
ep = 2

[trainer.model.fusions]
enabled = ["gate_up"]

[trainer.model.moe.compute]
type = "bf16"
backend = "sonicmoe"

[trainer.model.moe.dispatch]
type = "torch"
```

```toml
[trainer.model.quantization]
type = "mxfp8"
recipe = "mxfp8_rceil"

[trainer.model.moe.compute]
type = "mxfp8"
recipe = "mxfp8_rceil"

[trainer.model.moe.dispatch]
type = "torch"
transport = "mxfp8"
```

All MoE compute backends accept `apply_to`:

- `"all"` (default) applies the backend to all expert groups.
- `"85%"` applies it to the first 85% of model layers, rounded down. For a 48-layer model, this selects layers 0–39.
- `[0, 1, 2, 3]` selects explicit zero-based model layer indices; `[]` selects none.

Percentages must be between 0% and 100%; explicit indices must be within the model's layer count. Non-MoE blocks in hybrid models count toward layer indices and percentages. Each selected layer uses the backend for all its routed experts. Other expert groups use BF16 compute and BF16 token transport while retaining the configured dispatch backend and expert parallelism. Dense linear quantization is configured separately.

For example, this selects routed experts in Qwen3's first four model layers:

```toml
[trainer.model.moe.compute]
type = "mxfp8"
apply_to = [0, 1, 2, 3]
```

Backend shape checks and token alignment apply only to the selected compute path.

In RL runs, configure the same precision selection for rollouts. Inference module names can differ from the trainer's names, and inference precision is configured explicitly, not inferred from `apply_to`. Check the selected modules on both sides before comparing trainer and rollout logprobs.

GLM-5.2 adds IndexShare: the DSA sparse-attention indexer runs only on a subset of layers and the remaining layers reuse the cached top-k indices. The trainer reads this schedule from the model's `indexer_types` config field and enables the index cache automatically, so no extra config is needed.

### Router precision

Router gates use BF16 operands and share the transformer block's FSDP unit. Logits are produced in FP32 directly from the gate GEMM;
score functions, normalization and routing weights remain FP32.

For models that weight expert outputs after expert computation, local and Torch EP dispatch multiply
by FP32 routing weights and sum the contributions in FP32, then cast once to the expert output dtype.
This also covers MXFP8 expert compute with Torch dispatch. With `token_copies = "per_rank"`, each EP rank
sums its share of a token's contributions in FP32 and sends the partial sum in the expert output dtype; the
partial sums are then added in FP32. With DeepEP, each rank sums its experts'
outputs for a token in FP32 and casts once, then DeepEP's combine adds these per-rank BF16 sums in FP32
(across nodes, after summing each node's ranks in FP32 and casting to BF16). MegaMoE uses its own combine
kernels and does not share this accumulation guarantee.

### LM head precision

The LM head computes FP32 logits from its BF16 operands: one GEMM writes the logits in FP32 instead of rounding them to BF16 (fused and vanilla head). Gradients stay BF16. This matches inference, whose `enable_fp32_lm_head` defaults to `true` (vLLM's FP32 head), and lowers the trainer–inference mismatch.

### FP32 parameters

A model can keep parameters out of FSDP's BF16 cast when its checkpoint stores them, and vLLM computes them, in FP32 (`fp32_modules` on the model class): GLM-5.3 Flash's hyper-connections and KDA decay (`A_log`, `dt_bias`). Each module holding them is its own FSDP unit with FP32 masters, gathered in FP32 before the decoder layers run, and inference receives them in FP32.

### Expert Parallelism Backends

`[trainer.model.moe.dispatch]` selects how routed tokens are dispatched and combined:

- **`torch`** (default): torch all-to-all with `transport = "bf16"` or, when MXFP8 expert compute is selected, `transport = "mxfp8"` on SM100. `token_copies = "per_rank"` sends each token once to every EP rank that holds one of its experts, instead of once per selected expert, and combines one partial sum per token and rank. Both all-to-alls then move fewer bytes when a token's experts often share ranks (many experts per token on few ranks). It needs the BF16 transport. With the gathered experts (BF16 or FP8) on every MoE layer and the expert-parallel group inside one node, `copy_engine = true` moves the dispatch's and the combine's rows, and their gradients, with peer-to-peer copies on the GPUs' copy engines, which take no SMs, on a stream of their own, signaled by stream memory operations (no NCCL kernel on the compute stream). Each transfer is waited for where its result is first needed: the shared expert's forward runs while the combine's rows travel, its backward while the combine's gradient travels, and the gate_up weight gradient while the dispatch's gradient travels. Every GPU holds two send buffers of the group's largest transfer in symmetric memory. The copy engines need a CUDA 13.0 driver or newer (`cuMemcpyBatchAsync_v2`).
- **`deepep`**: DeepEP custom dispatch/combine kernels. `num_sms` (default 32) is the number of SMs its kernels take from compute. DeepEP runs one communication channel per two SMs, so more SMs move tokens faster. Pre-built H100/H200 binaries use CUDA 13.0 and are installed by `uv sync --all-extras`.

```toml
[trainer.model.moe.dispatch]
type = "deepep"
num_sms = 32
```

### Runtime Fusions

`model.fusions` packs parameters that are always computed together into one tensor, turning several GEMMs into one. Both fusions are on by default:

- `gate_up` — each gated MoE expert's `gate_proj` and `up_proj` become one `[num_experts, 2 * intermediate_size, hidden_size]` weight, halving the routed-expert grouped GEMMs.
- `qkv` — an attention layer's `q_proj`, `k_proj` and `v_proj` (and their biases) become one linear layer.

```toml
[trainer.model.fusions]
enabled = ["gate_up", "qkv"]   # [] disables
```

Fusions are runtime-only. Checkpoints keep the canonical parameter names and shapes, so a run can turn a fusion on or off at any point and still load its own checkpoints, and exported weights are unaffected. Only modules that support a fusion are packed; a requested fusion that no module supports logs a warning and is skipped. Fusions are skipped when LoRA is enabled.

Muon receives the packed layout as matrix partitions and orthogonalizes each logical matrix on its own, so a packed parameter trains exactly as the parameters it replaces would — including per-projection learning-rate scaling for grouped-query attention — while keeping a single momentum tensor.

The experimental `shard_fused_on_dim1 = true` shards fused 2-D weights along dim 1 under FSDP, which makes weight loading and checkpointing zero-copy: fused weights and their optimizer state are read and written in place rather than assembled into a full copy on each rank first. It requires `hidden_size` to be divisible by the FSDP shard mesh size.

## Multimodal Training

### Supported Families

The built-in VLM registry covers:

| Family | `model_type` |
|---|---|
| Qwen3.5 | `qwen3_5` |
| Qwen3.5-MoE | `qwen3_5_moe` |
| Qwen3.8 Flash Next | `qwen4_exp` |
| Qwen4 MoE | `qwen4_moe` |

The trainer finds the vision encoder at `model.visual` and the language model at `model.language_model`.

Text-only checkpoints of these families set `language_model_only: true` in `config.json` and ship no `model.visual` weights. The trainer then builds no vision encoder. vLLM does not read this field, so for `rl` also set `inference.vllm.language_model_only = true`.

### Enabling VLM Mode

Add `[model.vlm]` to your RL or SFT config:

```toml
[model]
name = "Qwen/Qwen3.5-4B"

[model.vlm]
# freeze_vision_encoder = true  # default; set false to fine-tune the encoder
```

For `rl`, set `[model.vlm]` in the shared `[model]` block.

VLM training requires a registered custom PrimeRL implementation.

### Limitations

- **Vision encoder frozen by default.** The default LoRA targets do not match Qwen3.5 vision modules. Set `freeze_vision_encoder = false` to fine-tune the encoder; this is incompatible with LoRA because LoRA freezes all non-adapter parameters.
- **Precision settings are separate.** The examples serve with `inference.vllm.dtype = "bfloat16"` while retaining `trainer.model.optimization_dtype = "float32"` and `reduce_dtype = "float32"`. VLM mode does not require BF16 optimizer state or gradient reduction.
- **Monitor trainer–inference mismatch.** Image encoding, parallel reductions and model kernels can contribute numerical differences. Track `mismatch_kl/all/mean`, `masked_mismatch_kl/mean`, `unmasked_mismatch_kl/mean` and `is_masked/mean` alongside reward.
- **Images aren't logged to monitors.** Sample logging captures the prompt text but not the actual images.

## LoRA Training

LoRA is enabled by adding `[model.lora]`:

```toml
[model.lora]
rank = 16
alpha = 32
dropout = 0.0
```

`target_modules` defaults to a reasonable cross-family set (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `experts`, plus a few latent-projection names for Nemotron). Unknown names are silently ignored, so the defaults work across architectures. Add architecture-specific names to extend coverage (e.g. `in_proj` / `out_proj` for Mamba).

LoRA is supported across SFT and RL. By default the trainer sends only the adapter, through [ModelExpress](model-express.md#lora-adapters): the engines read it from the trainer's memory and swap it in while they serve. The inference server registers the adapter under the model name and serves the base model as `<model>-base`.

With `merge_for_inference = true`, the trainer merges the adapter into the base weights at every broadcast and sends full weights, as for full fine-tuning, and inference serves a plain model under its own name, without LoRA. Each broadcast then moves the whole model instead of the adapter, and each trainer GPU holds a copy of its shards of the adapted weights while it runs. Keep a copying `staging_mode` (`COPY_TO_HOST`, the default).

To start the adapter from another LoRA run's checkpoint step, set `init_from` to the step directory, local or remote (`s3://bucket/.../step_<N>`). The base still loads from `model.name`. The trainer reads the step's `adapter/manifest.json` and refuses the step unless it was trained on the same base with the same `rank`, `alpha`, adapted modules and layout. It then loads the step's adapter weights; the optimizer, progress and data start fresh. The step must come from a run that writes `adapter/manifest.json` (see [Checkpointing](training.md#enabling-checkpoints)). A resume ignores `init_from` and loads the run's own adapter.

```toml
[model.lora]
rank = 16
alpha = 32
init_from = "s3://bucket/runs/sft-lora/checkpoints/step_500"
```

## Disaggregated Prefill/Decode Inference

For large MoE serving, splitting prefill and decode onto separate vLLM groups can substantially improve throughput. Pick the prefill:decode ratio based on workload shape:

| Workload | P:D ratio | Why |
|---|---|---|
| Agentic (SWE, Lean) | 3:1 | Long growing contexts → prefill-heavy |
| Non-agentic (math, chat) | 1:2 | Short prompts, long generations → decode-heavy |

Example config: [`recipes/glm-5.3/gpu/rl/h200.toml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/recipes/glm-5.3/gpu/rl/h200.toml) — the compute overlay of a full RL run on `GLM-5` with P/D disaggregation behind the [router](inference.md#router), FP8 inference, and ModelExpress weight broadcast, paired with the inference config [`recipes/glm-5.3/infer.toml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/recipes/glm-5.3/infer.toml).

Monitor live queue depths to detect imbalance:

```bash
curl -s http://<prefill_node>:8100/metrics | grep num_requests_waiting
curl -s http://<decode_node>:8200/metrics | grep num_requests_waiting
```

If prefill queues and decode is idle, add prefill nodes (and vice versa).

The KV transfer uses the NIXL wheel that `uv sync` installs. It needs no source-built UCX.
