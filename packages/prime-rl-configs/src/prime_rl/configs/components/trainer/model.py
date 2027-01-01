from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import is_remote_url
from prime_rl.configs.blocks.model import BaseModelConfig, VLMConfig
from prime_rl.configs.components.trainer.moe import (
    DeepGemmFP8MoEComputeConfig,
    MegaMoeMoEDispatchConfig,
    MoEBalanceConfig,
    MoERuntimeConfig,
    MXFP8MoEComputeConfig,
    MXFP8Recipe,
    NVFP4MoEComputeConfig,
    TorchMoEDispatchConfig,
)

AttnImplementation: TypeAlias = Literal["flash_attention_2", "flash_attention_3", "flash_attention_4", "auto"]

DSABackend: TypeAlias = Literal["tilelang", "cudnn_flashmla"]

MODULE_TARGET_SEPARATOR = "@"


class ActivationCheckpointConfig(BaseConfig):
    """Activation checkpointing: recompute activations in the backward pass instead of keeping them in memory."""

    mode: Literal["full", "selective"] = "full"
    """Both modes checkpoint whole transformer blocks. ``selective`` additionally retains selected operations."""

    freq: int = Field(1, ge=1)
    """Apply activation checkpointing to every N layers."""

    targets: list[str] | None = None
    """Operator names or namespaces retained in selective mode. ``None`` uses the default targets; an explicit list replaces them. Append ``@<module path pattern>`` to retain an operator only inside matching modules, for example ``"prime_rl::fp8_blockwise_mm@self_attn.o_b_proj"``. The pattern is an ``fnmatch`` glob over module paths relative to the checkpointed block, and it also covers the matching modules' descendants. Module-qualified targets require ``model.compile``, and the trainer raises after the first training forward if one matched no traced operation."""

    @field_validator("targets")
    @classmethod
    def validate_targets(cls, targets: list[str] | None) -> list[str] | None:
        for target in targets or []:
            operation, separator, module_pattern = target.partition(MODULE_TARGET_SEPARATOR)
            if not operation or (separator and (not module_pattern or MODULE_TARGET_SEPARATOR in module_pattern)):
                raise ValueError(
                    f"Invalid activation checkpointing target {target!r}: expected an operator or namespace, "
                    "optionally followed by '@<module path pattern>'."
                )
        return targets

    token_chunk_size: int | None = Field(None, ge=3)
    """Experimental. Checkpoint token-local blocks in chunks of this many tokens per rank, so their recompute and backward hold one chunk's activations at a time. Only supported for Nemotron-H, whose MoE layers are the only blocks it chunks; it has no effect on other models. Requires ``ep == 1`` or ``ep == cp``, and ``model.moe_balance`` without ``seq_aux_coeff`` or ``lei_coeff``. ``None`` checkpoints every block whole."""


class ActivationOffloadingConfig(BaseConfig):
    """Offload tensors saved for backward to pinned CPU memory during the forward pass."""

    max_inflight_activations: int = Field(5, ge=1)
    """Max activations kept on GPU while their offload copies are in flight on the side stream. Higher values give more copy/compute overlap at the cost of GPU memory."""


OffloadMode: TypeAlias = Literal["none", "optimizer", "full"]


class CompileConfig(BaseConfig):
    """``torch.compile`` of the transformer blocks."""

    fullgraph: bool = False
    """Compile transformer blocks with ``fullgraph=True``."""

    mode: Literal["reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs", "lite"] | None = None
    """``torch.compile`` mode. ``reduce-overhead`` records CUDA graphs to cut kernel launch overhead; ``max-autotune`` modes trade longer compile times for tuned kernels (``max-autotune`` also records CUDA graphs, ``max-autotune-no-cudagraphs`` does not). CUDA-graphed layers re-record on new input shapes. ``None`` uses PyTorch's default mode."""


class FusionsConfig(BaseConfig):
    """Runtime parameter fusions."""

    enabled: list[Literal["gate_up", "qkv"]] = ["gate_up", "qkv"]
    """Runtime parameter fusions. ``gate_up`` runs each MoE expert's gate and up projections as one grouped GEMM; ``qkv`` runs attention's q, k and v projections as one GEMM. Only modules that support a fusion are packed, checkpoints keep the canonical parameter names and shapes, and fusions are skipped when LoRA is enabled. Set to ``[]`` to disable."""

    shard_fused_on_dim1: bool = False
    """Experimental. Shard fused 2-D weights along dim 1 under FSDP so that weight loading and checkpointing are zero-copy: the checkpoint reads and writes the fused weights and their optimizer state in place, instead of assembling a full copy of every fused weight on each rank first. Requires the hidden size to be divisible by the FSDP shard mesh size."""


class LoRAConfig(BaseConfig):
    """LoRA adapters. The trainer freezes all non-adapter parameters."""

    rank: int = Field(16, ge=1)
    """Rank of the low-rank decomposition matrices."""

    alpha: float = Field(32.0, ge=0)
    """LoRA scaling parameter."""

    dropout: float = Field(0.0, ge=0, le=1)
    """LoRA dropout rate."""

    target_modules: list[str] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "experts",
        "fc1_latent_proj",
        "fc2_latent_proj",
    ]
    """Module names or regex patterns to apply LoRA to. Simple names (e.g. ``q_proj``) match any component in the module path; regex patterns match anywhere in the name. Names unknown to the current model are silently ignored, so defaults cover multiple architectures. NemotronH note: ``experts`` matches the ReLU² grouped experts; ``fc1_latent_proj``/``fc2_latent_proj`` adapt the latent projections. Add ``in_proj``/``out_proj`` to also LoRA Mamba."""

    init_from: str | None = None
    """A checkpoint step of another LoRA run, local or remote (``s3://.../step_<N>``), to start the adapter from. The
    base still loads from ``model.name`` and must be the one the step was trained on, with the same ``rank``,
    ``alpha`` and adapted modules; the optimizer, progress and data start fresh. Ignored on resume, which loads the
    run's own adapter."""

    merge_for_inference: bool = False
    """Merge the adapter into the base weights on the trainer and send full weights, so inference serves a plain model without LoRA. Otherwise only the adapter is sent."""


class DebugModelConfig(BaseConfig):
    """Debugging knobs for the model and distributed training."""

    num_layers: int | None = None
    """Override the number of transformer layers (truncates the model). If None, loads all layers."""

    force_balanced_routing: bool = False
    """Replace MoE token-choice routing with a round-robin assignment so every expert sees an equal share. Intended for fake-data smoke tests where untrained routing would otherwise OOM under severe imbalance. Gating scores are still gathered from the override indices so the forward pass stays consistent."""


_DEFAULT_FP8_IGNORE_PATTERNS: list[str] = [
    "lm_head",
    "router",
    # Use escaped dots — re.search treats `.` as any-char, so the previous
    # "mlp.gate." pattern was also matching dense MLP `mlp.gate_proj` (the
    # trailing `.` was matching `_`). That left the dense MLP gate projection
    # in BF16 on the trainer while inference quantized it to FP8, causing
    # hidden-state drift before the MoE router.
    r"mlp\.gate\.",
    r"shared_expert\.output_gate",  # Qwen3.5 MoE: nn.Linear(hidden, 1, bias=False)
    "eh_proj",
    "weights_proj",
    "in_proj_a",
    "in_proj_b",
]


class QuantizedLinearConfig(BaseConfig):
    """Settings shared by the quantized dense linear formats."""

    quantized_all_gather: bool = False
    """FSDP all-gathers the quantized linears' weights as the GEMM's quantized casts instead of in bf16: fewer
    all-gather bytes, and the GEMMs one all-gather serves (forward, activation-checkpoint recompute, backward) share its
    cast, from the bf16 rounding of the master weight, as the GEMM casts a bf16 weight. Applies to the linears whose
    rows split into whole quantization blocks over the FSDP ranks; the others keep the bf16 all-gather. Checkpoints hold
    plain tensors either way."""

    all_gather_ignore_patterns: list[str] = [r"kv_b_proj$"]
    """Linear module names that keep the bf16 all-gather under ``quantized_all_gather`` (their GEMMs stay quantized):
    modules whose weight the model reads directly instead of calling the module, such as GLM's absorbed MLA
    ``kv_b_proj``."""


class FP8Config(QuantizedLinearConfig):
    """Replace dense linear modules with DeepGEMM FP8 linears."""

    type: Literal["fp8"] = "fp8"
    ignore_patterns: list[str] = _DEFAULT_FP8_IGNORE_PATTERNS
    """Dense linear module names excluded from DeepGEMM FP8 replacement."""

    extra_ignore_patterns: list[str] = []
    """Patterns appended to `ignore_patterns`, to exclude model-specific modules while keeping the defaults."""


class MXFP8Config(QuantizedLinearConfig):
    """Replace dense linear modules with torchao MXFP8 linears."""

    type: Literal["mxfp8"] = "mxfp8"
    recipe: MXFP8Recipe = "mxfp8_rceil"
    """MXFP8 recipe for dense linear modules."""

    ignore_patterns: list[str] = _DEFAULT_FP8_IGNORE_PATTERNS
    """Dense linear module names excluded from torchao MXFP8 replacement."""

    extra_ignore_patterns: list[str] = []
    """Patterns appended to `ignore_patterns`, to exclude model-specific modules while keeping the defaults."""


class NVFP4Config(BaseConfig):
    """Replace dense linear modules with NVFP4 linears matching the engines' online NVFP4 per-token linear
    (``quantization_config.linear = {weight = "nvfp4", activation = "nvfp4_per_token"}``, SM100): NVFP4 forward on the
    FP4 tensor cores, MXFP8 backward on the forward's NVFP4 operands. Keep ``ignore_patterns`` in step with the
    engines' ``quantization_config.ignore``."""

    type: Literal["nvfp4"] = "nvfp4"

    four_over_six: bool = False
    """Pick each activation block's scale with 4/6, as the engines do with ``FLASHINFER_NVFP4_4OVER6=1``."""

    ignore_patterns: list[str] = [
        *_DEFAULT_FP8_IGNORE_PATTERNS,
        "hyper_connection",
        r"\.ple\.",
        "indexer",
        "visual",
    ]
    """Dense linear module names kept in bf16: routers and gates, lm_head, hyper-connections, n-gram position
    learning, sparse-attention indexers and vision."""

    extra_ignore_patterns: list[str] = []
    """Patterns appended to `ignore_patterns`, to exclude model-specific modules while keeping the defaults."""

    scale_groups: list[list[str]] = [
        ["q_proj", "k_proj", "v_proj"],
        ["gate_proj", "up_proj"],
        ["in_proj_qkv", "in_proj_z"],
    ]
    """Sibling linears the engines fuse into one layer and quantize with one weight scale; they share it here."""

    @property
    def flashinfer_env(self) -> dict[str, str]:
        """FlashInfer quantizer settings the trainer and the engines share: IEEE division, 4/6 on or off."""
        return {
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "1",
            "FLASHINFER_NVFP4_4OVER6": "1" if self.four_over_six else "0",
        }


QuantizationConfig: TypeAlias = Annotated[FP8Config | MXFP8Config | NVFP4Config, Field(discriminator="type")]


class ScratchInit(BaseConfig):
    """The model's own random init (its ``_init_weights``, with the ``initializer_range`` of ``model.name``'s
    config.json); ``model.name`` supplies only the architecture and the tokenizer."""

    type: Literal["scratch"] = "scratch"

    seed: int = 0
    """Seed of the init: the same seed gives the same weights on the same GPU layout."""


class PretrainedInit(BaseConfig):
    """The weights stored at ``model.name``: an HF model (Hub id or local directory), or a checkpoint step directory
    (``.../step_<N>``) of another run, whose ``trainer/`` weights load and whose ``config.json`` and tokenizer files
    supply the architecture and the tokenizer. A step directory starts the run at step 0 with a fresh optimizer,
    scheduler and data."""

    type: Literal["pretrained"] = "pretrained"


InitConfig: TypeAlias = Annotated[ScratchInit | PretrainedInit, Field(discriminator="type")]


def validate_frozen_engram_tables(model: "TrainerModelConfig", inference_model: str, fix: str) -> None:
    """The trainer leaves frozen n-gram tables out of every update, so inference must load them from HF weights."""
    if not model.freeze_engram_tables:
        return
    # Same rule as the inference server's, on the paths this host sees
    if is_remote_url(inference_model) or (Path(inference_model) / "trainer").is_dir():
        raise ValueError(
            f"model.freeze_engram_tables needs inference to start from HF weights, but its model {inference_model} is a "
            "checkpoint step directory: the server would start with random n-gram tables, and the trainer leaves "
            f"frozen tables out of every weight update. {fix}"
        )


class TrainerModelConfig(BaseModelConfig):
    """The model to train, its parallelism, precision and kernels."""

    vlm: VLMConfig | None = None
    """VLM configuration. Setting this enables vision-language model support."""

    init: InitConfig = PretrainedInit()
    """Where the weights start. A resumed run loads its own checkpoint instead, whatever the type."""

    seq_len: int = 2048
    """Sequence length the model is trained on."""

    attn: AttnImplementation = "auto"
    """Attention implementation. ``auto`` selects FA3 on Hopper (SM90) and FA4 on Blackwell (SM100+)."""

    compile: CompileConfig | None = CompileConfig()
    """Compile the model with ``torch.compile``. If None, the model runs eagerly."""

    fusions: FusionsConfig = FusionsConfig()
    """Runtime parameter fusions."""

    ac: ActivationCheckpointConfig | None = ActivationCheckpointConfig()
    """Activation checkpointing configuration. If None, activation checkpointing is disabled."""

    ac_offloading: ActivationOffloadingConfig | None = ActivationOffloadingConfig()
    """Activation offloading configuration. If None, activation offloading is disabled."""

    offload: OffloadMode = "optimizer"
    """CPU offloading. ``optimizer`` keeps optimizer states (momentum, variance) in CPU RAM and weights on GPU. ``full`` keeps FP32 masters, optimizer states, and accumulated gradients in CPU RAM and runs each optimizer chunk on CPU as soon as its last gradient arrives, overlapped with backward; it supports AdamW, SignSGD and Muon, and rounds each gradient to BF16 once before the FP32 CPU update. AdamW and SignSGD disable gradient clipping; Muon keeps it, orthogonalizing on the GPU during the final backward. ``none`` keeps everything on GPU."""

    cache_quantized_casts: bool = False
    """Cast each weight that FSDP all-gathers quantized (``quantization.quantized_all_gather``,
    ``moe.compute.quantized_all_gather``) once per optimizer step instead of on every all-gather: every micro step's
    forward, recompute and backward reuse the step's first cast. Holds one quantized copy of each local shard until the
    optimizer step."""

    reshard_after_forward: bool = True
    """Reshard the model after each forward pass."""

    dp_replicate: int = 1
    """Data parallel dim where model weights are replicated."""

    ep: int | Literal["auto"] = "auto"
    """Expert parallelism degree for MoE layers. 1 disables EP. ``auto`` resolves for MoE models to the largest degree up to 8 that divides both ``fsdp_island_size = world_size // dp_replicate`` and the expert count and is a multiple of ``cp``, and to 1 for non-MoE models. Set an explicit integer to override."""

    moe: MoERuntimeConfig = MoERuntimeConfig()
    """Routed-expert compute and token-dispatch runtime."""

    moe_balance: MoEBalanceConfig | None = None
    """MoE router load balancing (aux-loss-free, SMEBU, or quantile balancing) for supervised training (SFT / pretrain).
    If None, router selection biases are not updated."""

    cp: int = 1
    """Context parallelism degree. 1 disables CP."""

    cp_layout: Literal["contiguous", "zigzag"] = "contiguous"
    """How CP splits a row. `contiguous`: rank `r` holds chunk `r` of `cp`. `zigzag`: chunks `r` and `2 * cp - 1 - r`
    of `2 * cp` (`cp_chunks`), evening out single-document rows. SFT and pretraining, for models that support it."""

    @property
    def cp_chunks(self) -> int:
        return self.cp * (2 if self.cp_layout == "zigzag" and self.cp > 1 else 1)

    optimization_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for model optimization."""

    reduce_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for gradient/parameter reductions."""

    bf16_grad_transport: bool = False
    """Send BF16 gradients as BF16 in the FSDP reduce-scatters whose ranks are all on different nodes (e.g. the experts' with EP equal to the GPUs per node): an all-to-all of each rank's gradient chunks, summed in FP32 on the rank that owns them, instead of casting to FP32 before NCCL's reduce-scatter. The same values are added in the same precision, in a different order, with half the bytes on the network. Needs ``reduce_dtype = "float32"`` and a reduce-scatter every micro step: gradients that FSDP accumulates without syncing (``set_requires_gradient_sync(False)``) are FP32 sums, which the BF16 cast would round."""

    ep_prefetch_layers: Literal[1, 2] = 1
    """How many decoder layers to prefetch in each direction with expert parallelism. Two uses more GPU memory."""

    reduce_scatter_max_input_buffers: int = Field(1, ge=1)
    """Maximum number of FSDP gradient reduce-scatter input buffers kept in flight. Raising it trades memory (about one layer's gradients per extra buffer) for overlap when reduce-scatters are exposed, e.g. MoE without EP or full activation checkpointing."""

    quantization: QuantizationConfig | None = None
    """Low-precision replacement of dense linear modules. If None, no dense linear is quantized."""

    dsa_backend: DSABackend = "cudnn_flashmla"
    """Kernels for the sparse attention of ``glm_moe_dsa`` (DSA sparse MLA, e.g. GLM-5), ``deepseek_v4`` and ``deepseek_v41``. ``cudnn_flashmla`` runs the FlashMLA sparse prefill forward with the cuDNN frontend CuTe-DSL backward; it needs an SM90, SM100 or SM103 GPU, vLLM's bundled FlashMLA (installed with the ``gpu`` extra), 64 or 128 attention heads and head_dim 512, and setup fails otherwise. ``tilelang`` runs the TileLang forward and backward."""

    kv_precision: Literal["auto", "bf16", "fp8"] = "auto"
    """Precision the sparse attention of ``deepseek_v4``, ``deepseek_v41``, ``glm_moe_dsa`` and ``glm5_next`` reads keys and values at, to match vLLM's KV cache. ``fp8`` rounds them as an FP8 cache stores them, with a straight-through gradient: DeepSeek V4 and V4.1 as ``fp8_ds_mla``, and GLM-5 and GLM-5.3 Flash to unscaled e4m3, with the queries as vLLM's FP8 attention reads them. ``auto`` follows vLLM's default cache: ``fp8`` for DeepSeek V4 and V4.1, and for GLM-5 and GLM-5.3 Flash on SM10x GPUs (B200, B300); ``bf16`` otherwise. An RL run resolves ``auto`` to ``bf16`` when every engine sets ``kv_cache_dtype = "bfloat16"``. ``fp8`` fails on other models, which read keys and values in bf16."""

    dsv4_compressor_backend: Literal["cudnn", "torch"] = "cudnn"
    """Backend of the DeepSeek V4 compressors' softmax-gated pooling. ``cudnn`` runs the cuDNN frontend's fused CSA/HCA compressor where its kernels apply: an SM100 or newer GPU, bf16 activations, and a compress rate of 2 or 4, or 128 with head_dim 128 or 512. Elsewhere it silently runs the torch ops, so on SM90 GPUs such as the H100 and H200 ``cudnn`` runs torch. ``cudnn`` scans each entry's document list, so it wins on rows of few long documents and loses to the flat torch ops on rows of many short documents. ``torch`` always runs the torch ops."""

    freeze_moe_router: bool | Literal["auto"] = "auto"
    """Freeze MoE router gate parameters. ``auto``: ``True`` for RL, ``False`` for SFT; a no-op on non-MoE models. Frozen routers get no optimizer state, so resuming a checkpoint saved with a frozen router with ``freeze_moe_router=false`` fails on missing DCP keys."""

    freeze_engram_tables: bool = False
    """Freeze the hashed n-gram tables (DeepSeek-V4.1's engram tables, ~98B parameters each), so they carry no gradient or optimizer state, stay out of FSDP and are stored in bf16. The layers reading them still train. Required by DeepSeek-V4.1, which fails at setup without it; a no-op on models without n-gram tables."""

    lora: LoRAConfig | None = None
    """LoRA configuration. If None, LoRA is disabled."""

    debug: DebugModelConfig = DebugModelConfig()
    """Debugging knobs for the model and distributed training."""

    fused_lm_head_token_chunk_size: int | Literal["disabled"] = 8192
    """Flattened token chunk size for the fused LM head. ``int >= 1`` sets the tokens per LM-head chunk explicitly; ``disabled`` uses the vanilla LM head. In SFT the fused head computes the summed cross-entropy and its gradients chunk by chunk, holding one chunk's full-vocab logits at a time."""

    @model_validator(mode="after")
    def validate_scratch_lora(self):
        if self.init.type == "scratch" and self.lora is not None:
            raise ValueError('model.lora adapts pretrained weights, which model.init.type = "scratch" does not load')
        return self

    @model_validator(mode="after")
    def bf16_grad_transport_requires_fp32_reduce(self):
        if self.bf16_grad_transport and self.reduce_dtype != "float32":
            raise ValueError('model.bf16_grad_transport sums in FP32, so it needs model.reduce_dtype = "float32"')
        return self

    @model_validator(mode="after")
    def validate_cp(self):
        if self.cp > 1 and self.attn not in ["flash_attention_2", "flash_attention_3", "flash_attention_4", "auto"]:
            raise ValueError("CP is only supported with flash attention 2, 3, or 4")
        return self

    @model_validator(mode="after")
    def module_qualified_ac_targets_require_compile(self):
        if (
            self.compile is None
            and self.ac is not None
            and any(MODULE_TARGET_SEPARATOR in target for target in self.ac.targets or [])
        ):
            raise ValueError("Module-qualified model.ac.targets require model.compile.")
        return self

    @model_validator(mode="after")
    def ac_offloading_requires_ac(self):
        """Activation offloading requires activation checkpointing, so ``ac = None`` disables both."""
        if self.ac is None:
            self.ac_offloading = None
        return self

    @model_validator(mode="after")
    def validate_token_chunk_size_with_moe_balance(self):
        if (
            self.ac is not None
            and self.ac.token_chunk_size is not None
            and self.moe_balance is not None
            and (self.moe_balance.seq_aux_coeff > 0 or self.moe_balance.lei_coeff > 0)
        ):
            raise ValueError(
                "model.ac.token_chunk_size does not support model.moe_balance.seq_aux_coeff or lei_coeff: "
                "those losses couple tokens across the micro-batch, while token chunking runs each MoE layer per chunk. "
                'Set both to 0 (seq_aux_coeff defaults to 1e-4 for model.moe_balance.type = "quantile").'
            )
        return self

    @model_validator(mode="after")
    def validate_moe_runtime(self):
        if self.ep == 1:
            return self

        compute = self.moe.compute
        dispatch = self.moe.dispatch
        if isinstance(dispatch, TorchMoEDispatchConfig) and dispatch.transport == "mxfp8":
            if not isinstance(compute, MXFP8MoEComputeConfig):
                raise ValueError("MXFP8 transport requires model.moe.compute.type='mxfp8'.")
        return self

    @model_validator(mode="after")
    def validate_quantized_all_gather(self):
        compute = self.moe.compute
        flags = []
        if (
            isinstance(compute, (DeepGemmFP8MoEComputeConfig, MXFP8MoEComputeConfig, NVFP4MoEComputeConfig))
            and compute.quantized_all_gather
        ):
            if isinstance(self.moe.dispatch, MegaMoeMoEDispatchConfig):
                raise ValueError(
                    "model.moe.compute.quantized_all_gather does not apply to Mega MoE layers, whose kernels compute "
                    "the experts."
                )
            if self.fusions.shard_fused_on_dim1:
                raise ValueError(
                    "model.moe.compute.quantized_all_gather casts each FSDP shard of whole experts, but "
                    "model.fusions.shard_fused_on_dim1 shards the packed expert weights on dim 1."
                )
            flags.append("model.moe.compute.quantized_all_gather")
        if isinstance(self.moe.dispatch, MegaMoeMoEDispatchConfig) and self.moe.dispatch.quantized_all_gather:
            if self.fusions.shard_fused_on_dim1:
                raise ValueError(
                    "model.moe.dispatch.quantized_all_gather casts each FSDP shard of whole experts, but "
                    "model.fusions.shard_fused_on_dim1 shards the packed expert weights on dim 1."
                )
            flags.append("model.moe.dispatch.quantized_all_gather")
        if isinstance(self.quantization, QuantizedLinearConfig) and self.quantization.quantized_all_gather:
            flags.append("model.quantization.quantized_all_gather")
        for flag in flags:
            if self.lora is not None:
                raise ValueError(
                    f"{flag} does not support LoRA: LoRA modules hold their adapters, not the base weights, as their "
                    "parameters."
                )
            # Full offload recasts the GPU parameters to their compute dtype after fully_shard, which drops the masters
            if self.offload == "full":
                raise ValueError(f'{flag} does not support model.offload = "full".')
        if self.cache_quantized_casts and not flags:
            raise ValueError("model.cache_quantized_casts needs a quantized all-gather flag.")
        if "model.quantization.quantized_all_gather" in flags and self.fusions.shard_fused_on_dim1:
            raise ValueError(
                "model.quantization.quantized_all_gather casts whole blocks of rows of each FSDP shard, which "
                "model.fusions.shard_fused_on_dim1 does not give."
            )
        return self


def rl_micro_batch_multiple(model: TrainerModelConfig) -> int:
    """RL micro batches are padded to a multiple of this: one shard per CP rank, and MXFP8 linears quantize
    grad_output in 32-token blocks per CP rank."""
    if isinstance(model.quantization, MXFP8Config):
        return model.cp * 32
    return model.cp
