import re
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from prime_rl.configs.monitors import MonitorsConfig
from prime_rl.configs.shared import (
    BaseCheckpointConfig,
    BaseModelConfig,
    ControlConfig,
    EnvVars,
    FileSystemWeightBroadcastConfig,
    GCConfig,
    HeartbeatConfig,
    ResumeConfig,
    TrainerLogConfig,
    VLMConfig,
    WeightBroadcastConfig,
    ZMQTransportConfig,
)
from prime_rl.utils.config import BaseConfig, default_output_dir

# -- Shared trainer configs (used by both SFT and RL trainers) --

AttnImplementation: TypeAlias = Literal["flash_attention_2", "flash_attention_3", "flash_attention_4", "auto"]
DSABackend: TypeAlias = Literal["tilelang", "cudnn_flashmla"]

MODULE_TARGET_SEPARATOR = "@"


class ActivationCheckpointConfig(BaseConfig):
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
    """Experimental. Checkpoint token-local blocks in chunks of this many tokens per rank, so their recompute and backward hold one chunk's activations at a time. Only supported for Nemotron-H, whose MoE layers are the only blocks it chunks; it has no effect on other models. Requires ``ep == 1`` or ``ep == cp``. ``None`` checkpoints every block whole."""


class ActivationOffloadingConfig(BaseConfig):
    """Offload tensors saved for backward to pinned CPU memory during the forward pass."""

    max_inflight_activations: int = Field(5, ge=1)
    """Max activations kept on GPU while their offload copies are in flight on the side stream. Higher values give more copy/compute overlap at the cost of GPU memory."""


OffloadMode: TypeAlias = Literal["none", "optimizer", "full"]


class CompileConfig(BaseConfig):
    fullgraph: bool = False
    """Compile transformer blocks with ``fullgraph=True``."""

    mode: Literal["reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs", "lite"] | None = None
    """``torch.compile`` mode. ``reduce-overhead`` records CUDA graphs to cut kernel launch overhead; ``max-autotune`` modes trade longer compile times for tuned kernels (``max-autotune`` also records CUDA graphs, ``max-autotune-no-cudagraphs`` does not). CUDA-graphed layers re-record on new input shapes. ``None`` uses PyTorch's default mode."""


class FusionsConfig(BaseConfig):
    enabled: list[Literal["gate_up", "qkv"]] = ["gate_up", "qkv"]
    """Runtime parameter fusions. ``gate_up`` runs each MoE expert's gate and up projections as one grouped GEMM; ``qkv`` runs attention's q, k and v projections as one GEMM. Only modules that support a fusion are packed, checkpoints keep the canonical parameter names and shapes, and fusions are skipped when LoRA is enabled. Set to ``[]`` to disable."""

    shard_fused_on_dim1: bool = False
    """Experimental. Shard fused 2-D weights along dim 1 under FSDP so that weight loading and checkpointing are zero-copy: the checkpoint reads and writes the fused weights and their optimizer state in place, instead of assembling a full copy of every fused weight on each rank first. Requires the hidden size to be divisible by the FSDP shard mesh size."""


class LoRAConfig(BaseConfig):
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


class DebugModelConfig(BaseConfig):
    num_layers: int | None = None
    """Override the number of transformer layers (truncates the model)."""

    force_balanced_routing: bool = False
    """Replace MoE token-choice routing with a round-robin assignment so every expert sees an equal share. Intended for fake-data smoke tests where untrained routing would otherwise OOM under severe imbalance. Gating scores are still gathered from the override indices so the forward pass stays consistent."""


MXFP8Recipe: TypeAlias = Literal["mxfp8_rceil", "mxfp8_rceil_wgrad_with_hp"]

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


class FP8Config(BaseConfig):
    type: Literal["fp8"] = "fp8"
    ignore_patterns: list[str] = _DEFAULT_FP8_IGNORE_PATTERNS
    """Dense linear module names excluded from DeepGEMM FP8 replacement."""

    extra_ignore_patterns: list[str] = []
    """Patterns appended to `ignore_patterns`, to exclude model-specific modules while keeping the defaults."""


class MXFP8Config(BaseConfig):
    type: Literal["mxfp8"] = "mxfp8"
    recipe: MXFP8Recipe = "mxfp8_rceil"
    """MXFP8 recipe for dense linear modules."""

    ignore_patterns: list[str] = _DEFAULT_FP8_IGNORE_PATTERNS
    """Dense linear module names excluded from torchao MXFP8 replacement."""

    extra_ignore_patterns: list[str] = []
    """Patterns appended to `ignore_patterns`, to exclude model-specific modules while keeping the defaults."""


QuantizationConfig: TypeAlias = Annotated[FP8Config | MXFP8Config, Field(discriminator="type")]


class MoEComputeConfigBase(BaseConfig):
    apply_to: str | list[Annotated[int, Field(ge=0, strict=True)]] = "all"
    """Model layers to use this backend for: ``"all"``, a percentage such as ``"85%"``,
    or zero-based layer indices such as ``[0, 1, 2]``. Percentages select the first fraction
    of model layers, rounded down. Other expert groups use BF16 compute and transport.
    """

    @field_validator("apply_to")
    @classmethod
    def validate_apply_to(cls, value: str | list[int]) -> str | list[int]:
        if isinstance(value, str) and value != "all":
            if re.fullmatch(r"\d+(?:\.\d+)?%", value) is None or float(value[:-1]) > 100:
                raise ValueError('apply_to must be "all", a percentage from "0%" to "100%", or a list of layer indices')
        return value

    def resolve_layers(self, num_layers: int) -> set[int]:
        if isinstance(self.apply_to, list):
            invalid = [index for index in self.apply_to if index >= num_layers]
            if invalid:
                raise ValueError(
                    f"apply_to layer indices {invalid} are out of range for a model with {num_layers} layers"
                )
            return set(self.apply_to)
        count = num_layers if self.apply_to == "all" else int(num_layers * float(self.apply_to[:-1]) / 100)
        return set(range(count))


class BF16MoEComputeConfig(MoEComputeConfigBase):
    """Run routed experts in bfloat16."""

    type: Literal["bf16"] = "bf16"
    backend: Literal["torch", "sonicmoe", "fused_gather"] = "torch"
    """Expert compute implementation. ``fused_gather`` stores each received token once and gathers the gate_up GEMM's
    rows from it, with the SwiGLU in that GEMM's epilogue (SM90 only, SwiGLU experts without biases); it pairs with
    ``dispatch.type = "torch"`` (bf16 transport) or ``"copy_engine"``."""


class DeepGemmFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with DeepGEMM FP8 kernels."""

    type: Literal["deepgemm_fp8"] = "deepgemm_fp8"

    backend: Literal["grouped", "fused_gather"] = "grouped"
    """``grouped`` runs the expert GEMMs on the dispatch's expert input. ``fused_gather`` keeps the bf16
    ``fused_gather`` backend's dataflow with the forward and input-gradient GEMMs in blockwise FP8 and the weight
    gradients in bf16; it needs ``dispatch.type = "copy_engine"`` and ``fp8_all_gather`` (SM90 only)."""

    fp8_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as the GEMM's 128 x 128-block FP8 casts: half the all-gather bytes,
    and one cast per all-gather instead of one per GEMM. Needs FSDP
    to shard the expert weights on the expert dimension into equal shards (no ``fusions.shard_fused_on_dim1``), no
    LoRA, and ``backend = "fused_gather"``. Checkpoints hold plain tensors either way."""


class MXFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with Prime's vendored MXFP8 implementation."""

    type: Literal["mxfp8"] = "mxfp8"
    recipe: MXFP8Recipe = "mxfp8_rceil"
    """MXFP8 expert-compute recipe."""


class NVFP4MoEComputeConfig(MoEComputeConfigBase):
    """Run routed experts with the numerics of vLLM's online ``nvfp4_per_token`` MoE: NVFP4 forward with per-token
    activation scales and the engines' load-time weight quantizer, MXFP8 backward on the dequantized operands (SM100).
    In ``rl`` the engines must run ``quantization = "online"`` with ``quantization_config.moe = "nvfp4_per_token"``."""

    type: Literal["nvfp4"] = "nvfp4"
    four_over_six: bool = False
    """Choose each activation block's scale with 4/6 (the lower-error of the max-6 and max-4 scales), as FlashInfer's
    ``FLASHINFER_NVFP4_4OVER6``. ``rl`` applies the same setting to the engines. Weights never use it."""

    @property
    def flashinfer_env(self) -> dict[str, str]:
        """FlashInfer quantizer settings the trainer and the engines share: IEEE division, 4/6 on or off."""
        return {
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "1",
            "FLASHINFER_NVFP4_4OVER6": "1" if self.four_over_six else "0",
        }


MoEComputeConfig: TypeAlias = Annotated[
    BF16MoEComputeConfig | DeepGemmFP8MoEComputeConfig | MXFP8MoEComputeConfig | NVFP4MoEComputeConfig,
    Field(discriminator="type"),
]


class TorchMoEDispatchConfig(BaseConfig):
    """Dispatch and combine routed tokens with torch all-to-all collectives."""

    type: Literal["torch"] = "torch"
    transport: Literal["bf16", "mxfp8"] = "bf16"
    """Wire format for routed activations and their reverse-path gradients."""


class DeepEPMoEDispatchConfig(BaseConfig):
    """Dispatch and combine routed tokens with DeepEP."""

    type: Literal["deepep"] = "deepep"
    num_sms: int = Field(32, ge=1)
    """SMs allocated to DeepEP communication kernels."""


class CopyEngineMoEDispatchConfig(BaseConfig):
    """Dispatch and combine routed tokens inside one node with GPU copy engines over symmetric memory, overlapped with
    the expert GEMMs and the shared expert. Requires ``compute.backend = "fused_gather"`` (``bf16`` or
    ``deepgemm_fp8``) and an expert-parallel group within one node."""

    type: Literal["copy_engine"] = "copy_engine"


class LLEPConfig(BaseConfig):
    """Least-loaded expert parallelism (https://arxiv.org/abs/2601.17111): a rank whose experts are overloaded hands
    part of their routes, with a copy of the experts' weights, to the least-loaded ranks. The computation stays exact."""

    alpha: float = Field(1.05, ge=1.0)
    """A rank counts as full at ``alpha`` times the mean routes per rank."""

    min_chunk: int = Field(1024, ge=1)
    """Fewest routes worth copying an expert's weights to another rank."""

    lam: float = Field(1.1, ge=0.0)
    """Below this busiest-rank over mean-rank load, every expert stays on its own rank (standard EP)."""

    max_foreign: int = Field(8, ge=1)
    """Experts a rank can compute for other ranks; each costs one expert's weights (and gradients) of memory."""

    chunk_tokens: int | None = Field(None, ge=1)
    """Tokens per rank per kernel call. A larger batch runs as several calls, so the symmetric buffers hold one chunk
    instead of the whole batch (for long sequences). ``None``: one call per layer."""

    max_recv: float = Field(1.3, gt=0.0)
    """Routes a rank's buffers hold, as a multiple of its own routes (``max_tokens_per_rank * top_k``). The plan keeps
    every rank within about ``max(alpha, lam)`` of the mean, so this can be far below the ``ep`` multiple plain Mega MoE
    reserves. A plan that would exceed it (only when helpers run out of foreign slots) stops the kernel with an error."""

    @model_validator(mode="after")
    def validate_max_recv(self):
        if self.max_recv < max(self.alpha, self.lam):
            raise ValueError("model.moe.dispatch.llep.max_recv must be at least max(alpha, lam).")
        return self


class MegaMoeMoEDispatchConfig(BaseConfig):
    type: Literal["mega_moe"] = "mega_moe"
    precision: Literal["bf16", "mxfp8", "mxfp8_qat", "fp8", "fp8_bwd", "nvfp4"] = "bf16"
    """Expert GEMM precision. ``mxfp8``: forward and backward in MXFP8 (SM100). ``mxfp8_qat``: MXFP8 forward, BF16
    backward on the forward's dequantized weights, as MXFP8 quantization-aware training computes (SM100). ``fp8``:
    forward and backward in blockwise FP8 (SM90). ``fp8_bwd``: BF16 forward, blockwise FP8 backward (SM90).
    ``nvfp4``: NVFP4 forward as vLLM's online ``nvfp4_per_token`` MoE computes it (per-token activation and per-expert
    weight scales), MXFP8 backward on the forward's NVFP4 operands (SM100). In ``rl`` the engines must run that MoE
    quantization with the same ``four_over_six``."""

    four_over_six: bool = False
    """``nvfp4`` only: choose each activation block's scale with 4/6, as FlashInfer's ``FLASHINFER_NVFP4_4OVER6``."""

    max_tokens_per_rank: int | None = Field(None, ge=1)
    """Tokens per rank per MoE call that the symmetric buffer is sized for. Defaults to the rank's share of the
    micro batch under context parallelism (``model.seq_len / model.cp`` for RL,
    ``data.micro_batch_size * data.seq_len / model.cp`` for SFT) and cannot be smaller."""

    num_reserved_sms: int = Field(16, ge=2)
    """SMs left free for concurrent NCCL kernels. In the worst case each NCCL kernel uses all ``NCCL_MAX_CTAS``, so
    at most ``num_reserved_sms // NCCL_MAX_CTAS`` NCCL kernels can run concurrently. FSDP overlaps an all-gather and
    a reduce-scatter, and HSDP (``dp_replicate > 1``) adds an all-reduce, so the trainer sets ``NCCL_MAX_CTAS`` to
    this value divided by 2 (3 under HSDP) when it is unset and requires it to be at most that. Defaults to 32 with
    ``llep``, whose weight copies run next to the grid."""

    llep: LLEPConfig | None = None
    """Balance imbalanced routing with least-loaded expert parallelism. Requires ``precision = "bf16"`` (SM90),
    ``"mxfp8"``, ``"mxfp8_qat"`` or ``"nvfp4"`` (SM100)."""

    @model_validator(mode="after")
    def validate_llep_precision(self):
        if self.llep is not None and self.precision not in ("bf16", "mxfp8", "mxfp8_qat", "nvfp4"):
            raise ValueError(
                "model.moe.dispatch.llep requires model.moe.dispatch.precision 'bf16', 'mxfp8', 'mxfp8_qat' or 'nvfp4'."
            )
        return self

    @model_validator(mode="after")
    def validate_four_over_six(self):
        if self.four_over_six and self.precision != "nvfp4":
            raise ValueError("model.moe.dispatch.four_over_six requires model.moe.dispatch.precision 'nvfp4'.")
        return self

    @model_validator(mode="after")
    def llep_reserved_sms(self):
        if self.llep is not None and "num_reserved_sms" not in self.model_fields_set:
            self.num_reserved_sms = 32
        return self


def rl_micro_batch_multiple(model: "ModelConfig") -> int:
    """RL micro batches are padded to a multiple of this: one shard per CP rank, and MXFP8 linears quantize
    grad_output in 32-token blocks per CP rank."""
    if isinstance(model.quantization, MXFP8Config):
        return model.cp * 32
    return model.cp


def mega_moe_max_tokens_per_rank(max_tokens_per_rank: int | None, micro_batch_tokens: int, cp: int) -> int:
    """A rank with more tokens than its buffer fails alone while its peers wait in the kernel, so the
    buffer must hold the rank's full share of the micro batch. Context parallelism splits every micro
    batch evenly over the ``cp`` ranks, so that share is ``micro_batch_tokens / cp``."""
    rank_tokens = -(-micro_batch_tokens // cp)
    if max_tokens_per_rank is None:
        return rank_tokens
    if max_tokens_per_rank < rank_tokens:
        raise ValueError(
            f"model.moe.dispatch.max_tokens_per_rank ({max_tokens_per_rank}) must be at least the tokens a rank "
            f"holds per micro batch ({micro_batch_tokens} tokens over cp={cp}: {rank_tokens})."
        )
    return max_tokens_per_rank


MoEDispatchConfig: TypeAlias = Annotated[
    TorchMoEDispatchConfig | CopyEngineMoEDispatchConfig | DeepEPMoEDispatchConfig | MegaMoeMoEDispatchConfig,
    Field(discriminator="type"),
]


class MoERuntimeConfig(BaseConfig):
    """Independent routed-expert compute and token-dispatch choices."""

    compute: MoEComputeConfig = BF16MoEComputeConfig()
    dispatch: MoEDispatchConfig = TorchMoEDispatchConfig()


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


class ModelConfig(BaseModelConfig):
    vlm: VLMConfig | None = None
    """VLM configuration. Setting this enables vision-language model support."""

    conversion_dir: Path | None = None
    """Directory for the auto-converted weights (written to a `prime`/`hf` subdirectory). If not set, we write into the model snapshot directory."""

    init: InitConfig = PretrainedInit()
    """Where the weights start. A resumed run loads its own checkpoint instead, whatever the type."""

    seq_len: int = 2048
    """Sequence length the model is trained on."""

    attn: AttnImplementation = "auto"
    """Attention implementation. ``auto`` selects FA3 on Hopper (SM90) and FA4 on Blackwell (SM100+)."""

    compile: CompileConfig | None = CompileConfig()
    """Compile the model with ``torch.compile``."""

    fusions: FusionsConfig = FusionsConfig()
    """Runtime parameter fusions, on by default."""

    ac: ActivationCheckpointConfig | None = ActivationCheckpointConfig()
    """Activation checkpointing configuration. If None, activation checkpointing is disabled."""

    ac_offloading: ActivationOffloadingConfig | None = ActivationOffloadingConfig()
    """Activation offloading configuration. If None, activation offloading is disabled."""

    offload: OffloadMode = "optimizer"
    """CPU offloading. ``optimizer`` keeps optimizer states (momentum, variance) in CPU RAM and weights on GPU. ``full`` keeps FP32 masters, optimizer states, and accumulated gradients in CPU RAM and runs each optimizer chunk on CPU as soon as its last gradient arrives, overlapped with backward; it supports AdamW and SignSGD only, disables gradient clipping, and rounds each gradient to BF16 once before the FP32 CPU update. ``none`` keeps everything on GPU."""

    reshard_after_forward: bool = True
    """Reshard the model after each forward pass."""

    dp_replicate: int = 1
    """Data parallel dim where model weights are replicated."""

    ep: int | Literal["auto"] = "auto"
    """Expert parallelism degree for MoE layers. 1 disables EP. ``auto`` resolves for MoE models to the largest degree up to 8 that divides both ``fsdp_island_size = world_size // dp_replicate`` and the expert count and is a multiple of ``cp``, and to 1 for non-MoE models. Set an explicit integer to override."""

    moe: MoERuntimeConfig = MoERuntimeConfig()
    """Routed-expert compute and token-dispatch runtime."""

    cp: int = 1
    """Context parallelism degree. 1 disables CP."""

    optimization_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for model optimization."""

    reduce_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for gradient/parameter reductions."""

    reduce_scatter_max_input_buffers: int = Field(1, ge=1)
    """Maximum number of FSDP gradient reduce-scatter input buffers kept in flight. Raising it trades memory (about one layer's gradients per extra buffer) for overlap when reduce-scatters are exposed, e.g. MoE without EP or full activation checkpointing."""

    quantization: QuantizationConfig | None = None

    dsa_backend: DSABackend = "cudnn_flashmla"
    """Kernels for the sparse attention of ``glm_moe_dsa`` (DSA sparse MLA, e.g. GLM-5) and ``deepseek_v4``. ``cudnn_flashmla`` (default) runs the FlashMLA sparse prefill forward with the cuDNN frontend CuTe-DSL backward; it needs an SM90, SM100 or SM103 GPU, vLLM's bundled FlashMLA (installed with the ``gpu`` extra), 64 or 128 attention heads and head_dim 512, and setup fails otherwise. ``tilelang`` runs the TileLang forward and backward."""

    dsv4_kv_precision: Literal["bf16", "fp8"] = "fp8"
    """Precision DeepSeek V4 attention reads keys and values at. ``fp8`` rounds them as vLLM's ``fp8_ds_mla`` KV cache stores them, with a straight-through gradient."""

    dsv4_compressor_backend: Literal["cudnn", "torch"] = "cudnn"
    """Backend of the DeepSeek V4 compressors' softmax-gated pooling. ``cudnn`` (default) runs the cuDNN frontend's fused CSA/HCA compressor where its kernels apply: an SM100 or newer GPU, bf16 activations, and a compress rate of 2 or 4, or 128 with head_dim 128 or 512. Elsewhere it silently runs the torch ops, so on SM90 GPUs such as the H100 and H200 ``cudnn`` runs torch. ``cudnn`` scans each entry's document list, so it wins on rows of few long documents and loses to the flat torch ops on rows of many short documents. ``torch`` always runs the torch ops."""

    freeze_moe_router: bool | Literal["auto"] = "auto"
    """Freeze MoE router gate parameters. ``auto`` (default): ``True`` for RL, ``False`` for SFT; a no-op on non-MoE models. Frozen routers get no optimizer state, so resuming a checkpoint saved with a frozen router with ``freeze_moe_router=false`` fails on missing DCP keys."""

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
    def validate_moe_runtime(self):
        compute = self.moe.compute
        dispatch = self.moe.dispatch
        fused_gather = isinstance(compute, BF16MoEComputeConfig) and compute.backend == "fused_gather"
        fp8_fused_gather = isinstance(compute, DeepGemmFP8MoEComputeConfig) and compute.backend == "fused_gather"
        if isinstance(dispatch, CopyEngineMoEDispatchConfig):
            if not (fused_gather or fp8_fused_gather):
                raise ValueError(
                    "model.moe.dispatch.type='copy_engine' requires model.moe.compute.backend = 'fused_gather' "
                    "(type 'bf16' or 'deepgemm_fp8')."
                )
            if compute.apply_to != "all":
                raise ValueError(
                    "model.moe.dispatch.type='copy_engine' requires model.moe.compute.apply_to='all': a layer on the "
                    "fallback compute would have no copy-engine dispatch."
                )
            if self.ep == 1:
                raise ValueError("model.moe.dispatch.type='copy_engine' requires expert parallelism (model.ep > 1).")
        if fused_gather and self.lora is not None:
            raise ValueError(
                "model.moe.compute.backend='fused_gather' does not support LoRA: LoRA wraps the routed experts and "
                "disables the gate_up fusion the compute needs."
            )
        if self.ep == 1:
            return self

        if fused_gather and isinstance(dispatch, (DeepEPMoEDispatchConfig, MegaMoeMoEDispatchConfig)):
            raise ValueError(
                f"model.moe.compute.backend='fused_gather' does not support model.moe.dispatch.type='{dispatch.type}'; "
                "use 'torch' or 'copy_engine'."
            )
        if isinstance(dispatch, TorchMoEDispatchConfig) and dispatch.transport == "mxfp8":
            if not isinstance(compute, MXFP8MoEComputeConfig):
                raise ValueError("MXFP8 transport requires model.moe.compute.type='mxfp8'.")
        return self

    @model_validator(mode="after")
    def validate_fp8_all_gather(self):
        compute = self.moe.compute
        if not isinstance(compute, DeepGemmFP8MoEComputeConfig):
            return self
        if compute.backend == "fused_gather" and not (
            isinstance(self.moe.dispatch, CopyEngineMoEDispatchConfig) and compute.fp8_all_gather
        ):
            raise ValueError(
                "model.moe.compute = {type = 'deepgemm_fp8', backend = 'fused_gather'} requires "
                "model.moe.dispatch.type = 'copy_engine' and model.moe.compute.fp8_all_gather = true."
            )
        if not compute.fp8_all_gather:
            return self
        if compute.backend != "fused_gather":
            raise ValueError("model.moe.compute.fp8_all_gather requires model.moe.compute.backend = 'fused_gather'.")
        if self.fusions.shard_fused_on_dim1:
            raise ValueError(
                "model.moe.compute.fp8_all_gather casts each FSDP shard of whole experts, but "
                "model.fusions.shard_fused_on_dim1 shards the packed expert weights on dim 1."
            )
        if self.lora is not None:
            raise ValueError(
                "model.moe.compute.fp8_all_gather does not support LoRA: LoRA experts hold their adapters, "
                "not the expert weights, as their parameters."
            )
        return self


class TokenizerConfig(BaseConfig):
    name: str | None = None
    """Tokenizer name or path. If None, the model's default tokenizer is used."""

    trust_remote_code: bool | None = None
    """Trust remote code when initializing the tokenizer. If None, inherits the model's ``trust_remote_code`` setting."""

    chat_template: str | None = None
    """Chat template for the tokenizer. Either a Jinja2 template string or a path to a template file. If None, the tokenizer's default chat template is used."""


class ConstantSchedulerConfig(BaseConfig):
    type: Literal["constant"] = "constant"

    start_step: int = Field(0, ge=0)
    """The step the schedule starts at. A constant schedule is the same at every step."""


class LinearSchedulerConfig(BaseConfig):
    type: Literal["linear"] = "linear"

    warmup_steps: int = Field(10, ge=0)
    """Warmup steps for the learning rate scheduler."""

    decay_steps: int = Field(10, ge=0)
    """Steps to decay the learning rate during the final portion of training."""

    min_lr: float = Field(0.0, ge=0)
    """Learning rate the base param group, whose peak is ``optim.lr``, warms up from and decays to. Every other param
    group warms up from and decays to ``min_lr / optim.lr`` times its own peak. 0 means a factor of ``1e-8``."""

    start_step: int = Field(0, ge=0)
    """The step the schedule starts at: its warmup and decay span the ``max_steps - start_step`` steps after it. Set
    it to a resume step to start a fresh schedule there."""


class CosineSchedulerConfig(BaseConfig):
    type: Literal["cosine"] = "cosine"

    warmup_steps: int = Field(10, ge=0)
    """Warmup steps for the learning rate scheduler."""

    min_lr: float = Field(0.0, ge=0)
    """Learning rate the base param group, whose peak is ``optim.lr``, warms up from and decays to. Every other param
    group warms up from and decays to ``min_lr / optim.lr`` times its own peak. 0 means a warmup from ``1e-8`` times
    the peak and a decay to 0."""

    start_step: int = Field(0, ge=0)
    """The step the schedule starts at: its warmup and decay span the ``max_steps - start_step`` steps after it. Set
    it to a resume step to start a fresh schedule there."""


SchedulerConfig: TypeAlias = Annotated[
    ConstantSchedulerConfig | LinearSchedulerConfig | CosineSchedulerConfig, Field(discriminator="type")
]


def validate_scheduler(scheduler: SchedulerConfig, max_steps: int | None) -> None:
    """Check scheduler phases against max_steps so misconfigurations fail at config time."""
    if max_steps is not None and scheduler.start_step >= max_steps:
        raise ValueError(f"start_step ({scheduler.start_step}) must be less than max_steps ({max_steps})")
    # The steps the schedule spans
    horizon = max_steps - scheduler.start_step if max_steps is not None else None
    if isinstance(scheduler, LinearSchedulerConfig):
        if scheduler.warmup_steps == 0 and scheduler.decay_steps == 0:
            raise ValueError(
                "Linear scheduler requires warmup_steps > 0 or decay_steps > 0 (use the constant scheduler instead)"
            )
        if scheduler.decay_steps == 1:
            raise ValueError("decay_steps must be 0 or at least 2")
        if scheduler.decay_steps > 0:
            if horizon is None:
                raise ValueError("Must specify max_steps when using a linear scheduler with decay_steps > 0")
            if scheduler.warmup_steps + scheduler.decay_steps > horizon:
                raise ValueError(
                    f"warmup_steps ({scheduler.warmup_steps}) + decay_steps ({scheduler.decay_steps}) "
                    f"must not exceed max_steps - start_step ({horizon})"
                )
    if isinstance(scheduler, CosineSchedulerConfig):
        if horizon is None:
            raise ValueError("Must specify max_steps when using a cosine scheduler")
        if scheduler.warmup_steps >= horizon:
            raise ValueError(
                f"warmup_steps ({scheduler.warmup_steps}) must be less than max_steps - start_step ({horizon})"
            )


class BaseOptimizerConfig(BaseConfig):
    lr: float = Field(1e-6, ge=0)
    """Peak learning rate."""

    weight_decay: Annotated[float, Field(ge=0)] | Literal["auto"] = "auto"
    """L2 weight-decay coefficient. ``"auto"`` (default) resolves to ``0.0`` for RL and ``0.01`` for SFT."""

    max_norm: float | None = Field(1.0, ge=0)
    """Maximum gradient norm to clip to. If None, gradient clipping is disabled."""


class AdamWConfig(BaseOptimizerConfig):
    type: Literal["adamw"] = "adamw"

    betas1: float = Field(0.9, ge=0)
    """Adam first-moment (β1) decay."""

    betas2: float = Field(0.999, ge=0)
    """Adam second-moment (β2) decay."""

    eps: float = Field(1e-8, gt=0)
    """Adam epsilon, added to the denominator of the update."""


class MuonConfig(BaseOptimizerConfig):
    type: Literal["muon"] = "muon"

    mu: float = Field(0.95, ge=0)
    """Momentum factor for the Muon algorithm."""

    nesterov: bool = True
    """Nesterov momentum for the Muon updates."""

    betas1: float = Field(0.9, ge=0)
    """β1 for the AdamW sub-optimizer used on non-Muon params."""

    betas2: float = Field(0.95, ge=0)
    """β2 for the AdamW sub-optimizer used on non-Muon params."""

    eps: float = Field(1e-8, gt=0)
    """Epsilon for the AdamW sub-optimizer used on non-Muon params, and for the Newton-Schulz normalization."""

    update_rms: float = Field(0.2, gt=0)
    """RMS of each Muon update matrix, so Muon reuses the AdamW learning rate. DeepSeek-V4.1 uses 0.18."""

    newton_schulz_schedule: Literal["default", "deepseek_v4", "polar_express", "step3p5"] = "default"
    """Coefficient schedule of the Newton-Schulz iteration that orthogonalizes the updates. ``default``: 5 quintic steps with per-step coefficients. ``deepseek_v4``: 8 steps of (3.4445, -4.7750, 2.0315), then 2 steps of (2, -1.5, 0.5) that pin the singular values at 1. ``polar_express``: 5 steps of Polar Express (arXiv 2505.16932) in bf16, with its 1.01 safety factor. ``step3p5``: 6 Polar Express steps in fp16, as in Step 3.5 Flash."""


class SignSGDConfig(BaseOptimizerConfig):
    type: Literal["sign_sgd"] = "sign_sgd"


OptimizerConfig: TypeAlias = Annotated[AdamWConfig | MuonConfig | SignSGDConfig, Field(discriminator="type")]


class RemoteCheckpointConfig(BaseConfig):
    dir: str
    """Object store URL checkpoints are mirrored to, e.g. ``s3://bucket/run/checkpoints`` (credentials and endpoint from the ``AWS_*`` environment)."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints in the remote. If None, never clean old remote checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep remote checkpoints at every N steps permanently. If None, no interval-based keeping."""


class CheckpointConfig(BaseCheckpointConfig):
    remote: RemoteCheckpointConfig | None = None
    """Mirror checkpoints to an object store. A sync process per node uploads each step once it is on disk, with ``.metadata`` last; ``keep_last``/``keep_interval`` apply to the disk and ``remote.keep_last``/``remote.keep_interval`` to the remote. Resume pulls a step that is not complete on disk while the trainer starts up."""

    skip_dataloader: bool = False
    """Skip loading the dataloader from checkpoint."""

    skip_optimizer: bool = False
    """Start the optimizer state fresh: new moments and Muon step counts. Loads none of the checkpoint's param
    groups, so it has no hyperparameters to compare and logs no mismatch warning."""

    async_save: bool = False
    """Write checkpoints in the background. A save copies this rank's model and optimizer state into pinned host
    buffers and returns; a background thread writes the copy while training continues. The buffers are kept for
    the next save, so this costs pinned host memory about the size of the rank's checkpoint shard. Without
    optimizer offload the copy also overlaps the next step, until its optimizer step. A save first waits for the
    previous write to finish."""


class IPOLossConfig(BaseConfig):
    type: Literal["ipo"] = "ipo"
    eps: float = Field(0.3, ge=0)
    """Maximum absolute probability change before a token is masked."""

    max_importance_ratio: float = Field(1e4, ge=1, allow_inf_nan=False)
    """Cap the importance weight of accepted tokens while preserving its policy gradient."""

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""


class IcePopLossConfig(BaseConfig):
    type: Literal["icepop"] = "icepop"

    ratio_low: float = Field(0.2, gt=0)
    """Lower accepted trainer-to-inference probability ratio."""

    ratio_high: float = Field(5.0, gt=0)
    """Upper accepted trainer-to-inference probability ratio."""

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""

    score_centering: bool = False
    """Center the ratio-masked importance-weighted score under the sampler."""

    score_centering_topk: int = Field(128, ge=1)
    """Captured head size for an untruncated sampler with a proportional tail.
    Probabilities retain full-vocabulary normalization. With sampling replay, the
    complete recorded support is captured instead."""

    @model_validator(mode="after")
    def validate_ratio_bounds(self):
        if self.ratio_low > self.ratio_high:
            raise ValueError("ratio_low must not exceed ratio_high")
        return self


class CustomLossConfig(BaseConfig):
    type: Literal["custom"] = "custom"

    import_path: str
    """Import path to the loss function (e.g. ``my_module.my_loss``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the loss function."""


LossConfig: TypeAlias = Annotated[
    IPOLossConfig | IcePopLossConfig | CustomLossConfig,
    Field(discriminator="type"),
]


class FakeDataLoaderConfig(BaseConfig):
    batch_size: int = Field(2, ge=1)
    """Batch size of the fake data loader."""

    generate_samples: bool = False
    """Generate separate samples and pack them into a single micro-batch instead of using random tensors."""

    doc_len: int | None = Field(None, ge=1)
    """Length of each generated sample, the last one cut to fill the micro batch. If None, lengths are random up to a micro batch's length / 8. Requires generate_samples."""

    @model_validator(mode="after")
    def doc_len_requires_generate_samples(self):
        if self.doc_len is not None and not self.generate_samples:
            raise ValueError("data.fake.doc_len requires data.fake.generate_samples")
        return self


class DataLoaderConfig(BaseConfig):
    fake: FakeDataLoaderConfig | None = None
    """Use a fake data loader sampling random micro-batches (for debugging)."""

    num_workers: int = Field(1, ge=0)
    """Number of background threads that prepare micro batches ahead of the training loop, analogous to torch DataLoader's ``num_workers`` but with threads instead of processes. 0 prepares them on the main thread."""

    pad_to_seq_len: bool = False
    """Pad every micro batch to ``model.seq_len`` instead of to a multiple of the context-parallel degree. Rows then have one static shape, which avoids recompilation on dynamic sequence lengths (torch.compile, DeepGEMM JIT kernels, ...) at the cost of extra padding."""


class BaseTrainerConfig(BaseConfig):
    """Fields and validators shared by the RL trainer (``TrainerConfig``) and the SFT and pretraining trainer
    (``SupervisedTrainerConfig``)."""

    auto_freeze_moe_router: ClassVar[bool]
    auto_weight_decay: ClassVar[float]

    model: ModelConfig = ModelConfig()

    tokenizer: TokenizerConfig = TokenizerConfig()

    optim: OptimizerConfig = AdamWConfig()

    scheduler: SchedulerConfig = ConstantSchedulerConfig()

    ckpt: CheckpointConfig | None = None

    log: TrainerLogConfig = TrainerLogConfig()

    matmul_precision: Literal["highest", "high", "medium"] = "high"
    """Precision for float32 matrix multiplications. ``highest`` is full FP32 (required on ROCm/AMD GPUs to avoid catastrophic precision loss in softmax over large vocabularies). ``high`` enables TF32 on NVIDIA GPUs for a speedup with minor precision tradeoff. See ``torch.set_float32_matmul_precision``."""

    max_steps: int | None = None
    """Maximum number of training steps. If None, runs indefinitely."""

    memory_profiler_path: Path | None = None
    """Path to write the memory profile to."""

    gc: GCConfig | None = GCConfig()
    """Garbage collection config. Disables automatic GC and runs deterministic collections every N steps to avoid stragglers. Set to null to use Python's default GC behavior."""

    trace_path: Path | None = None
    """Path to write the PyTorch profiler trace to."""

    dist_timeout_seconds: int = 900
    """Timeout in seconds for torch distributed ops: a hung collective (e.g. a dead rank) fails the run after this long."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    control: ControlConfig | None = None
    """Serve the run control API on the master rank (pause or checkpoint the run
    after the next step). If None, the run takes no control requests."""

    env_vars: EnvVars = {}
    """Extra environment variables for the trainer process(es). Merged on top of the launcher defaults."""

    @model_validator(mode="after")
    def resolve_auto_defaults(self):
        if self.model.freeze_moe_router == "auto":
            self.model.freeze_moe_router = self.auto_freeze_moe_router
        if self.optim.weight_decay == "auto":
            self.optim.weight_decay = self.auto_weight_decay
        return self

    @model_validator(mode="after")
    def full_optimizer_offload_requires_supported_optimizer(self):
        if self.model.offload == "full" and self.optim.type not in ("adamw", "sign_sgd"):
            raise ValueError("Full optimizer offload only supports AdamW and SignSGD")
        return self

    @model_validator(mode="after")
    def full_optimizer_offload_disables_grad_clipping(self):
        if self.model.offload == "full" and self.optim.max_norm is not None:
            warnings.warn(
                "Gradient clipping prevents optimizer-in-backward overlap with CPU optimizer offload. "
                "Automatically setting optim.max_norm to None (disabled).",
                stacklevel=1,
            )
            self.optim.max_norm = None
        return self

    @model_validator(mode="after")
    def vlm_freeze_incompatible_with_lora(self):
        if self.model.vlm is not None and not self.model.vlm.freeze_vision_encoder and self.model.lora is not None:
            raise ValueError(
                "freeze_vision_encoder=false is incompatible with LoRA. "
                "LoRA freezes all non-adapter parameters including the vision encoder."
            )
        return self

    @model_validator(mode="after")
    def dont_do_massive_traces(self):
        if self.trace_path:
            if self.max_steps is None:
                raise ValueError("Must specify max_steps when tracing")
            if self.max_steps >= 10:
                raise ValueError(
                    "Tracing more than 10 steps is not recommended as your trace will be massive. Remove this line if you really want to trace more steps."
                )
        return self

    @model_validator(mode="after")
    def validate_scheduler_steps(self):
        validate_scheduler(self.scheduler, self.max_steps)
        return self

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self


class TrainerConfig(BaseTrainerConfig):
    # RL keeps the pretrained router.
    auto_freeze_moe_router = True
    # RL optimizes the reward objective, not a fixed dataset; L2 decay toward zero fights it.
    auto_weight_decay = 0.0

    data: DataLoaderConfig = DataLoaderConfig()

    loss: LossConfig = IPOLossConfig()
    """Loss config for the rl loss component (see ``setup_rl_loss_fn``). The ce / ref_kl components are fixed and do not read this."""

    resume: ResumeConfig | None = None
    """Resume training from a checkpoint. None starts from scratch; an empty block resumes from the latest checkpoint, ``resume.step`` from that step, ``resume.dir`` from an external checkpoint step directory. Without ``ckpt`` the run loads but saves no new checkpoints. The checkpoint supplies the training state; the hyperparameters and the learning rate schedule come from this config."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to broadcast updated weights from trainer to inference."""

    rollout_transport: ZMQTransportConfig = ZMQTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory to write outputs to — checkpoints, weights, rollouts, and logs are written as subdirectories. Should be a persistent directory with enough disk space and unique per experiment running on a single node. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    annotations: bool = True
    """Write the trainer's recomputed per-token logprobs and entropies as trace annotations,
    so a trace can show trainer against sampler token by token. Needs ``monitors.file``.
    Each step gathers every trained token to the master rank before the optimizer step;
    disable with ``--no-annotations`` to skip that work."""

    warmup: bool = True
    """Before waiting for the first batch, run the training step's forward and backward on synthetic micro batches
    that train nothing, so compilation, kernel JIT and communicator setup happen while the trainer would idle. The
    warmup leaves the weights and the optimizer state unchanged."""

    enable_router_replay: bool = False
    """Return routed experts in the batch so the trainer can replay routing. Requires ``enable_return_routed_experts=true`` on the vLLM server (or ``--enable-return-routed-experts``) and is only supported for custom models."""

    @model_validator(mode="after")
    def validate_lora_broadcast(self):
        if self.model.lora is not None and self.weight_broadcast.type in ("nccl", "modelexpress"):
            raise ValueError(
                "LoRA requires weight_broadcast.type = 'filesystem': vLLM loads adapters only from a "
                "PEFT-shaped directory on disk - in-memory transports have no disk artifact to load from."
            )
        return self

    @model_validator(mode="after")
    def validate_retain(self):
        if not self.rollout_transport.retain:
            return self
        if not (self.ckpt and self.ckpt.interval):
            raise ValueError("rollout_transport.retain needs ckpt.interval: only a checkpoint releases a retained step")
        if self.weight_broadcast.type != "filesystem":
            raise ValueError(
                f"rollout_transport.retain is not yet supported with weight_broadcast.type = "
                f"'{self.weight_broadcast.type}': a restarted trainer cannot rejoin its transfer group. "
                "Use weight_broadcast.type = 'filesystem'."
            )
        return self

    @model_validator(mode="after")
    def resolve_mega_moe_max_tokens_per_rank(self):
        """RL micro batches are one packed sequence of up to ``model.seq_len`` tokens, padded to
        ``rl_micro_batch_multiple`` and split over the CP ranks."""
        dispatch = self.model.moe.dispatch
        if dispatch.type == "mega_moe":
            multiple = rl_micro_batch_multiple(self.model)
            micro_batch_tokens = -(-self.model.seq_len // multiple) * multiple
            dispatch.max_tokens_per_rank = mega_moe_max_tokens_per_rank(
                dispatch.max_tokens_per_rank, micro_batch_tokens, self.model.cp
            )
        return self
