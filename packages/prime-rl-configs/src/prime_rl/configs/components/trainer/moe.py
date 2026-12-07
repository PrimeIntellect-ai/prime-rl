import re
from typing import Annotated, Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from prime_rl.configs.base import BaseConfig

MXFP8Recipe: TypeAlias = Literal["mxfp8_rceil", "mxfp8_rceil_wgrad_with_hp"]


class MoEComputeConfigBase(BaseConfig):
    """Fields shared by the routed-expert compute backends."""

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
    backend: Literal["torch", "sonicmoe"] = "torch"
    """Expert compute implementation."""


class DeepGemmFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with DeepGEMM FP8 kernels."""

    type: Literal["deepgemm_fp8"] = "deepgemm_fp8"

    quantized_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as their 128 x 128-block FP8 casts instead of in bf16: half the
    all-gather bytes, and one weight cast per optimizer step instead of one per GEMM call. Each rank casts its experts
    on the step's first all-gather and keeps the cast until the optimizer step (one byte per shard element). The cast
    starts from the bf16 rounding of the master weight, as the GEMMs cast the bf16 all-gathered weight, so the numerics
    do not change. Needs each rank's experts to split evenly over the FSDP ranks that shard them."""


class MXFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with Prime's vendored MXFP8 implementation."""

    type: Literal["mxfp8"] = "mxfp8"
    recipe: MXFP8Recipe = "mxfp8_rceil"
    """MXFP8 expert-compute recipe."""

    quantized_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as their MXFP8 casts instead of in bf16, and the grouped GEMMs read
    the gathered casts: one weight cast per optimizer step instead of one per GEMM call. The forward all-gather sends
    the cast scaled along the input dim and the backward all-gather sends it with the cast scaled along the output dim
    (the recompute reads the first, the input gradient the second): about 1 and 2 bytes per element instead of 2 and 2.
    Each rank keeps its experts' casts until the optimizer step (about two bytes per shard element). The numerics do
    not change. Needs each rank's experts to split evenly over the FSDP ranks that shard them."""


class NVFP4MoEComputeConfig(MoEComputeConfigBase):
    """Run routed experts with the numerics of vLLM's online ``nvfp4_per_token`` MoE: NVFP4 forward with per-token
    activation scales and the engines' load-time weight quantizer, MXFP8 backward on the dequantized operands (SM100).
    In ``rl`` the engines must run ``quantization = "online"`` with ``quantization_config.moe = "nvfp4_per_token"``."""

    type: Literal["nvfp4"] = "nvfp4"
    four_over_six: bool = False
    """Choose each activation block's scale with 4/6 (the lower-error of the max-6 and max-4 scales), as FlashInfer's
    ``FLASHINFER_NVFP4_4OVER6``. ``rl`` applies the same setting to the engines. Weights never use it."""

    quantized_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as their NVFP4 quantization (packed values, block scales and the
    per-expert scale) instead of in bf16: about 0.56 bytes per element instead of 2, in the forward and the backward
    all-gather. Each rank quantizes its experts once per optimizer step and keeps the result until the optimizer step;
    the backward requantizes the gathered weights to MXFP8 as before. The numerics do not change. Needs the ``gate_up``
    fusion (gate and up share each expert's scale) and each rank's experts to split evenly over the FSDP ranks that
    shard them."""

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
    """Dispatch routed tokens, run the experts and combine their outputs in DeepGEMM's fused Mega MoE kernels."""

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

    num_reserved_sms: Annotated[int, Field(ge=2)] | Literal["auto"] = "auto"
    """SMs left free for concurrent NCCL kernels. In the worst case each NCCL kernel uses all ``NCCL_MAX_CTAS``, so
    at most ``num_reserved_sms // NCCL_MAX_CTAS`` NCCL kernels can run concurrently. FSDP overlaps an all-gather and
    a reduce-scatter, and HSDP (``dp_replicate > 1``) adds an all-reduce, so the trainer sets ``NCCL_MAX_CTAS`` to
    this value divided by 2 (3 under HSDP) when it is unset and requires it to be at most that. ``auto`` is 32 with
    ``llep``, whose weight copies run next to the grid, and 16 without."""

    llep: LLEPConfig | None = None
    """Balance imbalanced routing with least-loaded expert parallelism. Requires ``precision = "bf16"`` (SM90),
    ``"mxfp8"``, ``"mxfp8_qat"`` or ``"nvfp4"`` (SM100)."""

    quantized_all_gather: bool = False
    """``mxfp8`` only: FSDP all-gathers the routed experts' weights as the MXFP8 operands the kernels read instead of
    in bf16, and the kernels read the gathered operands: one weight cast per optimizer step instead of one per kernel
    call. The forward all-gather sends the operands scaled along the input dim and the backward all-gather sends them
    with the operands scaled along the output dim (the recompute reads the first, the backward kernel both): about 1
    and 2 bytes per element instead of 2 and 2. Each rank keeps its experts' casts until the optimizer step (about two
    bytes per shard element). The numerics do not change. Needs the ``gate_up`` fusion and each rank's experts to split
    evenly over the FSDP ranks that shard them."""

    @model_validator(mode="after")
    def validate_llep_precision(self):
        if self.llep is not None and self.precision not in ("bf16", "mxfp8", "mxfp8_qat", "nvfp4"):
            raise ValueError(
                "model.moe.dispatch.llep requires model.moe.dispatch.precision 'bf16', 'mxfp8', 'mxfp8_qat' or 'nvfp4'."
            )
        return self

    @model_validator(mode="after")
    def validate_quantized_all_gather_precision(self):
        if self.quantized_all_gather and self.precision != "mxfp8":
            raise ValueError("model.moe.dispatch.quantized_all_gather requires model.moe.dispatch.precision 'mxfp8'.")
        return self

    @model_validator(mode="after")
    def validate_four_over_six(self):
        if self.four_over_six and self.precision != "nvfp4":
            raise ValueError("model.moe.dispatch.four_over_six requires model.moe.dispatch.precision 'nvfp4'.")
        return self

    @model_validator(mode="after")
    def llep_reserved_sms(self):
        if self.num_reserved_sms == "auto":
            self.num_reserved_sms = 32 if self.llep is not None else 16
        return self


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
    TorchMoEDispatchConfig | DeepEPMoEDispatchConfig | MegaMoeMoEDispatchConfig,
    Field(discriminator="type"),
]


class MoERuntimeConfig(BaseConfig):
    """Independent routed-expert compute and token-dispatch choices."""

    compute: MoEComputeConfig = BF16MoEComputeConfig()
    """Routed-expert compute backend."""

    dispatch: MoEDispatchConfig = TorchMoEDispatchConfig()
    """How routed tokens move to and from the expert-parallel ranks."""
