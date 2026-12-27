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
    backend: Literal["torch", "sonicmoe", "gathered"] = "torch"
    """Expert compute implementation. ``gathered`` runs the experts on the per-rank dispatch's received tokens in place
    (SonicMoE's dataflow on quack's grouped GEMMs): the gate_up GEMM gathers its rows from them and applies the SwiGLU
    in its epilogue, the routing-weighted sum follows the down GEMM, and the backward keeps only the gate_up
    pre-activation besides the received tokens, recomputing the SwiGLU and the routing weights' gradient in the down
    GEMM's dgrad. Needs ``model.moe.dispatch.token_copies = "per_rank"``, SwiGLU experts (plain, or DeepSeek V4's
    clamped SwiGLU) with the gate_up fusion, and an SM90 or SM100 GPU."""


class DeepGemmFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with DeepGEMM FP8 kernels."""

    type: Literal["deepgemm_fp8"] = "deepgemm_fp8"

    backend: Literal["grouped", "gathered"] = "grouped"
    """``grouped`` runs the expert GEMMs, weight gradients included, in blockwise FP8 on the dispatch's BF16 expert
    input and keeps BF16 activations for the backward. ``gathered`` keeps the BF16 ``gathered`` backend's dataflow
    (rows read in place from the received tokens, the routing-weighted sum after the down GEMM) with every GEMM in
    blockwise FP8, and keeps the pre-activation in FP8 for the backward. ``gathered`` runs on every transport of the
    per-rank dispatch (NCCL, the copy engines, one rank) and needs ``quantized_all_gather`` and SM90; the switches below are
    on with it unless set false. Under ``grouped``, the switches below that are not set are off."""

    quantized_all_gather: bool = True
    """FSDP all-gathers the routed experts' weights as the GEMM's 128 x 128-block FP8 casts: half the all-gather bytes,
    and the GEMMs one all-gather serves (forward, activation-checkpoint recompute, backward) share its cast; every
    all-gather casts again, from the bf16 rounding of the master weight, as the grouped GEMMs cast a bf16 weight. Needs FSDP to shard the expert weights on the expert dimension into equal shards (no
    ``fusions.shard_fused_on_dim1``) and no LoRA. Checkpoints hold plain tensors either way. Required by
    ``gathered``."""

    fp8_dispatch: bool = True
    """With ``gathered``, send the dispatch's tokens in FP8 with 1x128 scales (about half the bytes), cast as the
    dispatch's scatter writes them, and feed them to the gate_up GEMM without a cast on the receiving rank. The forward
    reads the same FP8 values; the gate_up weight gradient re-casts the FP8 tokens instead of casting the BF16 ones."""

    @model_validator(mode="after")
    def resolve_backend_switches(self):
        gathered_only = ("fp8_dispatch",)
        if self.backend == "grouped":
            for name in gathered_only:
                if name in self.model_fields_set and getattr(self, name):
                    raise ValueError(f'model.moe.compute.{name} requires backend = "gathered".')
            for name in (*gathered_only, "quantized_all_gather"):
                if name not in self.model_fields_set:
                    setattr(self, name, False)
        return self


class MXFP8MoEComputeConfig(MoEComputeConfigBase):
    """Run routed-expert grouped GEMMs with Prime's vendored MXFP8 implementation."""

    type: Literal["mxfp8"] = "mxfp8"
    recipe: MXFP8Recipe = "mxfp8_rceil"
    """MXFP8 expert-compute recipe."""

    quantized_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as their two MXFP8 casts (scaled along the input dim for the
    forward and the recompute, along the output dim for the input gradient), cast on every all-gather, and the grouped
    GEMMs read them instead of casting the weights themselves. About 2 bytes per element, as in bf16. The numerics do
    not change. Needs each rank's experts to split evenly over the FSDP ranks that shard them, more than one."""


class NVFP4MoEComputeConfig(MoEComputeConfigBase):
    """Run routed experts with the numerics of vLLM's online ``nvfp4_per_token`` MoE: NVFP4 forward with per-token
    activation scales and the engines' load-time weight quantizer. On SM100 the GEMMs run on the FP4 tensor cores; on
    SM90 (H200), which has none, on the exactly dequantized operands (E2M1 times E4M3 is exact in FP16) with FP32
    accumulation, so only the accumulation order differs. In ``rl`` the engines must run ``quantization = "online"``
    with ``quantization_config.moe = "nvfp4_per_token"``."""

    type: Literal["nvfp4"] = "nvfp4"
    backward: Literal["mxfp8", "bf16"] = "mxfp8"
    """``mxfp8``: MXFP8 dgrad and wgrad on the forward's NVFP4 operands (SM100). ``bf16``: BF16 dgrad on the weights
    the forward computed with and BF16 wgrad on the BF16 inputs, straight through the quantizers (SM100 and SM90; SM90
    needs it)."""
    four_over_six: bool = False
    """Choose each activation block's scale with 4/6 (the lower-error of the max-6 and max-4 scales), as FlashInfer's
    ``FLASHINFER_NVFP4_4OVER6``. ``rl`` applies the same setting to the engines. Weights never use it. SM90 needs it:
    its quantizer only has 4/6, as the H200 engines."""

    quantized_all_gather: bool = False
    """FSDP all-gathers the routed experts' weights as their NVFP4 quantization (packed values, block scales and the
    per-expert scale), quantized on every all-gather: about 0.56 bytes per element instead of 2, in the forward and the
    backward all-gather. The backward requantizes the gathered weights to MXFP8, or dequantizes them to BF16, as
    before. The numerics do not change.
    Needs the ``gate_up`` fusion (gate and up share each expert's scale) and each rank's experts to split evenly over
    the FSDP ranks that shard them, more than one."""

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


class GatheredLLEPConfig(LLEPConfig):
    """`LLEPConfig` on the gathered dispatch, whose GEMMs on the busiest rank set the layer time: each rank is full at
    the mean load."""

    alpha: float = Field(1.0, ge=1.0)
    """A rank counts as full at ``alpha`` times the mean routes per rank."""


class MegaMoeLLEPConfig(LLEPConfig):
    """`LLEPConfig` in the Mega MoE kernels, whose symmetric buffers hold a fixed number of routes."""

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


class TorchMoEDispatchConfig(BaseConfig):
    """Dispatch and combine routed tokens with torch all-to-all collectives."""

    type: Literal["torch"] = "torch"
    transport: Literal["bf16", "mxfp8"] = "bf16"
    """Wire format for routed activations and their reverse-path gradients."""

    token_copies: Literal["per_expert", "per_rank"] = "per_expert"
    """``per_expert`` sends a token to each of its selected experts. ``per_rank`` sends it once to every EP rank that
    holds one of its experts and sums its weighted expert outputs on that rank before the combine, so both all-to-alls
    move fewer bytes when a token's experts share ranks (top-8 of 256 experts on 8 ranks reaches 5.25 ranks per token)
    and, under torch.compile, activation checkpointing does not recompute the combine; the partial sums travel in bf16.
    Without expert parallelism, ``per_rank`` runs the local dispatch on the same kernels. Requires the ``bf16``
    transport."""

    copy_engine: bool = False
    """With the gathered expert compute and expert parallelism inside one node, move the dispatch's and the combine's
    rows (and their gradients) with peer-to-peer copies on copy engines, which take no SMs, on a stream of their own,
    signaled by stream memory operations, and wait for each transfer where its result is first needed: the shared
    expert's forward runs while the combine's rows travel, its backward while the combine's gradient travels, and the
    gate_up weight gradient while the dispatch's gradient travels. The same rows, kernels and sums. Every GPU holds
    two send buffers of the largest transfer in symmetric memory (8 ranks x 8,192 tokens of a 1,792-wide model:
    2 x 243 MB). Needs a CUDA 13.0 driver."""

    llep: GatheredLLEPConfig | None = None
    """With the BF16 gathered expert compute and expert parallelism inside one node, balance imbalanced routing with
    least-loaded expert parallelism: a rank whose experts get more routes than the mean hands part of them to less
    loaded ranks, which compute them on copies of the experts' weights, pushed on copy engines as the layer starts. The
    outputs and gradients are those of the same routes on the experts' own ranks, and a split expert's weight gradient
    is summed in fp32 and rounded once. Every GPU holds ``max_foreign`` experts' weights in bf16 and their gradients in
    fp32 in symmetric memory. Needs a prime-mega-moe ``deep_gemm`` build with LLEP and a CUDA 13.0 driver."""

    @model_validator(mode="after")
    def per_rank_requires_bf16_transport(self):
        if self.token_copies == "per_rank" and self.transport != "bf16":
            raise ValueError('model.moe.dispatch.token_copies = "per_rank" is not implemented for transport = "mxfp8".')
        if self.copy_engine and self.token_copies != "per_rank":
            raise ValueError('model.moe.dispatch.copy_engine requires model.moe.dispatch.token_copies = "per_rank".')
        return self


class DeepEPMoEDispatchConfig(BaseConfig):
    """Dispatch and combine routed tokens with DeepEP."""

    type: Literal["deepep"] = "deepep"
    num_sms: int = Field(32, ge=1)
    """SMs allocated to DeepEP communication kernels."""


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

    llep: MegaMoeLLEPConfig | None = None
    """Balance imbalanced routing with least-loaded expert parallelism. Requires ``precision = "bf16"`` (SM90),
    ``"mxfp8"``, ``"mxfp8_qat"`` or ``"nvfp4"`` (SM100)."""

    quantized_all_gather: bool = False
    """``mxfp8`` only: FSDP all-gathers the routed experts' weights as the MXFP8 operands the kernels read (scaled along
    the input dim for the forward, along the output dim for the backward), cast on every all-gather, and the kernels
    read them instead of casting the weights themselves. About 2 bytes per element, as in bf16. The numerics do not
    change. Needs the ``gate_up`` fusion and each rank's experts to split evenly over the FSDP ranks that shard them,
    more than one."""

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

    @model_validator(mode="after")
    def fp8_gathered_requirements(self):
        if not (isinstance(self.compute, DeepGemmFP8MoEComputeConfig) and self.compute.backend == "gathered"):
            return self
        if not self.compute.quantized_all_gather:
            raise ValueError(
                'model.moe.compute.backend = "gathered" with deepgemm_fp8 requires model.moe.compute.quantized_all_gather.'
            )
        return self

    @model_validator(mode="after")
    def gathered_requires_fused_dispatch(self):
        gathered = (
            isinstance(self.compute, (BF16MoEComputeConfig, DeepGemmFP8MoEComputeConfig))
            and self.compute.backend == "gathered"
        )
        per_rank = isinstance(self.dispatch, TorchMoEDispatchConfig) and self.dispatch.token_copies == "per_rank"
        if gathered and not per_rank:
            raise ValueError(
                'model.moe.compute.backend = "gathered" requires model.moe.dispatch.token_copies = "per_rank".'
            )
        copy_engine = isinstance(self.dispatch, TorchMoEDispatchConfig) and self.dispatch.copy_engine
        if copy_engine and not (gathered and self.compute.apply_to == "all"):
            raise ValueError(
                'model.moe.dispatch.copy_engine requires model.moe.compute.backend = "gathered" on every layer.'
            )
        llep = isinstance(self.dispatch, TorchMoEDispatchConfig) and self.dispatch.llep is not None
        if llep and not (
            isinstance(self.compute, BF16MoEComputeConfig) and gathered and self.compute.apply_to == "all"
        ):
            raise ValueError(
                'model.moe.dispatch.llep requires the bf16 model.moe.compute.backend = "gathered" on every layer.'
            )
        return self


class MoEBalanceConfigBase(BaseConfig):
    """Shared optional auxiliary routing losses and kernel settings for MoE load balancing."""

    fast_router_kernels: bool = False
    """Use faster router kernels with the same results: the ``histogram`` estimator counts required biases in one fused
    Triton kernel per MoE layer (atomic adds), and ``router_topk`` takes one warp per token."""

    seq_aux_coeff: float = Field(0.0, ge=0.0)
    """Coefficient of DeepSeek-V3 / Trinity Large's sequence-wise balance loss (``alpha * sum_i f_i P_i`` per packed
    row, from unbiased top-k selections, summed over CP shards when context parallelism is enabled). 0 disables it."""

    lei_coeff: float = Field(0.0, ge=0.0)
    """Coefficient of Load-Error Injection (arXiv 2609.28053): pushes router gate gradients by each expert's bounded
    relative load error without changing routing. 0 disables it."""

    lei_bound: float = Field(1.0, gt=0.0)
    """Bound ``B`` in Load-Error Injection's ``tanh(max_e |error_e| / B) / (max_e |error_e| / B)`` scaling."""


class AuxLossFreeBalanceConfig(MoEBalanceConfigBase):
    """Auxiliary-loss-free load balancing (Wang et al. 2024 / DeepSeek-V3): updates each expert's router selection
    bias after every optimizer step by ``update_rate * sign(mean_load - expert_load)``."""

    type: Literal["aux_loss_free"] = "aux_loss_free"

    update_rate: float = Field(1e-3, ge=0.0)
    """Step size ``gamma`` applied to the sign of each expert's load violation."""

    center_bias: bool = True
    """Subtract the mean bias across experts after each update to prevent global drift."""


class SMEBUBalanceConfig(MoEBalanceConfigBase):
    """Soft-clamped Momentum Expert Bias Updates (SMEBU, Arcee Trinity Large, arXiv 2602.17004): normalizes each
    expert's load violation by the mean load, soft-clamps with ``tanh(scale * v)``, mean-centers the update, and
    smooths it with exponential momentum before adding to ``selection_bias``."""

    type: Literal["smebu"] = "smebu"

    update_rate: float = Field(5e-4, ge=0.0)
    """Step size ``lambda`` scaling the soft-clamped violation before momentum smoothing."""

    momentum: float = Field(0.5, ge=0.0, lt=1.0)
    """Exponential moving average coefficient ``beta`` on the bias updates (0 disables momentum)."""

    scale: float = Field(2.0, gt=0.0)
    """Slope ``kappa`` inside ``tanh(kappa * (mean_load - expert_load) / mean_load)``."""


class QuantileBalanceConfig(MoEBalanceConfigBase):
    """Quantile Balancing (QB-H from Kimi K3 and Exact Quantile Balancing from arXiv 2609.28053): sets each expert's
    router selection bias after every optimizer step to the ``top_k / num_experts`` quantile of the bias it would have
    needed to be selected on each token of the step, mean-centered across experts."""

    type: Literal["quantile"] = "quantile"

    quantile_estimator: Literal["histogram", "exact"] = "histogram"
    """``histogram`` (QB-H, Kimi K3) accumulates a per-expert histogram on ``[b_min - 1, b_max + 1]`` and interpolates
    the quantile (requires scores in ``[0, 1]``, i.e. ``sigmoid`` or ``softmax``). ``exact`` (QB-E, arXiv 2609.28053)
    counts exact BF16 values per expert and finds the exact quantile via two 256-bin radix all-reduces."""

    quantile_bins: int = Field(1024, ge=2)
    """Number of histogram bins per expert for ``quantile_estimator = "histogram"``."""

    seq_aux_coeff: float = Field(1e-4, ge=0.0)
    """Weight of DeepSeek-V3's sequence-wise balance loss (DeepSeek-V3's default ``1e-4``). 0 turns it off."""


MoEBalanceConfig: TypeAlias = Annotated[
    AuxLossFreeBalanceConfig | SMEBUBalanceConfig | QuantileBalanceConfig,
    Field(discriminator="type"),
]
