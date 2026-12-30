from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class ConstantSchedulerConfig(BaseConfig):
    """Constant learning rate at ``optim.lr``."""

    type: Literal["constant"] = "constant"

    start_step: int = Field(0, ge=0)
    """The step the schedule starts at. A constant schedule is the same at every step."""


class LinearSchedulerConfig(BaseConfig):
    """Linear warmup to ``optim.lr``, a constant phase, then a linear decay to ``min_lr`` (WSD)."""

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
    """Linear warmup to ``optim.lr``, then a cosine decay to ``min_lr`` at ``max_steps``."""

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
    """Fields shared by all optimizers."""

    lr: float = Field(1e-6, ge=0)
    """Peak learning rate."""

    weight_decay: Annotated[float, Field(ge=0)] = 0.01
    """L2 weight-decay coefficient. The supervised trainers (SFT, pretraining) keep this 0.01; the RL trainer fills an
    unset value with its default instance's 0.0."""

    max_norm: float | None = Field(1.0, ge=0)
    """Maximum gradient norm to clip to. If None, gradient clipping is disabled."""

    offload_grad_budget_mib: int = Field(4096, ge=0)
    """Per-rank budget in MiB for gradients awaiting CPU accumulation with model.offload = "full".
    Zero disables the limit. A single larger gradient can proceed once the queue drains."""

    embed_lr_scale: float = Field(1.0, gt=0)
    """LR multiplier for token embedding weights (useful for models with small-RMS embeddings such as Qwen4)."""

    lm_head_lr_scale: float = Field(1.0, gt=0)
    """LR multiplier for LM head weights (useful for models without logit softcapping such as Qwen4)."""


class AdamWConfig(BaseOptimizerConfig):
    """AdamW optimizer."""

    type: Literal["adamw"] = "adamw"

    betas1: float = Field(0.9, ge=0)
    """Adam first-moment (β1) decay."""

    betas2: float = Field(0.999, ge=0)
    """Adam second-moment (β2) decay."""

    eps: float = Field(1e-8, gt=0)
    """Adam epsilon, added to the denominator of the update."""


class NewtonSchulzConfig(BaseConfig):
    """Polynomial schedule for Newton-Schulz orthogonalization.

    Each iteration applies ``X <- a*X + (b*A + c*A^2)*X`` with ``A = X X^T`` (or ``X^T X`` for tall matrices)
    after Frobenius normalization in bf16.

    Common recipes:
    - Default Muon: ``method = "default"``, ``steps = 5``, ``refine_steps = 0``, ``dtype = "bf16"``
    - DeepSeek-V4.1: ``method = "quintic"``, ``steps = 8``, ``refine_steps = 2``, ``dtype = "bf16"``
    - Polar Express (arXiv 2505.16932): ``method = "polar_express"``, ``steps = 5``, ``dtype = "bf16"``
    - Step 3.5 Flash: ``method = "polar_express"``, ``steps = 6``, ``dtype = "fp16"``
    - Dimuon (Tinker): ``method = "polar_express"``, ``steps = 5``, ``dtype = "fp16"``
    """

    method: Literal["default", "quintic", "polar_express"] = "default"
    """Polynomial family. ``default``: 5 per-step quintic polynomials (standard Muon; requires ``steps = 5``). ``quintic``: constant quintic ``(3.4445, -4.7750, 2.0315)`` repeated ``steps`` times (DeepSeek-V4.1 uses ``steps = 8`` with ``refine_steps = 2``). ``polar_express``: Polar Express per-step polynomials (arXiv 2505.16932) with 1.01 safety factor."""

    steps: int = Field(5, ge=1)
    """Number of main polynomial iterations (DeepSeek-V4.1 uses 8 with ``method = "quintic"``; Step 3.5 Flash uses 6 with ``method = "polar_express"``)."""

    refine_steps: int = Field(0, ge=0)
    """Number of trailing ``(2.0, -1.5, 0.5)`` iterations that pin singular values to 1 (DeepSeek-V4.1 uses 2)."""

    dtype: Literal["bf16", "fp16"] = "bf16"
    """Iteration dtype after bf16 normalization (Step 3.5 Flash and Dimuon use ``"fp16"``)."""

    @model_validator(mode="after")
    def validate_default_steps(self):
        if self.method == "default" and self.steps != 5:
            raise ValueError(
                'optim.newton_schulz.method = "default" is a fixed 5-step schedule; '
                'use method = "quintic" or "polar_express" for other step counts'
            )
        return self


class MuonConfig(BaseOptimizerConfig):
    """Muon on the weight matrices (Nesterov momentum) and AdamW (or Sinkhorn on embeddings) on
    the remaining params."""

    type: Literal["muon"] = "muon"

    offload_defer_momentum: bool = True
    """With full CPU offload, update matrix momentum once from the complete BF16 gradient sum.
    This reduces CPU memory traffic during gradient accumulation. Set to false to update momentum on each
    contribution and retain the previous FP32 rounding behavior."""

    mu: float = Field(0.95, ge=0)
    """Momentum factor for the Muon algorithm."""

    update_rms: float = Field(0.18, gt=0, allow_inf_nan=False)
    """Scale for matrix and Sinkhorn updates before applying the learning rate. AdamW updates are unaffected."""

    betas1: float = Field(0.9, ge=0)
    """β1 for the AdamW sub-optimizer used on non-Muon params."""

    betas2: float = Field(0.95, ge=0)
    """β2 for the AdamW sub-optimizer used on non-Muon params."""

    eps: float = Field(1e-8, gt=0)
    """Epsilon for the AdamW sub-optimizer (raising e.g. to 1e-6 or 1e-5 damps low-magnitude softmax residual drift in RL on the LM head / embeddings / norms; Newton-Schulz and Sinkhorn always use a fixed 1e-8 floor)."""

    newton_schulz: NewtonSchulzConfig = NewtonSchulzConfig()
    """Polynomial schedule for Newton-Schulz orthogonalization."""

    decay_norms: bool = True
    """Apply weight decay to normalization weights (RMSNorm, LayerNorm, etc.). Biases and 1-D non-normalization scales always have zero weight decay."""

    sinkhorn_embeddings: bool = False
    """Use Sinkhorn-balanced momentum (DeepSeek-V4.1, Algorithm 1: 11 iterations, tau = 1e-3, 5x LR on n-gram tables) instead of AdamW for token embeddings, LM head, and n-gram tables."""

    bf16_momentum: bool = False
    """Store matrix (and Sinkhorn) momentum buffers in bf16 between steps while keeping fp32 accumulation during the step."""


class DimuonConfig(MuonConfig):
    """Dimuon (github.com/anpaure/dimuon, Tinker's optimizer): EMA momentum (no Nesterov), diagonal row/column
    conditioning from the previous momentum around Newton-Schulz orthogonalization, and a fixed per-matrix Frobenius
    update norm set by update_rms."""

    type: Literal["dimuon"] = "dimuon"

    mu: float = Field(0.9, ge=0)
    """EMA momentum factor (Tinker uses 0.9)."""

    newton_schulz: NewtonSchulzConfig = NewtonSchulzConfig(method="polar_express", steps=5, dtype="fp16")
    """Polynomial schedule for Newton-Schulz orthogonalization (Tinker uses 5-step Polar Express in fp16)."""


class SignSGDConfig(BaseOptimizerConfig):
    """SignSGD: steps each param by the sign of its gradient. Keeps no optimizer state."""

    type: Literal["sign_sgd"] = "sign_sgd"


OptimizerConfig: TypeAlias = Annotated[
    AdamWConfig | MuonConfig | DimuonConfig | SignSGDConfig, Field(discriminator="type")
]
# One config class per optimizer with the supervised default values; each trainer kind wires its own subconfigs,
# which override only the fields that kind runs default differently.


class SFTAdamWConfig(AdamWConfig):
    """AdamW optimizer of the SFT trainer: the base defaults."""


class SFTMuonConfig(MuonConfig):
    """Muon of the SFT trainer: the base defaults."""


class SFTDimuonConfig(DimuonConfig):
    """Dimuon of the SFT trainer: the base defaults."""


class SFTSignSGDConfig(SignSGDConfig):
    """SignSGD of the SFT trainer: the base defaults."""


SFTOptimizerConfig: TypeAlias = Annotated[
    SFTAdamWConfig | SFTMuonConfig | SFTDimuonConfig | SFTSignSGDConfig, Field(discriminator="type")
]
# The SFT trainer's optimizer variants.


class RLAdamWConfig(AdamWConfig):
    """AdamW optimizer of the RL trainer: zero weight decay by default."""

    weight_decay: Annotated[float, Field(ge=0)] = 0.0
    """L2 weight-decay coefficient. RL optimizes the reward objective, not a fixed dataset, so 0.0 instead of the
    base 0.01."""


class RLMuonConfig(MuonConfig):
    """Muon of the RL trainer: zero weight decay by default, momentum 0.9."""

    weight_decay: Annotated[float, Field(ge=0)] = 0.0
    """L2 weight-decay coefficient. RL optimizes the reward objective, not a fixed dataset, so 0.0 instead of the
    base 0.01."""

    mu: float = Field(0.9, ge=0)
    """Momentum factor for the Muon algorithm. RL defaults to 0.9; SFT and pretraining keep the base 0.95."""


class RLDimuonConfig(DimuonConfig):
    """Dimuon of the RL trainer: zero weight decay by default."""

    weight_decay: Annotated[float, Field(ge=0)] = 0.0
    """L2 weight-decay coefficient. RL optimizes the reward objective, not a fixed dataset, so 0.0 instead of the
    base 0.01."""


class RLSignSGDConfig(SignSGDConfig):
    """SignSGD of the RL trainer: zero weight decay by default."""

    weight_decay: Annotated[float, Field(ge=0)] = 0.0
    """L2 weight-decay coefficient. RL optimizes the reward objective, not a fixed dataset, so 0.0 instead of the
    base 0.01."""


RLOptimizerConfig: TypeAlias = Annotated[
    RLAdamWConfig | RLMuonConfig | RLDimuonConfig | RLSignSGDConfig, Field(discriminator="type")
]
# The RL trainer's optimizer variants.
