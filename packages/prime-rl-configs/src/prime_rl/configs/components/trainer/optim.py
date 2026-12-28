from typing import Annotated, Literal, TypeAlias

from pydantic import Field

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

    weight_decay: Annotated[float, Field(ge=0)] | Literal["auto"] = "auto"
    """L2 weight-decay coefficient. ``"auto"`` resolves to ``0.0`` for RL and ``0.01`` for SFT and pretraining."""

    max_norm: float | None = Field(1.0, ge=0)
    """Maximum gradient norm to clip to. If None, gradient clipping is disabled."""

    offload_grad_budget_mib: int = Field(4096, ge=0)
    """Per-rank budget in MiB for gradients awaiting CPU accumulation with model.offload = "full".
    Zero disables the limit. A single larger gradient can proceed once the queue drains."""


class AdamWConfig(BaseOptimizerConfig):
    """AdamW optimizer."""

    type: Literal["adamw"] = "adamw"

    betas1: float = Field(0.9, ge=0)
    """Adam first-moment (β1) decay."""

    betas2: float = Field(0.999, ge=0)
    """Adam second-moment (β2) decay."""

    eps: float = Field(1e-8, gt=0)
    """Adam epsilon, added to the denominator of the update."""


class MuonConfig(BaseOptimizerConfig):
    """Muon on the weight matrices and an AdamW sub-optimizer on the other params."""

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
    """SignSGD: steps each param by the sign of its gradient. Keeps no optimizer state."""

    type: Literal["sign_sgd"] = "sign_sgd"


OptimizerConfig: TypeAlias = Annotated[AdamWConfig | MuonConfig | SignSGDConfig, Field(discriminator="type")]
