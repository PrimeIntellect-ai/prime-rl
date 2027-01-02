from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class IPOLossConfig(BaseConfig):
    """IPO loss: policy gradient with a capped importance ratio. A symmetric trust region masks tokens whose
    probability moved more than ``eps``."""

    type: Literal["ipo"] = "ipo"
    eps: float = Field(0.3, ge=0)
    """Maximum absolute probability change before a token is masked."""

    max_importance_ratio: float = Field(1e4, ge=1, allow_inf_nan=False)
    """Cap the importance weight of accepted tokens while preserving its policy gradient."""

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""


class IcePopLossConfig(BaseConfig):
    """IcePop loss: policy gradient that masks tokens whose trainer-to-inference probability ratio is outside
    ``[ratio_low, ratio_high]``."""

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


class FIPOLossConfig(BaseConfig):
    """Future-KL Influenced Policy Optimization weights each token's advantage by discounted policy shifts."""

    type: Literal["fipo"] = "fipo"

    gamma: float = Field(0.99, ge=0.0, le=1.0, allow_inf_nan=False)
    """Discount per position, from current-token KL only (0) to the full undiscounted suffix (1)."""

    alpha: float = Field(1.0, ge=0.0, allow_inf_nan=False)
    """Scale Future-KL before exponentiation. Zero recovers clipped PPO when the influence bounds include 1."""

    future_kl_mode: Literal["k1", "k2", "k3"] = "k1"
    """Token estimator for log ratio r. k1 uses r, k2 uses r²/2 and k3 uses exp(-r) - 1 + r."""

    influence_clip_low: float | None = Field(0.5, gt=0.0, allow_inf_nan=False)
    """Lower bound on the detached influence weight, or None to disable it."""

    influence_clip_high: float | None = Field(2.0, gt=0.0, allow_inf_nan=False)
    """Upper bound on the detached influence weight, or None to disable it."""

    max_future_kl: float = Field(20.0, gt=0.0, allow_inf_nan=False)
    """Maximum absolute scaled Future-KL before exponentiation."""

    eps_low: float = Field(0.2, ge=0.0, allow_inf_nan=False)
    """Lower PPO clip distance below a ratio of 1."""

    eps_high: float = Field(0.2, ge=0.0, allow_inf_nan=False)
    """Upper PPO clip distance above a ratio of 1."""

    dual_clip: float | None = Field(None, gt=1.0, allow_inf_nan=False)
    """Optional dual-clip ceiling on the loss multiple for negative advantages."""

    max_importance_ratio: float = Field(1e4, ge=1.0, allow_inf_nan=False)
    """Cap the off-policy importance ratio while preserving its policy gradient."""

    adv_tau: float = Field(1.0, ge=0.0, allow_inf_nan=False)
    """Temperature for the advantage term."""

    chunk_size: int = Field(256, ge=1)
    """Block width for the exact reverse scan over the sequence."""

    @model_validator(mode="after")
    def validate_influence_bounds(self):
        low, high = self.influence_clip_low, self.influence_clip_high
        if low is not None and high is not None and low > high:
            raise ValueError("influence_clip_low must not exceed influence_clip_high")
        return self


class CustomLossConfig(BaseConfig):
    """Custom loss: the function at ``import_path``, called as ``fn(inputs, **kwargs)``."""

    type: Literal["custom"] = "custom"

    import_path: str
    """Import path to the loss function (e.g. ``my_module.my_loss``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the loss function."""


LossConfig: TypeAlias = Annotated[
    IPOLossConfig | IcePopLossConfig | FIPOLossConfig | CustomLossConfig,
    Field(discriminator="type"),
]
