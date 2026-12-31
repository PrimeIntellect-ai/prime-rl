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


class AdaptiveKLCoefConfig(BaseConfig):
    """Adaptation of the sampler KL coefficient toward a target KL."""

    target: float = Field(gt=0, allow_inf_nan=False)
    """Mean per-token sampler KL to hold. After every step the coefficient doubles when the
    step's KL exceeds ``1.5 * target`` and halves when it falls below ``target / 1.5``."""

    min_coef: float = Field(1e-4, gt=0, allow_inf_nan=False)
    """Lower bound of the adapted coefficient."""

    max_coef: float = Field(10.0, gt=0, allow_inf_nan=False)
    """Upper bound of the adapted coefficient."""

    @model_validator(mode="after")
    def validate_coef_bounds(self):
        if self.min_coef > self.max_coef:
            raise ValueError("min_coef must not exceed max_coef")
        return self


class SamplerKLConfig(BaseConfig):
    """Penalty on KL(sampler || trainer) over the rl tokens: a pull toward the policy that
    sampled each token that does not depend on the advantage."""

    coef: float = Field(0.01, ge=0, allow_inf_nan=False)
    """KL coefficient. With ``adaptive`` set, its initial value."""

    estimator: Literal["exact", "k1"] = "exact"
    """``exact`` sums the captured head plus one aggregate tail bin. This is a lower bound
    on full-vocabulary KL, exact under the proportional-tail model or on complete replay
    support; it cannot detect redistribution within the uncaptured tail. ``k1`` uses ``log q(y) - log p(y)``
    on the sampled token and needs no captured head."""

    min_staleness: int = Field(1, ge=0)
    """Only tokens at least this many policy versions stale train the KL. The default leaves
    tokens sampled by the trained policy itself, whose mismatch is purely numerical,
    unpenalized. Stale tokens still include numerical mismatch. ``0`` applies the KL to every rl token."""

    max_staleness: int | None = Field(None, ge=0)
    """Only tokens at most this many policy versions stale train the KL, so the pull acts on the trainer-sampler
    mismatch of recent samplers and not on how far the policy has moved since an old one. None has no upper bound."""

    staleness_decay: float | None = Field(None, gt=0, le=1, allow_inf_nan=False)
    """Weight each penalized token's KL by ``staleness_decay ** (staleness - min_staleness)``, so the pull is
    strongest toward the most recent sampler and fades for older ones. None weights every penalized token alike."""

    adaptive: AdaptiveKLCoefConfig | None = None
    """Adapt the coefficient toward a target KL. If None, the coefficient is fixed."""

    @model_validator(mode="after")
    def validate_staleness_window(self):
        if self.max_staleness is not None and self.max_staleness < self.min_staleness:
            raise ValueError("sampler_kl.max_staleness must be at least min_staleness")
        return self


class ReinforceLossConfig(BaseConfig):
    """REINFORCE loss: policy gradient without importance weights. Off-policy, the update carries a drift toward
    the sampler scaled by the mean advantage at each prefix unless the score is centered."""

    type: Literal["reinforce"] = "reinforce"

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""

    score_centering: bool = False
    """Center the score under the sampler."""

    score_centering_topk: int = Field(128, ge=1)
    """Captured head size for an untruncated sampler with a proportional tail, used by score
    centering and the exact sampler KL. With sampling replay, the complete recorded support
    is captured instead."""

    sampler_kl: SamplerKLConfig | None = None
    """KL(sampler || trainer) penalty. If None, no penalty."""

    @property
    def captures_sampler_head(self) -> bool:
        return self.score_centering or (self.sampler_kl is not None and self.sampler_kl.estimator == "exact")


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
    """Captured head size for an untruncated sampler with a proportional tail, used by score
    centering and the exact sampler KL. Probabilities retain full-vocabulary normalization.
    With sampling replay, the complete recorded support is captured instead."""

    sampler_kl: SamplerKLConfig | None = None
    """KL(sampler || trainer) penalty, applied to accepted and rejected tokens alike. If None,
    no penalty."""

    @property
    def captures_sampler_head(self) -> bool:
        return self.score_centering or (self.sampler_kl is not None and self.sampler_kl.estimator == "exact")

    @model_validator(mode="after")
    def validate_ratio_bounds(self):
        if self.ratio_low > self.ratio_high:
            raise ValueError("ratio_low must not exceed ratio_high")
        return self


class CustomLossConfig(BaseConfig):
    """Custom loss: the function at ``import_path``, called as ``fn(inputs, **kwargs)``."""

    type: Literal["custom"] = "custom"

    import_path: str
    """Import path to the loss function (e.g. ``my_module.my_loss``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the loss function."""


LossConfig: TypeAlias = Annotated[
    IPOLossConfig | IcePopLossConfig | ReinforceLossConfig | CustomLossConfig,
    Field(discriminator="type"),
]
