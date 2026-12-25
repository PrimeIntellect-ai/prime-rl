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


class NPOLossConfig(BaseConfig):
    """Nesterov Policy Optimization (https://arxiv.org/abs/2612.41057): a policy mirror descent step toward an anchor
    policy, fit by the residual variance of its optimality condition under the sampler, so it needs no importance
    ratio. Per token, ``-A * h(a) + Var_v~mu(h(v)) / 2``, where ``h`` is the log ratio of the policy to the anchor,
    centered under the sampler over its top ``topk`` tokens and one tail. The anchor is a Nesterov moving average of
    the weights, updated after every optimizer step: ``m = beta * m + (1 - beta) * theta``,
    ``anchor = alpha * theta + (1 - alpha) * m``. The trainer holds the anchor's weights and an FP32 ``m``, sharded
    like the model's, and runs a forward pass of the anchor on every micro batch."""

    type: Literal["npo"] = "npo"

    beta: float = Field(0.99, ge=0, lt=1)
    """Memory decay of the slow average ``m``: it averages about ``1 / (1 - beta)`` steps."""

    alpha: float = Field(0.9, ge=0, lt=1)
    """Lookahead weight: how far the anchor sits from the slow average toward the current weights. Larger values
    weaken the pull toward older weights."""

    topk: int = Field(128, ge=1)
    """Sampler logprobs captured per token, the head of the partition the centering and the variance run over; the
    rest of the vocabulary is one tail. With sampling replay, the complete recorded support is captured instead."""


class CustomLossConfig(BaseConfig):
    """Custom loss: the function at ``import_path``, called as ``fn(inputs, **kwargs)``."""

    type: Literal["custom"] = "custom"

    import_path: str
    """Import path to the loss function (e.g. ``my_module.my_loss``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the loss function."""


LossConfig: TypeAlias = Annotated[
    IPOLossConfig | IcePopLossConfig | NPOLossConfig | CustomLossConfig,
    Field(discriminator="type"),
]


def sampler_head_size(loss: LossConfig) -> int | None:
    """The sampler top logprobs per token that ``loss`` reads (score centering, NPO), or None."""
    if isinstance(loss, NPOLossConfig):
        return loss.topk
    if isinstance(loss, IcePopLossConfig) and loss.score_centering:
        return loss.score_centering_topk
    return None
