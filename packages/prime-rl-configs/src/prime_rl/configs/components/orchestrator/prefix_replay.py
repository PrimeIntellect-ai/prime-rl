from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    field_validator,
)

from prime_rl.configs.base import BaseConfig

GroupSelectionStrategy = Literal["abs_adv", "variance", "uniform", "inv_pass_rate"]
RolloutSelectionStrategy = Literal["abs_adv", "adv_sq", "uniform", "best", "worst"]
PositionSelectionStrategy = Literal["uniform", "early", "late", "first", "last"]


class PrefixReplayTagConfig(BaseConfig):
    """Per-tag rollout prefix replay configuration."""

    ratio: float = Field(ge=0.0, le=1.0)
    """Probability of drawing a fork for this tag on a new task draw (sum across tags <= 1.0)."""

    group: GroupSelectionStrategy = "abs_adv"
    """Group weighting strategy across mixed groups: ``abs_adv`` (group std), ``variance``,
    ``uniform``, or ``inv_pass_rate`` (favors lower-pass-rate harder tasks)."""

    rollout: RolloutSelectionStrategy = "abs_adv"
    """Rollout selection strategy within a chosen group: ``abs_adv`` (50/50 pass/fail on binary),
    ``adv_sq`` (rare pass on hard tasks, rare fail on easy tasks), ``uniform``, ``best``, or ``worst``."""

    position: PositionSelectionStrategy = "uniform"
    """Fork-point selection strategy when a rollout emits multiple matching points:
    ``uniform``, ``early`` (linearly biased earlier), ``late`` (linearly biased later), ``first``, or ``last``."""

    user_message: str | list[str] | None = None
    """Optional follow-up user message (or non-empty list sampled uniformly per forked group)
    appended when resuming an idle/end-of-rollout fork point (e.g.
    ``"Check your work again to make sure."``)."""

    @field_validator("user_message")
    @classmethod
    def _validate_user_message(cls, value: str | list[str] | None) -> str | list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("`user_message` must be a non-empty string.")
            return value
        if not value:
            raise ValueError("`user_message` list must be non-empty.")
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Every entry in `user_message` must be a non-empty string.")
        return value


def _reject_bool_prefix_replay(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("`prefix_replay` must be a float in [0.0, 1.0] or a {tag: ratio | table} mapping.")
    if isinstance(value, dict):
        for tag, entry in value.items():
            if isinstance(entry, bool):
                raise ValueError(f"Fork tag {tag!r} ratio must be a float in [0.0, 1.0], got bool.")
            if isinstance(entry, dict) and isinstance(entry.get("ratio"), bool):
                raise ValueError(f"Fork tag {tag!r} ratio must be a float in [0.0, 1.0], got bool.")
    return value


def _validate_prefix_replay(
    value: float | dict[str, float | PrefixReplayTagConfig],
) -> float | dict[str, float | PrefixReplayTagConfig]:
    if isinstance(value, (int, float)):
        ratio = float(value)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"`prefix_replay` ratio must be in [0.0, 1.0], got {ratio}.")
        return ratio
    cleaned: dict[str, float | PrefixReplayTagConfig] = {}
    total = 0.0
    for tag, entry in value.items():
        if not tag:
            raise ValueError("Fork tag names in `prefix_replay` must be non-empty strings.")
        if isinstance(entry, PrefixReplayTagConfig):
            cleaned[tag] = entry
            total += entry.ratio
        else:
            ratio = float(entry)
            if not (0.0 <= ratio <= 1.0):
                raise ValueError(f"Fork tag {tag!r} ratio must be in [0.0, 1.0], got {ratio}.")
            cleaned[tag] = ratio
            total += ratio
    if total > 1.0 + 1e-9:
        raise ValueError(f"Sum of `prefix_replay` tag ratios must be <= 1.0, got {total:.4f}.")
    return cleaned


PrefixReplayConfig = Annotated[
    float | dict[str, float | PrefixReplayTagConfig],
    BeforeValidator(_reject_bool_prefix_replay),
    AfterValidator(_validate_prefix_replay),
]
"""Rollout prefix replay setting: either a single catch-all fork probability in ``[0.0, 1.0]``
or a ``{tag: probability | PrefixReplayTagConfig}`` mapping whose ratios sum to ``<= 1.0``
(``0.0`` / ``{}`` disables)."""


def prefix_replay_tag_configs(
    spec: float | dict[str, float | PrefixReplayTagConfig],
) -> dict[str | None, PrefixReplayTagConfig]:
    """Normalize a ``prefix_replay`` setting into an active ``tag -> PrefixReplayTagConfig`` table
    (``None`` matches any emitted fork point)."""
    if isinstance(spec, dict):
        result: dict[str | None, PrefixReplayTagConfig] = {}
        for tag, entry in spec.items():
            cfg = entry if isinstance(entry, PrefixReplayTagConfig) else PrefixReplayTagConfig(ratio=float(entry))
            if cfg.ratio > 0.0:
                result[tag] = cfg
        return result
    if spec > 0.0:
        return {None: PrefixReplayTagConfig(ratio=float(spec))}
    return {}


def prefix_replay_tag_ratios(spec: float | dict[str, float | PrefixReplayTagConfig]) -> dict[str | None, float]:
    """Normalize a ``prefix_replay`` setting into an active ``tag -> probability`` table
    (``None`` matches any emitted fork point)."""
    return {tag: cfg.ratio for tag, cfg in prefix_replay_tag_configs(spec).items()}
