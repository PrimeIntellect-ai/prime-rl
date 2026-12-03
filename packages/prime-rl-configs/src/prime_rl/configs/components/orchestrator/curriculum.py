from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class StandardSamplerConfig(BaseConfig):
    type: Literal["standard"] = "standard"


class DifficultyPoolConfig(BaseConfig):
    threshold: float
    """Inclusive maximum reward assigned to this pool."""

    weight: float = Field(ge=0)
    """Relative per-task sampling weight."""


def default_difficulty_pools() -> dict[str, DifficultyPoolConfig]:
    return {
        "hard": DifficultyPoolConfig(threshold=0.25, weight=0.2),
        "normal": DifficultyPoolConfig(threshold=0.75, weight=1.0),
        "easy": DifficultyPoolConfig(threshold=1.0, weight=0.2),
    }


class DifficultyPoolSamplerConfig(BaseConfig):
    type: Literal["difficulty_pool"] = "difficulty_pool"

    pools: dict[str, DifficultyPoolConfig] = Field(default_factory=default_difficulty_pools)
    """Named pools ordered by their reward thresholds."""

    unseen_weight: float = Field(1.0, ge=0)
    """Relative per-task sampling weight of tasks without a score yet."""

    seed: int = 42

    @model_validator(mode="after")
    def validate_pools(self):
        if not self.pools:
            raise ValueError("DifficultyPoolSampler requires at least one pool")
        thresholds = [pool.threshold for pool in self.pools.values()]
        if len(set(thresholds)) != len(thresholds):
            raise ValueError("Difficulty pool thresholds must be unique")
        if not any(pool.weight > 0 for pool in self.pools.values()):
            raise ValueError("At least one difficulty pool must have a positive weight")
        return self


TaskSamplerConfig: TypeAlias = Annotated[
    StandardSamplerConfig | DifficultyPoolSamplerConfig,
    Field(discriminator="type"),
]


class AdvRangeGateConfig(BaseConfig):
    type: Literal["advantage_range"] = "advantage_range"

    reject_min: float = 0.0
    reject_max: float = 0.0

    @model_validator(mode="after")
    def validate_range(self):
        if self.reject_min > self.reject_max:
            raise ValueError("reject_min must be less than or equal to reject_max")
        return self


AdmissionGateConfig: TypeAlias = AdvRangeGateConfig


class CurriculumConfig(BaseConfig):
    sampler: TaskSamplerConfig = Field(default_factory=StandardSamplerConfig)
    """Task selection policy. The default cycles through the task iterator in source order."""

    gates: dict[str, AdmissionGateConfig] = Field(default_factory=dict)
    """Named admission policies. Every gate observes every finalized group,
    and a group trains only when every gate admits it."""
