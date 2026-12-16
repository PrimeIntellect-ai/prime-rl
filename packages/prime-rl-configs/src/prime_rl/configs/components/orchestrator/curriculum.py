from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class StandardSamplerConfig(BaseConfig):
    """Task sampler that cycles through the taskset in source order. A finite taskset yields a least-sampled task next."""

    type: Literal["standard"] = "standard"


class DifficultyPoolConfig(BaseConfig):
    """One pool of the difficulty-pool sampler."""

    threshold: float
    """Inclusive maximum reward assigned to this pool."""

    weight: float = Field(ge=0)
    """Relative per-task sampling weight."""


def default_difficulty_pools() -> dict[str, DifficultyPoolConfig]:
    return {
        "hard": DifficultyPoolConfig(threshold=0.25, weight=1.0),
        "normal": DifficultyPoolConfig(threshold=0.75, weight=1.0),
        "easy": DifficultyPoolConfig(threshold=1.0, weight=0.0),
    }


class DifficultyPoolSamplerConfig(BaseConfig):
    """Task sampler that puts each scored task in a pool by its latest group mean reward, and samples
    tasks by the weight of their pool. The pool with the highest threshold also takes higher rewards.
    Requires a finite taskset."""

    type: Literal["difficulty_pool"] = "difficulty_pool"

    pools: dict[str, DifficultyPoolConfig] = Field(default_factory=default_difficulty_pools)
    """Named pools ordered by their reward thresholds."""

    unseen_weight: float = Field(1.0, ge=0)
    """Relative per-task sampling weight of tasks without a score yet."""

    seed: int = 42
    """Seed of the sampler's random number generator."""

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
    """Admission gate that rejects a group when all its advantages fall inside
    ``[reject_min, reject_max]``. The ``[0, 0]`` range rejects groups with no learning signal.
    A group without advantages passes."""

    type: Literal["advantage_range"] = "advantage_range"

    reject_min: float = 0.0
    """Inclusive lower bound of the rejected advantage range."""
    reject_max: float = 0.0
    """Inclusive upper bound of the rejected advantage range."""

    @model_validator(mode="after")
    def validate_range(self):
        if self.reject_min > self.reject_max:
            raise ValueError("reject_min must be less than or equal to reject_max")
        return self


AdmissionGateConfig: TypeAlias = AdvRangeGateConfig


class HardTaskGroupSizeConfig(BaseConfig):
    """Sample tasks with a low recent pass rate at a larger group size."""

    multiplier: int = Field(2, ge=1)
    """A hard task's group has ``group_size * multiplier`` rollouts."""

    max_pass_rate: float = Field(1 / 16, ge=0, le=1)
    """A task is hard when its pass rate (mean reward of its trainable rollouts) over its
    last ``window`` groups is at most this."""

    min_sightings: int = Field(1, ge=1)
    """Groups a task must have finalized before it can count as hard."""

    window: int = Field(4, ge=1)
    """Most recent finalized groups per task that make up its pass rate."""

    @model_validator(mode="after")
    def validate_window(self):
        if self.min_sightings > self.window:
            raise ValueError("min_sightings must be at most window")
        return self


class CurriculumConfig(BaseConfig):
    """Task sampler and admission gates of a training source."""

    sampler: TaskSamplerConfig | None = None
    """Task selection policy. None uses the default difficulty-pool sampler on finite RL sources
    (excluding ``debug``), and the standard sampler on streaming tasksets, ``debug``, and
    distillation algorithms (``opd``, ``opsd``, ``sft``)."""

    gates: dict[str, AdmissionGateConfig] = Field(default_factory=dict)
    """Named admission policies. Every gate observes every finalized group,
    and a group trains only when every gate admits it."""

    hard_tasks: HardTaskGroupSizeConfig | None = None
    """Draw hard tasks (low recent pass rate) with a larger group. None draws every
    group at the source's ``group_size``."""
