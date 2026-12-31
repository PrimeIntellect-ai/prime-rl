from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.utils.diff import Live


class StandardSamplerConfig(BaseConfig):
    """Task sampler that cycles through the taskset in source order. A finite taskset yields a least-sampled task next."""

    type: Literal["standard"] = "standard"


class DifficultyPoolConfig(BaseConfig):
    """One pool of the difficulty-pool sampler."""

    threshold: float
    """Inclusive maximum reward assigned to this pool."""

    weight: float = Field(ge=0)
    """Relative per-task sampling weight."""


class DifficultyPoolSamplerConfig(BaseConfig):
    """Sample finite tasks whose latest trainable group falls within the curriculum's pass-rate window."""

    type: Literal["difficulty_pool"] = "difficulty_pool"

    pools: dict[str, DifficultyPoolConfig] | None = None
    """By default, fully solved tasks have weight zero and other observed tasks in the window
    have weight one. Explicit pools replace those weights using the latest group mean reward.
    The highest threshold also takes higher rewards. The pass-rate window always applies."""

    unseen_weight: float = Field(1.0, ge=0)
    """Relative per-task sampling weight of tasks without a score yet."""

    seed: int = 42
    """Seed of the sampler's random number generator."""

    @model_validator(mode="after")
    def validate_pools(self):
        if self.pools is None:
            return self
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


class CurriculumConfig(BaseConfig):
    """Task sampler, admission gates and pass-rate window of a training source."""

    sampler: TaskSamplerConfig | None = None
    """Task selection policy. None uses the difficulty-pool sampler on finite RL sources
    (excluding ``debug``), and the standard sampler on streaming tasksets, ``debug``, and
    distillation algorithms (``opd``, ``opsd``, ``sft``)."""

    gates: dict[str, AdmissionGateConfig] = Field(default_factory=dict)
    """Named admission policies. Every gate observes every finalized group,
    and a group trains only when every gate admits it."""

    min_pass_rate: Annotated[float, Live()] = Field(0.0, ge=0, le=1)
    """Inclusive lower bound of the pass-rate window. A group trains only if its pass rate
    (the fraction of its trainable rollouts that passed: ``Trace.passed``, or a reward of 1
    when every reward is 0 or 1) satisfies ``min_pass_rate <= pass_rate <= max_pass_rate``; a
    group outside the window is skipped like a uniform-reward group: not scored, not trained
    on, and not charged a length penalty. E.g. ``[0.2, 0.8]`` with 16 rollouts trains groups
    with 4-12 passes. The default ``[0, 1]`` filters nothing beyond the uniform-reward skip of
    group-relative algorithms. A group with no verdict counts ``reward >= 1`` as passed. The
    difficulty-pool sampler gives tasks outside the window, and tasks every rollout passed,
    zero weight based on their latest trainable group. A live change applies to future draws
    and groups finalized after it."""

    max_pass_rate: Annotated[float, Live()] = Field(1.0, ge=0, le=1)
    """Inclusive upper bound of the pass-rate window (see ``min_pass_rate``)."""

    @model_validator(mode="after")
    def validate_pass_rate_window(self):
        if self.min_pass_rate > self.max_pass_rate:
            raise ValueError(f"min_pass_rate={self.min_pass_rate} > max_pass_rate={self.max_pass_rate}")
        return self
