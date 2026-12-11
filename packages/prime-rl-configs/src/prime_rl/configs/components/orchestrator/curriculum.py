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


class WhittleSamplerConfig(BaseConfig):
    """Adaptive per-task rollout allocator backed by a restless solvability and pass-rate belief.

    Tracks per-task solvability probability and decaying Beta pass/fail counts, allocates
    variable group sizes via a closed-form Whittle priority index, and optionally replaces
    group advantages with causal prior-anchored pass@K advantages (enabling k = 1 groups on
    confirmed solvable tasks). Requires a finite taskset."""

    type: Literal["whittle"] = "whittle"

    budget: int = Field(96, ge=2)
    """Total rollout budget planned per allocation batch."""

    k_min: int = Field(1, ge=1)
    """Minimum rollouts per group for confirmed tasks (unconfirmed tasks always use >= 2)."""

    k_max: int = Field(32, ge=2)
    """Maximum rollouts per group for a single task."""

    target_k: int = Field(8, ge=1)
    """Target K for pass@K priority and advantage weighting."""

    pass1_mix: float = Field(0.15, ge=0.0)
    """Pass@1 weight mixed with pass@K weighting."""

    wakeup_prob: float = Field(0.015, ge=0.0, le=1.0)
    """Per-step probability that an unsolvable task becomes solvable."""

    discount: float = Field(0.96, gt=0.0, le=1.0)
    """Per-step exponential forgetting factor on Beta pass/fail counts."""

    cost_exponent: float = Field(0.0, ge=0.0, le=1.0)
    """Token-length priority cost exponent (0 disables; 0.5 weights by 1 / sqrt(mean_tokens))."""

    override_advantages: bool = True
    """Overwrite group advantages with prior-anchored pass@K advantages (required for k_min = 1)."""

    unseen_probe_frac: float = Field(0.35, ge=0.0, le=1.0)
    """Fraction of each planned batch reserved to probe never-observed tasks when both seen and unseen tasks exist."""

    seed: int = 42
    """Seed of the sampler's random number generator."""

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.k_min > self.k_max:
            raise ValueError("k_min must be less than or equal to k_max")
        if self.k_min == 1 and not self.override_advantages:
            raise ValueError("k_min=1 requires override_advantages=True")
        return self


TaskSamplerConfig: TypeAlias = Annotated[
    StandardSamplerConfig | DifficultyPoolSamplerConfig | WhittleSamplerConfig,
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
    """Task sampler and admission gates of a training source."""

    sampler: TaskSamplerConfig | None = None
    """Task selection policy. None uses the default difficulty-pool sampler on finite RL sources
    (excluding ``debug``), and the standard sampler on streaming tasksets, ``debug``, and
    distillation algorithms (``opd``, ``opsd``, ``sft``)."""

    gates: dict[str, AdmissionGateConfig] = Field(default_factory=dict)
    """Named admission policies. Every gate observes every finalized group,
    and a group trains only when every gate admits it."""
