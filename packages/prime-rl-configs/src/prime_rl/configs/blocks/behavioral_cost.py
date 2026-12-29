"""Turn-level behavioral cost functions for GRPO-family algorithms."""

from typing import Any, Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class TurnCostDetectorConfig(BaseConfig):
    """User-supplied turn-level behavioral cost scorer.

    Imported at startup and invoked once per trainable trace in the env worker as
    ``detector_fn(trace, **kwargs) -> dict[int, float]`` mapping ``Trace.nodes`` indices to
    nonnegative turn costs. Shared nodes across forked branches train only once, matching
    ``TraceHead.token_layout``."""

    import_path: str
    """Import path to the callable (e.g. ``my_module.score_bad_turns``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the callable."""


class BehavioralCostConfig(BaseConfig):
    """Turn-localized vs terminal behavioral cost credit assignment for GRPO-family algorithms.

    Per-node costs come from environment/task metadata (`trace.info[source_key]`, mapping
    ``Trace.nodes`` indices to nonnegative floats) and/or an optional pluggable ``detector``.
    Only trainable assistant nodes are charged; non-trainable nodes are ignored and shared
    prefix nodes across forked branches are counted once.

    In ``localized`` mode, the GRPO group baseline and base advantage come from task reward
    (and any ``length_penalty``) alone: clean turns keep the uncorrupted base advantage,
    while each charged turn's trainable tokens subtract that turn's cost via
    ``TraceHead.branch_advantages``.

    In ``terminal`` mode, each trace's total cost (summed across trainable turns and capped
    at ``max_cost``) is subtracted from its reward before the group baseline so every token
    in the rollout shares the shift."""

    mode: Literal["terminal", "localized"] = "localized"
    """How per-turn costs map onto token advantages."""

    source_key: str = "node_costs"
    """``Trace.info`` key holding an environment-provided ``dict[int | str, float]`` mapping
    ``Trace.nodes`` indices to nonnegative costs."""

    apply_to: Literal["all", "passed"] = "all"
    """Which rollouts in a charged group pay behavioral costs. ``all`` charges every non-exempt
    trace; ``passed`` charges only passing rollouts so failed rollouts keep pure task credit."""

    apply_to_uniform_groups: bool = False
    """Whether to admit uniform-reward groups (e.g. all-pass groups with distinct turn costs)
    and apply behavioral costs to them. When ``False`` (default), GRPO skips uniform-reward
    groups and Echo keeps zero RL advantage on them."""

    max_cost: float | None = Field(0.5, gt=0, allow_inf_nan=False)
    """Cap on a trace's total behavioral cost. When the sum of turn costs exceeds ``max_cost``,
    every turn cost is scaled proportionally so relative turn severity is preserved. ``None``
    leaves total cost uncapped."""

    skip_stop_conditions: list[str] = Field(default_factory=list)
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from behavioral costs."""

    detector: TurnCostDetectorConfig | None = None
    """Optional user-supplied per-node behavioral cost callable."""
