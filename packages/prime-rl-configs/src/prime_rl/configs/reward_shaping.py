from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BeforeValidator, Field

from prime_rl.utils.config import BaseConfig


def _default_length_penalty_type(value: Any) -> Any:
    if isinstance(value, dict):
        return {"type": "linear", **value}
    return value


class LinearLengthPenaltyConfig(BaseConfig):
    """Linear ``pass_rate``-scaled penalty subtracted from each reward before advantage estimation — the sum of three terms (completion tokens, input tokens, turns), each normalized by the group's own max for that quantity and disabled by setting its coefficient to 0."""

    type: Literal["linear"] = "linear"

    num_output_tokens_weight: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Scale on the output-token term. Each reward is reduced by ``num_output_tokens_weight * pass_rate * (rollout num_output_tokens / group's max num_output_tokens)`` — where ``pass_rate`` is the group's mean reward — before advantage estimation subtraction. Finite and non-negative; 0 disables the term."""

    num_input_tokens_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the input-token term — tokens the model conditioned on but did not generate (``num_total_tokens - num_output_tokens``: prompts, tool responses), as a fraction of the group's max input tokens. 0 disables the term."""

    num_turns_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the turns term (``pass_rate * (rollout num_turns / group's max num_turns)``). 0 disables the term."""


class LinearSubagentLengthPenaltyConfig(LinearLengthPenaltyConfig):
    """Linear penalty using per-call output and new input tokens, weighted by semantic subagent membership before group normalization. Assumes branches do not share physical prefixes."""

    type: Literal["linear-subagent"] = "linear-subagent"  # type: ignore[assignment]

    subagent_token_weight: float = Field(0.0, ge=0, le=1, allow_inf_nan=False)
    """Multiplier on subagent input and output tokens before group normalization. Uses harness-declared ``subagent_call`` edges and their continuations, compaction attempts, and compacted contexts; unlabelled calls count at full weight. Nested subagents use the same multiplier. 0 excludes subagent tokens, 1 counts them fully. Does not change the turns term or training-token weights."""


class CostLengthPenaltyConfig(BaseConfig):
    """Linear cost penalty subtracted from every rollout's reward before advantage estimation:
    ``r - clip(weight * cost, 0, 1)``, with
    ``cost = num_output_tokens_weight * output + num_input_tokens_weight * input`` in tokens. Subagent tokens
    count like the main agent's, so delegating work does not lower the cost. The reward
    ``R = S - lambda_e * C`` of Cognition's SWE-2, where ``weight`` is lambda_e for the source's reasoning
    effort, set to the slope of the base model's reward-vs-cost Pareto curve at that effort so that moving
    along the curve leaves the objective unchanged to first order. It neither scales with the group's pass
    rate nor depends on the rest of the group, and it reaches failed rollouts too, unless every rollout of
    the group failed (no positive reward), in which case the group is not charged. A rollout whose stop condition
    is in ``skip_stop_conditions`` is not charged either."""

    type: Literal["cost"] = "cost"

    weight: float = Field(ge=0, allow_inf_nan=False)
    """lambda: reward subtracted per cost token, before the clip to 1 (e.g. 4e-6). 0 disables the penalty. Each
    source sets its own, so sources sampled at different reasoning efforts can each use their frontier slope."""

    num_output_tokens_weight: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Weight of an output (sampled) token in the cost."""

    num_input_tokens_weight: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Weight of a new input token in the cost: tokens the model conditioned on but did not generate (prompts,
    tool responses), each counted once per trainable branch, as the ``linear`` penalty counts them."""

    skip_stop_conditions: list[str] = ["max_turn_tokens"]
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from the cost, so it keeps its reward as
    is: framework limits or ``@vf.stop`` names. Pair one with a fixed reward for it in the env (``scoring.skip``
    or ``@vf.stop(skip_scoring=...)``). Run-wide caps such as ``max_turns`` or the token budgets keep the cost by
    default, since they bound every rollout alike."""


LengthPenaltyConfig: TypeAlias = Annotated[
    LinearLengthPenaltyConfig | LinearSubagentLengthPenaltyConfig | CostLengthPenaltyConfig,
    Field(discriminator="type"),
    BeforeValidator(_default_length_penalty_type),
]


class LengthPenaltyShapingConfig(BaseConfig):
    type: Literal["length_penalty"] = "length_penalty"
    penalty: LengthPenaltyConfig
    """Length penalty to subtract from each rollout's task reward."""


RewardShapingConfig: TypeAlias = LengthPenaltyShapingConfig
