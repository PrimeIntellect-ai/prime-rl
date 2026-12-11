"""Length penalties: a cost on long rollouts that GRPO-family algorithms subtract from each reward."""

from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class LinearLengthPenaltyConfig(BaseConfig):
    """Linear ``pass_rate``-scaled penalty subtracted from each reward before the GRPO baseline — the sum of three terms (completion tokens, input tokens, turns), each normalized by the group's own max for that quantity and disabled by setting its coefficient to 0."""

    type: Literal["linear"] = "linear"

    num_output_tokens_weight: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Scale on the output-token term. Each reward is reduced by ``num_output_tokens_weight * pass_rate * (rollout num_output_tokens / group's max num_output_tokens)`` — where ``pass_rate`` is the group's mean reward — before the GRPO baseline subtraction. 0 disables the term."""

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
    """Linear cost penalty subtracted from every rollout's reward before the GRPO baseline:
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


class RuleBreakPenaltyConfig(BaseConfig):
    """A charge per rule break, added to a length cost inside its clip."""

    penalty_metrics: list[str] = Field(default_factory=list)
    """Trace metrics that count a rollout's rule breaks, such as a task metric counting its malformed tool calls.
    Their sum, capped at ``max_penalty`` and scaled by ``penalty_weight``, adds to the length cost inside the same
    clip: the rollout keeps running and scoring, and pays per break. A metric the trace lacks counts 0."""

    penalty_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Penalty per unit of the summed ``penalty_metrics`` (gamma). 0 disables the term."""

    max_penalty: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Cap on the summed ``penalty_metrics`` before ``penalty_weight`` scales it. None leaves it uncapped (the clip
    to 1 still bounds the whole penalty)."""

    @model_validator(mode="after")
    def penalty_weight_needs_metrics(self):
        if self.penalty_weight > 0 and not self.penalty_metrics:
            raise ValueError("length_penalty.penalty_weight is set but penalty_metrics is empty")
        return self


class BudgetLengthPenaltyConfig(RuleBreakPenaltyConfig):
    """Penalty against a token budget, subtracted from each charged rollout's reward before the GRPO baseline:
    ``r - clip(weight * (num_total_tokens / budget) ** alpha + penalty_weight * min(max_penalty, breaks), 0, 1)``,
    where ``breaks`` sums the ``penalty_metrics`` of the trace. It neither scales with the group's pass rate nor
    depends on the rest of the group. With ``apply_to = "all"`` it reaches failed rollouts too, so a long failure
    scores below a short one; a group where every rollout failed (no positive reward) is not charged. A rollout
    whose stop condition is in ``skip_stop_conditions`` is not charged either."""

    type: Literal["budget"] = "budget"

    budget: int = Field(gt=0)
    """Token budget the length cost is measured against, normally the env's ``agent.max_total_tokens``: the
    rollout's ``num_total_tokens`` (new input counted once, plus all output) is the count that limit applies to."""

    alpha: float = Field(1.5, gt=0, allow_inf_nan=False)
    """Exponent on the budget fraction. Above 1 the cost stays small for short rollouts and rises steeply toward
    the budget."""

    weight: float = Field(1.0, ge=0, allow_inf_nan=False)
    """The length cost at the budget (lambda), before the clip to 1. 0 disables the length term. Each source sets
    its own, so sources sampled at different reasoning efforts can weigh length differently."""

    apply_to: Literal["all", "solved"] = "all"
    """Which rollouts are charged. ``"all"`` charges every rollout of a group that has a success. ``"solved"``
    charges only rollouts with reward >= 1, so a failed rollout keeps its reward whatever its length."""

    skip_stop_conditions: list[str] = Field(default_factory=list)
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from the penalty, so it keeps its reward as
    is, for example a stop the env gives a fixed reward (``scoring.skip``). Empty by default: a rollout that hits a
    limit is scored as usual and then pays its length cost."""


class TimeLengthPenaltyConfig(RuleBreakPenaltyConfig):
    """Penalty on a solved rollout's time against its group's typical time, subtracted before the GRPO baseline:
    ``r - min(1, weight * (span / median - 1) + penalty_weight * min(max_penalty, breaks))`` on each rollout with reward
    >= 1. ``span`` runs from the rollout's first model call to the end of its last, all agents together, less the time
    it sat checkpointed before a restore; ``median`` is the median span of the group's finished rollouts. A solve at the
    group's median keeps its reward, a slower one pays and a faster one gains, so the charge ranks solves by time
    without shrinking what a solve is worth against a failure. Dividing by the group's own median cancels the task's
    length and the serving speed, which the rollouts of a group share. Failed rollouts keep their reward."""

    type: Literal["time"] = "time"

    weight: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Reward per group median of time: a solve at ``1 + 1 / weight`` times the median keeps no reward, and one with
    no time at all gains ``weight``."""

    one_sided: bool = False
    """Charge only solves slower than the group median: a faster solve keeps its reward instead of gaining up to
    ``weight``. The penalty then trims slow solves without rewarding speed past the group's typical time."""

    finished_stop_conditions: list[str] = ["agent_completed"]
    """Stop conditions (``Trace.stop_condition``) of finished rollouts, whose spans set the group's median. Limits and
    violations leave a rollout out."""

    unfinished_metrics: list[str] = Field(default_factory=list)
    """Trace metrics that leave a finished rollout out of the median when positive, such as one counting agents a
    turn cap stopped. A group with no other finished rollout takes the median over the ones they left out."""


LengthPenaltyConfig: TypeAlias = Annotated[
    LinearLengthPenaltyConfig
    | LinearSubagentLengthPenaltyConfig
    | CostLengthPenaltyConfig
    | BudgetLengthPenaltyConfig
    | TimeLengthPenaltyConfig,
    Field(discriminator="type"),
]
