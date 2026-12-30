"""Length penalties: a cost on long rollouts that GRPO-family algorithms subtract from each reward."""

from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class LinearLengthPenaltyConfig(BaseConfig):
    """Linear ``pass_rate``-scaled penalty subtracted from each reward before the GRPO baseline — the sum of three terms (completion tokens, input tokens, turns), each normalized by the group's own max for that quantity and disabled by setting its coefficient to 0."""

    type: Literal["linear"] = "linear"

    num_output_tokens_weight: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Scale on the output-token term. Each reward is reduced by ``num_output_tokens_weight * pass_rate * (rollout num_output_tokens / group's max num_output_tokens)`` — where ``pass_rate`` is the fraction of the group's rollouts that passed (``Trace.passed``) — before the GRPO baseline subtraction. 0 disables the term."""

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
    rate nor depends on the rest of the group, and it reaches failed rollouts too, except in groups where no
    rollout passed (``Trace.passed``) and no reward is above 0, which are not charged. A rollout whose stop condition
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


class BudgetLengthPenaltyConfig(BaseConfig):
    """Penalty against a token budget plus per-rollout charges, subtracted from each charged rollout's reward before
    the GRPO baseline: ``r - clip(length + charges, 0, 1)`` with ``length = weight * (num_total_tokens / budget) **
    alpha`` and ``charges = min(max_charge, penalty_weight * breaks + long_turn_weight * long_turns)``, where
    ``breaks`` sums the ``penalty_metrics`` of the trace. It neither scales with the group's pass rate nor depends on
    the rest of the group under the default individual length cost. With ``apply_to = "all"`` the length cost
    reaches failed rollouts too. A group where every rollout failed (no positive reward) is charged only with
    ``charge_failed_groups``. A rollout whose stop condition is in ``skip_stop_conditions`` is not charged."""

    type: Literal["budget"] = "budget"

    budget: int = Field(gt=0)
    """Token budget the length cost is measured against, normally the env's ``agent.max_total_tokens``: the
    rollout's ``num_total_tokens`` (new input counted once, plus all output) is the count that limit applies to."""

    alpha: float = Field(1.5, gt=0, allow_inf_nan=False)
    """Exponent on the budget fraction. Above 1 the cost stays small for short rollouts and rises steeply toward
    the budget; 1 makes it linear."""

    weight: float = Field(1.0, ge=0, allow_inf_nan=False)
    """The length cost at the budget (lambda), before the clip to 1. 0 disables the length term. Each source sets
    its own, so sources sampled at different reasoning efforts can weigh length differently."""

    apply_to: Literal["all", "solved"] = "all"
    """Which rollouts of a charged group pay the length cost: every rollout (``"all"``), or only rollouts with
    reward >= 1 (``"solved"``), so a failed rollout pays its charges whatever its length."""

    failure_length: Literal["individual", "mean", "zero"] = "individual"
    """In a complete binary GRPO group with a solve and at least two comparable failures, replace each
    failure's length cost with the failures' mean or zero. Each trace needs one unit-weight binary grade
    and may have finite zero-weight auxiliary scores. Per-rollout charges still apply. Both variants retain
    individual costs if charge inputs are invalid or the combined penalty would clip under individual or mean costs."""

    log_group_stats: bool = False
    """Log aggregate costs per scored group. The effective cohort also reports eligibility across traces and
    the original length-cost spread, absolute cost change and positive credit rate among eligible failures."""

    penalty_metrics: list[str] = Field(default_factory=list)
    """Trace metrics that count a rollout's rule breaks, such as a task metric counting its malformed tool calls.
    Their sum, scaled by ``penalty_weight``, adds to the charges: the rollout keeps running and scoring, and pays
    per break. A metric the trace lacks counts 0."""

    penalty_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Charge per unit of the summed ``penalty_metrics`` (gamma). 0 disables the term."""

    long_turn_tokens: int | None = Field(None, gt=0)
    """A model call on a trainable branch that generates at least this many tokens counts as a long turn, an early
    warning before the env's per-turn cap (e.g. 75% of it). None counts none."""

    long_turn_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Charge per long turn. 0 disables the term."""

    max_charge: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Cap on the charges (rule breaks and long turns together). None leaves them uncapped (the clip to 1 still
    bounds the whole penalty)."""

    charge_failed_groups: bool = False
    """Charge groups where every rollout failed too, so their rollouts differ by their charges and train. Off, such
    a group keeps its rewards."""

    ungraded_reward: float | None = Field(None, allow_inf_nan=False)
    """Shaped reward of a charged rollout its env did not grade (verifiers ``scoring.skip``: a truncated turn, the
    token budget, a format violation), in place of its reward minus costs. Set it below ``-max_charge`` to rank
    such a rollout below every failure. None charges it like any other rollout."""

    skip_stop_conditions: list[str] = Field(default_factory=list)
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from the penalty, so it keeps its reward as
    is, for example a stop the env gives a fixed reward (``scoring.skip``). Empty by default: a rollout that hits a
    limit is scored as usual and then pays its length cost."""

    @model_validator(mode="after")
    def weights_need_their_counts(self):
        if self.penalty_weight > 0 and not self.penalty_metrics:
            raise ValueError("length_penalty.penalty_weight is set but penalty_metrics is empty")
        if self.long_turn_weight > 0 and self.long_turn_tokens is None:
            raise ValueError("length_penalty.long_turn_weight is set but long_turn_tokens is None")
        if self.failure_length != "individual":
            if self.apply_to != "all":
                raise ValueError('length_penalty.failure_length requires apply_to="all"')
            if self.charge_failed_groups:
                raise ValueError("length_penalty.failure_length requires charge_failed_groups=False")
        return self


LengthPenaltyConfig: TypeAlias = Annotated[
    LinearLengthPenaltyConfig | LinearSubagentLengthPenaltyConfig | CostLengthPenaltyConfig | BudgetLengthPenaltyConfig,
    Field(discriminator="type"),
]
