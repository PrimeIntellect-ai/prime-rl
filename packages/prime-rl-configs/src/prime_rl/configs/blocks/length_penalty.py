"""Linear cost and critical-path time length penalty for GRPO-family algorithms."""

from pydantic import Field, field_validator, model_validator

from prime_rl.configs.base import BaseConfig


def _validate_non_negative_map(values: dict[str, float]) -> dict[str, float]:
    for key, value in values.items():
        if value < 0 or value != value or value == float("inf"):
            raise ValueError(f"value for {key!r} must be a finite non-negative number, got {value!r}")
    return values


class ModelPricingConfig(BaseConfig):
    """API-style pricing and throughput model for LLM calls.

    Input tokens are split deterministically along the trace's physical prefix tree into uncached
    new-input tokens and cached prefix-read tokens so modeled cost and latency are immune to
    training-cluster KV-cache eviction noise.
    """

    input_cost_per_million: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per 1M uncached input tokens (e.g. USD / 1M tokens)."""

    cached_input_cost_per_million: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per 1M cached input tokens (repeated prefix tokens on subsequent turns)."""

    output_cost_per_million: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per 1M output (completion) tokens."""

    overhead_seconds: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Fixed latency in seconds per model call on the critical path (TTFT, network, scheduling).
    Does not cancel out across rollouts with different numbers of sequential turns."""

    input_tokens_per_second: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Modeled prefill throughput for uncached input tokens (tokens/sec). None = 0s."""

    cached_input_tokens_per_second: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Modeled read throughput for cached input tokens (tokens/sec). None = 0s."""

    output_tokens_per_second: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Modeled decode throughput for output tokens (tokens/sec). None = 0s."""


class ToolPricingConfig(BaseConfig):
    """Per-tool cost and optional modeled latency overrides.

    Tool timing is always hybrid: any turn where every tool resolves to a modeled latency (from
    ``latencies[kind]``, a harness-supplied ``ToolEvent.latency_s``, or ``default_latency_seconds``)
    uses the modeled batch latency (``max`` across parallel tool calls in the turn); otherwise it
    uses the checkpoint-adjusted actual wall-clock gap. Leave ``default_latency_seconds = None``
    for actual wall-clock timing (with optional per-tool overrides), or set it to a float (e.g.
    ``0.0``) to replace all wall-clock tool timing with modeled latencies.
    """

    default_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Default cost per tool call when neither ``costs[kind]`` nor a harness-supplied cost is set."""

    default_latency_seconds: float | None = Field(None, ge=0, allow_inf_nan=False)
    """Fallback modeled latency in seconds per tool call. None keeps actual wall-clock timing for
    unoverridden tools; setting a float switches all unoverridden tools to modeled timing."""

    max_actual_gap_seconds: float | None = Field(None, ge=0, allow_inf_nan=False)
    """Optional upper bound on actual wall-clock inter-call gaps (seconds) to cap infra/sandbox spikes."""

    costs: dict[str, float] = Field(default_factory=dict)
    """Per-tool-kind cost overrides (multiplied by ``ToolEvent.count``). Overrides harness costs."""

    latencies: dict[str, float] = Field(default_factory=dict)
    """Per-tool-kind modeled latency overrides in seconds. Overrides harness latencies and actual
    wall-clock gaps."""

    @field_validator("costs", "latencies")
    @classmethod
    def validate_non_negative_maps(cls, value: dict[str, float]) -> dict[str, float]:
        return _validate_non_negative_map(value)


class DynamicLengthPenaltyConfig(BaseConfig):
    """Adaptive version-gated 2D budget controller for ``LengthPenaltyConfig``.

    Maintains a factored dimensionless penalty vector at the target budgets:

    ``(w_cost, w_time) = (alpha * m, (1 - alpha) * m)``,
    ``lambda_cost = w_cost / target_cost``, ``lambda_time = w_time / target_time``

    where ``m`` is the total pressure along the cost/time ray and ``alpha = sigmoid(theta)``
    (``rho = w_cost / w_time = exp(theta)``) shifts pressure toward whichever axis is further
    above target while relaxing slack axes. For 1D control (only ``target_cost`` or only
    ``target_time`` set), ``alpha`` is fixed at ``1.0`` or ``0.0`` and the untargeted axis keeps
    its static ``lambda_*``.

    Updates are **version-gated** so extreme async pipelines (e.g. ``max_async_level = 128+``)
    never wind up ``lambda`` on stale in-flight rollouts: after every update, the controller waits
    until ``settle_steps`` batches containing traces scored under the new revision ship to the
    trainer, opens ``gate_version = shipped_step``, and accumulates at least ``min_samples`` fresh
    rollouts generated by policy versions ``>= gate_version`` before taking the next step.
    """

    target_cost: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Target mean rollout cost ``C*`` (same units as ``budget.cost``). None leaves ``lambda_cost`` static."""

    target_time: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Target mean critical-path time ``T*`` (seconds). None leaves ``lambda_time`` static."""

    step_size: float = Field(0.25, gt=0, le=2.0, allow_inf_nan=False)
    """Log-space step size ``eta_m`` for total penalty magnitude ``m`` per version-gated update."""

    rho_step_size: float = Field(0.25, ge=0, le=2.0, allow_inf_nan=False)
    """Logit-space step size ``eta_rho`` for the 2D cost/time ray angle ``theta = log(w_cost / w_time)``.
    Set to ``0.0`` to lock the ray slope at its initial ratio."""

    init_cost_share: float = Field(0.5, gt=0, lt=1, allow_inf_nan=False)
    """Initial 2D cost share ``alpha_0 in (0, 1)`` when both targets are set and initial static
    ``lambda_cost`` / ``lambda_time`` do not specify a positive ratio."""

    min_cost_share: float = Field(0.05, gt=0, lt=0.5, allow_inf_nan=False)
    """Minimum share kept on each active axis in 2D mode (``alpha in [min_cost_share, 1 - min_cost_share]``),
    preventing a slack axis from permanently collapsing to zero."""

    init_weight: float | None = Field(None, ge=0, allow_inf_nan=False)
    """Initial total normalized penalty at target (``m_0 = lambda_cost * C* + lambda_time * T*``).
    None derives ``m_0`` from static ``lambda_cost`` / ``lambda_time`` when positive, else falls
    back to ``min(max_weight, max(min_weight, 0.05))``."""

    min_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Lower bound on total normalized penalty ``m`` at target (reward units)."""

    max_weight: float = Field(0.5, gt=0, allow_inf_nan=False)
    """Upper bound on total normalized penalty ``m`` at target (reward units)."""

    deadband: float = Field(0.05, ge=0, lt=1.0, allow_inf_nan=False)
    """Symmetric log-error deadband around target where magnitude ``m`` stays fixed (e.g. ``0.05`` ≈ ±5%)."""

    max_log_error: float = Field(1.0, gt=0, le=5.0, allow_inf_nan=False)
    """Per-update clip on log-space error ``log(mean / target)`` to bound single-step multiplicative jumps."""

    min_samples: int = Field(64, ge=1)
    """Minimum fresh post-gate rollouts required before executing one controller update."""

    settle_steps: int = Field(1, ge=1)
    """Number of shipped training batches scored under the current controller revision before
    opening ``gate_version`` at the ``settle_steps``-th shipped step."""

    @model_validator(mode="after")
    def validate_dynamic_budget(self):
        if self.target_cost is None and self.target_time is None:
            raise ValueError("dynamic length penalty requires at least one of target_cost or target_time")
        if self.min_weight > self.max_weight:
            raise ValueError(f"min_weight ({self.min_weight}) must be <= max_weight ({self.max_weight})")
        if self.init_weight is not None and not (self.min_weight <= self.init_weight <= self.max_weight):
            raise ValueError(
                f"init_weight ({self.init_weight}) must lie within [min_weight={self.min_weight}, max_weight={self.max_weight}]"
            )
        if self.deadband >= self.max_log_error:
            raise ValueError(f"deadband ({self.deadband}) must be < max_log_error ({self.max_log_error})")
        return self


class LengthPenaltyConfig(BaseConfig):
    """Linear production-aligned penalty subtracted from each rollout's reward before the GRPO
    baseline: ``r - (lambda_cost * cost + lambda_time * time)`` (optionally capped at
    ``max_penalty``).

    - ``cost`` is the additive total across every model call (main agent, subagents, compaction)
      plus every tool call.
    - ``time`` is the critical-path duration over the rollout's causal execution DAG, combining
      modeled model-call latency with actual or modeled tool latency so parallel tools and async
      subagents off the critical path do not double-count latency.

    Neither term is normalized by the group mean/max or scaled by pass rate, avoiding late-stage
    cost collapse. Solved-none groups and rollouts whose stop condition is in
    ``skip_stop_conditions`` are not charged.
    """

    lambda_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Reward subtracted per unit total cost (e.g. per $1). 0 disables the cost term."""

    lambda_time: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Reward subtracted per second of critical-path time. 0 disables the time term."""

    max_penalty: float | None = Field(None, ge=0, allow_inf_nan=False)
    """Optional upper clip on ``lambda_cost * cost + lambda_time * time``. None = unclipped linear."""

    skip_stop_conditions: list[str] = Field(default_factory=lambda: ["max_turn_tokens"])
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from the penalty."""

    model: ModelPricingConfig = Field(default_factory=ModelPricingConfig)
    """Default API-style pricing and throughput model for LLM calls."""

    model_overrides: dict[str, ModelPricingConfig] = Field(default_factory=dict)
    """Optional per-model pricing/throughput overrides keyed by ``ModelCall.model`` (e.g. for
    cheaper or faster subagent models)."""

    tools: ToolPricingConfig = Field(default_factory=ToolPricingConfig)
    """Per-tool cost and modeled latency overrides."""

    dynamic: DynamicLengthPenaltyConfig | None = None
    """Optional adaptive version-gated 2D controller that tunes ``lambda_cost`` / ``lambda_time``
    to hold mean rollout cost and/or critical-path time at target budgets."""
