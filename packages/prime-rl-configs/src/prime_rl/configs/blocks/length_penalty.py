"""Linear cost and critical-path time length penalty for GRPO-family algorithms."""

from pydantic import Field, field_validator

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

    input_cost_per_million: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Cost per 1M uncached (new) input tokens (e.g. USD / 1M tokens). Defaults to 1.0 so that
    setting only ``lambda_cost`` emulates the legacy 1:1 ``(new_input + output)`` token cost
    (in millions of tokens)."""

    cached_input_cost_per_million: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per 1M cached input tokens (repeated prefix tokens on subsequent turns). Defaults to
    0.0 to match legacy token-cost behavior; set > 0 for API-style cached-prefix billing."""

    output_cost_per_million: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Cost per 1M output (completion) tokens. Defaults to 1.0 so that setting only
    ``lambda_cost`` emulates the legacy 1:1 ``(new_input + output)`` token cost."""

    overhead_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Fixed cost per model call (additive across all turns, including subagents). Captures
    per-request inference overhead (scheduling, KV-cache slot residency, round-trip cost) that
    token-only pricing misses and rewards batching parallel tool calls even when ``lambda_time``
    is disabled."""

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
    """Reward subtracted per unit total cost (e.g. per 1M weighted tokens with default pricing, or
    per $1 with API $/1M token pricing). 0 disables the cost term."""

    lambda_time: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Reward subtracted per second of critical-path time. 0 disables the time term."""

    max_penalty: float | None = Field(1.0, ge=0, allow_inf_nan=False)
    """Optional upper clip on ``lambda_cost * cost + lambda_time * time``. Defaults to 1.0 to match
    legacy ``cost`` clamping; set to None for an unclipped linear penalty."""

    skip_stop_conditions: list[str] = Field(default_factory=lambda: ["max_turn_tokens"])
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from the penalty."""

    model: ModelPricingConfig = Field(default_factory=ModelPricingConfig)
    """Default API-style pricing and throughput model for LLM calls."""

    model_overrides: dict[str, ModelPricingConfig] = Field(default_factory=dict)
    """Optional per-model pricing/throughput overrides keyed by ``ModelCall.model`` (e.g. for
    cheaper or faster subagent models)."""

    tools: ToolPricingConfig = Field(default_factory=ToolPricingConfig)
    """Per-tool cost and modeled latency overrides."""
