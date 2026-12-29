"""Turn-level behavioral cost functions for GRPO-family algorithms."""

from typing import Any, Literal

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class TurnCostDetectorConfig(BaseConfig):
    """User-supplied turn-level behavioral cost detector.

    The callable is imported at startup and invoked once per trainable trace in the env worker as
    ``detector_fn(trace, **kwargs) -> dict[int, float]`` mapping ``Trace.nodes`` indices to
    nonnegative turn costs. Shared nodes across forked branches train only once, matching
    ``TraceHead.token_layout``."""

    import_path: str
    """Import path to the detector callable (e.g. ``my_module.detect_bad_turns``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the detector."""


class BehavioralCostConfig(BaseConfig):
    """Behavioral cost function comparing terminal (rollout-uniform) vs turn-localized credit.

    In ``terminal`` mode, each trace's total behavioral cost (summed across trainable turns and
    capped at ``max_cost``) is subtracted from its reward before the GRPO group baseline so every
    token in the rollout shares the shift.

    In ``localized`` mode, the GRPO baseline and base advantage come from task reward (and any
    ``length_penalty``) alone: clean turns keep the uncorrupted base advantage, while each
    violating turn's trainable tokens subtract that turn's cost via ``TraceHead.branch_advantages``.

    In ``localized_mass_matched`` mode, clean turns still keep the base advantage, while violating
    turns scale their per-token cost by ``min(max_mass_scale, (C * L) / raw_violation_mass)`` so
    the total negative token-weighted advantage mass matches ``terminal`` mode without destabilizing
    very short turns."""

    mode: Literal["terminal", "localized", "localized_mass_matched"] = "localized"
    """How turn behavioral costs map onto token advantages."""

    apply_to: Literal["all", "passed"] = "all"
    """Which rollouts in a charged group pay behavioral costs. ``all`` charges every non-exempt
    trace; ``passed`` charges only passing rollouts so failed rollouts keep pure task credit."""

    max_cost: float | None = Field(0.5, gt=0, allow_inf_nan=False)
    """Cap on a trace's total behavioral cost. When the sum of turn costs exceeds ``max_cost``,
    every turn cost is scaled proportionally so relative turn severity is preserved. ``None``
    leaves total cost uncapped."""

    max_mass_scale: float = Field(8.0, ge=1.0, allow_inf_nan=False)
    """Upper bound on the per-token scale factor in ``localized_mass_matched`` mode."""

    empty_turn_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per trainable assistant turn that emits neither tool calls nor non-whitespace content."""

    malformed_tool_call_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per trainable assistant turn with malformed function-call JSON/empty tool name or
    leaked raw tool-call delimiter markup when no structured tool call parsed."""

    repeated_tool_call_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per trainable assistant turn that repeats the exact same tool call(s) and normalized
    arguments as the immediately preceding trainable assistant turn on the same branch."""

    intercept_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per trainable assistant turn referenced by a trace ``request_rewrites`` or
    ``response_rewrites`` ``InterceptRecord`` (optionally filtered by ``intercept_handlers``)."""

    intercept_handlers: list[str] | None = None
    """Optional allowlist of ``InterceptRecord.handler`` names charged by ``intercept_cost``.
    ``None`` matches all handlers."""

    long_turn_tokens: int | None = Field(None, gt=0)
    """Completion-token threshold for ``long_turn_cost``: trainable turns with at least this many
    trainable tokens incur ``long_turn_cost``."""

    long_turn_cost: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Cost per trainable assistant turn with at least ``long_turn_tokens`` trainable tokens."""

    skip_stop_conditions: list[str] = Field(default_factory=list)
    """Stop conditions (``Trace.stop_condition``) that exempt a rollout from behavioral costs."""

    detector: TurnCostDetectorConfig | None = None
    """Optional user-supplied per-node behavioral cost detector."""

    @model_validator(mode="after")
    def validate_long_turn(self):
        if self.long_turn_cost > 0.0 and self.long_turn_tokens is None:
            raise ValueError("behavioral_cost.long_turn_tokens must be set when long_turn_cost > 0")
        return self
