from pydantic import Field

from prime_rl.configs.base import BaseConfig


class OrchestratorSecurityConfig(BaseConfig):
    """Opt-in containment guardrails and security telemetry alerts for the orchestrator."""

    require_restricted_network: bool = False
    """Reject training sources whose agent runtime is unrestricted (``allow = ["*"]`` with
    no blocklist) or does not enforce network policies (e.g. ``SubprocessConfig``)."""

    require_offline: bool = False
    """Reject training sources whose agent runtime does not enforce framework-only egress
    (``allow = []``). Implies ``require_restricted_network``."""

    warn_on_security_events: bool = True
    """Log a warning per step when rollouts report containment security events (egress blocks,
    capability mediations, or interception rate-limit trips)."""

    max_security_events_per_step: int | None = Field(None, ge=1)
    """Optional circuit breaker: halt the run before shipping a training batch if a step's
    rollouts report more than this many containment security events. None disables it."""
