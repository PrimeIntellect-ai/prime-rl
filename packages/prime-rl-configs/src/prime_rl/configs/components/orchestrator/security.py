from collections.abc import Sequence

from pydantic import Field
from verifiers.v1.configs.agent import agent_config_fields
from verifiers.v1.configs.runtime import NetworkPolicyConfig

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.components.orchestrator.sources import TrainSourceConfig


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

    def validate_sources(self, sources: Sequence[TrainSourceConfig]) -> None:
        """Enforce opt-in run-level network policy guardrails across training sources."""
        if not (self.require_restricted_network or self.require_offline):
            return
        for env_cfg in sources:
            for agent_name, agent in agent_config_fields(env_cfg.env).items():
                runtime = agent.runtime
                if not isinstance(runtime, NetworkPolicyConfig):
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' uses runtime "
                        f"'{runtime.type}' which does not enforce network policies "
                        "(orchestrator.security requires a restricted network runtime)."
                    )
                if self.require_offline and runtime.allow != []:
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' allows external "
                        f"egress (allow={runtime.allow!r}), violating orchestrator.security.require_offline."
                    )
                if not runtime.network_restricted:
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' has unrestricted "
                        "egress (allow=['*']), violating orchestrator.security.require_restricted_network."
                    )
