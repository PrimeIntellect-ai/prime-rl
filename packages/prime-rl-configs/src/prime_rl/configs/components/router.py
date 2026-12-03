from typing import Annotated, Literal, TypeAlias

from pydantic import ConfigDict, Field, model_validator

from prime_rl.configs.components.base import ComponentConfig
from prime_rl.configs.components.engine import (
    InferenceDeploymentConfig,
    ServerConfig,
    SingleNodeInferenceDeploymentConfig,
    VllmConfig,
)
from prime_rl.utils.config import BaseConfig

# Known llm-d EPP scorer plugins (used to guard the ``scorers`` map against typos).
KNOWN_SCORERS = frozenset(
    {
        "prefix-cache-scorer",
        "precise-prefix-cache-scorer",
        "queue-scorer",
        "kv-cache-utilization-scorer",
        "active-request-scorer",
        "load-aware-scorer",
        "running-requests-size-scorer",
        "token-load-scorer",
        "latency-scorer",
        "session-affinity-scorer",
        "lora-affinity-scorer",
    }
)


class VllmRouterConfig(BaseConfig):
    """PrimeIntellect vllm-router."""

    type: Literal["vllm-router"] = "vllm-router"

    request_timeout_secs: int = Field(14400, ge=1)
    """Maximum lifetime of a routed request, including streamed completions."""

    policy: str = "sticky_least_loaded"
    """Routing policy. Defaults to session-affine least-loaded routing; alternatives include ``consistent_hash`` and ``round_robin``."""

    pd_turn_retries: int = Field(2, ge=0)
    """Disaggregated P/D only: how often the router reruns a turn whose prefill or decode request failed with a connection error (``--pd-turn-retries``). A retry runs a fresh prefill and then decode, without the previous turn's decode KV. 0 returns the first error to the client."""


class LlmdRouterConfig(BaseConfig):
    """llm-d router backend (EPP + Envoy)."""

    type: Literal["llm-d"] = "llm-d"

    scorers: dict[str, float] = {
        "prefix-cache-scorer": 3.0,
        "active-request-scorer": 2.0,
    }
    """EPP scorer name → weight, applied to every routing profile (before the per-profile P/D overrides). Defaults to prefix-cache affinity plus in-flight (active-request) load balancing. Unknown scorer names are rejected."""

    prefill_scorer_overrides: dict[str, float] = {
        "queue-scorer": 2.0,
        "kv-cache-utilization-scorer": 2.0,
    }
    """P/D only: scorer → weight merged onto ``scorers`` for the prefill profile (a per-profile weight overrides the base)."""

    decode_scorer_overrides: dict[str, float] = {}
    """P/D only: scorer → weight merged onto ``scorers`` for the decode profile (a per-profile weight overrides the base); empty by default."""

    non_cached_tokens: int = 16
    """P/D only: requests with fewer than this many non-cached prompt tokens skip remote prefill and run decode-only."""

    decode_sidecar_port: int = 8300
    """P/D only: port the decode-side llm-d sidecar listens on."""

    @property
    def prefill_scorers(self) -> dict[str, float]:
        """Effective prefill-profile scorers: ``scorers`` merged with ``prefill_scorer_overrides``."""
        return {**self.scorers, **self.prefill_scorer_overrides}

    @property
    def decode_scorers(self) -> dict[str, float]:
        """Effective decode-profile scorers: ``scorers`` merged with ``decode_scorer_overrides``."""
        return {**self.scorers, **self.decode_scorer_overrides}

    @model_validator(mode="after")
    def validate_scorers(self):
        unknown = (
            set(self.scorers) | set(self.prefill_scorer_overrides) | set(self.decode_scorer_overrides)
        ) - KNOWN_SCORERS
        if unknown:
            raise ValueError(f"Unknown llm-d scorer(s): {sorted(unknown)}. Known scorers: {sorted(KNOWN_SCORERS)}.")
        return self


# Discriminated on ``type`` so the launch path can pick the router backend.
RouterBackendConfig: TypeAlias = Annotated[VllmRouterConfig | LlmdRouterConfig, Field(discriminator="type")]


class RouterConfig(ComponentConfig):
    model_config = ConfigDict(extra="ignore")

    server: ServerConfig = ServerConfig()
    router: RouterBackendConfig | None = Field(default_factory=VllmRouterConfig)
    vllm: VllmConfig = Field(default_factory=VllmConfig)
    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()
    worker_urls: list[str] = Field(default_factory=list)
    prefill_urls: list[str] = Field(default_factory=list)
    decode_urls: list[str] = Field(default_factory=list)
    intra_node_data_parallel_size: int | None = Field(default=None, ge=1)
    prometheus_port: int | None = Field(default=None, ge=1, le=65535)
