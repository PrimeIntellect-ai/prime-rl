from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.endpoints import EngineEndpoints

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
    """Routing policy. ``sticky_least_loaded`` is session-affine least-loaded routing; alternatives include ``consistent_hash`` and ``round_robin``."""

    pd_turn_retries: int = Field(2, ge=0)
    """Disaggregated P/D only: how often the router reruns a turn whose prefill or decode request failed with a connection error (``--pd-turn-retries``). A retry runs a fresh prefill and then decode, without the previous turn's decode KV. 0 returns the first error to the client."""


class LlmdRouterConfig(BaseConfig):
    """llm-d router backend (EPP + Envoy)."""

    type: Literal["llm-d"] = "llm-d"

    scorers: dict[str, float] = {
        "prefix-cache-scorer": 3.0,
        "active-request-scorer": 2.0,
    }
    """EPP scorer name → weight, applied to every routing profile (before the per-profile P/D overrides). Unknown scorer names are rejected."""

    prefill_scorer_overrides: dict[str, float] = {
        "queue-scorer": 2.0,
        "kv-cache-utilization-scorer": 2.0,
    }
    """P/D only: scorer → weight merged onto ``scorers`` for the prefill profile (a per-profile weight overrides the base)."""

    decode_scorer_overrides: dict[str, float] = {}
    """P/D only: scorer → weight merged onto ``scorers`` for the decode profile (a per-profile weight overrides the base)."""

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


RouterBackendConfig: TypeAlias = Annotated[VllmRouterConfig | LlmdRouterConfig, Field(discriminator="type")]


EPP_METRICS_PORT = 9090
"""Port of the llm-d EPP's Prometheus metrics when ``prometheus_port`` is unset."""


class RouterConfig(ComponentConfig):
    """Config of the router process: a vllm-router, or an llm-d EPP and Envoy, fronting the engines."""

    role = "router"
    command = ["router"]
    kind = "service"

    router: RouterBackendConfig = VllmRouterConfig()
    """Router backend and its settings."""

    host: str = "0.0.0.0"
    """Host the router binds."""

    port: int = Field(8000, ge=1, le=65535)
    """Client-facing port."""

    engines: list[EngineEndpoints] = []
    """The engines behind the router. The router finds their hosts in ``PRL_HOSTS`` when it starts, unless the
    URLs below are set."""

    worker_urls: list[str] = []
    """Engine URLs of a colocated deployment. Empty takes them from ``engines``."""

    prefill_urls: list[str] = []
    """Prefill engine URLs of a disaggregated deployment. Empty takes them from ``engines``."""

    decode_urls: list[str] = []
    """Decode engine URLs of a disaggregated deployment. Empty takes them from ``engines``."""

    intra_node_data_parallel_size: int = Field(1, ge=1)
    """Data-parallel ranks behind each URL. Only vllm-router addresses the ranks; llm-d sends to the URL."""

    pd_bidirectional_image_token_id: int | None = Field(None, ge=0, le=2**32 - 1)
    """Image pad token for bidirectional P/D. None keeps image turns on ordinary prefill."""

    pd_bidirectional_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode KV blocks for its next prefill. None disables
    bidirectional KV transfer."""

    decode_port: int | None = Field(None, ge=1, le=65535)
    """llm-d P/D only: first port of the decode engines on a node. The pd-sidecar of the engine on
    ``decode_port + k`` listens on ``router.decode_sidecar_port + k``, and llm-d routes decode requests to it."""

    prometheus_port: int | None = Field(None, ge=1, le=65535)
    """Port of the router's Prometheus metrics endpoint (None = the backend's default)."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        ports = [LaunchPort(name="http", port=self.port)]
        metrics = self.prometheus_port
        if metrics is None and self.router.type == "llm-d":
            metrics = EPP_METRICS_PORT
        if metrics is not None:
            ports.append(LaunchPort(name="metrics", port=metrics, metrics=True))
        return ports
