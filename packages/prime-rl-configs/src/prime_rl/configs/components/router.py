from pydantic import Field

from prime_rl.configs.base import BaseConfig, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.endpoints import EngineEndpoints


class RouterSettings(BaseConfig):
    """Settings of the prl-router, the one endpoint the orchestrator talks to. It routes requests with sticky
    least-loaded placement, runs disaggregated prefill/decode turns, and fans admin requests out to the engines."""

    session_ttl_s: int = Field(7200, ge=1)
    """Seconds without a request in flight after which a session is unpinned from its engine."""

    pd_turn_retries: int = Field(2, ge=0)
    """Disaggregated P/D only: how often the router reruns a turn whose prefill or decode request failed with a
    connection error. 0 returns the first error to the client."""

    threads: int = Field(0, ge=0)
    """Worker threads of the router. 0 uses one per core. Idle workers take over tasks from busy ones."""


class RouterConfig(ComponentConfig):
    """Config of the router process: a prl-router fronting the engines."""

    role = "router"
    command = ["router"]
    kind = "service"

    router: RouterSettings = RouterSettings()
    """Router settings."""

    host: str = "0.0.0.0"
    """Host the router binds."""

    port: int = Field(8000, ge=1, le=65535)
    """Client-facing port."""

    prometheus_port: int | None = Field(None, ge=1, le=65535)
    """Port of the router's Prometheus endpoint (``GET /metrics``). None disables it."""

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
    """Data-parallel ranks behind each URL, addressed with the ``X-data-parallel-rank`` header."""

    pd_bidirectional_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode KV handle for its next prefill
    (``deployment.bidirectional_kv_transfer``). None disables bidirectional KV transfer."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        ports = [LaunchPort(name="http", port=self.port)]
        if self.prometheus_port is not None:
            ports.append(LaunchPort(name="metrics", port=self.prometheus_port, metrics=True))
        return ports
