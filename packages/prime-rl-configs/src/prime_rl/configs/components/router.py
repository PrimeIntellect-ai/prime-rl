from pydantic import Field

from prime_rl.configs.base import AdminTokenUse, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.endpoints import EngineEndpoints


class RouterConfig(ComponentConfig):
    """Config of the router process: the prl-router, the one endpoint the orchestrator talks to. It routes requests
    with sticky least-loaded placement, runs disaggregated prefill/decode turns, and fans admin requests out to the
    engines. The launcher derives every field from the inference config."""

    role = "router"
    command = ["router"]
    kind = "service"

    host: str = "0.0.0.0"
    """Host the router binds."""

    port: int = Field(8000, ge=1, le=65535)
    """Client-facing port."""

    prometheus_port: int | None = Field(None, ge=1, le=65535)
    """Port of the router's Prometheus endpoint (``GET /metrics``). None disables it."""

    engines: list[EngineEndpoints] = Field(min_length=1)
    """The engines behind the router. The router finds their hosts in ``PRL_HOSTS`` when it starts."""

    intra_node_data_parallel_size: int = Field(1, ge=1)
    """Data-parallel ranks behind each URL, addressed with the ``X-data-parallel-rank`` header."""

    pd_bidirectional_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode KV handle for its next prefill
    (``deployment.bidirectional_kv_transfer``). None disables bidirectional KV transfer."""

    elastic: bool = False
    """Discover engine addresses through DNS and gate routing on the installed MX version."""

    def admin_token_use(self) -> AdminTokenUse:
        if self.elastic:
            return AdminTokenUse(sends="PRIME_RL_ADMIN_TOKEN")
        return super().admin_token_use()

    def ports(self, placement: Placement) -> list[LaunchPort]:
        ports = [LaunchPort(name="http", port=self.port)]
        if self.prometheus_port is not None:
            ports.append(LaunchPort(name="metrics", port=self.prometheus_port, metrics=True))
        return ports
