from pydantic import Field

from prime_rl.configs.base import BaseConfig, ComponentConfig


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

    router: RouterSettings = RouterSettings()
    """Router settings."""

    host: str = "0.0.0.0"
    """Host the router binds."""

    port: int = Field(8000, ge=1, le=65535)
    """Client-facing port."""

    prometheus_port: int | None = Field(29000, ge=1, le=65535)
    """Port of the router's Prometheus endpoint (``GET /metrics``). None disables it."""

    worker_urls: list[str] = []
    """Engine URLs of a colocated deployment. A multi-node launcher passes them at start (``--worker-urls``)."""

    prefill_urls: list[str] = []
    """Prefill engine URLs of a disaggregated deployment. The launcher passes them at start (``--prefill-urls``)."""

    decode_urls: list[str] = []
    """Decode engine URLs of a disaggregated deployment. The launcher passes them at start (``--decode-urls``)."""

    intra_node_data_parallel_size: int = Field(1, ge=1)
    """Data-parallel ranks behind each URL, addressed with the ``X-data-parallel-rank`` header."""

    pd_bidirectional_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode KV handle for its next prefill
    (``deployment.bidirectional_kv_transfer``). None disables bidirectional KV transfer."""
