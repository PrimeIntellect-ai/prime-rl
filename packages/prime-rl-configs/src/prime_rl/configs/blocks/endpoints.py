from typing import Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class EngineEndpoints(BaseConfig):
    """The API servers of one engine component. Each node of the component runs ``servers_per_node`` servers; a
    process finds the nodes' hosts in ``PRL_HOSTS``."""

    component: str
    """Key of the engine in ``components()`` (e.g. ``engine``, ``engine-prefill``)."""

    role: Literal["prefill", "decode"] | None = None
    """Role of the engine in a disaggregated deployment. None for an engine that serves whole requests."""

    port: int = Field(ge=1, le=65535)
    """Port of the first API server on a node. Server ``k`` listens on ``port + k``."""

    servers_per_node: int = Field(1, ge=1)
    """API servers on each node."""

    def urls(self, hosts: list[str]) -> list[str]:
        """The URL of every API server, node by node, on the nodes ``hosts``."""
        return [f"http://{host}:{self.port + k}" for host in hosts for k in range(self.servers_per_node)]


class InferenceEndpoints(BaseConfig):
    """Where a client finds the run's inference: the router, and the engines behind it for admin requests."""

    router_port: int = Field(ge=1, le=65535)
    """Port of the router, which runs on the first node of the ``router`` component."""

    engines: list[EngineEndpoints]
    """The engines behind the router."""
