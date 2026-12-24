from typing import Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig

WILDCARD_HOSTS = ("", "0.0.0.0", "::")


def reachable_host(host: str, bound: str | None) -> str:
    """The address to dial a server on ``host`` at. A run on one machine (``host`` is ``localhost``) dials the
    address the server binds when its config names one: a server bound to one interface does not answer on
    loopback."""
    if host == "localhost" and bound is not None and bound not in WILDCARD_HOSTS:
        return bound
    return host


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

    host: str | None = None
    """The address the API servers bind (``server.host``), if the config names one."""

    def urls(self, hosts: list[str]) -> list[str]:
        """The URL of every API server, node by node, on the nodes ``hosts``."""
        urls = []
        for node in hosts:
            host = reachable_host(node, self.host)
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            urls += [f"http://{host}:{self.port + k}" for k in range(self.servers_per_node)]
        return urls


class InferenceEndpoints(BaseConfig):
    """Where a client finds the run's inference: the router, and the engines behind it for admin requests."""

    router_port: int = Field(ge=1, le=65535)
    """Port of the router, which runs on the first node of the ``router`` component."""

    router_host: str | None = None
    """The address the router binds, if the config names one."""

    engines: list[EngineEndpoints]
    """The engines behind the router."""
