"""Where the processes of a run are: the one input a launcher gives every process besides its config.

A launcher sets these environment variables for each process it starts:

- ``PRL_HOSTS``: a JSON object from each component key of ``components()`` to the hosts of its nodes, one host
  per node and replica-major (``hosts[replica * nodes + node]``), as ``placement()`` sizes them.
- ``PRL_COMPONENT``: the key of the process's own component.
- ``PRL_NODE_RANK``: the index of the process's node in ``PRL_HOSTS[PRL_COMPONENT]``, or ``PRL_HOST``, its entry
  there, from a launcher that knows a node by its host.

Each process derives every peer address from these: the trainer's rendezvous, the orchestrator's rollout socket,
the router's engine URLs, an engine's data parallel rank and head. A process started without them runs every
component on ``localhost``.

A launcher may also set ``PRL_OWN_IP``, the address that the other nodes reach the process at (a Kubernetes pod's
``status.podIP``). Without it, the process finds the address itself.
"""

import json
import os
import socket
from dataclasses import dataclass, replace

HOSTS_VAR = "PRL_HOSTS"
COMPONENT_VAR = "PRL_COMPONENT"
HOST_VAR = "PRL_HOST"
NODE_RANK_VAR = "PRL_NODE_RANK"
OWN_IP_VAR = "PRL_OWN_IP"
LOCALHOST = "localhost"


@dataclass(frozen=True)
class Wiring:
    hosts: dict[str, list[str]] | None = None
    """Hosts of each component, or None for a process started on its own."""

    component: str | None = None
    node_rank: int = 0

    @classmethod
    def from_env(cls) -> "Wiring":
        raw = os.environ.get(HOSTS_VAR)
        hosts = json.loads(raw) if raw else None
        if hosts is not None and not all(
            isinstance(nodes, list) and nodes and all(isinstance(host, str) for host in nodes)
            for nodes in hosts.values()
        ):
            raise ValueError(f"{HOSTS_VAR} must map each component to a non-empty list of hosts, got {raw}")
        component = os.environ.get(COMPONENT_VAR) or None
        wiring = cls(hosts, component, int(os.environ.get(NODE_RANK_VAR, "0")))
        if hosts is not None and component is not None:
            nodes = wiring.nodes(component)
            if host := os.environ.get(HOST_VAR):
                if host not in nodes:
                    raise ValueError(f"{HOST_VAR}={host} is not a node of {component} ({nodes})")
                return replace(wiring, node_rank=nodes.index(host))
            if not 0 <= wiring.node_rank < len(nodes):
                raise ValueError(f"{NODE_RANK_VAR}={wiring.node_rank} is not a node of {component} ({nodes})")
        return wiring

    @classmethod
    def local(cls, placement: dict) -> "Wiring":
        """Every component of ``placement`` on this machine, as a local launcher starts them."""
        return cls({key: [LOCALHOST] * (where.replicas * where.nodes) for key, where in placement.items()})

    def env(self, component: str, node_rank: int = 0) -> dict[str, str]:
        """The environment variables that start a process of ``component`` on its node ``node_rank``."""
        assert self.hosts is not None
        return {
            HOSTS_VAR: json.dumps(self.hosts),
            COMPONENT_VAR: component,
            NODE_RANK_VAR: str(node_rank),
        }

    def nodes(self, component: str) -> list[str]:
        """The hosts of ``component``, one per node."""
        if self.hosts is None:
            return [LOCALHOST]
        if component not in self.hosts:
            raise KeyError(f"{HOSTS_VAR} has no host for {component}: it lists {sorted(self.hosts)}")
        return self.hosts[component]

    def host(self, component: str, node: int = 0) -> str:
        """The host of ``component``'s node ``node``."""
        return self.nodes(component)[node]

    @property
    def own_host(self) -> str:
        """The host this process runs on."""
        if self.component is None:
            return LOCALHOST
        return self.host(self.component, self.node_rank)

    @property
    def is_local(self) -> bool:
        """Whether every component runs on this machine."""
        return self.hosts is None or all(host == LOCALHOST for nodes in self.hosts.values() for host in nodes)

    @property
    def bind_host(self) -> str:
        """The address a server of this process binds: loopback when every component runs on this machine,
        every interface otherwise."""
        return LOCALHOST if self.is_local else "0.0.0.0"

    @property
    def own_ip(self) -> str:
        """The IPv4 address that the other nodes reach this process at."""
        if self.is_local:
            return "127.0.0.1"
        return os.environ.get(OWN_IP_VAR) or local_ip()


def interface_of(ip: str) -> str | None:
    """The network interface that holds the IPv4 address ``ip``, if one does."""
    import psutil

    for name, addresses in psutil.net_if_addrs().items():
        if any(address.family == socket.AF_INET and address.address == ip for address in addresses):
            return name
    return None


def local_ip() -> str:
    """The IPv4 address of the interface that routes off this machine. A UDP connect sends no packet; it only picks
    the route. Unlike resolving the host name, it never yields a loopback alias such as 127.0.1.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"
