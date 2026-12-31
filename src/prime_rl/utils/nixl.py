"""NIXL on machines without a network interface."""

from functools import wraps
from pathlib import Path

SYSFS_NET = Path("/sys/class/net")


def allow_transfers_without_network() -> None:
    """Let NIXL's UCX backend start where UCX finds no network interface, such as in gVisor containers.

    NIXL asks UCX to detect peer failures, which UCX's shared memory and CUDA IPC transports cannot, so without a network
    transport the backend fails to start. Without a network all peers share the machine, and the run stops all of them
    when one fails.
    """
    if SYSFS_NET.exists():
        return
    # The wheel of the ``gpu`` extra. ``nixl._api``, which only ``disagg`` installs, is an alias of this module.
    from nixl_cu13._api import nixl_agent

    create_backend = nixl_agent.create_backend
    if getattr(create_backend, "_prime_rl_without_network", False):
        return

    @wraps(create_backend)
    def create_backend_without_network(self, backend, initParams=None):
        params = dict(initParams or {})
        if backend == "UCX":
            params.setdefault("ucx_error_handling_mode", "none")
        return create_backend(self, backend, params)

    create_backend_without_network._prime_rl_without_network = True
    nixl_agent.create_backend = create_backend_without_network
