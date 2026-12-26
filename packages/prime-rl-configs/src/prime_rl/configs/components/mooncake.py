import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import ComponentConfig, LaunchPort, Placement
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig, MooncakeKVCacheOffloadConfig

MOONCAKE_RPC_PORT = 50051
"""Port of the Mooncake master's RPC service."""

MOONCAKE_METADATA_PORT = 8080
"""Port of the master's HTTP metadata server."""

MOONCAKE_METRICS_PORT = 9003
"""Port of the master's Prometheus metrics: the default of ``mooncake_master``."""


class MooncakeMasterConfig(ComponentConfig):
    """Config of the run-scoped Mooncake master + HTTP metadata server."""

    role = "mooncake"
    command = ["mooncake"]
    kind = "service"

    lease_ttl_s: float = Field(30.0, gt=0)
    """Default KV object lease TTL in seconds (``-default_kv_lease_ttl``)."""

    disk_path: Path | None = None
    """Optional shared disk-offload root (``-enable_offload=true -root_fs_dir``)."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return [
            LaunchPort(name="rpc", port=MOONCAKE_RPC_PORT),
            LaunchPort(name="metadata", port=MOONCAKE_METADATA_PORT),
            LaunchPort(name="metrics", port=MOONCAKE_METRICS_PORT, metrics=True),
        ]


EXTERNAL_STORE_VARS = ("MOONCAKE_MASTER_HOST", "MOONCAKE_CONFIG_PATH")
"""Variables that point the engines at a Mooncake store that runs outside the run."""


def external_mooncake_store() -> bool:
    """Whether the launcher's environment points the engines at a Mooncake store outside the run."""
    return any(os.environ.get(name, "").strip() for name in EXTERNAL_STORE_VARS)


def mooncake_master_config(offloads: Mapping[str, KVCacheOffloadConfig | None]) -> MooncakeMasterConfig | None:
    """Build the Mooncake master config from resolved per-role offload configs. None if no role offloads to
    Mooncake, or if the engines use an external store, which the run must not start a master next to."""
    mooncake = [offload for offload in offloads.values() if isinstance(offload, MooncakeKVCacheOffloadConfig)]
    if not mooncake or external_mooncake_store():
        return None
    disk_paths = {offload.disk.path for offload in mooncake if offload.disk is not None}
    if len(disk_paths) > 1:
        raise ValueError("Mooncake roles share one store master, so their disk tiers must use the same path.")
    return MooncakeMasterConfig(
        lease_ttl_s=max(offload.lease_ttl_s for offload in mooncake),
        disk_path=next(iter(disk_paths), None),
    )
