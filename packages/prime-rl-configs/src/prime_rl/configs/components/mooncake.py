from collections.abc import Mapping
from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import ComponentConfig
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig, MooncakeKVCacheOffloadConfig


class MooncakeMasterConfig(ComponentConfig):
    """Config of the run-scoped Mooncake master + HTTP metadata server."""

    role = "mooncake"
    command = ["mooncake"]
    kind = "service"

    lease_ttl_s: float = Field(30.0, gt=0)
    """Default KV object lease TTL in seconds (``-default_kv_lease_ttl``)."""

    disk_path: Path | None = None
    """Optional shared disk-offload root (``-enable_offload=true -root_fs_dir``)."""


def mooncake_master_config(offloads: Mapping[str, KVCacheOffloadConfig | None]) -> MooncakeMasterConfig | None:
    """Build the Mooncake master config from resolved per-role offload configs, or None if unused."""
    mooncake = [offload for offload in offloads.values() if isinstance(offload, MooncakeKVCacheOffloadConfig)]
    if not mooncake:
        return None
    disk_paths = {offload.disk.path for offload in mooncake if offload.disk is not None}
    if len(disk_paths) > 1:
        raise ValueError("Mooncake roles share one store master, so their disk tiers must use the same path.")
    return MooncakeMasterConfig(
        lease_ttl_s=max(offload.lease_ttl_s for offload in mooncake),
        disk_path=next(iter(disk_paths), None),
    )
