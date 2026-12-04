from collections.abc import Iterable
from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import ComponentConfig
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig

MOONCAKE_MASTER = "mooncake-master"
"""The component key of the Mooncake store master."""

MASTER_PORT = 50051
METADATA_PORT = 8080
CLIENT_PORT = 50052


class MooncakeMasterConfig(ComponentConfig):
    """Config of the Mooncake store master and HTTP metadata server. The engines of a run with Mooncake KV cache
    offload share it: each engine node joins its client to this one master."""

    role = "mooncake_master"
    command = ["python", "-m", "prime_rl.components.mooncake_master"]
    kind = "service"

    lease_ttl_s: float = Field(gt=0)
    """How long the master protects a newly written or read KV object from eviction (``-default_kv_lease_ttl``)."""

    disk_path: Path | None = None
    """Root of the store's disk tier, if any role has one."""


def mooncake_master_config(engines: Iterable[EngineConfig]) -> MooncakeMasterConfig | None:
    """The master that ``engines`` share, or None unless one of them offloads KV to Mooncake. Under P/D one master
    serves both roles, so it takes the larger lease."""
    offloads = [engine.kv_cache_offload for engine in engines]
    mooncake = [offload for offload in offloads if isinstance(offload, MooncakeKVCacheOffloadConfig)]
    if not mooncake:
        return None
    disk = next((offload.disk.path for offload in mooncake if offload.disk is not None), None)
    return MooncakeMasterConfig(lease_ttl_s=max(offload.lease_ttl_s for offload in mooncake), disk_path=disk)
