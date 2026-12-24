from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig

MOONCAKE_CLIENT_PORT = 50052
"""Port of the first ``mooncake_client`` on an engine node. Client ``k`` listens on this plus ``k``."""

MOONCAKE_MAX_CLIENTS = 8
"""Most ``mooncake_client`` processes on one engine node: one per NUMA node of its RDMA NICs."""


class CPUOffloadTier(BaseConfig):
    """CPU/DRAM tier of KV cache offload."""

    num_bytes: int = Field(..., ge=0)
    """CPU/DRAM offload capacity. For the ``native`` backend this is vLLM's aggregate ``cpu_bytes_to_use`` (scaled across workers internally; must be positive). For the ``mooncake`` backend this is the per-node store client's DRAM segment (``-global_segment_size``); 0 connects the node to the shared pool without contributing storage."""


class DiskOffloadTier(BaseConfig):
    """Disk tier of KV cache offload, behind the CPU tier."""

    path: Path
    """Filesystem root for the disk tier. For ``native`` this is the ``fs`` secondary tier's ``root_dir``; for ``mooncake`` it is the store client's ``MOONCAKE_OFFLOAD_FILE_STORAGE_PATH``. Capacity is bounded by the filesystem at ``path`` (neither backend enforces a byte quota)."""


class BaseKVCacheOffloadConfig(BaseConfig):
    """KV cache offload tiers that every offload backend has."""

    cpu: CPUOffloadTier | None = None
    """CPU/DRAM offload tier. Always required — disk-only offload is not supported."""

    disk: DiskOffloadTier | None = None
    """Optional disk tier, layered behind the CPU tier (GPU → DRAM → disk)."""

    @model_validator(mode="after")
    def valid_tiers(self):
        # Both backends support only two shapes: cpu-only or cpu+disk. Native disk
        # tiering needs a CPU primary tier; Mooncake standalone-store needs a DRAM
        # staging tier. Disk-only is rejected for both.
        if self.cpu is None:
            raise ValueError("inference.kv_cache_offload requires a cpu tier (disk-only offload is not supported).")
        return self


class NativeKVCacheOffloadConfig(BaseKVCacheOffloadConfig):
    """vLLM-native offloading. cpu-only uses ``OffloadingConnector`` + ``CPUOffloadingSpec``; cpu+disk uses ``TieringOffloadingSpec`` (CPU primary tier + ``fs`` disk secondary). Fully self-contained — no external processes."""

    type: Literal["native"] = "native"

    @model_validator(mode="after")
    def positive_cpu_capacity(self):
        if self.cpu is not None and self.cpu.num_bytes == 0:
            raise ValueError("Native KV cache offload requires a positive cpu.num_bytes.")
        return self

    def to_connector_dict(self) -> dict[str, Any]:
        assert self.cpu is not None
        extra: dict[str, Any] = {"cpu_bytes_to_use": int(self.cpu.num_bytes)}
        if self.disk is not None:
            extra["spec_name"] = "TieringOffloadingSpec"
            extra["secondary_tiers"] = [{"type": "fs", "root_dir": str(self.disk.path)}]
        return {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra,
        }


class MooncakeKVCacheOffloadConfig(BaseKVCacheOffloadConfig):
    """Mooncake distributed store offloading (SLURM and Kubernetes). The run's ``mooncake`` component runs one ``mooncake_master`` + metadata server; each engine node with positive ``cpu.num_bytes`` runs ``mooncake_client`` process(es) contributing its segment to the single shared pool, so prefixes cached on any node are reusable by all. The cpu tier sizes each node's DRAM segment; the optional disk tier adds an SSD tier."""

    type: Literal["mooncake"] = "mooncake"

    device_name: str = ""
    """RDMA device name(s) for the store (empty = auto-detect)."""

    lease_ttl_s: float = Field(30.0, gt=0)
    """How long the master protects a newly written or read KV object from eviction (``-default_kv_lease_ttl``).
    Leased objects are skipped by eviction, so a lease close to the time the pool takes to turn over leaves only
    fresh, not yet reused prefixes to evict, and one longer than the time it takes to fill blocks eviction: puts
    then fail and the store stops caching. The P/D prefill-to-decode handoff goes over NIXL and is governed by its
    own ``kv_lease_duration``, not this lease. Under P/D the larger of the two roles' values applies, since one
    master serves both."""

    lookup_async: bool = True
    """Look up a request's prefix in the store on a background thread (``lookup_async``), starting when the request
    arrives. A synchronous lookup blocks the scheduler for its whole duration (tens of ms for a long prompt, one key
    per KV block and group), and with data parallelism the ranks of a node step together, so one rank's lookup
    stalls them all."""

    def to_connector_dict(self) -> dict[str, Any]:
        # The engine joins the store and writes its addresses to the MOONCAKE_CONFIG_PATH JSON; blocks are keyed by
        # model + parallel rank + content hash (no instance id), so the shared pool is reused across nodes/replicas.
        return {
            "kv_connector": "MooncakeStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"lookup_async": self.lookup_async},
        }


KVCacheOffloadConfig: TypeAlias = Annotated[
    NativeKVCacheOffloadConfig | MooncakeKVCacheOffloadConfig, Field(discriminator="type")
]


class HiSparseConfig(BaseConfig):
    """vLLM HiSparse for DSA sparse-MLA models (e.g. GLM-5.x): the sparse-MLA KV lives in a pinned host pool and decode attention reads per-request GPU buffers of the indexer top-k rows."""

    host_pool_gib: float = Field(..., gt=0)
    """Pinned host pool per GPU worker, in GiB (``HiSparseConnector`` ``host_pool_gib``). Budget ``GPUs per node × host_pool_gib`` against node RAM."""


class SpillToStoreConfig(BaseConfig):
    """Write a finished turn's KV from decode to the Mooncake store shortly before its lease ends unread, and let a
    turn that returns later fetch it from there (``prime_rl.inference.kv_spill``).

    Without it, decode pins every idle session's KV for the whole ``decode_blocks_ttl_s``, and a turn that returns
    after the lease is recomputed in full. With it the lease can be a few tens of seconds: decode's KV cache then
    holds mostly running requests, and late turns cost one store read. Both roles need a Mooncake
    ``kv_cache_offload``; it only provides the store, vLLM's own store lookups, loads and saves stay off."""

    start_before_expiry_s: float = Field(10.0, gt=5)
    """How long before the lease ends the put starts. Prefill stops reading from decode 5 s before the lease ends,
    so the put must be done by then."""

    fetch_wait_s: float = Field(6.0, ge=0)
    """How long a fetch waits for the objects of a put that is still in flight before it gives up and the turn is
    recomputed."""

    fetchable_for_s: int = Field(3600, ge=1)
    """How long the router keeps a session's handle, and so how long after a turn its KV can still be fetched from
    the store (if the store has not evicted it)."""
