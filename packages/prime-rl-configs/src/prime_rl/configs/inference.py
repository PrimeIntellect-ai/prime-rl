import json
import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import ConfigDict, Field, model_validator
from pydantic_config import BaseConfig

from prime_rl.configs.shared import EnvVars
from prime_rl.utils.parsers import resolve_reasoning_parser, resolve_tool_call_parser

# TODO: Set thinking/ solution budget


class ServerConfig(BaseConfig):
    host: str | None = None
    """Host to bind to."""

    port: int = 8000
    """Port to bind to."""

    liveness_timeout_seconds: float = Field(30.0, gt=0)
    """Timeout in seconds for the ``/liveness`` endpoint's internal vLLM worker RPC. Health checks polling this endpoint should use a timeout at least this high."""

    admin_token_var: str = "PRIME_RL_ADMIN_TOKEN"
    """Name of the environment variable holding the admin token. When it, or ``<name>_SHA256`` holding the token's SHA-256 digest, is set, the admin routes (weight updates, pause/resume, broadcaster setup, LoRA loading) reject requests whose ``X-Prime-Admin-Token`` header does not match it."""

    require_admin_token: bool = False
    """Refuse to start when neither ``admin_token_var`` nor its ``_SHA256`` digest variable is set, instead of serving the admin routes without authentication."""


# Valid vLLM max_lora_rank values (`vllm.config.lora.MaxLoRARanks`), excluding 1 so
# tiny adapters round up to 8. Hardcoded rather than imported: prime-rl-configs does
# not depend on vLLM, and importing it costs seconds in every config-parsing process.
VALID_VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)

QuantizationType = Literal["fp8_per_block", "mxfp8", "online"]


class VllmConfig(BaseConfig):
    """Arguments forwarded to the vLLM server, under vLLM's own argument names
    (https://docs.vllm.ai/en/latest/configuration/engine_args.html).

    The fields below are the arguments prime-rl types, defaults, or reads back;
    any other vLLM argument can be set as well (``[inference.vllm] max_num_seqs = 256``
    or ``--vllm.max-num-seqs 256``) and passes through to the server verbatim.

    Parser fields (``tool_call_parser``, ``reasoning_parser``) default to ``"auto"``,
    which resolves to a concrete parser name at validation time from the tokenizer name, then the model name.
    Set to ``None`` to disable.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "Qwen/Qwen3-0.6B"
    """HF model name or local path."""

    max_model_len: int | None = None
    """Maximum model context length. If None, uses the model config's value."""

    chat_template: str | None = None
    """Chat template — a Jinja2 template string or path to a template file. If None, uses the model's default."""

    tool_call_parser: str | None = "auto"
    """Tool-call parser. Set to ``"auto"`` (default) to detect from the tokenizer name, then the model name, or ``None`` to disable."""

    reasoning_parser: str | None = "auto"
    """Parser for extracting reasoning content from model outputs. Set to ``"auto"`` (default) to detect from the tokenizer name, then the model name, or ``None`` to disable."""

    rope_scaling: dict[str, Any] | str | None = None
    """RoPE scaling configuration as a dict (e.g. ``{rope_type="yarn", factor=4.0, original_max_position_embeddings=32768}``)."""

    tensor_parallel_size: int = 1
    """Tensor parallel size."""

    data_parallel_size: int = Field(1, ge=1)
    """Data parallel size."""

    data_parallel_size_local: int | None = Field(None, ge=1)
    """Data parallel replicas to run on this node."""

    data_parallel_rpc_port: int = Field(13345, ge=1, le=65535)
    """RPC port for data parallel communication."""

    api_server_count: int = Field(1, ge=0)
    """API servers to run. Set to 0 for headless mode."""

    gpu_memory_utilization: float = 0.9
    """GPU memory utilization."""

    enable_prefix_caching: bool | None = None
    """Enable prefix caching."""

    quantization: QuantizationType | None = None
    """Online inference quantization method. If None, vLLM infers it from the checkpoint. ``"online"`` takes the
    per-layer-kind schemes from ``quantization_config``, e.g. ``{linear = "mxfp8", moe = "nvfp4_per_token"}``."""

    enable_lora: bool = False
    """Enable LoRA."""

    max_lora_rank: int | None = None
    """Maximum LoRA rank. Rounded up to the nearest value vLLM accepts."""

    lora_target_modules: list[str] | None = None
    """LoRA target modules."""

    enable_expert_parallel: bool = False
    """Enable expert parallelism for MoE models."""

    enable_eplb: bool = False
    """Enable expert parallel load balancer (EPLB)."""

    enable_ep_weight_filter: bool = True
    """Skip non-local expert weights at load time under expert parallelism, so each
    rank reads only its own expert shard from disk. No-op for non-MoE models, when
    expert parallelism is disabled, or under EPLB (redundant expert slots need all
    logical expert weights)."""

    enable_return_routed_experts: bool = False
    """Return routed experts in responses."""

    @model_validator(mode="before")
    @classmethod
    def parse_extra_values(cls, data: dict) -> dict:
        """Normalize pass-through (untyped) entries: kebab-case keys become snake_case,
        and string values — which is how CLI overrides arrive — are JSON-parsed so
        ``--vllm.max-num-seqs 256`` lands as an int and ``--vllm.compilation-config
        '{"cudagraph_mode": "NONE"}'`` as a dict. Non-JSON strings stay strings."""
        if not isinstance(data, dict):
            return data
        for key in [k for k in data if k not in cls.model_fields]:
            value = data.pop(key)
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            data[key.replace("-", "_")] = value
        return data

    @model_validator(mode="after")
    def auto_resolve_parsers(self):
        """Resolve ``"auto"`` parser values to concrete parser names from the tokenizer name, then the model name.

        Runs after ``RLConfig.auto_setup_shared_configs`` (mode=before) has
        propagated the shared ``[model] name`` and ``[tokenizer] name`` into ``inference.vllm``, so the
        names are set even when only the shared blocks specify them.
        """
        tokenizer = (self.model_extra or {}).get("tokenizer")
        names = [name for name in (tokenizer, self.model) if name]
        unresolved = []
        for field, resolve in (
            ("tool_call_parser", resolve_tool_call_parser),
            ("reasoning_parser", resolve_reasoning_parser),
        ):
            if getattr(self, field) == "auto":
                parser = next((parser for name in names if (parser := resolve(name))), None)
                setattr(self, field, parser)
                if parser is None:
                    unresolved.append(field)
        if unresolved and tokenizer is None and not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model):
            warnings.warn(
                f"No {' or '.join(unresolved)} matches the local model {self.model}: set tokenizer.name to the HF "
                "model name to pick them",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def auto_setup_max_lora_rank(self):
        """Auto-setup max_lora_rank by rounding up to the nearest valid vLLM value.

        vLLM only accepts specific values for max_lora_rank: (1, 8, 16, 32, 64, 128, 256, 320, 512).
        This validator ensures that any configured rank is rounded up to the minimum valid value
        that can serve adapters of the requested rank.
        """
        if self.max_lora_rank is not None:
            original_rank = self.max_lora_rank
            for valid_rank in VALID_VLLM_LORA_RANKS:
                if valid_rank >= self.max_lora_rank:
                    self.max_lora_rank = valid_rank
                    break
            else:
                raise ValueError(f"max_lora_rank={original_rank} exceeds vLLM maximum of {VALID_VLLM_LORA_RANKS[-1]}")
        return self

    @model_validator(mode="after")
    def auto_setup_api_server_count(self):
        """
        Ensures that we have at least as many API servers as data parallel
        size. Unless LoRA is enabled, in which case only one API server is
        supported (vLLM limitation).
        """
        if self.model_extra and self.model_extra.get("headless", False):
            self.api_server_count = 0
            return self

        if "api_server_count" not in self.model_fields_set:
            min_api_server_count = self.data_parallel_size_local or self.data_parallel_size
            if self.api_server_count < min_api_server_count:
                self.api_server_count = min_api_server_count

        if self.enable_lora:
            self.api_server_count = 1  # LoRA requires only one API server
        return self


class WeightBroadcastConfig(BaseConfig):
    type: Literal["nccl", "filesystem", "modelexpress"] = "filesystem"
    """Weight broadcast transport."""


class CPUOffloadTier(BaseConfig):
    num_bytes: int = Field(..., ge=0)
    """CPU/DRAM offload capacity. For the ``native`` backend this is vLLM's aggregate ``cpu_bytes_to_use`` (scaled across workers internally; must be positive). For the ``mooncake`` backend this is the per-node store client's DRAM segment (``-global_segment_size``); 0 connects the node to the shared pool without contributing storage."""


class DiskOffloadTier(BaseConfig):
    path: Path
    """Filesystem root for the disk tier. For ``native`` this is the ``fs`` secondary tier's ``root_dir``; for ``mooncake`` it is the store client's ``MOONCAKE_OFFLOAD_FILE_STORAGE_PATH``. Capacity is bounded by the filesystem at ``path`` (neither backend enforces a byte quota)."""


class BaseKVCacheOffloadConfig(BaseConfig):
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
    type: Literal["native"] = "native"
    """vLLM-native offloading. cpu-only uses ``OffloadingConnector`` + ``CPUOffloadingSpec``; cpu+disk uses ``TieringOffloadingSpec`` (CPU primary tier + ``fs`` disk secondary). Fully self-contained — no external processes."""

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
    type: Literal["mooncake"] = "mooncake"
    """Mooncake distributed store offloading (SLURM only). One ``mooncake_master`` + metadata server runs on the head inference node; every node runs a ``mooncake_client`` contributing its segment to the single shared pool, so prefixes cached on any node are reusable by all. The cpu tier sizes each node's DRAM segment; the optional disk tier adds an SSD tier."""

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
        # Addresses/sizes/tiers are realized by the per-node store launch in the sbatch
        # template (MOONCAKE_CONFIG_PATH JSON); blocks are keyed by model + parallel rank +
        # content hash (no instance id), so the shared pool is reused across nodes/replicas.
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


# Known llm-d EPP scorer plugins (used to guard the ``scorers`` map against typos).
KNOWN_SCORERS = frozenset(
    {
        "prefix-cache-scorer",
        "precise-prefix-cache-scorer",
        "queue-scorer",
        "kv-cache-utilization-scorer",
        "active-request-scorer",
        "load-aware-scorer",
        "running-requests-size-scorer",
        "token-load-scorer",
        "latency-scorer",
        "session-affinity-scorer",
        "lora-affinity-scorer",
    }
)


class VllmRouterConfig(BaseConfig):
    """PrimeIntellect vllm-router."""

    type: Literal["vllm-router"] = "vllm-router"

    request_timeout_secs: int = Field(14400, ge=1)
    """Maximum lifetime of a routed request, including streamed completions."""

    policy: str = "sticky_least_loaded"
    """Routing policy. Defaults to session-affine least-loaded routing; alternatives include ``consistent_hash`` and ``round_robin``."""

    pd_turn_retries: int = Field(2, ge=0)
    """Disaggregated P/D only: how often the router reruns a turn whose prefill or decode request failed with a connection error (``--pd-turn-retries``). A retry runs a fresh prefill and then decode, without the previous turn's decode KV. 0 returns the first error to the client."""


class LlmdRouterConfig(BaseConfig):
    """llm-d router backend (EPP + Envoy)."""

    type: Literal["llm-d"] = "llm-d"

    scorers: dict[str, float] = {
        "prefix-cache-scorer": 3.0,
        "active-request-scorer": 2.0,
    }
    """EPP scorer name → weight, applied to every routing profile (before the per-profile P/D overrides). Defaults to prefix-cache affinity plus in-flight (active-request) load balancing. Unknown scorer names are rejected."""

    prefill_scorer_overrides: dict[str, float] = {
        "queue-scorer": 2.0,
        "kv-cache-utilization-scorer": 2.0,
    }
    """P/D only: scorer → weight merged onto ``scorers`` for the prefill profile (a per-profile weight overrides the base)."""

    decode_scorer_overrides: dict[str, float] = {}
    """P/D only: scorer → weight merged onto ``scorers`` for the decode profile (a per-profile weight overrides the base); empty by default."""

    non_cached_tokens: int = 16
    """P/D only: requests with fewer than this many non-cached prompt tokens skip remote prefill and run decode-only."""

    decode_sidecar_port: int = 8300
    """P/D only: port the decode-side llm-d sidecar listens on."""

    @property
    def prefill_scorers(self) -> dict[str, float]:
        """Effective prefill-profile scorers: ``scorers`` merged with ``prefill_scorer_overrides``."""
        return {**self.scorers, **self.prefill_scorer_overrides}

    @property
    def decode_scorers(self) -> dict[str, float]:
        """Effective decode-profile scorers: ``scorers`` merged with ``decode_scorer_overrides``."""
        return {**self.scorers, **self.decode_scorer_overrides}

    @model_validator(mode="after")
    def validate_scorers(self):
        unknown = (
            set(self.scorers) | set(self.prefill_scorer_overrides) | set(self.decode_scorer_overrides)
        ) - KNOWN_SCORERS
        if unknown:
            raise ValueError(f"Unknown llm-d scorer(s): {sorted(unknown)}. Known scorers: {sorted(KNOWN_SCORERS)}.")
        return self


# Discriminated on ``type`` so the launch path can pick the router backend.
RouterBackendConfig: TypeAlias = Annotated[VllmRouterConfig | LlmdRouterConfig, Field(discriminator="type")]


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


class BidirectionalKVTransferConfig(BaseConfig):
    """Bidirectional NIXL KV transfer for multi-turn P/D (vLLM ``bidirectional_kv_xfer``).

    After a turn, decode keeps the turn's KV blocks (prompt and completion) for ``decode_blocks_ttl_s``. The router
    remembers them per session (``x-session-id``) and hands them to the next turn's prefill, which reads them from
    decode over NIXL and computes only the new tokens, instead of recomputing the conversation. Each handle is used at
    most once: decode frees the blocks after the first read, so a retried turn falls back to a plain prefill."""

    decode_blocks_ttl_s: int = Field(480, ge=1)
    """How long decode keeps a finished turn's blocks for the next turn (``decoder_kv_blocks_ttl``). Retained blocks
    occupy decode's KV cache until read or expired, so a long TTL with many idle sessions costs decode capacity."""

    router_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode handle. Must be shorter than ``decode_blocks_ttl_s`` so the router
    never hands out blocks decode has already released. Defaults to ``decode_blocks_ttl_s`` minus 30 s."""

    spill_to_store: SpillToStoreConfig | None = None
    """Spill expiring turns to the Mooncake store. The router then keeps handles for
    ``spill_to_store.fetchable_for_s``, past the lease: prefill finds such a handle expired and reads the store."""

    @property
    def effective_router_ttl_s(self) -> int:
        if self.router_ttl_s is not None:
            return self.router_ttl_s
        if self.spill_to_store is not None:
            return self.spill_to_store.fetchable_for_s
        return max(1, self.decode_blocks_ttl_s - 30)

    @model_validator(mode="after")
    def router_ttl_below_decode_ttl(self):
        if self.spill_to_store is not None:
            if self.decode_blocks_ttl_s <= self.spill_to_store.start_before_expiry_s:
                raise ValueError(
                    "bidirectional_kv_transfer.decode_blocks_ttl_s must be longer than "
                    "spill_to_store.start_before_expiry_s: the spill would otherwise start as the turn finishes."
                )
            return self
        if self.effective_router_ttl_s >= self.decode_blocks_ttl_s:
            raise ValueError(
                "bidirectional_kv_transfer.router_ttl_s must be shorter than decode_blocks_ttl_s: the router would "
                "otherwise hand out decode blocks that are already released."
            )
        return self


class BaseInferenceDeploymentConfig(BaseConfig):
    gpus_per_node: int = 8
    """GPUs per node."""


class SingleNodeInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    type: Literal["single_node"] = "single_node"


# Multi-node inference: each node runs an independent vLLM replica.
class MultiNodeInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    type: Literal["multi_node"] = "multi_node"

    num_nodes: int = Field(2, ge=1)
    """Inference nodes."""


# Disaggregated prefill/decode inference. Each replica is split into separate
# prefill and decode node groups. Requires NIXL for KV transfer and a router for
# request routing.
class DisaggregatedInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    type: Literal["disaggregated"] = "disaggregated"

    prefill_nodes_per_replica: int = Field(1, ge=1)
    """Nodes in each prefill vLLM instance."""

    decode_nodes_per_replica: int = Field(1, ge=1)
    """Nodes in each decode vLLM instance."""

    num_prefill_replicas: int = Field(1, ge=1)
    """Independent prefill vLLM instances."""

    num_decode_replicas: int = Field(1, ge=1)
    """Independent decode vLLM instances."""

    prefill_port: int = 8100
    """Port for prefill vLLM instances."""

    decode_port: int = 8200
    """Port for decode vLLM instances."""

    prefill_env_vars: EnvVars = {}
    """Extra environment variables exported only on prefill nodes."""

    decode_env_vars: EnvVars = {}
    """Extra environment variables exported only on decode nodes."""

    prefill_vllm_overrides: dict[str, Any] = {}
    """Extra vLLM config options merged into --vllm-extra only for prefill ranks (SLURM only)."""

    decode_vllm_overrides: dict[str, Any] = {}
    """Extra vLLM config options merged into --vllm-extra only for decode ranks (SLURM only)."""

    prefill_kv_cache_offload: KVCacheOffloadConfig | Literal["inherit"] | None = "inherit"
    """KV cache offload on prefill instances. ``inherit`` uses ``inference.kv_cache_offload``; None disables it."""

    decode_kv_cache_offload: KVCacheOffloadConfig | Literal["inherit"] | None = "inherit"
    """KV cache offload on decode instances. ``inherit`` uses ``inference.kv_cache_offload``; None disables it."""

    bidirectional_kv_transfer: BidirectionalKVTransferConfig | None = None
    """Bidirectional KV transfer: the next turn's prefill reads the previous turn's KV back from decode. Requires the
    ``vllm-router`` router. None (default) keeps one-way prefill-to-decode transfer."""

    nixl_nic_affinity: bool = True
    """Pin each single-GPU engine's NIXL/UCX traffic to the RDMA port nearest its GPU, on one rail
    (``UCX_NET_DEVICES``, ``UCX_MAX_RMA_RAILS=1``). Spreading GPUDirect RDMA over every NIC sends traffic across
    CPU sockets, which can stall the GPU under sustained P/D transfer load. Engines spanning several GPUs keep all
    ports."""

    @property
    def num_prefill_nodes(self) -> int:
        return self.prefill_nodes_per_replica * self.num_prefill_replicas

    @property
    def num_decode_nodes(self) -> int:
        return self.decode_nodes_per_replica * self.num_decode_replicas

    @property
    def num_nodes(self) -> int:
        return self.num_prefill_nodes + self.num_decode_nodes


InferenceDeploymentConfig: TypeAlias = Annotated[
    SingleNodeInferenceDeploymentConfig | MultiNodeInferenceDeploymentConfig | DisaggregatedInferenceDeploymentConfig,
    Field(discriminator="type"),
]


def prefill_uses_deepep_high_throughput(overrides: dict[str, Any]) -> bool:
    """vLLM cannot capture DeepEP high-throughput dispatch in a breakable CUDA graph."""
    return overrides.get("all2all_backend", "deepep_high_throughput") == "deepep_high_throughput"
