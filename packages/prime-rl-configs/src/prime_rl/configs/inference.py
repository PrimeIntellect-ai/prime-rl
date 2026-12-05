import json
import re
import warnings
from argparse import Namespace
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import ConfigDict, Field, model_validator
from pydantic_config import BaseConfig

from prime_rl.configs.shared import EnvVars, LogConfig, SlurmConfig
from prime_rl.utils.config import default_output_dir, find_package_resource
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
RouterConfig: TypeAlias = Annotated[VllmRouterConfig | LlmdRouterConfig, Field(discriminator="type")]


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


class InferenceConfig(BaseConfig):
    server: ServerConfig = ServerConfig()

    router: RouterConfig | None = Field(default_factory=VllmRouterConfig)
    """Router fronting the engine(s). Every deployment runs a single global router as the client-facing endpoint on ``server.port``, with the engines listening on ``backend_port``. Set to ``None`` to run a bare engine on ``server.port`` without a router (the SLURM launchers do this for per-rank engine processes; the sbatch script starts the router)."""

    backend_port: int = 8100
    """Port for the vLLM engine(s) behind the router. Defaults to ``server.port + 100``. Multi-node deployments start one engine per local DP rank at ``backend_port + rank``."""

    vllm: VllmConfig = Field(default_factory=VllmConfig)
    """vLLM server arguments, under vLLM's own argument names. Unknown fields pass through verbatim."""

    log: LogConfig = LogConfig()
    """Logging configuration."""

    env_vars: EnvVars = {}
    """Extra environment variables for the inference server process(es). Merged on top of the launcher defaults."""

    use_deep_gemm: bool = False
    """Enable vLLM DeepGEMM FP8 kernels ``VLLM_USE_DEEP_GEMM=1``. Only works with block-wise FP8 quantization (e.g. GLM-5-FP8)."""

    weight_broadcast: WeightBroadcastConfig = WeightBroadcastConfig()

    kv_cache_offload: KVCacheOffloadConfig | None = None
    """KV cache offload for inference workers, as composable CPU/disk tiers. Discriminated on ``type``: ``native`` (vLLM ``OffloadingConnector``/``TieringOffloadingSpec``, self-contained) or ``mooncake`` (per-node Mooncake distributed store). Disaggregated P/D combines the chosen connector with NIXL through ``MultiConnector``."""

    hisparse: HiSparseConfig | None = None
    """Enable vLLM HiSparse (experimental). Under disaggregated P/D it applies to decode instances only, and decode must not offload KV (``deployment.decode_kv_cache_offload = None``). vLLM checks its requirements at startup (a DSA model, no pipeline or decode context parallelism)."""

    use_pd_kv_transfer: bool = False
    """Auto-set for disaggregated P/D: emit the NIXL transfer connector. Persisted into the per-node config (which drops ``deployment``) so the connector is still built per worker. Not meant to be set by hand."""

    pd_decode_blocks_ttl_s: int | None = None
    """Auto-set from ``deployment.bidirectional_kv_transfer``: enables bidirectional NIXL transfer with this decode block TTL. Persisted into the per-node config like ``use_pd_kv_transfer``. Not meant to be set by hand."""
    pd_spill_to_store: SpillToStoreConfig | None = None
    """Auto-set from ``deployment.bidirectional_kv_transfer.spill_to_store``. Persisted into the per-node config like
    ``pd_decode_blocks_ttl_s``. Not meant to be set by hand."""

    kv_load_failure_policy: Literal["recompute", "fail"] | None = None
    """What vLLM does when a KV load from another instance fails or is declined (``kv_transfer_config.kv_load_failure_policy``): ``recompute`` computes the missing tokens locally, ``fail`` ends the request with an error. None keeps vLLM's default (``fail``). Under bidirectional P/D, prefill defaults to ``recompute``: it declines reading decode blocks that are about to expire, and that turn should then prefill locally instead of failing."""

    enable_return_sampling_mask: bool = False
    """Return per-token sampling masks (``sampling_mask``) on ``/inference/v1/generate`` responses via vLLM's native ``--return-sampling-mask`` (>= 0.28). The ``rl`` entrypoint enables this field for truncated policy sampling and for recorded sampler logprobs (``sampling.logprobs``, set by score centering), which are captured next to the mask. Standalone inference must set it explicitly because no orchestrator sampling config is available. The field persists into per-node configs. Requests opt in with ``extra_args.prl_replay = true``; only these requests require positive temperature. Their supports are captured whole, so top-p alone needs no top-k. Evaluation requests need not opt in. Under speculative decoding each accepted position carries its own support, and sampler logprobs need truncated (replayed) sampling."""

    sampling_support_capacity: int = Field(16 * 2**20, ge=1)
    """Entries (8 bytes each) in the per-step device buffer that holds captured sampling supports: the kept ids of every replayed request in one sampling step, plus sampler rows. Requests whose supports do not fit fail with an explicit error instead of being truncated; the server logs the maximum per-step total every minute."""

    routed_experts_in_kv_cache: bool = False
    """When routed experts are returned (``vllm.enable_return_routed_experts``, which ``trainer.enable_router_replay`` turns on), keep them in a GPU table indexed by KV-cache slot, written by the MoE layers inside the CUDA graphs, and gather each request's rows once when it finishes, instead of vLLM's per-step capture, host copy and block store. This removes most of the per-step host cost of returning routed experts. Requests with stop strings stream their rows, one step behind their tokens. The table takes ``num_moe_layers * experts_per_token`` bytes per KV-cache token (258 B for DeepSeek-V4-Flash, about 6% of its KV cache). With vLLM's extensible KV cache it comes out of ``gpu_memory_utilization`` (raise it by as much to keep the KV cache size); otherwise it is allocated on top of it. The engine logs the table's size at startup. Under P/D, prefill and decode each return the rows of the tokens they compute; with a KV connector, prefix-cache and loaded hits stop at the request's ``routed_experts_prompt_start``. Requires at most 256 experts and no pipeline or context parallelism or micro-batching, and refuses models whose prefix-cache hits can end inside a KV-cache block (Mamba 'align' hybrids)."""

    engine_dp_sync_shared_memory: bool = False
    """Run the EngineCore busy loop's data-parallel state sync (whether any rank has unfinished requests or all ranks want to pause, a gloo all-reduce every ``dp_sync_interval`` steps that blocks every rank until the slowest arrives) through node-local shared memory. A rank with unfinished requests and no pending pause already knows the result and does not wait; the others wait for every rank's flags. Every rank gets exactly the gloo all-reduce's result. Only takes effect when every DP rank runs on the same host, on x86, and without ``vllm.enable_fault_tolerance``; otherwise the engine logs why and keeps gloo."""

    frontend_block_hashes: bool = False
    """Hash each request's prompt blocks (for prefix caching and KV connectors) in the API server process and send them with the request, instead of in the EngineCore's input thread, where they compete with the engine's busy loop for the GIL. vLLM hashes at the GCD of the KV cache groups' block sizes (4 tokens for DeepSeek-V4), about 60 ms of Python per 75k-token prompt. The API server builds the engine's own request with the engine's reported prefix hash config and block hasher, so the hashes are bitwise the engine's. Only when every engine the API server talks to reports the same config (one engine per API server, as with an external DP load balancer); requests with multimodal inputs or prompt embeddings are still hashed by the engine."""

    fast_prefix_cache_lookup: bool = False
    """Look up a new request's locally cached prefix blocks in the EngineCore scheduler with fewer Python calls per block: ``BlockPool.get_cached_block`` reads the block hash map inline, and the full-attention and sliding-window searches over the prompt's block hashes look them up a chunk at a time with C-level ``map`` calls (the full-attention one stops at the first chunk with a miss). With a 4-token hash block a 75k-token prompt is about 19k hashes per KV cache group, which makes this lookup a multi-millisecond spike in ``schedule()`` for every new request. Same blocks and hit length as vLLM's lookup; applies only to the stock block pool and the vLLM source it was written against, otherwise the engine logs why and keeps the original."""

    fast_block_ids: bool = False
    """Build per-request KV block-id lists in the EngineCore scheduler with fewer Python steps per block: a leading run of the shared null block (the out-of-window prefix of sliding-window KV cache groups, ~30k blocks of an 80k-token DeepSeek-V4 request) becomes one repeated id, the rest is converted with C-level ``map`` calls, and NIXL's ``update_state_after_alloc`` counts prefix-hit blocks without that null run. Used when a request is scheduled after its KV load and when it finishes. Same block ids and NIXL state as vLLM; applies only to the vLLM source it was written against, otherwise the engine logs why and keeps the original."""

    enable_fp32_lm_head: bool = True
    """Run the lm_head projection in fp32 via a native bf16×bf16 → fp32 GEMM (``torch.mm`` with ``out_dtype=torch.float32``). Stabilizes logprob precision under FP8/bf16 inference, matching SGLang's ``--enable-fp32-lm-head``. Implemented natively by vLLM's LogitsProcessor, which reads ``head_dtype`` off the HF config, so this flag injects ``hf_overrides = {"head_dtype": "float32"}``."""

    enable_fp32_router_logits: bool = True
    """Request FP32 MoE router logits via ``hf_overrides = {"moe_router_dtype": "float32"}``. Operand and weight precision depend on the serving model implementation; FP32 logits do not imply FP32 gate weights. Trainer routers use BF16 operands with FP32 logits; configure serving gate precision explicitly to match."""

    # Launcher-only fields

    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()

    slurm: SlurmConfig | None = None
    """SLURM configuration. When set, the run is submitted as a SLURM job instead of running locally."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory for SLURM logs and generated scripts. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    dry_run: bool = False
    """Only validate and dump resolved configs, then exit early."""

    @model_validator(mode="after")
    def validate_multi_node_requires_slurm(self):
        if self.deployment.type in ("multi_node", "disaggregated") and self.slurm is None:
            raise ValueError("Must use SLURM for multi-node / disaggregated deployment.")
        return self

    @model_validator(mode="after")
    def validate_llmd_no_routed_experts(self):
        """Reject routed-expert return with the llm-d router (breaks P/D, unverified for multi-node)."""
        if self.router is not None and self.router.type == "llm-d" and self.vllm.enable_return_routed_experts:
            raise ValueError(
                "The llm-d router backend does not support routed-expert return "
                "(enable_return_routed_experts): it breaks P/D and is unverified for multi-node. "
                "Use router type 'vllm-router' for routed-expert runs."
            )
        return self

    @model_validator(mode="after")
    def validate_hisparse_decode_offload(self):
        """A HiSparse decode instance keeps its sparse-MLA KV in a host-resident layout: native offload rejects it, and Mooncake stores it under the same keys as prefill's regular layout, so prefill fails to load it."""
        if self.hisparse is None:
            return self
        if self.kv_cache_offload_by_role.get("decode") is not None:
            raise ValueError(
                "HiSparse runs on decode, which cannot also offload KV: set "
                "inference.deployment.decode_kv_cache_offload = None (prefill offload is supported)."
            )
        if isinstance(self.kv_cache_offload_by_role.get("all"), NativeKVCacheOffloadConfig):
            raise ValueError("HiSparse does not work with native KV cache offload: use Mooncake or no offload.")
        return self

    @model_validator(mode="after")
    def validate_bidirectional_kv_transfer(self):
        """Bidirectional transfer needs a router that tracks each session's decode blocks, and decode blocks in the
        regular paged layout (HiSparse keeps decode's sparse-MLA KV in a host pool that prefill cannot read)."""
        if self.deployment.type != "disaggregated" or self.deployment.bidirectional_kv_transfer is None:
            return self
        if self.router is None or self.router.type != "vllm-router":
            raise ValueError("deployment.bidirectional_kv_transfer requires the vllm-router router.")
        if self.hisparse is not None:
            raise ValueError("deployment.bidirectional_kv_transfer does not support HiSparse decode instances.")
        if self.deployment.bidirectional_kv_transfer.spill_to_store is not None:
            offloads = self.kv_cache_offload_by_role
            if any(offloads[role] is None or offloads[role].type != "mooncake" for role in ("prefill", "decode")):
                raise ValueError(
                    "bidirectional_kv_transfer.spill_to_store needs a Mooncake kv_cache_offload on prefill and "
                    "decode: it provides the store that expiring turns are written to."
                )
        return self

    @model_validator(mode="after")
    def validate_router_deployment(self):
        """The llm-d router (EPP + Envoy) is launched by the SLURM templates only; multi-node deployments need a router to front the per-rank engines."""
        if self.router is not None and self.router.type == "llm-d" and self.deployment.type == "single_node":
            raise ValueError("The llm-d router backend requires a multi-node or disaggregated SLURM deployment.")
        if self.router is None and self.deployment.type in ("multi_node", "disaggregated"):
            raise ValueError("Multi-node / disaggregated deployments require a router fronting the per-rank engines.")
        return self

    @model_validator(mode="after")
    def auto_setup_backend_port(self):
        if self.router is not None and "backend_port" not in self.model_fields_set:
            self.backend_port = self.server.port + 100
        return self

    @model_validator(mode="after")
    def auto_setup_kv_cache_offload(self):
        offloads = [offload for offload in self.kv_cache_offload_by_role.values() if offload is not None]
        if len({offload.disk.path for offload in offloads if offload.type == "mooncake" and offload.disk}) > 1:
            raise ValueError("Mooncake roles share one store master, so their disk tiers must use the same path.")
        if offloads:
            if self.vllm.enable_prefix_caching is False:
                raise ValueError("KV cache offloading requires inference.vllm.enable_prefix_caching to be true.")
            if "enable_prefix_caching" not in self.vllm.model_fields_set:
                self.vllm.enable_prefix_caching = True

        return self

    @model_validator(mode="after")
    def auto_setup_disaggregated(self):
        """Auto-configure inference for disaggregated P/D: enable EP and compute DP."""
        if self.deployment.type == "disaggregated":
            self.use_pd_kv_transfer = True
            if self.deployment.bidirectional_kv_transfer is not None:
                self.pd_decode_blocks_ttl_s = self.deployment.bidirectional_kv_transfer.decode_blocks_ttl_s
                self.pd_spill_to_store = self.deployment.bidirectional_kv_transfer.spill_to_store
            if "enable_expert_parallel" not in self.vllm.model_fields_set:
                self.vllm.enable_expert_parallel = True
            if "enable_eplb" not in self.vllm.model_fields_set:
                self.vllm.enable_eplb = False
            gpus_per_node = self.deployment.gpus_per_node
            tp = self.vllm.tensor_parallel_size
            dp_per_node = gpus_per_node // tp
            if self.vllm.data_parallel_size_local is None:
                self.vllm.data_parallel_size_local = dp_per_node
            if self.vllm.data_parallel_size == 1:
                self.vllm.data_parallel_size = dp_per_node
            if self.vllm.api_server_count == 1:
                self.vllm.api_server_count = dp_per_node
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        if self.slurm is not None and self.slurm.job_name is None:
            self.slurm.job_name = "inference"
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                self.slurm.template_path = templates_dir / "inference.sbatch.j2"
        return self

    @property
    def kv_cache_offload_by_role(self) -> dict[str, KVCacheOffloadConfig | None]:
        """KV cache offload per P/D role (``prefill``/``decode``), or ``all`` for other deployments."""
        if self.deployment.type != "disaggregated":
            return {"all": self.kv_cache_offload}
        overrides = {
            "prefill": self.deployment.prefill_kv_cache_offload,
            "decode": self.deployment.decode_kv_cache_offload,
        }
        return {role: self.kv_cache_offload if offload == "inherit" else offload for role, offload in overrides.items()}

    def for_pd_role(self, role: Literal["prefill", "decode"]) -> "InferenceConfig":
        """Self-contained engine config for one disaggregated role."""
        assert isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig)
        config = self.model_copy(deep=True)
        config.kv_cache_offload = self.kv_cache_offload_by_role[role]
        if role == "prefill":
            config.server.port = self.deployment.prefill_port
            config.hisparse = None
            if self.pd_decode_blocks_ttl_s is not None and "kv_load_failure_policy" not in self.model_fields_set:
                config.kv_load_failure_policy = "recompute"
            role_vllm: dict[str, Any] = {"all2all_backend": "deepep_high_throughput"}
            role_vllm.update(self.deployment.prefill_vllm_overrides)
            role_env: dict[str, str] = {}
            if prefill_uses_deepep_high_throughput(self.deployment.prefill_vllm_overrides):
                role_env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
            role_env.update(self.deployment.prefill_env_vars)
        else:
            config.server.port = self.deployment.decode_port
            role_vllm = {
                "all2all_backend": "deepep_low_latency",
                "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            }
            role_vllm.update(self.deployment.decode_vllm_overrides)
            role_env = dict(self.deployment.decode_env_vars)

        for key, value in role_vllm.items():
            setattr(config.vllm, key.replace("-", "_"), value)
        config.env_vars = {**config.env_vars, **role_env}
        return config

    def build_kv_transfer_config(self) -> dict[str, Any] | None:
        """Build the single vLLM ``kv_transfer_config`` from the transfer, offload and HiSparse connectors.

        Disaggregated P/D always uses NIXL for prefill→decode transfer. KV cache offload and
        HiSparse (if configured) contribute their own connectors. Several connectors are composed
        via ``MultiConnector``. Returns None when none applies.
        """
        connectors: list[dict[str, Any]] = []
        bidirectional = self.use_pd_kv_transfer and self.pd_decode_blocks_ttl_s is not None
        spill = self.pd_spill_to_store if bidirectional else None
        if self.use_pd_kv_transfer:
            nixl_extra: dict[str, Any] = {"num_threads": 1}
            if bidirectional:
                nixl_extra |= {"bidirectional_kv_xfer": True, "decoder_kv_blocks_ttl": self.pd_decode_blocks_ttl_s}
            if spill is not None:
                nixl_extra |= {
                    "prime_rl_spill_lead_s": spill.start_before_expiry_s,
                    "prime_rl_spill_fetch_wait_s": spill.fetch_wait_s,
                }
            connectors.append(
                {"kv_connector": "NixlConnector", "kv_role": "kv_both", "kv_connector_extra_config": nixl_extra}
            )
        if self.kv_cache_offload is not None:
            connector = self.kv_cache_offload.to_connector_dict()
            if spill is not None and connector["kv_connector"] == "MooncakeStoreConnector":
                # Capacity-only: the connector mounts the store client for the spill and does no lookups, loads or
                # saves of its own.
                connector["kv_role"] = "kv_consumer"
                connector["kv_connector_extra_config"]["enable_lookup"] = False
            elif self.use_pd_kv_transfer and connector["kv_connector"] == "MooncakeStoreConnector":
                # Decode instances also store the KV they generate, so the next turn's prefill can load it.
                connector["kv_connector_extra_config"]["save_decode_cache"] = True
            connectors.append(connector)
        if self.hisparse is not None:
            connectors.append(
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": self.hisparse.host_pool_gib},
                }
            )

        if not connectors:
            return None
        if len(connectors) == 1:
            config = connectors[0]
        else:
            config = {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"connectors": connectors},
            }
        if self.kv_load_failure_policy is not None:
            # The scheduler reads the policy from the top-level config only, also under MultiConnector.
            config["kv_load_failure_policy"] = self.kv_load_failure_policy
        return config

    # Fields vLLM rejects as None — omitted from the namespace so vLLM applies its
    # own default (e.g. quantization is inferred from the checkpoint).
    _OMIT_IF_NONE = frozenset(
        {"chat_template", "tool_call_parser", "reasoning_parser", "lora_target_modules", "quantization", "rope_scaling"}
    )

    def to_namespace(self) -> Namespace:
        """Dump the server + vllm sections into a vLLM-compatible Namespace."""
        namespace = Namespace(
            host=self.server.host,
            port=self.server.port,
            liveness_timeout_seconds=self.server.liveness_timeout_seconds,
            admin_token_var=self.server.admin_token_var,
        )

        extra_fields = self.vllm.model_extra or {}
        for key in (*type(self.vllm).model_fields, *extra_fields):
            value = getattr(self.vllm, key)
            # None extras are dropped too: `--vllm.foo None` means "use vLLM's default".
            if value is None and (key in self._OMIT_IF_NONE or key in extra_fields):
                continue
            setattr(namespace, key, value)

        # Auto tool choice is gated on a tool-call parser being resolved, unless
        # explicitly overridden.
        if "enable_auto_tool_choice" not in extra_fields:
            namespace.enable_auto_tool_choice = hasattr(namespace, "tool_call_parser")

        # Default `logprobs_mode` to `processed_logprobs`
        if not hasattr(namespace, "logprobs_mode"):
            namespace.logprobs_mode = "processed_logprobs"

        # Always surface cached prompt tokens in `usage` — the router's
        # cache-discount billing counters parse them off /inference/v1/generate.
        if "enable_prompt_tokens_details" not in extra_fields:
            namespace.enable_prompt_tokens_details = True

        # The orchestrator generates through /inference/v1/generate, a scale-out
        # endpoint that vLLM registers only with `--enable-scale-out`.
        if "enable_scale_out" not in extra_fields:
            namespace.enable_scale_out = True

        # vLLM's DeepseekV2-family (and transformers-backend MoE) gates read
        # `moe_router_dtype` off the HF config to pick the router logits dtype.
        if self.enable_fp32_router_logits:
            hf_overrides = getattr(namespace, "hf_overrides", None) or {}
            hf_overrides.setdefault("moe_router_dtype", "float32")
            namespace.hf_overrides = hf_overrides

        # vLLM's LogitsProcessor reads `head_dtype` off the HF config to pick the
        # lm_head projection dtype (fp32 runs as a native bf16xbf16 -> fp32 GEMM).
        if self.enable_fp32_lm_head:
            hf_overrides = getattr(namespace, "hf_overrides", None) or {}
            hf_overrides.setdefault("head_dtype", "float32")
            namespace.hf_overrides = hf_overrides

        if self.enable_return_sampling_mask:
            namespace.return_sampling_mask = True

        # The LoRA adapter is registered under the model name clients send, and vLLM rejects
        # an adapter named like a served base model, so serve the base under another name.
        if self.vllm.enable_lora and "served_model_name" not in extra_fields:
            namespace.served_model_name = [f"{self.vllm.model}-base"]

        kv_transfer_config = self.build_kv_transfer_config()
        if kv_transfer_config is not None:
            namespace.kv_transfer_config = kv_transfer_config

        return namespace


def prefill_uses_deepep_high_throughput(overrides: dict[str, Any]) -> bool:
    """vLLM cannot capture DeepEP high-throughput dispatch in a breakable CUDA graph."""
    return overrides.get("all2all_backend", "deepep_high_throughput") == "deepep_high_throughput"


MODEL_NAME_DRAFT_METHODS = ("mtp", "dspark")


def setup_dummy_load(inference: InferenceConfig, dummy: bool) -> None:
    """With ``dummy``, the server starts with placeholder weights (``load_format = "dummy"``), which the trainer's
    startup broadcast replaces, unless ``load_format`` is set explicitly. That is the case when the trainer's weights
    are not HF weights stored at ``model.name``: a ``scratch`` init, known from the config, or a checkpoint step
    directory as ``model.name``, which the inference server detects since only it is sure to see the path. HF weights
    still load from disk: vLLM checks that a load from disk writes every weight, but no weight transfer checks that the
    trainer's update does, so a weight the update misses keeps its pretrained value instead of a placeholder.

    Under a dummy-loaded target, a speculative draft with its own ``model`` still loads it from disk, except a
    ``draft_model`` draft, which vLLM loads with the target's load format. A draft that reads its weights from
    ``model.name`` (MTP, DSpark without a ``model``) gets none."""
    if dummy and "load_format" not in (inference.vllm.model_extra or {}):
        inference.vllm.load_format = "dummy"
    if getattr(inference.vllm, "load_format", None) != "dummy":
        return
    overrides = [inference.vllm.model_extra or {}]
    if isinstance(inference.deployment, DisaggregatedInferenceDeploymentConfig):
        overrides += [inference.deployment.prefill_vllm_overrides, inference.deployment.decode_vllm_overrides]
    for override in overrides:
        draft = next((value for key, value in override.items() if key.replace("-", "_") == "speculative_config"), None)
        if not draft:
            continue
        draft_keys = {key.replace("-", "_") for key in draft}
        # vLLM treats a draft with a model but no method as a draft_model draft
        method = str(draft.get("method") or ("draft_model" if "model" in draft_keys else None))
        if method == "draft_model":
            raise ValueError(
                'vLLM loads a speculative_config method "draft_model" draft with the target\'s load format, here '
                'dummy: use a method such as "eagle3", or load the target from disk (HF weights at model.name with model.init.type = "pretrained", or an explicit inference.vllm.load_format)'
            )
        if "model" in draft_keys:
            if "draft_load_config" not in draft_keys:
                draft["draft_load_config"] = {"load_format": "auto"}
            continue
        if method in MODEL_NAME_DRAFT_METHODS or method.endswith("_mtp"):
            raise ValueError(
                f'speculative_config method "{method}" reads its draft weights from model.name, which a dummy-loaded '
                'server does not load: set speculative_config.model to a draft checkpoint, or load the target from disk (HF weights at model.name with model.init.type = "pretrained", or an explicit inference.vllm.load_format)'
            )
