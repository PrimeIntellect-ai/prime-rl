import os
from argparse import Namespace
from typing import Any, Literal

from pydantic import Field, model_validator

from prime_rl.configs.base import AdminTokenUse, BaseConfig, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.endpoints import EngineEndpoints
from prime_rl.configs.blocks.log import LogConfig
from prime_rl.configs.blocks.run import EnvVars
from prime_rl.configs.components.engine.deployment import PDKVTransferConfig
from prime_rl.configs.components.engine.kv_cache import (
    MOONCAKE_CLIENT_PORT,
    MOONCAKE_MAX_CLIENTS,
    HiSparseConfig,
    KVCacheOffloadConfig,
    MooncakeKVCacheOffloadConfig,
    NativeKVCacheOffloadConfig,
)
from prime_rl.configs.components.engine.layout import engine_layout, set_engine_layout
from prime_rl.configs.components.engine.vllm import ServerConfig, VllmConfig


class EngineWeightBroadcastConfig(BaseConfig):
    """Weight broadcast that an engine receives updated weights over."""

    type: Literal["filesystem", "modelexpress"] = "filesystem"
    """Weight broadcast transport."""


class EngineSection(BaseConfig):
    """The settings of one inference engine that a user writes: a vLLM server without a router."""

    server: ServerConfig = ServerConfig()
    """API server of the engine: bind address, liveness timeout and admin token."""

    vllm: VllmConfig = Field(default_factory=VllmConfig)
    """vLLM server arguments, under vLLM's own argument names. Unknown fields pass through verbatim."""

    log: LogConfig = LogConfig()
    """Logging configuration."""

    env_vars: EnvVars = {}
    """Extra environment variables for the inference server process(es). Merged on top of the launcher defaults."""

    use_deep_gemm: bool = False
    """Enable vLLM DeepGEMM FP8 kernels ``VLLM_USE_DEEP_GEMM=1``. Only works with block-wise FP8 quantization (e.g. GLM-5-FP8)."""

    kv_cache_offload: KVCacheOffloadConfig | None = None
    """KV cache offload for inference workers, as composable CPU/disk tiers. Discriminated on ``type``: ``native`` (vLLM ``OffloadingConnector``/``TieringOffloadingSpec``, self-contained) or ``mooncake`` (per-node Mooncake distributed store). Disaggregated P/D combines the chosen connector with NIXL through ``MultiConnector``."""

    hisparse: HiSparseConfig | None = None
    """Enable vLLM HiSparse (experimental). Under disaggregated P/D it applies to decode instances only, and decode must not offload KV (``deployment.decode_kv_cache_offload = None``). vLLM checks its requirements at startup (a DSA model, no pipeline or decode context parallelism)."""

    kv_load_failure_policy: Literal["recompute", "fail"] | None = None
    """What vLLM does when a KV load from another instance fails or is declined (``kv_transfer_config.kv_load_failure_policy``): ``recompute`` computes the missing tokens locally, ``fail`` ends the request with an error. None keeps vLLM's default (``fail``). Under bidirectional P/D, prefill defaults to ``recompute``: it declines reading decode blocks that are about to expire, and that turn should then prefill locally instead of failing."""

    enable_return_sampling_mask: bool = False
    """Return per-token sampling masks (``sampling_mask``) on ``/inference/v1/generate`` responses via vLLM's native ``--return-sampling-mask`` (>= 0.28). The ``rl`` entrypoint enables this field for truncated policy sampling and for recorded sampler logprobs (``sampling.logprobs``, set by score centering), which are captured next to the mask. Standalone inference must set it explicitly because no orchestrator sampling config is available. Requests opt in with ``extra_args.prl_replay = true``; only these requests require positive temperature. Their supports are captured whole, so top-p alone needs no top-k. Evaluation requests need not opt in. Under speculative decoding each accepted position carries its own support, and sampler logprobs need truncated (replayed) sampling."""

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

    @model_validator(mode="after")
    def auto_setup_kv_cache_offload(self):
        offloads = [offload for offload in self.kv_cache_offload_by_role.values() if offload is not None]
        if len({offload.disk.path for offload in offloads if offload.type == "mooncake" and offload.disk}) > 1:
            raise ValueError("Mooncake roles share one store master, so their disk tiers must use the same path.")
        if offloads:
            if self.vllm.enable_prefix_caching is False:
                raise ValueError("KV cache offloading requires inference.vllm.enable_prefix_caching to be true.")
            if self.vllm.enable_prefix_caching is None:
                self.vllm.enable_prefix_caching = True

        return self

    @model_validator(mode="after")
    def validate_swa_bounded_replay(self):
        if (self.vllm.model_extra or {}).get("swa_bounded_replay"):
            raise ValueError(
                "vllm.swa_bounded_replay is not supported: it gives the first tokens of each request's last sliding "
                "window approximate states the trainer never computes."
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

    def fit_engines(self, gpus_per_node: int | None = None, nodes: int = 1, pin_local: bool = True) -> None:
        """Size the engine's data parallelism (see ``engine_layout``)."""
        set_engine_layout(self.vllm, engine_layout(self.vllm, gpus_per_node, nodes, pin_local))

    @property
    def kv_cache_offload_by_role(self) -> dict[str, KVCacheOffloadConfig | None]:
        """KV cache offload per P/D role (``prefill``/``decode``), or ``all`` when the config has no roles."""
        return {"all": self.kv_cache_offload}

    @property
    def speculative_configs(self) -> list[dict[str, Any]]:
        """The ``speculative_config`` of each engine this config starts."""
        return [self.vllm.speculative_config] if self.vllm.speculative_config else []


NIXL_SIDE_CHANNEL_BASE_PORT = 5600
"""NIXL side channel port of the first API server on a node of a disaggregated engine. Server ``k`` uses this plus
``k``."""
MODELEXPRESS_BASE_PORTS = {"MX_METADATA_PORT": 5855, "MX_WORKER_GRPC_PORT": 6855}
"""Where ModelExpress' loader listens for engines that copy the weights: on these ports, plus the index of the GPU. Its
own defaults, 5555 and 6555, are those of the rollout transport and of the trainer's manifests."""


class EngineConfig(EngineSection, ComponentConfig):
    """Config of one inference engine process. The launchers fill the fields it adds to ``EngineSection``."""

    role = "engine"
    command = ["engine"]
    kind = "service"

    def admin_token_use(self) -> AdminTokenUse:
        # A standalone server checks only a token that its operator supplies: a token the launcher made would lock
        # out every client. A server that requires one fails to start without it.
        return AdminTokenUse(checks=self.server.admin_token_var, optional=True)

    @property
    def group_spans_nodes(self) -> bool:
        """Whether the engine's servers form one expert parallel group over several nodes."""
        vllm = self.vllm
        return (
            self.server_per_rank
            and vllm.enable_expert_parallel
            and vllm.data_parallel_size > vllm.data_parallel_size_local
        )

    def ports(self, placement: Placement) -> list[LaunchPort]:
        servers = self.vllm.data_parallel_size_local if self.server_per_rank else 1
        ports = [LaunchPort(name="http", port=self.server.port, count=servers, metrics=True)]
        if self.pd_kv_transfer is not None:
            ports.append(LaunchPort(name="nixl-side-channel", port=NIXL_SIDE_CHANNEL_BASE_PORT, count=servers))
        if self.vllm.load_format == "modelexpress":
            vllm = self.vllm
            ranks = vllm.data_parallel_size_local or vllm.data_parallel_size
            gpus = ranks * vllm.tensor_parallel_size * vllm.pipeline_parallel_size
            for name, port in MODELEXPRESS_BASE_PORTS.items():
                ports.append(LaunchPort(name=name.lower().replace("_", "-"), port=port, count=gpus))
        if self.group_spans_nodes:
            # The first node of the group runs its coordinator.
            ports.append(LaunchPort(name="data-parallel-rpc", port=self.vllm.data_parallel_rpc_port, nodes="first"))
        if isinstance(self.kv_cache_offload, MooncakeKVCacheOffloadConfig):
            # The node starts one client per NUMA node of its RDMA NICs, which only the node knows: list the most.
            ports.append(LaunchPort(name="mooncake-client", port=MOONCAKE_CLIENT_PORT, count=MOONCAKE_MAX_CLIENTS))
        return ports

    def replaceable(self) -> bool:
        # The orchestrator gives a paused engine the current policy.
        return self.starts_paused

    weight_broadcast: EngineWeightBroadcastConfig = EngineWeightBroadcastConfig()
    """Transport the engine receives updated weights over. It selects the vLLM worker extension."""

    starts_paused: bool = False
    """Queue requests until the first weight update. An engine of an RL run loads the launch checkpoint, also when it
    restarts mid-run, and must not sample from it before the orchestrator has given it the current policy."""

    pd_kv_transfer: PDKVTransferConfig | None = None
    """NIXL KV transfer to the other role of a disaggregated deployment. The launcher sets it on the prefill and
    decode engines. None for an engine that is not part of a disaggregated deployment."""

    server_per_rank: bool = False
    """Run one API server process per local data parallel rank, each on its own ``tensor_parallel_size`` GPUs and
    on ``server.port + k``, behind the router. The process of each node starts its node's servers and finds the
    other nodes of the engine in ``PRL_HOSTS``. False runs one API server process for all of the node's ranks."""

    def endpoints(self, component: str, role: Literal["prefill", "decode"] | None = None) -> EngineEndpoints:
        """The API servers that the engine ``component`` runs on each of its nodes."""
        servers = self.vllm.data_parallel_size_local if self.server_per_rank else 1
        return EngineEndpoints(
            component=component, role=role, port=self.server.port, servers_per_node=servers, host=self.server.host
        )

    @model_validator(mode="after")
    def auto_setup_layout(self):
        """The launchers size each engine's data parallelism; an engine config written by hand runs the sizes it
        gives."""
        set_engine_layout(self.vllm, engine_layout(self.vllm))
        return self

    @model_validator(mode="after")
    def validate_server_per_rank(self):
        if self.server_per_rank and self.vllm.data_parallel_size_local is None:
            raise ValueError("server_per_rank needs vllm.data_parallel_size_local: the ranks, and servers, per node.")
        return self

    @model_validator(mode="after")
    def validate_weight_transfer_servers(self):
        """In-memory weight transfer waits for every worker, and vLLM starts ``api_server_count *
        tensor_parallel_size`` workers per node, so fewer API servers than local ranks deadlock it. LoRA runs one API
        server, a vLLM limit."""
        vllm = self.vllm
        local_ranks = vllm.data_parallel_size_local or vllm.data_parallel_size
        if self.weight_broadcast.type != "filesystem" and not vllm.enable_lora and vllm.api_server_count < local_ranks:
            raise ValueError(
                f"inference.vllm.api_server_count ({vllm.api_server_count}) is below the engine's {local_ranks} "
                f"local data parallel ranks, which deadlocks the {self.weight_broadcast.type} weight transfer. "
                "Remove it to start one API server per rank."
            )
        return self

    def build_kv_transfer_config(self) -> dict[str, Any] | None:
        """Build the single vLLM ``kv_transfer_config`` from the transfer, offload and HiSparse connectors.

        Disaggregated P/D always uses NIXL for prefill→decode transfer. KV cache offload and
        HiSparse (if configured) contribute their own connectors. Several connectors are composed
        via ``MultiConnector``. Returns None when none applies.
        """
        connectors: list[dict[str, Any]] = []
        pd = self.pd_kv_transfer
        bidirectional = pd.bidirectional if pd is not None else None
        spill = bidirectional.spill_to_store if bidirectional is not None else None
        if pd is not None:
            nixl_extra: dict[str, Any] = {"num_threads": 1}
            if bidirectional is not None:
                nixl_extra |= {
                    "bidirectional_kv_xfer": True,
                    "decoder_kv_blocks_ttl": bidirectional.decode_blocks_ttl_s,
                }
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
            elif pd is not None and connector["kv_connector"] == "MooncakeStoreConnector":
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
        {
            "chat_template",
            "tool_call_parser",
            "reasoning_parser",
            "lora_target_modules",
            "quantization",
            "rope_scaling",
            "tokenizer",
            "load_format",
            "speculative_config",
            "quantization_config",
            "moe_backend",
            "data_parallel_rank",
            "data_parallel_address",
        }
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

        # INTELLECT-4 uses its own turn format even though vLLM detects DeepSeek V4 from the architecture.
        if self.vllm.tool_call_parser == "intellect4":
            if "tokenizer_mode" not in extra_fields:
                namespace.tokenizer_mode = "intellect4"
            if "tool_parser_plugin" not in extra_fields:
                namespace.tool_parser_plugin = "prime_rl.inference.vllm.intellect4"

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

        # vLLM's SWA bounded replay (DeepSeek-V4.1) prefills later layers on each request's last
        # window only, so the first tokens of that window get approximate states the trainer
        # never computes. Always compute every window exactly.
        namespace.swa_bounded_replay = False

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

        # With the Hub offline, vLLM would name the model by its cache path, which ModelExpress rejects.
        # The LoRA adapter is registered under the model name clients send, and vLLM rejects
        # an adapter named like a served base model, so serve the base under another name.
        if "served_model_name" not in extra_fields:
            model = self.vllm.model
            namespace.served_model_name = [f"{model}-base" if self.vllm.enable_lora else model]

        kv_transfer_config = self.build_kv_transfer_config()
        if kv_transfer_config is not None:
            namespace.kv_transfer_config = kv_transfer_config

        default_moe_backend = os.environ.get("PRL_DEFAULT_MOE_BACKEND")
        if default_moe_backend and self.vllm.moe_backend is None:
            namespace.moe_backend = default_moe_backend

        return namespace


def set_max_lora_rank(vllm: VllmConfig, rank: int) -> None:
    """Serve adapters of the trainer's LoRA ``rank``. An explicit larger ``max_lora_rank`` stays."""
    if vllm.max_lora_rank is not None:
        if vllm.max_lora_rank < rank:
            raise ValueError(
                f"inference.vllm.max_lora_rank ({vllm.max_lora_rank}) is below the trainer's LoRA rank ({rank}). "
                "Remove it to inherit the LoRA rank."
            )
        return
    vllm.max_lora_rank = rank


MODEL_NAME_DRAFT_METHODS = ("mtp", "dspark")


def setup_dummy_load(engine: EngineSection, dummy: bool) -> None:
    """With ``dummy``, the server starts with placeholder weights (``load_format = "dummy"``), which the trainer's
    startup broadcast replaces, unless ``load_format`` is set explicitly. That is the case when the trainer's weights
    are not HF weights stored at ``model.name``: a ``scratch`` init, known from the config, or a checkpoint step
    directory as ``model.name``, which the inference server detects since only it is sure to see the path. HF weights
    still load from disk: vLLM checks that a load from disk writes every weight, but no weight transfer checks that the
    trainer's update does, so a weight the update misses keeps its pretrained value instead of a placeholder.

    Under a dummy-loaded target, a speculative draft with its own ``model`` still loads it from disk, except a
    ``draft_model`` draft, which vLLM loads with the target's load format. A draft that reads its weights from
    ``model.name`` (MTP, DSpark without a ``model``) gets none."""
    if dummy and engine.vllm.load_format is None:
        engine.vllm.load_format = "dummy"
    if engine.vllm.load_format != "dummy":
        return
    # These settings are for reading a checkpoint; vLLM rejects them with placeholder weights
    if "model_loader_extra_config" in (engine.vllm.model_extra or {}):
        engine.vllm.model_loader_extra_config = None
    for draft in engine.speculative_configs:
        draft_keys = {key.replace("-", "_") for key in draft}
        # vLLM treats a draft with a model but no method as a draft_model draft
        method = str(draft.get("method") or ("draft_model" if "model" in draft_keys else None))
        if method == "draft_model":
            raise ValueError(
                'vLLM loads a speculative_config method "draft_model" draft with the target\'s load format, here '
                'dummy: use a method such as "eagle3", or load the target from disk (HF weights at model.name with model.init.type = "pretrained", or an explicit vllm.load_format)'
            )
        if "model" in draft_keys:
            if "draft_load_config" not in draft_keys:
                draft["draft_load_config"] = {"load_format": "auto"}
            continue
        if method in MODEL_NAME_DRAFT_METHODS or method.endswith("_mtp"):
            raise ValueError(
                f'speculative_config method "{method}" reads its draft weights from model.name, which a dummy-loaded '
                'server does not load: set speculative_config.model to a draft checkpoint, or load the target from disk (HF weights at model.name with model.init.type = "pretrained", or an explicit vllm.load_format)'
            )
