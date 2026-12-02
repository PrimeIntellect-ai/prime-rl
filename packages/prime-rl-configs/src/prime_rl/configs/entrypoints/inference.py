import os
from argparse import Namespace
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from prime_rl.configs.components.engine import (
    DisaggregatedInferenceDeploymentConfig,
    HiSparseConfig,
    InferenceDeploymentConfig,
    KVCacheOffloadConfig,
    NativeKVCacheOffloadConfig,
    ServerConfig,
    SingleNodeInferenceDeploymentConfig,
    SpillToStoreConfig,
    VllmConfig,
    WeightBroadcastConfig,
    prefill_uses_deepep_high_throughput,
)
from prime_rl.configs.components.router import RouterBackendConfig, VllmRouterConfig
from prime_rl.configs.entrypoints.base import EntrypointConfig
from prime_rl.configs.shared import EnvVars, LogConfig, SlurmConfig
from prime_rl.utils.config import default_output_dir, find_package_resource


class InferenceConfig(EntrypointConfig):
    server: ServerConfig = ServerConfig()

    router: RouterBackendConfig | None = Field(default_factory=VllmRouterConfig)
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
        role_nodes = (
            self.deployment.prefill_nodes_per_replica if role == "prefill" else self.deployment.decode_nodes_per_replica
        )
        dp_local = config.vllm.data_parallel_size_local or config.vllm.data_parallel_size
        config.vllm.data_parallel_size = role_nodes * dp_local
        config.vllm.data_parallel_size_local = dp_local
        if not config.vllm.enable_lora:
            config.vllm.api_server_count = dp_local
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

        default_moe_backend = os.environ.get("PRL_DEFAULT_MOE_BACKEND")
        if default_moe_backend and getattr(namespace, "moe_backend", None) is None:
            namespace.moe_backend = default_moe_backend

        return namespace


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
