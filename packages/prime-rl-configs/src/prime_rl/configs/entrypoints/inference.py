from pathlib import Path
from typing import Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    default_output_dir,
)
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.components.engine import EngineConfig, EngineSection, EngineWeightBroadcastConfig
from prime_rl.configs.components.engine.deployment import (
    DisaggregatedInferenceDeploymentConfig,
    InferenceDeploymentConfig,
    PDKVTransferConfig,
    SingleNodeInferenceDeploymentConfig,
    prefill_uses_deepep_high_throughput,
)
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig
from prime_rl.configs.components.router import RouterBackendConfig, RouterConfig, VllmRouterConfig
from prime_rl.utils.config import find_package_resource

PDRole: TypeAlias = Literal["prefill", "decode"]


class ServingSection(EngineSection):
    """One engine behind a router on one node: the ``[inference]`` block of ``sft``."""

    router: RouterBackendConfig | None = Field(default_factory=VllmRouterConfig)
    """Router fronting the engine(s). Every deployment runs a single global router as the client-facing endpoint on ``server.port``, with the engines listening on ``backend_port``. Set to ``None`` to run a bare engine on ``server.port`` without a router (the SLURM launchers do this for per-rank engine processes; the sbatch script starts the router)."""

    backend_port: int | None = None
    """Port for the vLLM engine(s) behind the router. None uses ``server.port + 100``. Multi-node deployments start one engine per local DP rank at ``backend_port + rank``."""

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
    def auto_setup_backend_port(self):
        if self.backend_port is None:
            self.backend_port = self.server.port + 100
        return self

    def engine_config(self, weight_broadcast: str = "filesystem", **wired: Any) -> EngineConfig:
        """The engine process's config. Behind a router, the engine listens on ``backend_port``."""
        config = build_component_config(EngineConfig, self, weight_broadcast={"type": weight_broadcast}, **wired)
        if self.router is not None:
            config.server.port = self.backend_port
        return config

    def router_config(self, local: bool = True) -> RouterConfig | None:
        """The router process's config, or None without a vllm-router. A ``local`` router fronts the one engine
        on its host. A router for engines on other nodes binds every interface, and its launcher passes the
        engine URLs on the command line once it knows the hosts."""
        if not isinstance(self.router, VllmRouterConfig):
            return None
        host = (self.server.host or "0.0.0.0") if local else "0.0.0.0"
        worker_host = "localhost" if host == "0.0.0.0" else host
        return RouterConfig(
            router=self.router,
            host=host,
            port=self.server.port,
            worker_urls=[f"http://{worker_host}:{self.backend_port}"] if local else [],
            intra_node_data_parallel_size=(self.vllm.data_parallel_size_local or self.vllm.data_parallel_size)
            if local
            else 1,
            prometheus_port=self.server.port + 21000,
        )


class InferenceSection(ServingSection):
    """The ``[inference]`` block of ``rl``: a served model and its deployment."""

    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()
    """Deployment of the engines: one node, several nodes, or disaggregated prefill and decode."""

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
    def auto_setup_disaggregated(self):
        """Auto-configure inference for disaggregated P/D: enable EP and compute DP."""
        if self.deployment.type == "disaggregated":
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

    @property
    def vllm_overrides(self) -> list[dict[str, Any]]:
        overrides = super().vllm_overrides
        if isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            overrides += [self.deployment.prefill_vllm_overrides, self.deployment.decode_vllm_overrides]
        return overrides

    def engine_config(self, weight_broadcast: str = "filesystem", role: PDRole | None = None) -> EngineConfig:
        """The engine process's config. A disaggregated deployment runs one engine config per ``role``."""
        if not isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            if role is not None:
                raise ValueError(f"Only a disaggregated deployment has a {role} engine.")
            return super().engine_config(weight_broadcast)
        if role is None:
            raise ValueError("A disaggregated deployment runs a prefill and a decode engine: pass the role.")
        deployment = self.deployment
        config = super().engine_config(
            weight_broadcast,
            kv_cache_offload=self.kv_cache_offload_by_role[role],
            hisparse=self.hisparse if role == "decode" else None,
        )
        config.pd_kv_transfer = PDKVTransferConfig(bidirectional=deployment.bidirectional_kv_transfer)
        role_nodes = deployment.prefill_nodes_per_replica if role == "prefill" else deployment.decode_nodes_per_replica
        dp_local = config.vllm.data_parallel_size_local or config.vllm.data_parallel_size
        config.vllm.data_parallel_size = role_nodes * dp_local
        config.vllm.data_parallel_size_local = dp_local
        if not config.vllm.enable_lora:
            config.vllm.api_server_count = dp_local
        if role == "prefill":
            config.server.port = deployment.prefill_port
            if (
                deployment.bidirectional_kv_transfer is not None
                and "kv_load_failure_policy" not in self.model_fields_set
            ):
                config.kv_load_failure_policy = "recompute"
            role_vllm: dict[str, Any] = {"all2all_backend": "deepep_high_throughput"}
            role_vllm.update(deployment.prefill_vllm_overrides)
            role_env: dict[str, str] = {}
            if prefill_uses_deepep_high_throughput(deployment.prefill_vllm_overrides):
                role_env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
            role_env.update(deployment.prefill_env_vars)
        else:
            config.server.port = deployment.decode_port
            role_vllm = {
                "all2all_backend": "deepep_low_latency",
                "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            }
            role_vllm.update(deployment.decode_vllm_overrides)
            role_env = dict(deployment.decode_env_vars)
        for key, value in role_vllm.items():
            setattr(config.vllm, key.replace("-", "_"), value)
        config.env_vars = {**config.env_vars, **role_env}
        return config

    def engine_configs(self, weight_broadcast: str = "filesystem") -> dict[str, EngineConfig]:
        """The engine component configs: ``engine``, or ``engine-prefill`` and ``engine-decode``."""
        if isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            return {f"engine-{role}": self.engine_config(weight_broadcast, role) for role in ("prefill", "decode")}
        return {"engine": self.engine_config(weight_broadcast)}

    def engine_placement(self, replicas: int, nodes: int, gpus_per_node: int) -> dict[str, Placement]:
        """Where the engines of ``engine_configs`` run: ``replicas`` copies of a deployment on ``nodes`` nodes.
        Disaggregated roles take their node counts from ``deployment``."""
        deployment = self.deployment
        if isinstance(deployment, DisaggregatedInferenceDeploymentConfig):
            return {
                "engine-prefill": Placement(
                    replicas=replicas * deployment.num_prefill_replicas,
                    nodes=deployment.prefill_nodes_per_replica,
                    gpus_per_node=gpus_per_node,
                ),
                "engine-decode": Placement(
                    replicas=replicas * deployment.num_decode_replicas,
                    nodes=deployment.decode_nodes_per_replica,
                    gpus_per_node=gpus_per_node,
                ),
            }
        return {"engine": Placement(replicas=replicas, nodes=nodes, gpus_per_node=gpus_per_node)}

    def router_config(self, local: bool | None = None) -> RouterConfig | None:
        """The router process's config. The router is ``local`` to a single-node deployment."""
        config = super().router_config(self.deployment.type == "single_node" if local is None else local)
        deployment = self.deployment
        if config is not None and isinstance(deployment, DisaggregatedInferenceDeploymentConfig):
            if deployment.bidirectional_kv_transfer is not None:
                config.pd_bidirectional_ttl_s = deployment.bidirectional_kv_transfer.effective_router_ttl_s
        return config


class InferenceConfig(InferenceSection, EntrypointConfig):
    """Serve a model: a router fronting one engine locally, or a multi-node or P/D deployment on SLURM."""

    weight_broadcast: EngineWeightBroadcastConfig = EngineWeightBroadcastConfig()
    """Weight transport the engines accept updates over."""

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
    def auto_setup_slurm_template(self):
        if self.slurm is not None and self.slurm.job_name is None:
            self.slurm.job_name = "inference"
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                self.slurm.template_path = templates_dir / "inference.sbatch.j2"
        return self

    @model_validator(mode="after")
    def validate_components(self):
        """Build every component config, so a config that resolves can always launch."""
        self.components()
        return self

    def components(self) -> dict[str, ComponentConfig]:
        components: dict[str, ComponentConfig] = dict(self.engine_configs(self.weight_broadcast.type))
        router = self.router_config()
        if router is not None:
            components["router"] = router
        return components

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            vllm = self.vllm
            gpus = vllm.tensor_parallel_size * vllm.data_parallel_size * getattr(vllm, "pipeline_parallel_size", 1)
            placement = self.engine_placement(1, 1, gpus)
        else:
            placement = self.engine_placement(1, getattr(deployment, "num_nodes", 1), deployment.gpus_per_node)
        if self.router_config() is not None:
            placement["router"] = Placement()
        return placement
