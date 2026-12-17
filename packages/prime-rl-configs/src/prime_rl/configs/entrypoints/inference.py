from pathlib import Path
from typing import Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    default_output_dir,
    dump_resolved_config,
)
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.components.engine import EngineConfig, EngineSection, EngineWeightBroadcastConfig
from prime_rl.configs.components.engine.deployment import (
    DisaggregatedInferenceDeploymentConfig,
    InferenceDeploymentConfig,
    PDKVTransferConfig,
    PDSidecarConfig,
    SingleNodeInferenceDeploymentConfig,
    prefill_uses_deepep_high_throughput,
)
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig
from prime_rl.configs.components.mooncake import MooncakeMasterConfig, mooncake_master_config
from prime_rl.configs.components.router import LlmdRouterConfig, RouterBackendConfig, RouterConfig, VllmRouterConfig
from prime_rl.utils.config import find_package_resource

PDRole: TypeAlias = Literal["prefill", "decode"]


class ServingSection(EngineSection):
    """One engine behind a router: the ``[inference]`` block of ``sft``."""

    router: RouterBackendConfig = VllmRouterConfig()
    """Router fronting the engine(s). Every deployment runs one router as the client-facing endpoint on ``server.port``, with the engines listening on ``backend_port``."""

    backend_port: int | None = None
    """Port for the vLLM engine(s) behind the router. None uses ``server.port + 100``. Multi-node deployments start one engine per local DP rank at ``backend_port + rank``."""

    @model_validator(mode="after")
    def validate_llmd_no_routed_experts(self):
        """Reject routed-expert return with the llm-d router (breaks P/D, unverified for multi-node)."""
        if self.router.type == "llm-d" and self.vllm.enable_return_routed_experts:
            raise ValueError(
                "The llm-d router backend does not support routed-expert return "
                "(inference.vllm.enable_return_routed_experts, which trainer.enable_router_replay turns on): it "
                "breaks P/D and is unverified for multi-node. Use router type 'vllm-router' for routed-expert runs."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_backend_port(self):
        if self.backend_port is None:
            self.backend_port = self.server.port + 100
        return self

    def engine_config(
        self, weight_broadcast: str = "filesystem", require_admin_token: bool = False, **wired: Any
    ) -> EngineConfig:
        """The engine process's config. The engine listens on ``backend_port``, behind the router. A launcher that
        gives the engine an admin token asks it to ``require_admin_token``."""
        server = dump_resolved_config(self.server)
        server["port"] = self.backend_port
        if require_admin_token:
            server["require_admin_token"] = True
        server.update(wired.pop("server", {}))
        return build_component_config(
            EngineConfig, self, weight_broadcast={"type": weight_broadcast}, server=server, **wired
        )

    def router_config(self, local: bool = True, **wired: Any) -> RouterConfig:
        """The router process's config. A ``local`` router fronts the one engine on its host. A router for
        engines on other nodes binds every interface, and its launcher passes the engine URLs on the command
        line once it knows the hosts."""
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
            **wired,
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
        if self.router.type != "vllm-router":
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
    def validate_pd_sidecar_ports(self):
        """Each decode engine rank and its llm-d pd-sidecar listen on their own port."""
        if self.deployment.type != "disaggregated" or not isinstance(self.router, LlmdRouterConfig):
            return self
        ranks = self.deployment.gpus_per_node // self.vllm.tensor_parallel_size
        if abs(self.router.decode_sidecar_port - self.deployment.decode_port) < ranks:
            raise ValueError(
                f"router.decode_sidecar_port ({self.router.decode_sidecar_port}) must be at least {ranks} ports away "
                f"from deployment.decode_port ({self.deployment.decode_port}): each of the {ranks} decode ranks on "
                "a node listens on its own engine and sidecar port."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_disaggregated(self):
        """Each node of a disaggregated deployment runs one node's ranks of its role's engine. The role builder
        spans them over the role's nodes."""
        if self.deployment.type == "disaggregated":
            self.fit_engines(self.deployment.gpus_per_node)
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
    def speculative_configs(self) -> list[dict[str, Any]]:
        drafts = super().speculative_configs
        if isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            for overrides in (self.deployment.prefill_vllm_overrides, self.deployment.decode_vllm_overrides):
                drafts += [
                    value for key, value in overrides.items() if key.replace("-", "_") == "speculative_config" and value
                ]
        return drafts

    def engine_config(
        self, weight_broadcast: str = "filesystem", require_admin_token: bool = False, role: PDRole | None = None
    ) -> EngineConfig:
        """The engine process's config. A disaggregated deployment runs one engine config per ``role``."""
        if not isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            if role is not None:
                raise ValueError(f"Only a disaggregated deployment has a {role} engine.")
            return super().engine_config(weight_broadcast, require_admin_token)
        if role is None:
            raise ValueError("A disaggregated deployment runs a prefill and a decode engine: pass the role.")
        deployment = self.deployment
        role_nodes = deployment.prefill_nodes_per_replica if role == "prefill" else deployment.decode_nodes_per_replica
        dp_local = self.vllm.data_parallel_size_local or self.vllm.data_parallel_size
        vllm = {
            **dump_resolved_config(self.vllm),
            "data_parallel_size": role_nodes * dp_local,
            "data_parallel_size_local": dp_local,
        }
        if not self.vllm.enable_lora:
            vllm["api_server_count"] = dp_local
        wired: dict[str, Any] = {}
        if role == "prefill":
            port = deployment.prefill_port
            if deployment.bidirectional_kv_transfer is not None and self.kv_load_failure_policy is None:
                wired["kv_load_failure_policy"] = "recompute"
            role_vllm: dict[str, Any] = {"all2all_backend": "deepep_high_throughput"}
            role_vllm.update(deployment.prefill_vllm_overrides)
            role_env: dict[str, str] = {}
            if prefill_uses_deepep_high_throughput(deployment.prefill_vllm_overrides):
                role_env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
            role_env.update(deployment.prefill_env_vars)
        else:
            port = deployment.decode_port
            role_vllm = {
                "all2all_backend": "deepep_low_latency",
                "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            }
            role_vllm.update(deployment.decode_vllm_overrides)
            role_env = dict(deployment.decode_env_vars)
            if isinstance(self.router, LlmdRouterConfig):
                wired["pd_sidecar"] = PDSidecarConfig(port_offset=self.router.decode_sidecar_port - port)
        vllm.update({key.replace("-", "_"): value for key, value in role_vllm.items()})
        return super().engine_config(
            weight_broadcast,
            require_admin_token,
            kv_cache_offload=self.kv_cache_offload_by_role[role],
            hisparse=self.hisparse if role == "decode" else None,
            pd_kv_transfer=PDKVTransferConfig(bidirectional=deployment.bidirectional_kv_transfer),
            server={"port": port},
            vllm=vllm,
            env_vars={**self.env_vars, **role_env},
            **wired,
        )

    def engine_configs(
        self, weight_broadcast: str = "filesystem", require_admin_token: bool = False
    ) -> dict[str, EngineConfig]:
        """The engine component configs: ``engine``, or ``engine-prefill`` and ``engine-decode``."""
        if isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            return {
                f"engine-{role}": self.engine_config(weight_broadcast, require_admin_token, role)
                for role in ("prefill", "decode")
            }
        return {"engine": self.engine_config(weight_broadcast, require_admin_token)}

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

    def mooncake_master_config(self) -> MooncakeMasterConfig | None:
        """The Mooncake master process's config, or None unless Mooncake KV offload is enabled."""
        return mooncake_master_config(self.kv_cache_offload_by_role)

    def router_config(self, local: bool | None = None) -> RouterConfig:
        """The router process's config. The router is ``local`` to a single-node deployment."""
        deployment = self.deployment
        wired: dict[str, Any] = {}
        if isinstance(deployment, DisaggregatedInferenceDeploymentConfig):
            if deployment.bidirectional_kv_transfer:
                wired["pd_bidirectional_ttl_s"] = deployment.bidirectional_kv_transfer.effective_router_ttl_s
            if isinstance(self.router, LlmdRouterConfig):
                wired["decode_port"] = deployment.decode_port
        return super().router_config(deployment.type == "single_node" if local is None else local, **wired)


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
    def auto_setup_layout(self):
        """An expert-parallel engine of a multi-node deployment spans the nodes of its replica. Any other engine
        outside a disaggregated deployment runs the sizes of its config."""
        deployment = self.deployment
        if deployment.type == "multi_node" and self.vllm.enable_expert_parallel:
            self.fit_engines(deployment.gpus_per_node, nodes=deployment.nodes_per_replica)
        elif deployment.type != "disaggregated":
            self.fit_engines()
        return self

    @model_validator(mode="after")
    def validate_nodes_per_replica(self):
        if self.deployment.type == "multi_node" and self.deployment.nodes_per_replica > 1:
            if not self.vllm.enable_expert_parallel:
                raise ValueError(
                    "deployment.nodes_per_replica > 1 requires inference.vllm.enable_expert_parallel: only an "
                    "expert-parallel engine spans several nodes."
                )
        return self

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
        components: dict[str, ComponentConfig] = {
            **self.engine_configs(self.weight_broadcast.type),
            "router": self.router_config(),
        }
        mooncake = self.mooncake_master_config()
        if mooncake is not None:
            components["mooncake"] = mooncake
        return components

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            vllm = self.vllm
            gpus = vllm.tensor_parallel_size * vllm.data_parallel_size * vllm.pipeline_parallel_size
            placement = self.engine_placement(1, 1, gpus)
        else:
            placement = self.engine_placement(1, getattr(deployment, "num_nodes", 1), deployment.gpus_per_node)
        if self.mooncake_master_config() is not None:
            placement["mooncake"] = Placement()
        placement["router"] = Placement()
        return placement
