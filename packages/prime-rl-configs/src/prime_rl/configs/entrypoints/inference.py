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
    with_run_env,
)
from prime_rl.configs.blocks.endpoints import EngineEndpoints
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

PDRole: TypeAlias = Literal["prefill", "decode"]


class ServingSection(EngineSection):
    """One engine behind a router: the ``[inference]`` block of ``sft``."""

    router: RouterBackendConfig | None = VllmRouterConfig()
    """Router fronting the engine(s) on ``server.port``, with engines on ``backend_port``. None serves the engine
    directly on ``server.port``; KV mutations disable the default router on a single node."""

    backend_port: int | None = None
    """Port for the vLLM engine(s) behind the router. None uses ``server.port + 100``. Multi-node deployments start one engine per local DP rank at ``backend_port + rank``."""

    @model_validator(mode="after")
    def validate_llmd_no_routed_experts(self):
        """Reject routed-expert return with the llm-d router (breaks P/D, unverified for multi-node)."""
        if self.router is not None and self.router.type == "llm-d" and self.vllm.enable_return_routed_experts:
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
        self,
        weight_broadcast: str = "filesystem",
        require_admin_token: bool = False,
        server_per_rank: bool = False,
        **wired: Any,
    ) -> EngineConfig:
        """The engine process's config. The engine listens on ``backend_port``, behind the router. A launcher that
        gives the engine an admin token asks it to ``require_admin_token``. An engine sized per node runs a
        ``server_per_rank``."""
        server = dump_resolved_config(self.server)
        server["port"] = self.backend_port if self.router is not None else self.server.port
        if require_admin_token:
            server["require_admin_token"] = True
        server.update(wired.pop("server", {}))
        return build_component_config(
            EngineConfig,
            self,
            weight_broadcast={"type": weight_broadcast},
            server=server,
            server_per_rank=server_per_rank,
            **wired,
        )

    def router_config(self, engines: dict[str, EngineConfig], **wired: Any) -> RouterConfig | None:
        """The router process's config, fronting ``engines`` (keyed like ``components()``)."""
        if self.router is None:
            return None
        if any(engine.server_per_rank for engine in engines.values()):
            ranks_per_url = 1
        else:
            (engine,) = engines.values()
            ranks_per_url = engine.vllm.data_parallel_size_local or engine.vllm.data_parallel_size
        return RouterConfig(
            router=self.router,
            host=self.server.host or "0.0.0.0",
            port=self.server.port,
            engines=engine_endpoints(engines),
            intra_node_data_parallel_size=ranks_per_url,
            prometheus_port=self.server.port + 21000,
            **wired,
        )


def engine_endpoints(engines: dict[str, EngineConfig]) -> list[EngineEndpoints]:
    """The API servers of ``engines``, keyed like ``components()``."""
    roles: dict[str, PDRole] = {"engine-prefill": "prefill", "engine-decode": "decode"}
    return [engine.endpoints(key, roles.get(key)) for key, engine in engines.items()]


class InferenceSection(ServingSection):
    """The ``[inference]`` block of ``rl``, ``sft`` and ``pretrain``: a served model and its deployment."""

    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()
    """Deployment of one replica of the engines: one node, several nodes, or disaggregated prefill and decode."""

    @model_validator(mode="after")
    def validate_kv_mutation_deployment(self):
        if self.enable_kv_mutations:
            if self.deployment.type == "disaggregated":
                raise ValueError(
                    "inference.enable_kv_mutations is not supported with disaggregated P/D deployments "
                    "(KV mutations operate in-place on engine GPU blocks)."
                )
            if self.deployment.type == "single_node" and "router" not in self.model_fields_set:
                self.router = None
        if self.router is None and self.deployment.type != "single_node":
            raise ValueError("Multi-node and disaggregated deployments require a router.")
        return self

    @property
    def nodes_per_replica(self) -> int:
        return 1 if self.deployment.type == "single_node" else self.deployment.num_nodes

    def fit_replica_engines(self, gpus_per_node: int) -> None:
        """Size the engines of a replica on several nodes. An expert-parallel engine spans the replica's nodes;
        otherwise each node runs an engine of its own."""
        self.fit_engines(gpus_per_node, nodes=self.nodes_per_replica if self.vllm.enable_expert_parallel else 1)

    def reject_num_replicas(self) -> None:
        """``rl``, ``sft`` and ``pretrain`` set the replicas of their inference themselves."""
        if self.deployment.type == "multi_node" and self.deployment.num_replicas != 1:
            raise ValueError(
                "inference.deployment.num_replicas is for the inference entrypoint only. A run on several nodes takes "
                "its inference replicas from deployment.num_infer_nodes, the total of all replicas."
            )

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
        self,
        weight_broadcast: str = "filesystem",
        require_admin_token: bool = False,
        role: PDRole | None = None,
        server_per_rank: bool | None = None,
    ) -> EngineConfig:
        """The engine process's config. A disaggregated deployment runs one engine config per ``role``, each with a
        server per rank. Another engine runs a ``server_per_rank`` when it is sized per node; None takes it from
        ``deployment``."""
        if not isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            if role is not None:
                raise ValueError(f"Only a disaggregated deployment has a {role} engine.")
            if server_per_rank is None:
                server_per_rank = self.deployment.type == "multi_node"
            return super().engine_config(weight_broadcast, require_admin_token, server_per_rank)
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
            server_per_rank=True,
            kv_cache_offload=self.kv_cache_offload_by_role[role],
            hisparse=self.hisparse if role == "decode" else None,
            pd_kv_transfer=PDKVTransferConfig(
                bidirectional=deployment.bidirectional_kv_transfer, nic_affinity=deployment.nixl_nic_affinity
            ),
            server={"port": port},
            vllm=vllm,
            env_vars={**self.env_vars, **role_env},
            **wired,
        )

    def engine_configs(
        self,
        weight_broadcast: str = "filesystem",
        require_admin_token: bool = False,
        server_per_rank: bool | None = None,
    ) -> dict[str, EngineConfig]:
        """The engine component configs: ``engine``, or ``engine-prefill`` and ``engine-decode``."""
        if isinstance(self.deployment, DisaggregatedInferenceDeploymentConfig):
            return {
                f"engine-{role}": self.engine_config(weight_broadcast, require_admin_token, role)
                for role in ("prefill", "decode")
            }
        return {"engine": self.engine_config(weight_broadcast, require_admin_token, server_per_rank=server_per_rank)}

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

    def replica_placement(self, nodes: int, gpus_per_node: int) -> dict[str, Placement]:
        """Where the engines run on ``nodes`` inference nodes: a copy of the deployment per replica."""
        return self.engine_placement(max(nodes // self.nodes_per_replica, 1), self.nodes_per_replica, gpus_per_node)

    def mooncake_master_config(self) -> MooncakeMasterConfig | None:
        """The Mooncake master process's config, or None unless Mooncake KV offload is enabled."""
        return mooncake_master_config(self.kv_cache_offload_by_role)

    def router_config(self, engines: dict[str, EngineConfig]) -> RouterConfig | None:
        deployment = self.deployment
        wired: dict[str, Any] = {}
        if isinstance(deployment, DisaggregatedInferenceDeploymentConfig):
            if deployment.bidirectional_kv_transfer:
                wired["pd_bidirectional_ttl_s"] = deployment.bidirectional_kv_transfer.effective_router_ttl_s
            if isinstance(self.router, LlmdRouterConfig):
                wired["decode_port"] = deployment.decode_port
        return super().router_config(engines, **wired)


class InferenceConfig(InferenceSection, EntrypointConfig):
    """Serve a model: a router fronting one engine locally, or a multi-node or P/D deployment on SLURM."""

    entrypoint = "inference"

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
        """A single-node engine runs the sizes of its config. A multi-node deployment is one replica."""
        if self.deployment.type == "single_node":
            self.fit_engines()
        elif self.deployment.type == "multi_node":
            self.fit_replica_engines(self.deployment.gpus_per_node)
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_job_name(self):
        if self.slurm is not None and self.slurm.job_name is None:
            self.slurm.job_name = "inference"
        return self

    @model_validator(mode="after")
    def validate_components(self):
        """Build every component config, so a config that resolves can always launch."""
        self.components()
        return self

    def components(self) -> dict[str, ComponentConfig]:
        engines = self.engine_configs(self.weight_broadcast.type)
        router = self.router_config(engines)
        services: dict[str, ComponentConfig] = {"router": router} if router is not None else {}
        mooncake = self.mooncake_master_config()
        if mooncake is not None:
            services["mooncake"] = mooncake
        # The engines already carry env_vars; every other process of the deployment gets them too.
        return {**engines, **with_run_env(services, self.env_vars)}

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            vllm = self.vllm
            gpus = vllm.tensor_parallel_size * vllm.data_parallel_size * vllm.pipeline_parallel_size
            placement = self.engine_placement(1, 1, gpus)
        else:
            replicas = deployment.num_replicas if deployment.type == "multi_node" else 1
            placement = self.replica_placement(replicas * deployment.num_nodes, deployment.gpus_per_node)
        first = next(iter(placement))
        if self.mooncake_master_config() is not None:
            placement["mooncake"] = Placement(colocate=[first])
        if self.router is not None:
            placement["router"] = Placement(colocate=[first])
        return placement
