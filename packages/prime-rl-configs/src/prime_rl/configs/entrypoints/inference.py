from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from prime_rl.configs.components.engine import (
    DisaggregatedInferenceDeploymentConfig,
    EngineConfig,
    EngineSection,
    InferenceDeploymentConfig,
    KVCacheOffloadConfig,
    SingleNodeInferenceDeploymentConfig,
    prefill_uses_deepep_high_throughput,
)
from prime_rl.configs.components.router import RouterBackendConfig, VllmRouterConfig
from prime_rl.configs.entrypoints.base import EntrypointConfig
from prime_rl.configs.shared import SlurmConfig
from prime_rl.utils.config import default_output_dir, find_package_resource


class ServingSection(EngineSection):
    """One engine behind a router on one node: the ``[inference]`` block of ``sft``."""

    router: RouterBackendConfig | None = Field(default_factory=VllmRouterConfig)
    """Router fronting the engine(s). Every deployment runs a single global router as the client-facing endpoint on ``server.port``, with the engines listening on ``backend_port``. Set to ``None`` to run a bare engine on ``server.port`` without a router (the SLURM launchers do this for per-rank engine processes; the sbatch script starts the router)."""

    backend_port: int = 8100
    """Port for the vLLM engine(s) behind the router. Defaults to ``server.port + 100``. Multi-node deployments start one engine per local DP rank at ``backend_port + rank``."""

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
        if self.router is not None and "backend_port" not in self.model_fields_set:
            self.backend_port = self.server.port + 100
        return self


class InferenceSection(ServingSection):
    """The ``[inference]`` block of ``rl``: a served model and its deployment."""

    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()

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


class InferenceConfig(InferenceSection, EngineConfig, EntrypointConfig):
    """Serve a model: a router fronting one engine locally, or a multi-node or P/D deployment on SLURM."""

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
    def auto_setup_pd_kv_transfer(self):
        if self.deployment.type == "disaggregated":
            self.use_pd_kv_transfer = True
            if self.deployment.bidirectional_kv_transfer is not None:
                self.pd_decode_blocks_ttl_s = self.deployment.bidirectional_kv_transfer.decode_blocks_ttl_s
                self.pd_spill_to_store = self.deployment.bidirectional_kv_transfer.spill_to_store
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
