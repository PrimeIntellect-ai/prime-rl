import warnings
from typing import Annotated, TypeAlias
from urllib.parse import urlparse

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    copy_validated,
    dump_resolved_config,
)
from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.configs.blocks.client import has_default_base_url
from prime_rl.configs.blocks.deployment import BaseMultiNodeDeploymentConfig, BaseSingleNodeDeploymentConfig
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.blocks.weight_broadcast import (
    FileSystemWeightBroadcastConfig,
    NCCLWeightBroadcastSection,
    weight_broadcast_config,
)
from prime_rl.configs.components.engine import (
    EngineConfig,
    set_max_lora_rank,
    setup_dummy_load,
)
from prime_rl.configs.components.env_worker_pool import EnvWorkerPoolConfig, env_worker_pool_config, env_worker_pool_key
from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig, modelexpress_server_config
from prime_rl.configs.components.mooncake import MooncakeMasterConfig, mooncake_master_config
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection
from prime_rl.configs.components.trainer.model import FROZEN_ENGRAM_MODELEXPRESS_ERROR
from prime_rl.configs.entrypoints.inference import ServingSection
from prime_rl.utils.config import find_package_resource


class SupervisedSingleNodeDeploymentConfig(BaseSingleNodeDeploymentConfig):
    """Run the trainer, and the inference server of online evals, on one node."""

    num_infer_gpus: int = Field(0, ge=0)
    """GPUs of the inference server of online evals. Without online evals nothing uses them, so the
    default is none; a run with an [inference] block for its evals sets it."""

    @model_validator(mode="after")
    def validate_gpu_count(self):
        if self.num_train_gpus > self.gpus_per_node:
            raise ValueError(f"num_train_gpus ({self.num_train_gpus}) exceeds gpus_per_node ({self.gpus_per_node}).")
        return self


class SupervisedMultiNodeDeploymentConfig(BaseMultiNodeDeploymentConfig):
    """Run the trainer, and the inference of online evals, on several nodes as one SLURM job."""

    num_infer_nodes: int = Field(0, ge=0)
    """Inference nodes for online evals. These nodes share one SLURM allocation with the
    trainer nodes."""

    infer_nodes_per_replica: int = Field(1, ge=1)
    """Inference nodes per engine replica. An expert-parallel engine spans the nodes of its replica, so its
    expert group holds ``infer_nodes_per_replica * gpus_per_node`` GPUs. Must divide ``num_infer_nodes``."""

    @model_validator(mode="after")
    def validate_infer_nodes_per_replica(self):
        if self.num_infer_nodes % self.infer_nodes_per_replica != 0:
            raise ValueError(
                f"deployment.num_infer_nodes ({self.num_infer_nodes}) must be divisible by "
                f"deployment.infer_nodes_per_replica ({self.infer_nodes_per_replica})."
            )
        return self


SupervisedDeploymentConfig: TypeAlias = Annotated[
    SupervisedSingleNodeDeploymentConfig | SupervisedMultiNodeDeploymentConfig, Field(discriminator="type")
]


class SupervisedConfig(SupervisedTrainerSection, EntrypointConfig):
    """The launch fields of the ``sft`` and ``pretrain`` entrypoints: online-eval inference, deployment, SLURM."""

    inference: ServingSection | None = None
    """Inference server for online evals. If None (with ``eval`` set), the launcher
    does not start a server and evals connect to ``eval.client.base_url``."""

    clean: bool = False
    """Delete the run directory (``output_dir / run.name``) before starting training. Required to overwrite a run directory that contains artifacts from a previous run when not resuming."""

    deployment: SupervisedDeploymentConfig = SupervisedSingleNodeDeploymentConfig()
    """GPU and node placement of the trainer and the online-eval inference."""

    slurm: SlurmConfig | None = None
    """SLURM configuration. When set, the run is submitted as a SLURM job instead of running locally."""

    dashboard: bool = True
    """Make sure a local dashboard daemon serves this run's output dir (started on
    demand in interactive sessions; an already-running daemon's URL is logged)."""

    dry_run: bool = False
    """Only validate and dump resolved configs, then exit early."""

    ### Pre-validation normalization

    @model_validator(mode="before")
    @classmethod
    def propagate_model_to_inference(cls, data):
        """Fill ``inference.vllm.model`` and ``tokenizer`` from ``model.name`` and ``tokenizer.name`` before
        InferenceConfig construction, so its parser auto-resolution sees the right names. An unset tokenizer is the
        model's, as the trainer resolves it, so a resolved config parses to the same engine."""
        if not isinstance(data, dict):
            return data
        inference = data.get("inference")
        if not isinstance(inference, dict):
            return data
        vllm = inference.setdefault("vllm", {})
        if not isinstance(vllm, dict):
            return data

        def name(section: str) -> str | None:
            config = data.get(section)
            return config.get("name") if isinstance(config, dict) else None

        model = name("model")
        if model:
            vllm.setdefault("model", model)
        tokenizer = name("tokenizer") or model or cls.model_fields["model"].default.name
        if tokenizer:
            vllm.setdefault("tokenizer", tokenizer)
        return data

    ### Validate configs (e.g. raise for unsupported (combinations of) configs)

    @model_validator(mode="after")
    def validate_deployment(self):
        if self.deployment.type == "multi_node" and self.slurm is None:
            raise ValueError("Must use SLURM for multi-node deployment.")
        return self

    @model_validator(mode="after")
    def validate_weight_broadcast_inference(self):
        if self.weight_broadcast is not None and self.weight_broadcast.type != "filesystem" and self.inference is None:
            raise ValueError(
                f"{self.weight_broadcast.type} weight broadcast requires launcher-managed inference. "
                "Add an [inference] block or set weight_broadcast.type = 'filesystem'."
            )
        return self

    @property
    def inference_world_size(self) -> int:
        """Inference GPUs across all engines. Each one is a worker of the in-memory weight transfer."""
        if self.deployment.type == "multi_node":
            return self.deployment.num_infer_nodes * self.deployment.gpus_per_node
        inference = self.resolved_inference()
        if inference is None:
            return 1
        return inference.vllm.data_parallel_size * inference.vllm.tensor_parallel_size

    def resolved_inference(self) -> ServingSection | None:
        """``[inference]`` with the engine settings that the rest of the run implies: the trainer's init and LoRA,
        and the engine layout of the deployment."""
        if self.inference is None:
            return None
        inference = self.inference.model_copy(deep=True)
        # A scratch init reaches the server with the trainer's startup broadcast.
        setup_dummy_load(inference, self.model.init.type == "scratch")
        # LoRA runs broadcast the raw adapter, which evals reload via /load_lora_adapter, unless it is merged
        lora = self.model.lora
        if lora is not None and not lora.merge_for_inference:
            inference.vllm.enable_lora = True
            set_max_lora_rank(inference.vllm, lora.rank)
        inference = copy_validated(inference)
        if self.deployment.type == "multi_node" and inference.vllm.enable_expert_parallel:
            inference.fit_engines(self.deployment.gpus_per_node, nodes=self.deployment.infer_nodes_per_replica)
        elif self.deployment.type == "multi_node":
            inference.fit_engines()
        else:
            inference.fit_engines(self.deployment.num_infer_gpus, pin_local=False)
        return inference

    def weight_broadcast_config(self, nccl_host: str = "localhost") -> dict | None:
        """The ``weight_broadcast`` of a process that takes part in the weight transfer."""
        if self.weight_broadcast is None:
            return None
        return weight_broadcast_config(self.weight_broadcast, self.inference_world_size, nccl_host)

    def trainer_config(self) -> SupervisedTrainerSection:
        """The trainer process's config: the trainer fields at the top level."""
        raise NotImplementedError

    def online_eval_config(self) -> SFTOnlineEvalConfig | None:
        """The online-eval process's config: ``[eval]`` plus the run fields it reads."""
        if self.eval is None:
            return None
        online_eval = self.eval.model_copy(deep=True)
        # A multi-node launcher passes the client URLs at runtime, once SLURM assigns the hosts.
        if self.inference is not None and self.deployment.type == "single_node":
            host = self.inference.server.host or "localhost"
            client = online_eval.client
            if has_default_base_url(client):
                client.base_url = f"http://{host}:{self.inference.server.port}/v1"
            # Admin ops (pause/update_weights/resume) bypass the router and hit the engine.
            if client.admin_base_url is None:
                client.admin_base_url = [f"http://{host}:{self.inference.backend_port}/v1"]
        return build_component_config(
            SFTOnlineEvalConfig,
            online_eval,
            model=self.model.name,
            weight_broadcast=self.weight_broadcast_config(),
            max_steps=self.max_steps,
            resume=dump_resolved_config(self.resume) if self.resume else None,
            ckpt_output_dir=ckpt_output_dir(self.run_dir, self.ckpt),
            # The dashboard reads the eval's file-monitor artifacts from the trainer's run directory.
            output_dir=self.run_dir,
            log={"level": self.log.level, "json_logging": self.log.json_logging},
            monitors=dump_resolved_config(self.monitors),
        )

    def engine_configs(self) -> dict[str, EngineConfig]:
        """The engine process config of the online evals, keyed like ``components()``."""
        inference = self.resolved_inference()
        if inference is None:
            return {}
        # The launcher gives the engine the run's admin token, so it may not serve its admin routes open.
        return {"engine": inference.engine_config(self.weight_broadcast.type, require_admin_token=True)}

    def router_config(self) -> RouterConfig | None:
        """The router process's config. A multi-node launcher passes the engine URLs at start."""
        inference = self.resolved_inference()
        if inference is None:
            return None
        return inference.router_config(local=self.deployment.type == "single_node")

    def env_worker_pool_configs(self) -> dict[str, EnvWorkerPoolConfig]:
        """The config of every env worker pool the online evals start, keyed ``envs/eval/<source name>``."""
        if self.eval is None:
            return {}
        return {
            env_worker_pool_key("eval", source.resolved_name): env_worker_pool_config(source, self.log, self.run_dir)
            for source in self.eval.source
            if source.serve.address is None
        }

    def mooncake_master_config(self) -> MooncakeMasterConfig | None:
        """The Mooncake master config of online-eval inference, or None unless Mooncake KV offload is enabled."""
        if self.eval is None or self.inference is None:
            return None
        return mooncake_master_config(self.inference.kv_cache_offload_by_role)

    def modelexpress_server_config(self) -> ModelExpressServerConfig | None:
        """The config of the ModelExpress server that the online evals start, or None if they start none."""
        if self.eval is None or (self.slurm is not None and not self.slurm.launch_modelexpress):
            return None
        return modelexpress_server_config(self.weight_broadcast, self.run_dir / "logs")

    def components(self) -> dict[str, ComponentConfig]:
        components: dict[str, ComponentConfig] = {"trainer": self.trainer_config()}
        online_eval = self.online_eval_config()
        if online_eval is None:
            return components
        components["online-eval"] = online_eval
        modelexpress = self.modelexpress_server_config()
        if modelexpress is not None:
            components["modelexpress-server"] = modelexpress
        components.update(self.engine_configs())
        mooncake = self.mooncake_master_config()
        if mooncake is not None:
            components["mooncake"] = mooncake
        router = self.router_config()
        if router is not None:
            components["router"] = router
        components.update(self.env_worker_pool_configs())
        return components

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            placement = {"trainer": Placement(gpus_per_node=deployment.num_train_gpus)}
            engine = Placement(gpus_per_node=deployment.num_infer_gpus)
        else:
            placement = {"trainer": Placement(nodes=deployment.num_train_nodes, gpus_per_node=deployment.gpus_per_node)}
            engine = Placement(nodes=max(deployment.num_infer_nodes, 1), gpus_per_node=deployment.gpus_per_node)
        if self.eval is None:
            return placement
        placement["online-eval"] = Placement()
        if self.modelexpress_server_config() is not None:
            placement["modelexpress-server"] = Placement()
        if self.inference is not None:
            placement["engine"] = engine
        if self.mooncake_master_config() is not None:
            placement["mooncake"] = Placement()
        if self.router_config() is not None:
            placement["router"] = Placement()
        for name in self.env_worker_pool_configs():
            placement[name] = Placement()
        return placement

    @model_validator(mode="after")
    def auto_setup_online_eval(self):
        """Check the online evals, and default the trainer-to-inference weight transport."""
        if self.eval is None:
            if self.inference is not None:
                raise ValueError("[inference] is only used for online evals — add an [eval] block or remove it.")
            return self

        lora = self.model.lora
        sends_adapter = lora is not None and not lora.merge_for_inference
        if sends_adapter and self.inference is None:
            warnings.warn(
                "LoRA is enabled, but inference is not configured. When manually starting the inference server, "
                "make sure to set --enable_lora and --max-lora-rank.",
                stacklevel=2,
            )

        if self.weight_broadcast is None:
            if sends_adapter or self.inference is None:
                self.weight_broadcast = FileSystemWeightBroadcastConfig()
            else:
                self.weight_broadcast = NCCLWeightBroadcastSection()
        if self.weight_broadcast.type != "filesystem" and sends_adapter:
            raise ValueError(
                "LoRA training is not yet supported with in-memory weight broadcast. "
                "Set weight_broadcast.type = 'filesystem', or model.lora.merge_for_inference = true."
            )
        if self.model.freeze_engram_tables and self.weight_broadcast.type == "modelexpress":
            raise ValueError(FROZEN_ENGRAM_MODELEXPRESS_ERROR)

        if self.deployment.type == "multi_node":
            # Dedicated nodes in the SFT allocation run the inference pool, router,
            # env worker pools, and evals process.
            if self.inference is None:
                raise ValueError(
                    "Multi-node online evals require an [inference] block - dedicated nodes in the "
                    "SFT allocation run the inference pool and evals process."
                )
            if self.deployment.num_infer_nodes < 1:
                raise ValueError("Online evals on a multi-node deployment require deployment.num_infer_nodes >= 1.")
            if self.deployment.infer_nodes_per_replica > 1 and not self.inference.vllm.enable_expert_parallel:
                raise ValueError(
                    "deployment.infer_nodes_per_replica > 1 requires inference.vllm.enable_expert_parallel: only an "
                    "expert-parallel engine spans several nodes."
                )
            if self.inference.vllm.model != self.model.name:
                raise ValueError(
                    f"inference.vllm.model ({self.inference.vllm.model}) does not match model.name "
                    f"({self.model.name}). Remove inference.vllm.model to inherit it."
                )
            if self.deployment.gpus_per_node % self.inference.vllm.tensor_parallel_size != 0:
                raise ValueError(
                    f"deployment.gpus_per_node ({self.deployment.gpus_per_node}) must be divisible by "
                    f"inference.vllm.tensor_parallel_size ({self.inference.vllm.tensor_parallel_size})."
                )
            if self.max_steps is None:
                warnings.warn(
                    "Online evals without max_steps: the evals process never sees a final checkpoint, "
                    "so the SFT SLURM job holds its allocation until its walltime.",
                    stacklevel=2,
                )
            return self

        if self.inference is None:
            warnings.warn(
                "Online evals are configured without an [inference] block - the launcher will not "
                f"start an inference server. Make sure one is running at eval.client.base_url "
                f"({self.eval.client.base_url}) with weight_broadcast.type = 'filesystem', "
                "otherwise the online-eval process will hang waiting for it. If a router fronts the "
                "deployment, set eval.client.admin_base_url to the engine URLs - admin ops "
                "(pause/update_weights/resume) must bypass the router.",
                stacklevel=2,
            )
            return self

        if self.deployment.num_infer_gpus < 1:
            raise ValueError(
                "Online evals with an [inference] block need GPUs for it: set deployment.num_infer_gpus (for example 1)."
            )
        total_gpus = self.deployment.num_train_gpus + self.deployment.num_infer_gpus
        if total_gpus > self.deployment.gpus_per_node:
            raise ValueError(
                f"Total GPU count ({total_gpus} = {self.deployment.num_train_gpus} train + "
                f"{self.deployment.num_infer_gpus} infer) exceeds gpus_per_node "
                f"({self.deployment.gpus_per_node})."
            )

        if self.inference.vllm.model != self.model.name:
            raise ValueError(
                f"inference.vllm.model ({self.inference.vllm.model}) does not match model.name "
                f"({self.model.name}). Remove inference.vllm.model to inherit it."
            )

        client = self.eval.client
        if not has_default_base_url(client) and urlparse(client.base_url).port != self.inference.server.port:
            raise ValueError(
                f"eval.client.base_url port ({urlparse(client.base_url).port}) does not match "
                f"inference.server.port ({self.inference.server.port})."
            )
        return self

    ### Auto-setup and validate shared configs

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        if self.slurm is not None and self.slurm.job_name is None:
            self.slurm.job_name = self.run.name
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                if self.deployment.type == "single_node":
                    self.slurm.template_path = templates_dir / "single_node_sft.sbatch.j2"
                else:
                    self.slurm.template_path = templates_dir / "multi_node_sft.sbatch.j2"
        return self

    @model_validator(mode="after")
    def validate_components(self):
        """Build every component config, so a config that resolves can always launch."""
        self.components()
        return self
