import warnings
from typing import Annotated, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    copy_validated,
    dump_resolved_config,
    with_run_env,
)
from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.configs.blocks.client import reject_derived_endpoints
from prime_rl.configs.blocks.deployment import BaseMultiNodeDeploymentConfig, BaseSingleNodeDeploymentConfig
from prime_rl.configs.blocks.endpoints import InferenceEndpoints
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
from prime_rl.configs.components.engine.deployment import NUM_REPLICAS_OF_A_RUN
from prime_rl.configs.components.env_worker_pool import (
    ENV_WORKER_POOL_BASE_PORT,
    EnvWorkerPoolConfig,
    env_worker_pool_config,
    env_worker_pool_key,
    env_worker_pool_ports,
)
from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig, modelexpress_server_config
from prime_rl.configs.components.mooncake import MooncakeMasterConfig, mooncake_master_config
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection
from prime_rl.configs.components.trainer.model import FROZEN_ENGRAM_MODELEXPRESS_ERROR
from prime_rl.configs.entrypoints.inference import InferenceSection, engine_endpoints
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


SupervisedDeploymentConfig: TypeAlias = Annotated[
    SupervisedSingleNodeDeploymentConfig | SupervisedMultiNodeDeploymentConfig, Field(discriminator="type")
]


class SupervisedConfig(SupervisedTrainerSection, EntrypointConfig):
    """The launch fields of the ``sft`` and ``pretrain`` entrypoints: online-eval inference, deployment, SLURM."""

    inference: InferenceSection | None = None
    """Inference server for online evals. If None (with ``eval`` set), the launcher
    does not start a server and evals connect to ``eval.client.base_url``."""

    clean: bool = False
    """Delete the run directory (``output_dir / run.name``) before starting training. Required to overwrite a run directory that contains artifacts from a previous run when not resuming."""

    env_worker_pool_port: int = Field(ENV_WORKER_POOL_BASE_PORT, ge=1, le=65535)
    """Port of the run's first env worker pool; its other pools take the next ports. Set another range to run two
    runs with env worker pools on one host."""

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

    def resolved_inference(self) -> InferenceSection | None:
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
        if self.deployment.type == "multi_node":
            inference.fit_replica_engines(self.deployment.gpus_per_node)
        else:
            inference.fit_engines(self.deployment.num_infer_gpus, pin_local=False)
        return inference

    def weight_broadcast_config(self) -> dict | None:
        """The ``weight_broadcast`` of a process that takes part in the weight transfer."""
        if self.weight_broadcast is None:
            return None
        return weight_broadcast_config(
            self.weight_broadcast, self.inference_world_size, self.modelexpress_server_config() is not None
        )

    def trainer_config(self) -> SupervisedTrainerSection:
        """The trainer process's config: the trainer fields at the top level."""
        raise NotImplementedError

    def online_eval_config(self) -> SFTOnlineEvalConfig | None:
        """The online-eval process's config: ``[eval]`` plus the run fields it reads."""
        if self.eval is None:
            return None
        inference = (
            InferenceEndpoints(
                router_port=self.inference.server.port,
                router_host=self.inference.server.host,
                engines=engine_endpoints(self.engine_configs()),
            )
            if self.inference is not None
            else None
        )
        return build_component_config(
            SFTOnlineEvalConfig,
            self.eval,
            inference=inference,
            env_worker_pool_ports=env_worker_pool_ports(
                list(self.env_worker_pool_configs()), self.env_worker_pool_port
            ),
            env_worker_pool_owner=self.run_dir.as_posix(),
            model=self.model.name,
            run_name=self.run.name,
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
        # The launcher gives the engine the run's admin token, so it may not serve its admin routes open. Each node
        # of a multi-node run starts its own engine, with a server per rank.
        engine = inference.engine_config(
            self.weight_broadcast.type,
            require_admin_token=True,
            server_per_rank=self.deployment.type == "multi_node",
        )
        return {"engine": engine}

    def router_config(self) -> RouterConfig | None:
        """The router process's config."""
        inference = self.resolved_inference()
        if inference is None:
            return None
        return inference.router_config(self.engine_configs())

    def env_worker_pool_configs(self) -> dict[str, EnvWorkerPoolConfig]:
        """The config of every env worker pool the online evals start, keyed ``envs/eval/<source name>``."""
        if self.eval is None:
            return {}
        sources = {
            env_worker_pool_key("eval", source.resolved_name): source
            for source in self.eval.source
            if source.serve.address is None
        }
        ports = env_worker_pool_ports(list(sources), self.env_worker_pool_port)
        return {
            key: env_worker_pool_config(
                source, self.log, self.run_dir, ports[key], run_name=self.run.name, owner=self.run_dir.as_posix()
            )
            for key, source in sources.items()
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
        trainer = self.trainer_config()
        online_eval = self.online_eval_config()
        if online_eval is None:
            return with_run_env({"trainer": trainer}, self.env_vars)
        # The trainer opens the shared W&B run; the online evals, which drain after it exits, finish it.
        components: dict[str, ComponentConfig] = {
            "trainer": trainer.model_copy(
                update={"monitors": trainer.monitors.share_wandb("trainer", "trainer", "online-eval")}
            ),
            "online-eval": online_eval.model_copy(
                update={"monitors": online_eval.monitors.share_wandb("online-eval", "trainer", "online-eval")}
            ),
        }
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
        return with_run_env(components, self.env_vars)

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            placement = {"trainer": Placement(gpus_per_node=deployment.num_train_gpus)}
            engine = Placement(gpus_per_node=deployment.num_infer_gpus)
        else:
            placement = {"trainer": Placement(nodes=deployment.num_train_nodes, gpus_per_node=deployment.gpus_per_node)}
            nodes = self.inference.nodes_per_replica if self.inference is not None else 1
            replicas = max(deployment.num_infer_nodes // nodes, 1)
            engine = Placement(replicas=replicas, nodes=nodes, gpus_per_node=deployment.gpus_per_node)
        if self.eval is None:
            return placement
        first = "engine" if self.inference is not None else "trainer"
        placement["online-eval"] = Placement(colocate=[first])
        if self.modelexpress_server_config() is not None:
            placement["modelexpress-server"] = Placement(colocate=["trainer"])
        if self.inference is not None:
            placement["engine"] = engine
        if self.mooncake_master_config() is not None:
            placement["mooncake"] = Placement(colocate=[first])
        if self.router_config() is not None:
            placement["router"] = Placement(colocate=[first])
        for name in self.env_worker_pool_configs():
            placement[name] = Placement(colocate=[first])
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

        if self.inference is not None:
            reject_derived_endpoints(
                self.eval.client, self.eval.inference_metrics_roles, "eval.client", "eval.inference_metrics_roles"
            )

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
            if self.inference.deployment.type == "disaggregated":
                raise ValueError("Online evals do not support a disaggregated inference.deployment.")
            if self.inference.deployment.type == "multi_node" and self.inference.deployment.num_replicas != 1:
                raise ValueError(NUM_REPLICAS_OF_A_RUN)
            if self.deployment.num_infer_nodes % self.inference.nodes_per_replica != 0:
                raise ValueError(
                    f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must be divisible by the "
                    f"nodes of one inference replica, inference.deployment.num_nodes ({self.inference.nodes_per_replica})."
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
