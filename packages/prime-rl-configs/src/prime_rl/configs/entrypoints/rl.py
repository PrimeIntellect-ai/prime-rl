import re
import uuid
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias
from urllib.parse import urlparse

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    BaseConfig,
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    copy_validated,
    default_output_dir,
    dump_resolved_config,
)
from prime_rl.configs.blocks.algorithm import FrozenModelConfig
from prime_rl.configs.blocks.ckpt import BaseCheckpointConfig, ResumeConfig, ckpt_output_dir
from prime_rl.configs.blocks.client import has_default_base_url
from prime_rl.configs.blocks.deployment import BaseMultiNodeDeploymentConfig, BaseSingleNodeDeploymentConfig
from prime_rl.configs.blocks.model import TokenizerConfig, VLMConfig
from prime_rl.configs.blocks.monitors import FileMonitorStorageConfig, MonitorsConfig
from prime_rl.configs.blocks.run import EnvVars, RunConfig
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.blocks.transport import ZMQTransportConfig
from prime_rl.configs.blocks.weight_broadcast import (
    FileSystemWeightBroadcastConfig,
    NCCLWeightBroadcastSection,
    WeightBroadcastSection,
    weight_broadcast_config,
)
from prime_rl.configs.components.engine import (
    EngineConfig,
    set_max_lora_rank,
    setup_dummy_load,
)
from prime_rl.configs.components.env_worker_pool import (
    ROLLOUT_STORE_DIR,
    EnvWorkerPoolConfig,
    env_worker_pool_config,
    env_worker_pool_key,
)
from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig, modelexpress_server_config
from prime_rl.configs.components.orchestrator import OrchestratorConfig, OrchestratorSection, SpeculativeDecodingConfig
from prime_rl.configs.components.orchestrator.ckpt import OrchestratorCheckpointConfig
from prime_rl.configs.components.orchestrator.sampling import TrainSamplingConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer import TrainerConfig, TrainerSection
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import FROZEN_ENGRAM_MODELEXPRESS_ERROR, InitConfig
from prime_rl.configs.components.trainer.moe import NVFP4MoEComputeConfig
from prime_rl.configs.entrypoints.inference import InferenceSection
from prime_rl.utils.config import find_package_resource


def propagate_shared_fields(data: Any) -> Any:
    """Propagate ``RLConfig``'s shared top-level fields into the matching sub-config
    dicts before sub-configs are constructed, so each sub-config's ``mode="after"``
    validators see the resolved values at construction time.

    Behaviour:
      - **Fill-if-absent**: an explicit sub-config value is never overwritten.
        The shared block acts as a default, not a stomper.
      - **Consistency mutex**: setting the same field at both the shared and
        sub-config level only raises when the values *disagree*. Matching
        values are accepted as a harmless no-op so that the materialized
        config (``model_dump`` writes both copies) round-trips through re-load.
        The original footgun the mutex was designed to catch — a sub-config
        value silently winning over a later CLI shared override — is still
        caught because that scenario produces *different* values.
    """
    if not isinstance(data, dict):
        return data

    def get(path: str) -> Any | None:
        node: Any = data
        for p in path.split("."):
            if not isinstance(node, dict) or p not in node:
                return None
            node = node[p]
        return node

    def fill(path: str, value: Any) -> None:
        parts = path.split(".")
        if parts[0] not in data or not isinstance(data[parts[0]], dict):
            return
        node = data
        for p in parts[:-1]:
            if not isinstance(node, dict):
                return
            node = node.setdefault(p, {})
        if isinstance(node, dict) and parts[-1] not in node:
            node[parts[-1]] = value

    conflicts: list[tuple[str, str]] = []

    def propagate(shared_path: str, *targets: str) -> None:
        """Verbatim shared → targets. Records *disagreeing* overlap into
        ``conflicts`` and fills each target if the shared value is set. Matching
        values are silently accepted so the materialized config round-trips
        through re-load.
        """
        value = get(shared_path)
        if value is None:
            return
        for target in targets:
            sub_value = get(target)
            if sub_value is not None and sub_value != value:
                conflicts.append((shared_path, target))
        for target in targets:
            fill(target, value)

    # [model] → trainer / orchestrator / inference.
    propagate(
        "model.name",
        "trainer.model.name",
        "inference.vllm.model",
        "orchestrator.model.name",
    )
    propagate("model.vlm", "trainer.model.vlm")
    propagate("model.init", "trainer.model.init")

    # [log]
    propagate("log.level", "trainer.log.level", "orchestrator.log.level", "inference.log.level")
    propagate(
        "log.json_logging",
        "trainer.log.json_logging",
        "orchestrator.log.json_logging",
        "inference.log.json_logging",
    )

    # [tokenizer]. ``name`` also flows to ``inference.vllm`` (vLLM's ``--tokenizer``, which also picks its "auto"
    # parsers) and ``chat_template`` too (vLLM's ``--chat-template``); ``trust_remote_code`` can legitimately differ
    # between sub-configs (auto-derived from model names, which may differ for FP8-quantized inference variants).
    propagate("tokenizer.name", "trainer.tokenizer.name", "inference.vllm.tokenizer")
    propagate("tokenizer.trust_remote_code", "trainer.tokenizer.trust_remote_code")
    propagate(
        "tokenizer.chat_template",
        "trainer.tokenizer.chat_template",
        "inference.vllm.chat_template",
    )

    propagate("seq_len", "trainer.model.seq_len", "orchestrator.seq_len")

    # [deployment] gpus_per_node → inference: the nested inference deployment sizes its
    # engines per node from its own copy.
    propagate("deployment.gpus_per_node", "inference.deployment.gpus_per_node")

    # Cascade trainer.tokenizer.chat_template → inference.vllm.chat_template
    # (vLLM ``--chat-template``). Read trainer's value *after* the shared
    # propagation above so we cover both:
    #   - shared ``[tokenizer] chat_template`` (already filled both above,
    #     this re-fill is a no-op via fill-if-absent), and
    #   - ``[trainer.tokenizer] chat_template`` set directly without shared
    #     (only path that reaches inference; ``RLConfig.validate_shared_configs``
    #     would otherwise complain about the missing inference value).
    trainer_chat_template = get("trainer.tokenizer.chat_template")
    if trainer_chat_template is not None:
        fill("inference.vllm.chat_template", trainer_chat_template)

    if conflicts:
        lines = [
            "Shared config conflicts with matching sub-config field(s). Pick one place "
            "to set each value — duplicating it is ambiguous and the sub-config "
            "would silently shadow any later shared-level override (e.g. on the CLI):",
        ]
        for shared, sub in conflicts:
            lines.append(f"  - [{shared!r}] is set, but [{sub!r}] is also set")
        raise ValueError("\n".join(lines))

    return data


class SharedLogConfig(BaseConfig):
    """The ``rl`` entrypoint's shared log config, propagated to trainer, orchestrator, and inference."""

    level: str | None = None
    """Log level for trainer, orchestrator, and inference. When unset, each sub-config's own log level applies (defaults to ``$PRIME_LOG_LEVEL`` if set, else ``info``)."""

    json_logging: bool = False
    """Emit newline-delimited JSON logs for aggregation (Loki, Grafana, etc.). Propagated to trainer, orchestrator, and inference."""


class RLCheckpointConfig(BaseCheckpointConfig):
    """Checkpointing of an ``rl`` run. The trainer and the orchestrator save each step to one directory with one
    retention policy. The settings that only one of them reads go in ``[trainer.ckpt]`` and ``[orchestrator.ckpt]``."""


class RLMonitorsConfig(MonitorsConfig):
    """The monitors of an ``rl`` run: the trainer and the orchestrator log to one run per monitor. The trace options
    of the file monitor go in ``[orchestrator.monitors.file]``, as only the orchestrator logs episodes."""

    file: FileMonitorStorageConfig | None = FileMonitorStorageConfig()
    """Log metrics and episode traces to the run's output directory. Disable with ``--no-monitors.file``."""


class SharedModelConfig(BaseConfig):
    """The ``rl`` entrypoint's shared model config, propagated to trainer, orchestrator, and inference."""

    name: str = "Qwen/Qwen3-0.6B"
    """HF model name or local path."""

    vlm: "VLMConfig | None" = None
    """VLM configuration. Set this to enable vision-language model support."""

    init: InitConfig | None = None
    """Where the trainer's weights start. Propagates to ``trainer.model.init``."""


class RLSingleNodeDeploymentConfig(BaseSingleNodeDeploymentConfig):
    """Run the trainer, the orchestrator, and inference on one node."""

    @model_validator(mode="after")
    def validate_gpu_count(self):
        total = self.num_train_gpus + self.num_infer_gpus
        if total > self.gpus_per_node:
            raise ValueError(
                f"Total GPU count ({total} = {self.num_train_gpus} train + {self.num_infer_gpus} infer)"
                f" exceeds gpus_per_node ({self.gpus_per_node})."
            )
        return self


class RLMultiNodeDeploymentConfig(BaseMultiNodeDeploymentConfig):
    """Run the trainer and inference on separate nodes as one SLURM job."""

    num_infer_nodes: int | None = Field(None, ge=0)
    """Inference nodes per replica. If unset, inferred from ``inference.deployment``. Set to 0 to skip inference and orchestrator (requires fake data)."""

    num_infer_replicas: int = Field(1, ge=1)
    """Independent inference replicas. Total inference nodes = ``num_infer_nodes * num_infer_replicas``."""

    orchestrator_on_inference: bool = False
    """Run the orchestrator on the last inference node instead of trainer rank 0 (frees host RAM on the trainer node)."""

    @property
    def infer_nodes_per_replica(self) -> int:
        return self.num_infer_nodes or 0

    @property
    def total_infer_nodes(self) -> int:
        return self.infer_nodes_per_replica * self.num_infer_replicas


RLDeploymentConfig: TypeAlias = Annotated[
    RLSingleNodeDeploymentConfig | RLMultiNodeDeploymentConfig, Field(discriminator="type")
]


def validate_nvfp4_engines(compute: NVFP4MoEComputeConfig, engines: dict[str, EngineConfig]) -> None:
    """NVFP4 trainer experts reproduce vLLM's online ``nvfp4_per_token`` experts on the FlashInfer TRT-LLM backend
    (vLLM's other backends round differently), so every engine must run them, with the trainer's FlashInfer
    quantizer settings."""
    for name, engine in engines.items():
        vllm = engine.vllm
        quantization, quantization_config, moe_backend = vllm.quantization, vllm.quantization_config, vllm.moe_backend
        if (
            quantization != "online"
            or (quantization_config or {}).get("moe") != "nvfp4_per_token"
            or moe_backend != "flashinfer_trtllm"
        ):
            raise ValueError(
                "trainer.model.moe.compute.type = 'nvfp4' needs engines on vLLM's online nvfp4_per_token experts "
                f"with moe_backend = 'flashinfer_trtllm', but the {name} config runs quantization = "
                f"{quantization!r}, quantization_config = {quantization_config!r}, moe_backend = {moe_backend!r}."
            )
        disagreeing = {
            key: engine.env_vars.get(key)
            for key, value in compute.flashinfer_env.items()
            if engine.env_vars.get(key) != value
        }
        if disagreeing:
            raise ValueError(
                f"The {name} config's {disagreeing} disagree with the trainer's NVFP4 experts "
                f"({compute.flashinfer_env}); set them through trainer.model.moe.compute."
            )


class RLConfig(EntrypointConfig):
    """Reinforcement learning: the trainer, the orchestrator, and an optional launcher-managed inference
    server."""

    mode: Literal["rl"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run rl`` accepts only
    "rl" (or no mode)."""

    trainer: TrainerSection
    """The trainer: model, optimizer, and loss."""

    orchestrator: OrchestratorSection
    """The orchestrator: envs, sampling, and the rollouts it sends to the trainer."""

    inference: InferenceSection | None = None
    """Inference server configuration. If None, the rl entrypoint will not start an inference server (useful for manually started servers)."""

    env_vars: EnvVars = {}
    """Extra environment variables for every launched RL component. Component-specific env_vars override these."""

    run: RunConfig = Field(default_factory=RunConfig)
    """Run metadata. ``run.name`` names the run directory under ``output_dir``."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory that groups related runs. Each run writes its artifacts to ``output_dir / run.name``. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    clean: bool = False
    """Delete the run directory (``output_dir / run.name``) before starting training. Required to overwrite a run directory that contains artifacts from a previous run when not resuming."""

    @property
    def run_dir(self) -> Path:
        assert self.run.dir is not None  # resolved at construction
        return self.output_dir / self.run.dir

    @property
    def env_worker_pool_replicas(self) -> int | None:
        """Multi-node runs start one replica of each env worker pool per inference node."""
        if self.deployment.type == "multi_node" and self.deployment.total_infer_nodes > 0:
            return self.deployment.total_infer_nodes
        return None

    @property
    def inference_world_size(self) -> int:
        """Inference GPUs across all engines. Each one is a worker of the in-memory weight transfer."""
        if self.deployment.type == "multi_node":
            # The launchers start gpus_per_node / tp servers per node, each sharded over tp GPUs.
            return self.deployment.total_infer_nodes * self.deployment.gpus_per_node
        inference = self.resolved_inference()
        if inference is None:
            return 1
        return inference.vllm.data_parallel_size * inference.vllm.tensor_parallel_size

    @property
    def score_centering(self) -> bool:
        loss = self.trainer.loss
        return loss.type == "icepop" and loss.score_centering

    def score_centering_logprobs(self, sampling: TrainSamplingConfig) -> int:
        """The sampler logprobs that score centering reads. A replayed support comes back whole with its sampler
        logprobs, whatever the count."""
        return 1 if sampling.truncates_distribution() else self.trainer.loss.score_centering_topk

    @property
    def captures_sampling_masks(self) -> bool:
        """Truncated train sampling needs the engines to return the sampling masks that the trainer replays.
        Recorded sampler logprobs, which score centering requests, are captured next to them."""
        return self.score_centering or any(
            sampling.truncates_distribution() or sampling.logprobs for sampling in self.orchestrator.policy_samplings
        )

    @property
    def launch_draft(self) -> str | None:
        """The draft model that the engines launch with, when the orchestrator swaps drafts on them."""
        dynamo = self.orchestrator.model.client.dynamo
        if self.inference is None or (dynamo is not None and dynamo.enabled):
            return None
        return (self.inference.vllm.speculative_config or {}).get("model")

    def resolved_inference(self) -> InferenceSection | None:
        """``[inference]`` with the engine settings that the rest of the run implies: the trainer's init, LoRA,
        router replay and NVFP4 experts, the orchestrator's sampling, and the engine layout of the deployment."""
        if self.inference is None:
            return None
        inference = self.inference.model_copy(deep=True)
        vllm = inference.vllm
        # A scratch init reaches the engines with the trainer's startup broadcast.
        setup_dummy_load(inference, self.trainer.model.init.type == "scratch")
        if self.trainer.model.lora is not None:
            vllm.enable_lora = True
            set_max_lora_rank(vllm, self.trainer.model.lora.rank)
        if self.trainer.enable_router_replay:
            vllm.enable_return_routed_experts = True
        compute = self.trainer.model.moe.compute
        if isinstance(compute, NVFP4MoEComputeConfig):
            if vllm.moe_backend is None:
                vllm.moe_backend = "flashinfer_trtllm"
            for name, value in compute.flashinfer_env.items():
                inference.env_vars.setdefault(name, value)
        if self.captures_sampling_masks:
            inference.enable_return_sampling_mask = True
        inference = copy_validated(inference)
        # On a single node, one engine fills the inference GPUs. On several nodes, an expert-parallel engine spans
        # the inference nodes of a replica, and otherwise each node runs an engine of its own. A disaggregated
        # deployment sizes its role engines itself.
        if inference.deployment.type == "disaggregated":
            return inference
        if self.deployment.type == "single_node":
            inference.fit_engines(self.deployment.num_infer_gpus, pin_local=False)
        elif inference.vllm.enable_expert_parallel:
            inference.fit_engines(self.deployment.gpus_per_node, nodes=self.deployment.infer_nodes_per_replica)
        else:
            inference.fit_engines(self.deployment.gpus_per_node)
        return inference

    def _run_fields(self) -> dict[str, Any]:
        """The run-level settings that the trainer and the orchestrator both read."""
        return {
            "max_steps": self.max_steps,
            "resume": self.resume,
            "rollout_transport": self.rollout_transport,
            "monitors": self.monitors,
        }

    def _component_ckpt(self, cls: type[BaseCheckpointConfig], section: BaseConfig | None) -> Any:
        """A component's checkpointing: the run's ``[ckpt]`` plus the settings that only the component reads."""
        if self.ckpt is None:
            return None
        return build_component_config(cls, self.ckpt, **(dump_resolved_config(section) if section else {}))

    def _orchestrator_monitors(self) -> dict[str, Any]:
        """The run's monitors plus the trace options that only the orchestrator reads."""
        monitors = dump_resolved_config(self.monitors)
        if monitors["file"] is not None:
            monitors["file"] |= dump_resolved_config(self.orchestrator.monitors.file)
        return monitors

    def trainer_config(self) -> TrainerConfig:
        """The trainer process's config: ``[trainer]`` plus the fields the launcher fills."""
        # Inference servers on other nodes connect to the trainer's rendezvous.
        host = "0.0.0.0" if self.deployment.type == "multi_node" else "localhost"
        return build_component_config(
            TrainerConfig,
            self.trainer,
            **self._run_fields(),
            ckpt=self._component_ckpt(TrainerCheckpointConfig, self.trainer.ckpt),
            output_dir=self.run_dir,
            weight_broadcast=weight_broadcast_config(self.weight_broadcast, self.inference_world_size, host),
        )

    def orchestrator_config(self) -> OrchestratorConfig:
        """The orchestrator process's config: ``[orchestrator]`` plus the fields the launcher fills and the settings
        that the rest of the run implies."""
        orchestrator = self.orchestrator.model_copy(deep=True)
        if self.launch_draft is not None and orchestrator.speculative_decoding is None:
            orchestrator.speculative_decoding = SpeculativeDecodingConfig(draft=self.launch_draft)
        if self.score_centering:
            orchestrator.update_policy_samplings(
                lambda sampling: copy_validated(
                    sampling, logprobs=max(sampling.logprobs or 0, self.score_centering_logprobs(sampling))
                )
            )
        inference = self.inference
        if inference is not None:
            client = orchestrator.model.client
            host = inference.server.host or "localhost"
            # Policy-sourced algorithms keep the client default, which is the router at inference.server.port = 8000.
            if not orchestrator.any_policy_sourced and has_default_base_url(client):
                client.base_url = f"http://{host}:{inference.server.port}/v1"
            # Admin ops (pause/update_weights/resume) bypass the router and hit the engine. Multi-node runs get
            # ADMIN_URLS from the sbatch.
            if self.deployment.type == "single_node" and client.admin_base_url is None:
                client.admin_base_url = [f"http://{host}:{inference.backend_port}/v1"]
            pd = inference.deployment
            if (
                self.deployment.type == "multi_node"
                and pd.type == "disaggregated"
                and orchestrator.inference_metrics_roles is None
            ):
                # External-LB: one admin client per DP rank, so roles expand per rank (stride = dp_local =
                # gpus_per_node / tp). ADMIN_URLS lists all prefill ranks, then all decode ranks, per replica.
                stride = self.deployment.gpus_per_node // inference.vllm.tensor_parallel_size
                roles = ["prefill"] * (pd.num_prefill_nodes * stride) + ["decode"] * (pd.num_decode_nodes * stride)
                orchestrator.inference_metrics_roles = roles * self.deployment.num_infer_replicas
        return build_component_config(
            OrchestratorConfig,
            orchestrator,
            **(self._run_fields() | {"monitors": self._orchestrator_monitors()}),
            ckpt=self._component_ckpt(OrchestratorCheckpointConfig, self.orchestrator.ckpt),
            output_dir=self.run_dir,
            weight_broadcast=weight_broadcast_config(self.weight_broadcast, self.inference_world_size),
            env_worker_pool_replicas=self.env_worker_pool_replicas,
        )

    def engine_configs(self) -> dict[str, EngineConfig]:
        """The engine process configs, keyed like ``components()``: ``[inference]`` plus the weight transport."""
        inference = self.resolved_inference()
        if inference is None:
            return {}
        # The launcher gives every engine the run's admin token, so none may serve its admin routes open.
        return inference.engine_configs(self.weight_broadcast.type, require_admin_token=True)

    def router_config(self) -> RouterConfig | None:
        """The router process's config. A multi-node launcher passes the engine URLs at start."""
        inference = self.resolved_inference()
        if inference is None:
            return None
        return inference.router_config(local=self.deployment.type == "single_node")

    def env_worker_pool_configs(self) -> dict[str, EnvWorkerPoolConfig]:
        """The config of every env worker pool the run starts, keyed ``envs/<split>/<source name>``."""
        retain = self.rollout_transport.retain
        save_dir = ckpt_output_dir(self.run_dir, self.ckpt)
        return {
            env_worker_pool_key(split, source.resolved_name): env_worker_pool_config(
                source,
                self.orchestrator.log,
                save_dir,
                store_dir=ROLLOUT_STORE_DIR if retain and split == "train" else None,
            )
            for split, source in self.orchestrator.managed_env_sources
        }

    def modelexpress_server_config(self) -> ModelExpressServerConfig | None:
        """The config of the ModelExpress server that the run starts, or None if it starts none."""
        if self.slurm is not None and not self.slurm.launch_modelexpress:
            return None
        return modelexpress_server_config(self.weight_broadcast, self.run_dir / "logs")

    @property
    def launches_orchestrator(self) -> bool:
        """A multi-node run without inference nodes trains only: it starts no orchestrator."""
        return not (self.deployment.type == "multi_node" and self.deployment.infer_nodes_per_replica == 0)

    def components(self) -> dict[str, ComponentConfig]:
        components: dict[str, ComponentConfig] = {"trainer": self.trainer_config()}
        modelexpress = self.modelexpress_server_config()
        if modelexpress is not None:
            components["modelexpress-server"] = modelexpress
        if not self.launches_orchestrator:
            return components
        components["orchestrator"] = self.orchestrator_config()
        components.update(self.engine_configs())
        router = self.router_config()
        if router is not None:
            components["router"] = router
        components.update(self.env_worker_pool_configs())
        return components

    def placement(self) -> dict[str, Placement]:
        deployment = self.deployment
        if deployment.type == "single_node":
            placement = {"trainer": Placement(gpus_per_node=deployment.num_train_gpus)}
        else:
            placement = {"trainer": Placement(nodes=deployment.num_train_nodes, gpus_per_node=deployment.gpus_per_node)}
        if self.modelexpress_server_config() is not None:
            placement["modelexpress-server"] = Placement()
        if deployment.type == "multi_node" and deployment.infer_nodes_per_replica == 0:
            return placement
        if self.inference is None:
            engines = {}
        elif deployment.type == "single_node":
            engines = self.inference.engine_placement(1, 1, deployment.num_infer_gpus)
        else:
            engines = self.inference.engine_placement(
                deployment.num_infer_replicas, deployment.infer_nodes_per_replica, deployment.gpus_per_node
            )
        placement["orchestrator"] = Placement()
        placement.update(engines)
        if self.router_config() is not None:
            placement["router"] = Placement()
        for name in self.env_worker_pool_configs():
            placement[name] = Placement(replicas=self.env_worker_pool_replicas or 1)
        return placement

    def _resolve_run_name(self) -> None:
        """Fill the auto-generated run name and directory. Every validator that reads them calls it first, so the
        result does not depend on the order of the validators."""
        if self.run.name is None:
            envs = "+".join(dict.fromkeys(source.resolved_name for source in self.orchestrator.train.source))
            model = self.trainer.model.name.split("/")[-1]
            self.run.name = f"{envs or 'no-env'}--{model}--{uuid.uuid4().hex[:8]}".lower()
        if self.run.dir is None:
            self.run.dir = self.run.name

    ### Shared configurations

    log: SharedLogConfig = SharedLogConfig()
    """Shared log config. Propagated to trainer, orchestrator, and inference."""

    ckpt: RLCheckpointConfig | None = None
    """Checkpointing of the trainer and the orchestrator. If None, the run saves no checkpoints."""

    resume: ResumeConfig | None = None
    """Resume the run from a checkpoint (point at it with the previous run's ``run.name``). Without ``[ckpt]`` the run loads the checkpoint but saves no new ones. If None, does not resume."""

    monitors: RLMonitorsConfig = RLMonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``). The trainer and the orchestrator log to one run per monitor."""

    model: SharedModelConfig | None = None
    """Shared model config. If None, falls back to the sub-config model settings."""

    tokenizer: TokenizerConfig | None = None
    """Shared tokenizer config. Propagated to trainer, orchestrator, and inference. If None, each component uses its own tokenizer config (defaulting to model name)."""

    max_steps: int | None = None
    """Maximum training steps of the trainer and the orchestrator. If None, the run does not stop on its own."""

    seq_len: int | None = None
    """Shared sequence length. Propagates to ``trainer.model.seq_len`` and ``orchestrator.seq_len``; a component value that differs is an error. Leave it unset to set the two separately."""

    weight_broadcast: WeightBroadcastSection | None = None
    """How the trainer sends weights to inference. Copied to the trainer, the orchestrator, and inference. If None,
    uses NCCL with launcher-managed inference, and the filesystem without it, with LoRA, or with
    ``rollout_transport.retain``."""

    rollout_transport: ZMQTransportConfig = ZMQTransportConfig()
    """How the orchestrator sends rollouts to the trainer."""

    deployment: RLDeploymentConfig = RLSingleNodeDeploymentConfig()
    """GPU and node placement of the trainer and inference."""

    slurm: SlurmConfig | None = None
    """SLURM configuration. If None, runs locally."""

    dashboard: bool = True
    """Make sure a local dashboard daemon serves this run's output dir (started on
    demand in interactive sessions; an already-running daemon's URL is logged)."""

    dry_run: bool = False
    """Only validate and dump resolved configs, then exit early."""

    @model_validator(mode="after")
    def validate_draft_swaps(self):
        """The orchestrator swaps drafts on the engines, starting from the draft they launch with."""
        speculative = self.orchestrator.speculative_decoding
        if self.launch_draft is not None and speculative is not None and speculative.draft != Path(self.launch_draft):
            raise ValueError(
                "orchestrator.speculative_decoding.draft must be the inference draft at launch; "
                "change it live with update_config"
            )
        return self

    ### Validate configs (e.g. raise for unsupported (combinations of) configs)

    @model_validator(mode="after")
    def auto_setup_infer_nodes(self):
        if self.deployment.type != "multi_node":
            return self

        if self.inference is None:
            inferred_nodes = 0
        elif self.inference.deployment.type == "multi_node":
            inferred_nodes = self.inference.deployment.num_nodes
        elif self.inference.deployment.type == "disaggregated":
            inferred_nodes = self.inference.deployment.num_nodes
        else:
            inferred_nodes = 1

        if self.deployment.num_infer_nodes is None:
            self.deployment.num_infer_nodes = inferred_nodes
        elif (
            self.inference is not None
            and self.inference.deployment.type == "multi_node"
            and self.deployment.num_infer_nodes != inferred_nodes
        ):
            raise ValueError(
                f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must equal "
                f"inference.deployment.num_nodes ({inferred_nodes}) for multi-node inference."
            )
        return self

    @model_validator(mode="after")
    def validate_deployment(self):
        if self.deployment.type == "multi_node":
            if self.slurm is None:
                raise ValueError("Must use SLURM for multi-node deployment.")
            num_infer_nodes = self.deployment.infer_nodes_per_replica
            if num_infer_nodes > 0 and not self.inference:
                raise ValueError("Must configure inference when using multi-node deployment with inference nodes.")
            if num_infer_nodes == 0 and self.inference:
                raise ValueError(
                    "Cannot configure inference with num_infer_nodes = 0. "
                    "Either set num_infer_nodes > 0 or remove the inference config."
                )
            if num_infer_nodes == 0 and not self.trainer.data.fake:
                raise ValueError(
                    "Must use fake data (trainer.data.fake) when num_infer_nodes = 0, "
                    "since no orchestrator or inference server will be running."
                )
        return self

    ### Auto-setup shared configs (before sub-config construction)

    @model_validator(mode="before")
    @classmethod
    def auto_setup_shared_configs(cls, data: Any) -> Any:
        """Propagate shared top-level fields into sub-config dicts before sub-configs
        are constructed. See ``propagate_shared_fields`` for the full
        propagation table, transforms, and the mutex rule.
        """
        return propagate_shared_fields(data)

    @model_validator(mode="after")
    def validate_wandb_online(self):
        """The trainer and the orchestrator log to one shared W&B run, which needs the W&B server."""
        if self.monitors.wandb is not None and self.monitors.wandb.offline:
            raise ValueError("rl logs to one shared W&B run, which cannot run offline: unset monitors.wandb.offline.")
        return self

    @model_validator(mode="after")
    def auto_setup_run_identity(self):
        """Default the W&B and Prime platform run names to ``run.name``.

        Explicit names always win: only unset names inherit, and an explicit W&B
        name also names the platform run. The run identity itself is runtime-only
        ($PRL_RUN_ID / $PRL_RUN_NAME, set by the ``rl`` entrypoint), never sub-config.
        """
        self._resolve_run_name()
        wandb, prime = self.monitors.wandb, self.monitors.prime
        if prime is not None and prime.name is None:
            prime.name = (wandb.name if wandb is not None else None) or self.run.name
        if wandb is not None and wandb.name is None:
            wandb.name = self.run.name
        return self

    ### Validate shared configs (after sub-config construction)

    @model_validator(mode="after")
    def validate_component_ckpt(self):
        """The trainer and the orchestrator checkpoint each step together, so a component's checkpoint settings
        need the run's ``[ckpt]``."""
        if self.ckpt is None:
            for name in ("trainer", "orchestrator"):
                if getattr(self, name).ckpt is not None:
                    raise ValueError(f"[{name}.ckpt] needs [ckpt], which turns checkpointing on for the whole run.")
        return self

    @model_validator(mode="after")
    def validate_shared_configs(self):
        """Cross-component constraints for values set per sub-config rather than through the
        shared fields (``propagate_shared_fields`` already rejects shared vs sub-config conflicts)."""
        trainer, orchestrator, inference = self.trainer, self.orchestrator, self.inference

        def require_equal(name: str, values: dict[str, Any]) -> None:
            if len({repr(v) for v in values.values()}) > 1:
                found = ", ".join(f"{path}={value!r}" for path, value in values.items())
                raise ValueError(f"{name} must match across components ({found}). Set the shared [{name}] instead.")

        if inference is not None:
            require_equal(
                "deployment.gpus_per_node",
                {
                    "deployment.gpus_per_node": self.deployment.gpus_per_node,
                    "inference.deployment.gpus_per_node": inference.deployment.gpus_per_node,
                },
            )
            # The orchestrator queries the inference server it is paired with; without one, it
            # must match the trainer whose weights the external server receives.
            require_equal(
                "model.name",
                {"inference.vllm.model": inference.vllm.model, "orchestrator.model.name": orchestrator.model.name},
            )
        else:
            require_equal(
                "model.name",
                {"trainer.model.name": trainer.model.name, "orchestrator.model.name": orchestrator.model.name},
            )
        # ``tokenizer.name`` / ``trust_remote_code`` may differ (e.g. FP8-quantized inference variants).
        chat_templates = {
            "trainer.tokenizer.chat_template": trainer.tokenizer.chat_template,
        }
        if inference is not None:
            chat_templates["inference.vllm.chat_template"] = inference.vllm.chat_template
        require_equal("tokenizer.chat_template", chat_templates)
        if trainer.model.seq_len < orchestrator.seq_len:
            raise ValueError(
                f"trainer.model.seq_len ({trainer.model.seq_len}) must be >= orchestrator.seq_len "
                f"({orchestrator.seq_len}) so the trainer can handle every sequence the orchestrator produces."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_weight_broadcast(self):
        """Auto-setup shared weight broadcast config for trainer, orchestrator, and inference.

        Defaults to NCCL broadcast when no ``weight_broadcast`` is configured. Falls back to
        filesystem when LoRA is enabled (not yet supported by in-memory transfer), when no
        inference server is configured, or with ``rollout_transport.retain`` (a restarted
        trainer cannot rejoin an in-memory transfer group).
        """
        retain = self.rollout_transport.retain
        if self.weight_broadcast is None:
            if self.trainer.model.lora is not None or self.inference is None or retain:
                self.weight_broadcast = FileSystemWeightBroadcastConfig()
            else:
                self.weight_broadcast = NCCLWeightBroadcastSection()
        if self.weight_broadcast.type != "filesystem" and self.trainer.model.lora is not None:
            raise ValueError(
                "LoRA requires weight_broadcast.type = 'filesystem': vLLM loads adapters only from a "
                "PEFT-shaped directory on disk (LoRAModel.from_local_checkpoint) - in-memory transports "
                "have no disk artifact to load from."
            )
        if self.trainer.model.freeze_engram_tables and self.weight_broadcast.type == "modelexpress":
            raise ValueError(FROZEN_ENGRAM_MODELEXPRESS_ERROR)
        if self.weight_broadcast.type != "filesystem" and retain:
            raise ValueError(
                f"rollout_transport.retain is not yet supported with weight_broadcast.type = "
                f"'{self.weight_broadcast.type}': a restarted trainer cannot rejoin its transfer group. "
                "Use weight_broadcast.type = 'filesystem'."
            )
        return self

    @model_validator(mode="after")
    def validate_enough_devices_for_nccl(self):
        if self.deployment.type == "single_node":
            if self.weight_broadcast.type == "nccl":
                if self.deployment.num_train_gpus + self.deployment.num_infer_gpus < 2:
                    raise ValueError(
                        "NCCL weight broadcast requires at least 2 GPUs to build the broadcast process group."
                    )
        return self

    @model_validator(mode="after")
    def validate_eplb(self):
        if self.inference is not None and self.inference.vllm.enable_eplb:
            raise ValueError("inference.vllm.enable_eplb is not supported with RL weight updates.")
        return self

    @model_validator(mode="after")
    def warn_policy_without_inference(self):
        if self.inference is None and self.launches_orchestrator:
            warnings.warn(
                "No [inference] block is configured, so the launcher does not start the policy inference server. "
                "Every algorithm needs one for evals and weight updates: make sure one serves "
                f"orchestrator.model.client.base_url ({self.orchestrator.model.client.base_url}), or the "
                "orchestrator hangs waiting for it.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def warn_frozen_models_are_external(self):
        if not self.launches_orchestrator:
            return self
        endpoints = [
            f"{teacher.name} ({teacher.base_url})"
            for source in self.orchestrator.train.source
            if isinstance(teacher := getattr(source.algo, "teacher", None), FrozenModelConfig)
        ]
        if endpoints:
            warnings.warn(
                "The launcher does not start frozen models. Make sure these endpoints serve before the orchestrator "
                f"starts, or rollouts hang: {', '.join(dict.fromkeys(endpoints))}",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def warn_lora_without_inference(self):
        if self.trainer.model.lora is not None and self.inference is None:
            warnings.warn(
                "LoRA is enabled, but inference is not configured. When manually starting the inference server, "
                "make sure to set --enable_lora and --max-lora-rank.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def warn_router_replay_without_inference(self):
        if self.trainer.enable_router_replay and self.inference is None:
            warnings.warn(
                "Router replay is enabled, but inference is not configured. When manually starting the inference server, make sure to pass `--enable-return-routed-experts` to the vLLM server.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def validate_score_centering(self):
        if not self.score_centering:
            return self
        if not self.orchestrator.policy_samplings:
            raise ValueError("Score centering requires a policy-sampled training source")
        for sampling in self.orchestrator.policy_samplings:
            if sampling.temperature <= 0:
                raise ValueError("Score centering requires stochastic sampling (temperature > 0)")
            k = self.score_centering_logprobs(sampling)
            if sampling.logprobs is not None and sampling.logprobs < k:
                raise ValueError(f"Score centering needs sampling.logprobs >= {k}")
        return self

    @model_validator(mode="after")
    def warn_sampling_masks_without_inference(self):
        if self.captures_sampling_masks and self.inference is None:
            warnings.warn(
                "Truncated train sampling or sampler logprobs with no managed inference server: set "
                "`enable_return_sampling_mask = true` on the standalone server's config so it "
                "returns the sampling masks and sampler logprobs the trainer needs.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def warn_qwen35_plus_prefill_cudagraph(self):
        if self.inference is None:
            return self
        vllm = self.inference.vllm
        model_name = vllm.model or self.model.name
        if not re.search(r"qwen(?:3\.[5-9]|4)(?:[^0-9]|$)", model_name, re.IGNORECASE):
            return self
        extra = vllm.model_extra or {}
        if extra.get("enforce_eager"):
            return self
        cc = extra.get("compilation_config")
        has_prefill_cg = isinstance(cc, dict) and (
            cc.get("cudagraph_mode") == "NONE"
            or any(
                cc.get(key) is not None
                for key in (
                    "max_prefill_cudagraph_capture_tokens",
                    "prefill_cudagraph_capture_token_sizes",
                    "max_cudagraph_capture_size",
                    "cudagraph_capture_sizes",
                )
            )
        )
        is_colocated_dp_ep = (
            vllm.enable_expert_parallel
            and isinstance(vllm.data_parallel_size, int)
            and vllm.data_parallel_size > 1
            and self.inference.deployment.type != "disaggregated"
        )
        missing_cg = not has_prefill_cg
        missing_psi = is_colocated_dp_ep and "prefill_schedule_interval" not in extra
        if not missing_cg and not missing_psi:
            return self
        if missing_cg and missing_psi:
            warnings.warn(
                f"{model_name} on SM90 (H100/H200) defaults to a 512-token prefill CUDA graph cap "
                "(vllm-project/vllm#65973) and unaligned DP prefill steps, which can halve multi-turn DEP "
                "throughput. On Hopper GPUs, consider setting [inference.vllm] "
                "compilation_config = { max_prefill_cudagraph_capture_tokens = 4096 } and "
                "prefill_schedule_interval = 2 (not needed on B200/SM100).",
                stacklevel=2,
            )
        elif missing_cg:
            warnings.warn(
                f"{model_name} on SM90 (H100/H200) defaults to a 512-token prefill CUDA graph cap "
                "(vllm-project/vllm#65973), causing >512-token prefill chunks to run in eager Python. "
                "On Hopper GPUs, consider setting [inference.vllm] "
                "compilation_config = { max_prefill_cudagraph_capture_tokens = 4096 } (not needed on B200/SM100).",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"{model_name} with colocated DP+EP defaults to prefill_schedule_interval = 1, so staggered "
                "prefills pull pure-decode ranks out of FULL CUDA graphs. Consider setting [inference.vllm] "
                "prefill_schedule_interval = 2.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def validate_mooncake_offload_requires_slurm(self):
        if (
            self.slurm is None
            and self.inference is not None
            and self.inference.kv_cache_offload is not None
            and self.inference.kv_cache_offload.type == "mooncake"
        ):
            raise ValueError(
                "Mooncake KV offload requires SLURM — the per-node store is launched by the sbatch "
                "template. Use inference.kv_cache_offload.type='native' for local runs."
            )
        return self

    @model_validator(mode="after")
    def validate_disaggregated_nodes(self):
        if self.inference is None or self.inference.deployment.type != "disaggregated":
            return self
        if self.deployment.type != "multi_node":
            return self
        expected_infer_nodes = self.inference.deployment.num_nodes
        if self.deployment.infer_nodes_per_replica != expected_infer_nodes:
            raise ValueError(
                f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must equal the derived "
                f"disaggregated inference nodes per replica ({expected_infer_nodes})."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        """Auto-setup the default single-node/multi-node SLURM template if no custom template is provided."""
        self._resolve_run_name()
        if self.slurm is not None and self.slurm.job_name is None:
            self.slurm.job_name = self.run.name
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                if self.deployment.type == "single_node":
                    self.slurm.template_path = templates_dir / "single_node_rl.sbatch.j2"
                else:
                    self.slurm.template_path = templates_dir / "multi_node_rl.sbatch.j2"
        return self

    @model_validator(mode="after")
    def validate_components(self):
        """Build every component config, so a config that resolves can always launch. Settings that must agree
        across processes are checked on the configs the processes read."""
        self._resolve_run_name()
        components = self.components()
        engines = {name: config for name, config in components.items() if isinstance(config, EngineConfig)}
        orchestrator = components.get("orchestrator")
        compute = self.trainer.model.moe.compute
        if isinstance(compute, NVFP4MoEComputeConfig):
            validate_nvfp4_engines(compute, engines)
        if self.deployment.type == "single_node" and self.inference is not None:
            # The local launch serves the policy on inference.server.port; the orchestrator must send there.
            assert isinstance(orchestrator, OrchestratorConfig)
            client_port = urlparse(orchestrator.model.client.base_url).port
            if client_port != self.inference.server.port:
                raise ValueError(
                    f"orchestrator.model.client.base_url port ({client_port}) does not match inference.server.port "
                    f"({self.inference.server.port}). Update the base_url to use port {self.inference.server.port}."
                )
        if isinstance(orchestrator, OrchestratorConfig) and any(e.speculative_configs for e in engines.values()):
            # Speculative verification captures replayed supports, not untruncated sampler rows.
            if any(not s.truncates_distribution() and s.logprobs for s in orchestrator.policy_samplings):
                raise ValueError(
                    "With speculative decoding, sampler logprobs (e.g. score centering) need truncated train sampling"
                )
        return self

    ### Warnings
