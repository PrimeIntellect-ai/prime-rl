import uuid
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import (
    BaseConfig,
    ComponentConfig,
    EntrypointConfig,
    Placement,
    build_component_config,
    default_output_dir,
)
from prime_rl.configs.blocks.ckpt import ResumeConfig, ckpt_output_dir
from prime_rl.configs.blocks.deployment import BaseMultiNodeDeploymentConfig, BaseSingleNodeDeploymentConfig
from prime_rl.configs.blocks.model import TokenizerConfig, VLMConfig
from prime_rl.configs.blocks.monitors import FileMonitorConfig, PrimeMonitorConfig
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
    reject_explicit_data_parallel_size,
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
from prime_rl.configs.components.orchestrator.sampling import TrainSamplingConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer import TrainerConfig, TrainerSection
from prime_rl.configs.components.trainer.ckpt import RemoteCheckpointConfig
from prime_rl.configs.components.trainer.model import InitConfig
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

    # [ckpt] leaves. (Bare empty ``[ckpt]`` block enablement is at the end.)
    for leaf in ("output_dir", "interval", "keep_last", "keep_interval"):
        propagate(f"ckpt.{leaf}", f"trainer.ckpt.{leaf}", f"orchestrator.ckpt.{leaf}")
    propagate("ckpt.rollouts", "orchestrator.ckpt.rollouts")
    propagate("ckpt.rollouts_save_timeout", "orchestrator.ckpt.rollouts_save_timeout")
    propagate("ckpt.async_save", "trainer.ckpt.async_save")
    propagate("ckpt.remote", "trainer.ckpt.remote")

    # [monitors.wandb] leaves. (Bare empty ``[monitors.wandb]`` block enablement is at the end.)
    # ``monitors.wandb.name`` flows verbatim to both sub-configs: the rl entrypoint
    # always runs W&B in shared mode, so both log to one run.
    for leaf in ("project", "entity", "name", "group", "tags"):
        propagate(
            f"monitors.wandb.{leaf}",
            f"trainer.monitors.wandb.{leaf}",
            f"orchestrator.monitors.wandb.{leaf}",
        )

    # [monitors.file] leaf. (Bare empty ``[monitors.file]`` block enablement is at the end.)
    propagate("monitors.file.path", "trainer.monitors.file.path", "orchestrator.monitors.file.path")

    # [monitors.prime] leaf.
    propagate("monitors.prime.name", "trainer.monitors.prime.name", "orchestrator.monitors.prime.name")

    # [tokenizer]. ``name`` also flows to ``inference.vllm`` (vLLM's ``--tokenizer``, which also picks its "auto"
    # parsers) and ``chat_template`` too (vLLM's ``--chat-template``); ``trust_remote_code`` can legitimately differ
    # between sub-configs (auto-derived from model names, which may differ for FP8-quantized inference variants).
    propagate("tokenizer.name", "trainer.tokenizer.name", "orchestrator.tokenizer.name", "inference.vllm.tokenizer")
    propagate(
        "tokenizer.trust_remote_code",
        "trainer.tokenizer.trust_remote_code",
        "orchestrator.tokenizer.trust_remote_code",
    )
    propagate(
        "tokenizer.chat_template",
        "trainer.tokenizer.chat_template",
        "orchestrator.tokenizer.chat_template",
        "inference.vllm.chat_template",
    )

    propagate("resume", "trainer.resume", "orchestrator.resume")

    # [rollout_transport] → both sub-configs (host is launcher-injected for zmq multi-node).
    propagate("rollout_transport", "trainer.rollout_transport", "orchestrator.rollout_transport")

    # Top-level scalars.
    propagate("max_steps", "trainer.max_steps", "orchestrator.max_steps")
    propagate("seq_len", "trainer.model.seq_len", "orchestrator.seq_len")

    # [deployment] gpus_per_node → inference: the nested inference deployment sizes its
    # engines per node from its own copy.
    propagate("deployment.gpus_per_node", "inference.deployment.gpus_per_node")

    # Cascade trainer.tokenizer.chat_template → inference.vllm.chat_template
    # (vLLM ``--chat-template``). Read trainer's value *after* the shared
    # propagation above so we cover both:
    #   - shared ``[tokenizer] chat_template`` (already filled all three above,
    #     this re-fill is a no-op via fill-if-absent), and
    #   - ``[trainer.tokenizer] chat_template`` set directly without shared
    #     (only path that reaches inference; ``RLConfig.validate_shared_configs``
    #     would otherwise complain about the missing inference value).
    trainer_chat_template = get("trainer.tokenizer.chat_template")
    if trainer_chat_template is not None:
        fill("inference.vllm.chat_template", trainer_chat_template)

    # Bare ``[ckpt]`` / ``[monitors.wandb]`` block: presence-only signal that
    # enables the section with defaults on both sub-configs. Necessary because
    # ``trainer.ckpt`` / ``orchestrator.ckpt`` are Optional[None] by default —
    # without this an empty shared block would be a no-op. Leaf-level conflicts
    # (e.g. shared ``ckpt.interval`` vs ``trainer.ckpt.interval``) are already
    # caught above; the bare block is exempt because ``[ckpt]`` +
    # ``[trainer.ckpt] skip_optimizer = true`` is a legitimate "enable + customise
    # per side" pattern. CLI ``--no-ckpt`` / ``--no-monitors.wandb`` land as the
    # *string* ``"None"`` until ``BaseConfig``'s parent-class validator converts
    # it, which happens after this one — the disable must propagate too, since
    # the monitor sub-configs default to enabled.
    presence_targets = {
        "ckpt": ("trainer", "orchestrator"),
        "monitors.wandb": ("trainer", "orchestrator"),
        "monitors.file": ("trainer", "orchestrator"),
        "monitors.prime": ("trainer", "orchestrator"),
    }
    for key, targets in presence_targets.items():
        value = get(key)
        if isinstance(value, dict):
            for target in targets:
                fill(f"{target}.{key}", {})
        elif value == "None":
            for target in targets:
                fill(f"{target}.{key}", "None")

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


class SharedWandbConfig(BaseConfig):
    """The ``rl`` entrypoint's shared W&B config. Trainer and orchestrator log to one W&B run."""

    project: str | None = "prime-rl"
    """W&B project."""

    entity: str | None = None
    """W&B entity."""

    name: str | None = None
    """W&B run name. Inherits ``run.name`` when unset."""

    group: str | None = None
    """W&B group."""

    tags: list[str] | None = None
    """W&B tags attached to the run."""


class SharedMonitorsConfig(BaseConfig):
    """The ``rl`` entrypoint's shared monitor configs, propagated to trainer and orchestrator."""

    wandb: SharedWandbConfig | None = None
    """Shared W&B config. Propagated to trainer and orchestrator."""

    file: FileMonitorConfig | None = None
    """Shared local JSONL metric sink. If set, enables ``<output_dir>/monitors/file/metrics.jsonl`` on both trainer and orchestrator."""

    prime: PrimeMonitorConfig | None = None
    """Shared Prime platform monitor. Propagated to trainer and orchestrator, which log to one Prime run."""


class SharedCheckpointConfig(BaseConfig):
    """The ``rl`` entrypoint's shared checkpoint config, propagated to trainer and orchestrator."""

    output_dir: Path | None = None
    """Override directory for checkpoints and weights. When set, checkpoints and weight snapshots are written here instead of under the trainer ``output_dir``."""

    interval: int | None = None
    """Interval at which to save checkpoints."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints on disk. If None, never clean old checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep checkpoints at every N steps permanently (e.g. ``keep_interval=100`` keeps step 100, 200, ...). If None, no interval-based keeping."""

    rollouts: bool = False
    """Also checkpoint the orchestrator's finished but unshipped episodes and its running rollouts, so a resumed run continues them (``orchestrator.ckpt.rollouts``)."""

    rollouts_save_timeout: int = Field(120, ge=1)
    """Seconds each running rollout gets to take its memory checkpoint at a rollout checkpoint (``orchestrator.ckpt.rollouts_save_timeout``)."""

    async_save: bool | None = None
    """Write trainer checkpoints in the background (see ``trainer.ckpt.async_save``). If None, uses the trainer's default."""

    remote: RemoteCheckpointConfig | None = None
    """Mirror the trainer checkpoints to an object store (see ``trainer.ckpt.remote``)."""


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
        if self.inference is None:
            return 1
        return self.inference.vllm.data_parallel_size * self.inference.vllm.tensor_parallel_size

    def trainer_config(self) -> TrainerConfig:
        """The trainer process's config: ``[trainer]`` plus the fields the launcher fills."""
        # Inference servers on other nodes connect to the trainer's rendezvous.
        host = "0.0.0.0" if self.deployment.type == "multi_node" else "localhost"
        return build_component_config(
            TrainerConfig,
            self.trainer,
            output_dir=self.run_dir,
            weight_broadcast=weight_broadcast_config(self.weight_broadcast, self.inference_world_size, host),
        )

    def orchestrator_config(self) -> OrchestratorConfig:
        """The orchestrator process's config: ``[orchestrator]`` plus the fields the launcher fills."""
        return build_component_config(
            OrchestratorConfig,
            self.orchestrator,
            output_dir=self.run_dir,
            weight_broadcast=weight_broadcast_config(self.weight_broadcast, self.inference_world_size),
            env_worker_pool_replicas=self.env_worker_pool_replicas,
        )

    def engine_configs(self) -> dict[str, EngineConfig]:
        """The engine process configs, keyed like ``components()``: ``[inference]`` plus the weight transport."""
        if self.inference is None:
            return {}
        engines = self.inference.engine_configs(self.weight_broadcast.type)
        for engine in engines.values():
            # The launcher gives every engine the run's admin token, so none may serve its admin routes open.
            engine.server.require_admin_token = True
        return engines

    def router_config(self) -> RouterConfig | None:
        """The router process's config. A multi-node launcher passes the engine URLs at start."""
        if self.inference is None:
            return None
        return self.inference.router_config(local=self.deployment.type == "single_node")

    def env_worker_pool_configs(self) -> dict[str, EnvWorkerPoolConfig]:
        """The config of every env worker pool the run starts, keyed ``envs/<split>/<source name>``."""
        retain = self.rollout_transport is not None and self.rollout_transport.retain
        save_dir = ckpt_output_dir(self.run_dir, self.orchestrator.ckpt)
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

    def components(self) -> dict[str, ComponentConfig]:
        components: dict[str, ComponentConfig] = {"trainer": self.trainer_config()}
        modelexpress = self.modelexpress_server_config()
        if modelexpress is not None:
            components["modelexpress-server"] = modelexpress
        if self.deployment.type == "multi_node" and self.deployment.infer_nodes_per_replica == 0:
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
        """Fill the auto-generated run name and directory (idempotent — called by every
        validator that reads them, so it does not depend on validator ordering)."""
        if self.run.name is None:
            envs = "+".join(dict.fromkeys(source.resolved_name for source in self.orchestrator.train.source))
            model = self.trainer.model.name.split("/")[-1]
            self.run.name = f"{envs or 'no-env'}--{model}--{uuid.uuid4().hex[:8]}".lower()
        if self.run.dir is None:
            self.run.dir = self.run.name

    ### Shared configurations

    log: SharedLogConfig = SharedLogConfig()
    """Shared log config. Propagated to trainer, orchestrator, and inference."""

    ckpt: SharedCheckpointConfig | None = None
    """Shared checkpoint config. If None, falls back to the sub-config checkpoint settings."""

    resume: ResumeConfig | None = None
    """Resume the run from a checkpoint (point at it with the previous run's ``run.name``). Without ``[ckpt]`` the run loads the checkpoint but saves no new ones. If None, does not resume."""

    monitors: SharedMonitorsConfig = SharedMonitorsConfig()
    """Shared monitor configs (``monitors.wandb``, ``monitors.file``, ``monitors.prime``). Propagated to trainer and orchestrator."""

    model: SharedModelConfig | None = None
    """Shared model config. If None, falls back to the sub-config model settings."""

    tokenizer: TokenizerConfig | None = None
    """Shared tokenizer config. Propagated to trainer, orchestrator, and inference. If None, each component uses its own tokenizer config (defaulting to model name)."""

    max_steps: int | None = None
    """Shared maximum training steps. If None, falls back to the sub-config ``max_steps``."""

    seq_len: int | None = None
    """Shared sequence length. Propagates to ``trainer.model.seq_len`` and ``orchestrator.seq_len``; a component value that differs is an error. Leave it unset to set the two separately."""

    weight_broadcast: WeightBroadcastSection | None = None
    """How the trainer sends weights to inference. Copied to the trainer, the orchestrator, and inference. If None,
    uses NCCL with launcher-managed inference, else the filesystem."""

    rollout_transport: ZMQTransportConfig | None = None
    """How the orchestrator sends rollouts to the trainer. Propagated to both."""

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
    def auto_setup_draft_swaps(self):
        """The orchestrator swaps drafts on the engines, starting from the draft they launch with."""
        dynamo = self.orchestrator.model.client.dynamo
        if self.inference is None or (dynamo is not None and dynamo.enabled):
            return self
        draft = (getattr(self.inference.vllm, "speculative_config", None) or {}).get("model")
        if draft is None:
            return self
        if self.orchestrator.speculative_decoding is None:
            self.orchestrator.speculative_decoding = SpeculativeDecodingConfig(draft=draft)
        elif self.orchestrator.speculative_decoding.draft != Path(draft):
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
    def auto_setup_run_name(self):
        self._resolve_run_name()
        return self

    @model_validator(mode="after")
    def auto_setup_run_identity(self):
        """Default the W&B and Prime platform run names to ``run.name``.

        Explicit names always win: only unset names inherit. Runs after the
        orchestrator's own ``auto_setup_prime_monitor_name``, so an explicitly
        set W&B name still takes precedence for the platform run name. The run
        identity itself is runtime-only ($PRL_RUN_ID / $PRL_RUN_NAME, set by the
        ``rl`` entrypoint), never sub-config.
        """
        self._resolve_run_name()
        for wandb in (self.monitors.wandb, self.trainer.monitors.wandb, self.orchestrator.monitors.wandb):
            if wandb is not None and wandb.name is None:
                wandb.name = self.run.name
        for prime in (self.monitors.prime, self.trainer.monitors.prime, self.orchestrator.monitors.prime):
            if prime is not None and prime.name is None:
                prime.name = self.run.name
        return self

    ### Validate shared configs (after sub-config construction)

    @model_validator(mode="after")
    def validate_shared_configs(self):
        """Cross-component constraints for values set per sub-config rather than through the
        shared fields (``propagate_shared_fields`` already rejects shared vs sub-config conflicts)."""
        trainer, orchestrator, inference = self.trainer, self.orchestrator, self.inference

        def require_equal(name: str, values: dict[str, Any]) -> None:
            if len({repr(v) for v in values.values()}) > 1:
                found = ", ".join(f"{path}={value!r}" for path, value in values.items())
                raise ValueError(f"{name} must match across components ({found}). Set the shared [{name}] instead.")

        # The components log to one run per monitor, so a monitor is on in all or none.
        for name in ("wandb", "file", "prime"):
            require_equal(
                f"monitors.{name}",
                {
                    f"{component}.monitors.{name}": getattr(config.monitors, name) is not None
                    for component, config in (("trainer", trainer), ("orchestrator", orchestrator))
                },
            )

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
            "orchestrator.tokenizer.chat_template": orchestrator.tokenizer.chat_template,
        }
        if inference is not None:
            chat_templates["inference.vllm.chat_template"] = inference.vllm.chat_template
        require_equal("tokenizer.chat_template", chat_templates)
        require_equal(
            "max_steps", {"trainer.max_steps": trainer.max_steps, "orchestrator.max_steps": orchestrator.max_steps}
        )
        require_equal("resume", {"trainer.resume": trainer.resume, "orchestrator.resume": orchestrator.resume})
        if trainer.model.seq_len < orchestrator.seq_len:
            raise ValueError(
                f"trainer.model.seq_len ({trainer.model.seq_len}) must be >= orchestrator.seq_len "
                f"({orchestrator.seq_len}) so the trainer can handle every sequence the orchestrator produces."
            )
        if (trainer.ckpt is None) != (orchestrator.ckpt is None):
            raise ValueError(
                "Checkpointing must be configured on both trainer and orchestrator. Use the shared [ckpt]."
            )
        if trainer.ckpt and orchestrator.ckpt:
            # Both halves of a step share one directory and one retention policy.
            for leaf in ("output_dir", "interval", "keep_last", "keep_interval"):
                require_equal(
                    f"ckpt.{leaf}",
                    {
                        f"trainer.ckpt.{leaf}": getattr(trainer.ckpt, leaf),
                        f"orchestrator.ckpt.{leaf}": getattr(orchestrator.ckpt, leaf),
                    },
                )
        trainer_wandb, orchestrator_wandb = trainer.monitors.wandb, orchestrator.monitors.wandb
        if trainer_wandb and orchestrator_wandb:
            require_equal(
                "monitors.wandb.project",
                {
                    "trainer.monitors.wandb.project": trainer_wandb.project,
                    "orchestrator.monitors.wandb.project": orchestrator_wandb.project,
                },
            )
        return self

    @model_validator(mode="after")
    def auto_setup_dummy_load(self):
        """A scratch init reaches inference with the trainer's startup broadcast, so vLLM loads no weights unless
        ``inference.vllm.load_format`` is set."""
        if self.inference is not None:
            setup_dummy_load(self.inference, self.trainer.model.init.type == "scratch")
        return self

    @model_validator(mode="after")
    def auto_setup_weight_broadcast(self):
        """Auto-setup shared weight broadcast config for trainer, orchestrator, and inference.

        Defaults to NCCL broadcast when no ``weight_broadcast`` is configured. Falls back to
        filesystem when LoRA is enabled (not yet supported by in-memory transfer), when no
        inference server is configured, or with ``rollout_transport.retain`` (a restarted
        trainer cannot rejoin an in-memory transfer group).
        """
        retain = self.trainer.rollout_transport.retain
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
    def auto_setup_rollout_transport(self):
        """Resolve the shared ``rollout_transport`` from the sub-configs so the launcher can
        read ``retain`` from it (mirrors ``auto_setup_weight_broadcast``).

        ``rollout_transport`` may be set either as the shared block (propagated down to both
        sub-configs by ``propagate_shared_fields``) or directly on
        ``trainer.rollout_transport`` / ``orchestrator.rollout_transport`` (the documented
        fallback). Either way the shared field must reflect the resolved per-component
        transport.
        """
        if self.trainer.rollout_transport.retain != self.orchestrator.rollout_transport.retain:
            raise ValueError(
                "trainer.rollout_transport.retain != orchestrator.rollout_transport.retain; set the "
                "shared [rollout_transport] instead."
            )
        if self.rollout_transport is None:
            self.rollout_transport = self.trainer.rollout_transport
        return self

    @model_validator(mode="after")
    def validate_eplb(self):
        if self.inference is not None and self.inference.vllm.enable_eplb:
            raise ValueError("inference.vllm.enable_eplb is not supported with RL weight updates.")
        return self

    @model_validator(mode="after")
    def auto_setup_lora(self):
        if self.trainer.model.lora is not None:
            if self.inference is not None:
                self.inference.vllm.enable_lora = True
                set_max_lora_rank(self.inference.vllm, self.trainer.model.lora.rank)
            else:
                warnings.warn(
                    "LoRA is enabled, but inference is not configured. When manually starting the inference server, "
                    "make sure to set --enable_lora and --max-lora-rank.",
                    stacklevel=2,
                )

        return self

    @model_validator(mode="after")
    def auto_setup_router_replay(self):
        if self.trainer.enable_router_replay:
            if self.inference is not None:
                if self.inference.vllm.enable_return_routed_experts is False:
                    warnings.warn(
                        "Router replay is enabled, but inference.vllm.enable_return_routed_experts is False. Setting to True.",
                        stacklevel=2,
                    )
                self.inference.vllm.enable_return_routed_experts = True
            else:
                warnings.warn(
                    "Router replay is enabled, but inference is not configured. When manually starting the inference server, make sure to pass `--enable-return-routed-experts` to the vLLM server.",
                    stacklevel=2,
                )
        return self

    @model_validator(mode="after")
    def auto_setup_nvfp4_experts(self):
        """NVFP4 trainer experts reproduce vLLM's online ``nvfp4_per_token`` experts on the FlashInfer TRT-LLM backend
        (vLLM's other backends round differently), so every engine must run them, with the trainer's FlashInfer
        quantizer settings. Disaggregated roles can override both, so each role is checked."""
        compute = self.trainer.model.moe.compute
        if not isinstance(compute, NVFP4MoEComputeConfig) or self.inference is None:
            return self
        vllm = self.inference.vllm
        if getattr(vllm, "moe_backend", None) is None:
            vllm.moe_backend = "flashinfer_trtllm"
        for name, value in compute.flashinfer_env.items():
            self.inference.env_vars.setdefault(name, value)
        deployment = self.inference.deployment
        roles = {"inference": ({}, {})} | {
            role: (getattr(deployment, f"{role}_vllm_overrides", {}), getattr(deployment, f"{role}_env_vars", {}))
            for role in ("prefill", "decode")
        }
        for role, (overrides, env_vars) in roles.items():
            quantization, quantization_config, moe_backend = (
                overrides.get(key, getattr(vllm, key, None))
                for key in ("quantization", "quantization_config", "moe_backend")
            )
            if (
                quantization != "online"
                or (quantization_config or {}).get("moe") != "nvfp4_per_token"
                or moe_backend != "flashinfer_trtllm"
            ):
                raise ValueError(
                    "trainer.model.moe.compute.type = 'nvfp4' needs engines on vLLM's online nvfp4_per_token experts "
                    f"with moe_backend = 'flashinfer_trtllm', but the {role} engines run quantization = "
                    f"{quantization!r}, quantization_config = {quantization_config!r}, moe_backend = {moe_backend!r}."
                )
            env_vars = {**self.inference.env_vars, **env_vars}
            disagreeing = {
                name: env_vars[name] for name, value in compute.flashinfer_env.items() if env_vars[name] != value
            }
            if disagreeing:
                raise ValueError(
                    f"The {role} engines' {disagreeing} disagree with the trainer's NVFP4 experts "
                    f"({compute.flashinfer_env}); set them through trainer.model.moe.compute."
                )
        return self

    @model_validator(mode="after")
    def validate_llmd_no_routed_experts(self):
        """Reject routed-expert return with the llm-d router (breaks P/D, unverified for multi-node).

        Runs after ``auto_setup_router_replay`` so it also catches the
        ``trainer.enable_router_replay`` path, which sets the inference flag here
        (after InferenceSection's own validators, which therefore miss it).
        """
        if self.inference is not None and self.inference.vllm.enable_return_routed_experts:
            router = self.inference.router
            if router is not None and router.type == "llm-d":
                raise ValueError(
                    "The llm-d router backend does not support routed-expert return "
                    "(inference.vllm.enable_return_routed_experts / trainer.enable_router_replay): it "
                    "breaks P/D and is unverified for multi-node. Use router type 'vllm-router' "
                    "for router-replay runs."
                )
        return self

    @model_validator(mode="after")
    def validate_multi_node_requires_router(self):
        if self.deployment.type == "multi_node" and self.inference is not None and self.inference.router is None:
            raise ValueError("Multi-node deployments require inference.router to front the per-rank engines.")
        return self

    @model_validator(mode="after")
    def auto_setup_score_centering(self):
        loss = self.trainer.loss
        if loss.type != "icepop" or not loss.score_centering:
            return self
        if not self.orchestrator.policy_samplings:
            raise ValueError("Score centering requires a policy-sampled training source")

        def request_logprobs(sampling: TrainSamplingConfig) -> TrainSamplingConfig:
            if sampling.temperature <= 0:
                raise ValueError("Score centering requires stochastic sampling (temperature > 0)")
            # A replayed support comes back whole with its sampler logprobs, whatever the count
            k = 1 if sampling.truncates_distribution() else loss.score_centering_topk
            if sampling.logprobs is not None and sampling.logprobs < k:
                raise ValueError(f"Score centering needs sampling.logprobs >= {k}")
            return sampling.model_copy(update={"logprobs": max(sampling.logprobs or 0, k)})

        self.orchestrator.update_policy_samplings(request_logprobs)
        return self

    @model_validator(mode="after")
    def validate_dynamo_sampling(self):
        """Score centering requests a logprob head after the orchestrator validated, so check again."""
        dynamo = self.orchestrator.model.client.dynamo
        if dynamo is not None and dynamo.enabled and (conflict := self.orchestrator.dynamo_sampling_conflict()):
            raise ValueError(f"Dynamo engines cannot serve {conflict}: their sidecar rejects prime-rl's extra_args")
        return self

    @model_validator(mode="after")
    def validate_speculative_sampler_logprobs(self):
        """Speculative verification captures replayed supports, not untruncated sampler rows."""
        if self.inference is None or not getattr(self.inference.vllm, "speculative_config", None):
            return self
        if any(not s.truncates_distribution() and s.logprobs for s in self.orchestrator.policy_samplings):
            raise ValueError(
                "With speculative decoding, sampler logprobs (e.g. score centering) need truncated train sampling"
            )
        return self

    @model_validator(mode="after")
    def auto_setup_sampling_mask_capture(self):
        """Truncated train sampling needs the inference server to return the sampling
        masks the trainer replays, and recorded sampler logprobs are captured next to them.
        Only opted-in requests capture masks; eval requests retain independent sampling settings."""
        if not any(
            sampling.truncates_distribution() or sampling.logprobs for sampling in self.orchestrator.policy_samplings
        ):
            return self
        if self.inference is None:
            warnings.warn(
                "Truncated train sampling or sampler logprobs with no managed inference server: set "
                "`enable_return_sampling_mask = true` on the standalone server's config so it "
                "returns the sampling masks and sampler logprobs the trainer needs.",
                stacklevel=2,
            )
            return self
        self.inference.enable_return_sampling_mask = True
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
    def auto_setup_deployment(self):
        if self.deployment.type == "single_node":  # single-node
            # fill up inference capacity with dp ranks
            if self.inference is not None:
                num_infer_gpus = self.deployment.num_infer_gpus
                if num_infer_gpus != self.inference.vllm.data_parallel_size * self.inference.vllm.tensor_parallel_size:
                    reject_explicit_data_parallel_size(self.inference.vllm, num_infer_gpus)
                    assert num_infer_gpus % self.inference.vllm.tensor_parallel_size == 0, (
                        "Number of inference GPUs must be divisible by the tensor parallel size"
                    )
                    self.inference.vllm.data_parallel_size = num_infer_gpus // self.inference.vllm.tensor_parallel_size
                # Ensure api_server_count matches DP so all workers are created.
                # Without this, in-memory weight transfer expects dp*tp workers
                # but only api_server_count*tp exist, causing a deadlock.
                dp = self.inference.vllm.data_parallel_size
                if self.inference.vllm.api_server_count < dp and not self.inference.vllm.enable_lora:
                    self.inference.vllm.api_server_count = dp

        elif self.deployment.type == "multi_node":  # multi-node
            if (
                self.inference is not None
                and self.inference.vllm.enable_expert_parallel
                and self.inference.deployment.type != "disaggregated"
            ):
                inference_tp = self.inference.vllm.tensor_parallel_size
                if self.deployment.gpus_per_node % inference_tp != 0:
                    raise ValueError(
                        "deployment.gpus_per_node must be divisible by inference.vllm.tensor_parallel_size "
                        "when inference.vllm.enable_expert_parallel is enabled in multi-node deployment."
                    )

                inferred_dp_local = self.deployment.gpus_per_node // inference_tp
                total_infer_gpus = self.deployment.infer_nodes_per_replica * self.deployment.gpus_per_node
                expected_global_world_size = self.inference.vllm.data_parallel_size * inference_tp
                if expected_global_world_size != total_infer_gpus:
                    raise ValueError(
                        "For multi-node expert parallel inference, inference.vllm.data_parallel_size * inference.vllm.tensor_parallel_size "
                        f"must match total inference GPUs ({total_infer_gpus}), got {expected_global_world_size}."
                    )

                if self.inference.vllm.data_parallel_size_local is None:
                    self.inference.vllm.data_parallel_size_local = inferred_dp_local
                elif self.inference.vllm.data_parallel_size_local != inferred_dp_local:
                    raise ValueError(
                        "inference.vllm.data_parallel_size_local must equal deployment.gpus_per_node / inference.vllm.tensor_parallel_size "
                        f"({inferred_dp_local}) when inference.vllm.enable_expert_parallel is enabled in multi-node deployment."
                    )

                if (
                    not self.inference.vllm.enable_lora
                    and self.inference.vllm.api_server_count == self.inference.vllm.data_parallel_size
                ):
                    self.inference.vllm.api_server_count = inferred_dp_local

            # Auto-infer DP and api_server_count for standard multi-node inference.
            # Without EP, vLLM only creates api_server_count * tp workers per node,
            # not gpus_per_node workers. If DP isn't set, the broadcast group expects
            # more workers than exist, deadlocking in-memory transfer initialization.
            if (
                self.inference is not None
                and not self.inference.vllm.enable_expert_parallel
                and self.inference.deployment.type != "disaggregated"
            ):
                dp_per_node = self.deployment.gpus_per_node // self.inference.vllm.tensor_parallel_size
                if self.inference.vllm.data_parallel_size == 1 and dp_per_node > 1:
                    self.inference.vllm.data_parallel_size = dp_per_node
                if self.inference.vllm.data_parallel_size_local is None and dp_per_node > 1:
                    self.inference.vllm.data_parallel_size_local = dp_per_node
                if self.inference.vllm.api_server_count == 1 and dp_per_node > 1:
                    self.inference.vllm.api_server_count = dp_per_node

        return self

    @model_validator(mode="after")
    def auto_setup_disaggregated_inference(self):
        """Auto-setup for disaggregated P/D inference within a multi-node deployment."""
        if self.inference is None or self.inference.deployment.type != "disaggregated":
            return self
        if self.deployment.type != "multi_node":
            return self

        infer_deploy = self.inference.deployment
        expected_infer_nodes = infer_deploy.num_nodes
        if self.deployment.infer_nodes_per_replica != expected_infer_nodes:
            raise ValueError(
                f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must equal the derived "
                f"disaggregated inference nodes per replica ({expected_infer_nodes})."
            )

        if "inference_metrics_roles" not in self.orchestrator.model_fields_set:
            # External-LB: one admin client per DP rank, so roles expand per rank
            # (stride = dp_local = gpus_per_node / tp). ADMIN_URLS lists all prefill
            # ranks, then all decode ranks, per replica — match that order.
            stride = self.deployment.gpus_per_node // self.inference.vllm.tensor_parallel_size
            role_order = ["prefill"] * (infer_deploy.num_prefill_nodes * stride) + ["decode"] * (
                infer_deploy.num_decode_nodes * stride
            )
            self.orchestrator = self.orchestrator.model_copy(
                update={"inference_metrics_roles": role_order * self.deployment.num_infer_replicas}
            )
        return self

    @model_validator(mode="after")
    def auto_setup_inference_client(self):
        """Auto-configure the orchestrator policy client from the inference server config.

        When no train env samples from the policy (e.g. sft_distill), set
        base_url. Policy-sourced algorithms rely on the ClientConfig default
        (``["http://localhost:8000/v1"]``), which already matches the
        auto-launched policy router at inference.server.port = 8000.
        """
        if self.inference is None:
            return self
        client = self.orchestrator.model.client
        if not self.orchestrator.any_policy_sourced and "base_url" not in client.model_fields_set:
            host = self.inference.server.host or "localhost"
            port = self.inference.server.port
            client.base_url = f"http://{host}:{port}/v1"
        if (
            self.deployment.type == "single_node"
            and self.inference.router is not None
            and "admin_base_url" not in client.model_fields_set
        ):
            # Admin ops (pause/update_weights/resume) must bypass the router and hit
            # the engine directly; multi-node runs get ADMIN_URLS from the sbatch.
            host = self.inference.server.host or "localhost"
            client.admin_base_url = [f"http://{host}:{self.inference.backend_port}/v1"]
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        """Auto-setup the default single-node/multi-node SLURM template if no custom template is provided."""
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
        """Build every component config, so a config that resolves can always launch."""
        self.components()
        return self

    ### Warnings
