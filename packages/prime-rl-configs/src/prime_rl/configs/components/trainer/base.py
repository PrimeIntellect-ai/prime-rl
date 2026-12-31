import uuid
import warnings
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from prime_rl.configs.base import DEFAULT_STOP_GRACE_S, BaseConfig, LaunchPort, Placement, default_output_dir
from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.log import SupervisedLogConfig, TrainerLogConfig
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.blocks.monitors import MonitorsConfig
from prime_rl.configs.blocks.run import ControlConfig, EnvVars, GCConfig, HeartbeatConfig, RunConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig, WeightBroadcastSection
from prime_rl.configs.components.online_eval import SFTOnlineEvalSection
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.data import BaseDataConfig, BaseValConfig, ValConfig
from prime_rl.configs.components.trainer.model import LoRAConfig, TrainerModelConfig
from prime_rl.configs.components.trainer.moe import mega_moe_max_tokens_per_rank
from prime_rl.configs.components.trainer.optim import (
    AdamWConfig,
    ConstantSchedulerConfig,
    MuonConfig,
    OptimizerConfig,
    SchedulerConfig,
    SFTAdamWConfig,
    SFTOptimizerConfig,
    validate_scheduler,
)

RENDEZVOUS_PORT = 29500
"""Port of the torchrun rendezvous of a trainer on several nodes, on its first node."""


def trainer_ports(
    control: ControlConfig | None, weight_broadcast: WeightBroadcastConfig | None, placement: Placement
) -> list[LaunchPort]:
    """The ports a trainer at ``placement`` listens on."""
    ports = []
    if placement.nodes > 1:
        ports.append(LaunchPort(name="rendezvous", port=RENDEZVOUS_PORT, nodes="first"))
    if control is not None:
        ports.append(LaunchPort(name="control", port=control.port, nodes="first"))
    if weight_broadcast is not None and weight_broadcast.type == "modelexpress":
        # Each local rank listens on both base ports plus its device id.
        ports += [
            LaunchPort(name="nixl-metadata", port=weight_broadcast.metadata_port, count=placement.gpus_per_node),
            LaunchPort(name="mx-manifest", port=weight_broadcast.manifest_port, count=placement.gpus_per_node),
        ]
    return ports


def validate_lora_broadcast(lora: LoRAConfig | None, broadcast: WeightBroadcastConfig) -> None:
    """Reject the ways to send weights that do not work with LoRA."""
    if lora is None or broadcast.type != "modelexpress":
        return
    if not lora.merge_for_inference:
        raise ValueError(
            "LoRA requires weight_broadcast.type = 'filesystem': vLLM loads adapters only from a "
            "PEFT-shaped directory on disk - in-memory transports have no disk artifact to load from. "
            "Set model.lora.merge_for_inference = true to send merged weights instead."
        )
    if broadcast.staging_mode == "IN_PLACE":
        raise ValueError(
            "model.lora.merge_for_inference needs a copying weight_broadcast.staging_mode: the merged weights "
            "are new tensors at every update, and IN_PLACE serves the trainer's own storage."
        )
    if broadcast.sparse:
        raise ValueError("weight_broadcast.sparse does not support LoRA, also not merged")


class BaseTrainerConfig(BaseConfig):
    """Fields and validators shared by the RL trainer (``TrainerConfig``) and the SFT and pretraining trainer
    (``SupervisedTrainerConfig``)."""

    auto_freeze_moe_router: ClassVar[bool]

    model: TrainerModelConfig = TrainerModelConfig()
    """The model to train, its parallelism, precision and kernels."""

    tokenizer: TokenizerConfig = TokenizerConfig()
    """Tokenizer. Unset ``name`` and ``trust_remote_code`` take their values from ``model``."""

    optim: OptimizerConfig = AdamWConfig()
    """Optimizer."""

    scheduler: SchedulerConfig = ConstantSchedulerConfig()
    """Learning rate schedule."""

    log: TrainerLogConfig = TrainerLogConfig()
    """Logging."""

    matmul_precision: Literal["highest", "high", "medium"] = "high"
    """Precision for float32 matrix multiplications. ``highest`` is full FP32 (required on ROCm/AMD GPUs to avoid catastrophic precision loss in softmax over large vocabularies). ``high`` enables TF32 on NVIDIA GPUs for a speedup with minor precision tradeoff. See ``torch.set_float32_matmul_precision``."""

    memory_profiler_path: Path | None = None
    """Path to write the memory profile to. If None, does not profile memory."""

    gc: GCConfig | None = GCConfig()
    """Garbage collection config. Disables automatic GC and runs deterministic collections every N steps to avoid stragglers. Set to null to use Python's default GC behavior."""

    trace_path: Path | None = None
    """Path to write the PyTorch profiler trace to. If None, does not trace."""

    dist_timeout_seconds: int = 900
    """Timeout in seconds for torch distributed ops: a hung collective (e.g. a dead rank) fails the run after this long."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress. If None, sends no heartbeats."""

    control: ControlConfig | None = None
    """Serve the run control API on the master rank (pause or checkpoint the run
    after the next step). If None, the run takes no control requests."""

    env_vars: EnvVars = {}
    """Extra environment variables for the trainer process(es). Merged on top of the launcher defaults."""

    @model_validator(mode="after")
    def resolve_auto_defaults(self):
        if self.model.freeze_moe_router == "auto":
            self.model.freeze_moe_router = self.auto_freeze_moe_router
        balance = self.model.moe_balance
        if (
            balance is not None
            and self.model.freeze_moe_router
            and (balance.seq_aux_coeff > 0 or balance.lei_coeff > 0)
        ):
            raise ValueError(
                "model.moe_balance.seq_aux_coeff and lei_coeff require unfrozen MoE routers "
                "(set model.freeze_moe_router = false)."
            )
        return self

    @model_validator(mode="after")
    def validate_muon_options(self):
        if not isinstance(self.optim, MuonConfig) or self.model.offload != "full":
            return self
        if self.optim.type == "dimuon":
            raise ValueError("Full optimizer offload does not support Dimuon; use offload = 'optimizer' or 'none'")
        if self.optim.sinkhorn_embeddings:
            raise ValueError(
                "Full optimizer offload does not support Sinkhorn embeddings; use offload = 'optimizer' or 'none'"
            )
        if self.optim.bf16_momentum:
            raise ValueError(
                "Full optimizer offload does not support bf16_momentum; use offload = 'optimizer' or 'none'"
            )
        if self.optim.newton_schulz.dtype != "bf16":
            raise ValueError('Full optimizer offload requires optim.newton_schulz.dtype = "bf16"')
        return self

    @model_validator(mode="after")
    def full_optimizer_offload_disables_grad_clipping(self):
        # Muon's offloaded step takes back and redoes clipped updates, so it keeps gradient clipping.
        if self.model.offload == "full" and self.optim.type != "muon" and self.optim.max_norm is not None:
            warnings.warn(
                "Gradient clipping prevents optimizer-in-backward overlap with CPU optimizer offload. "
                "Automatically setting optim.max_norm to None (disabled).",
                stacklevel=1,
            )
            self.optim.max_norm = None
        return self

    @model_validator(mode="after")
    def vlm_freeze_incompatible_with_lora(self):
        if self.model.vlm is not None and not self.model.vlm.freeze_vision_encoder and self.model.lora is not None:
            raise ValueError(
                "freeze_vision_encoder=false is incompatible with LoRA. "
                "LoRA freezes all non-adapter parameters including the vision encoder."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self


class TrainerRunConfig(BaseTrainerConfig):
    """A trainer with the run-level settings: checkpointing and the step count. ``rl`` sets these once for the
    whole run, so its ``[trainer]`` block leaves them out."""

    ckpt: TrainerCheckpointConfig | None = None
    """Checkpointing. If None, the run saves no checkpoints."""

    max_steps: int | None = None
    """Maximum number of training steps. If None, runs indefinitely."""

    def stop_grace_s(self) -> int:
        """A trainer that saves checkpoints may finish its checkpoint in flight before it exits."""
        return self.ckpt.stop_grace_s if self.ckpt is not None else DEFAULT_STOP_GRACE_S

    @model_validator(mode="after")
    def dont_do_massive_traces(self):
        if self.trace_path:
            if self.max_steps is None:
                raise ValueError("Must specify max_steps when tracing")
            if self.max_steps >= 10:
                raise ValueError(
                    "Tracing more than 10 steps is not recommended as your trace will be massive. Remove this line if you really want to trace more steps."
                )
        return self

    @model_validator(mode="after")
    def validate_scheduler_steps(self):
        validate_scheduler(self.scheduler, self.max_steps)
        return self


class SupervisedTrainerSection(TrainerRunConfig):
    """The trainer fields of SFT and pretraining (next-token loss on a fixed dataset, as opposed to RL), at the top
    level of their entrypoints."""

    auto_freeze_moe_router = False

    optim: SFTOptimizerConfig = SFTAdamWConfig()
    """Optimizer: the SFT trainer's own optimizer variants, the base defaults."""

    data: BaseDataConfig
    """Training data and its batching."""

    log: SupervisedLogConfig = SupervisedLogConfig()
    """Logging."""

    val: BaseValConfig | ValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    eval: SFTOnlineEvalSection | None = None
    """Online evaluation configuration: rollout-based evals against a live inference
    server that receives the trainer's weight broadcasts. If None, no online evals run."""

    weight_broadcast: WeightBroadcastSection | None = None
    """Trainer-to-inference weight transport for online evals. Defaults to ModelExpress. LoRA that sends only its
    adapter and external inference use filesystem broadcast."""

    resume: ResumeConfig | None = None
    """Resume the run from a checkpoint (point at it with the previous run's ``run.name``). Without ``[ckpt]`` the run loads the checkpoint but saves no new ones. The checkpoint supplies the training state; the hyperparameters and the learning rate schedule come from this config. If None, does not resume."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    run: RunConfig = Field(default_factory=RunConfig)
    """Run metadata. ``run.name`` names the run directory under ``output_dir``."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory that groups related runs. Each run writes its artifacts (checkpoints, logs, ...) to ``output_dir / run.name``. Should be a persistent directory with enough disk space. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    @property
    def run_dir(self) -> Path:
        assert self.run.dir is not None  # resolved at construction
        return self.output_dir / self.run.dir

    @model_validator(mode="after")
    def auto_setup_run_identity(self):
        """Auto-generate the run name (``<source>--<model>--<short-id>``, with the source only if it is the only
        one) when unset and default the run directory, W&B run name and platform run name to it when not set
        explicitly."""
        if self.run.name is None:
            sources = getattr(self.data, "source", [])
            dataset = "fake" if getattr(self.data, "fake", None) else sources[0].name if len(sources) == 1 else ""
            model = self.model.name.split("/")[-1]
            parts = [part for part in (dataset, model) if part]
            self.run.name = "--".join([*parts, uuid.uuid4().hex[:8]]).lower()
        if self.run.dir is None:
            self.run.dir = self.run.name
        if self.monitors.wandb is not None and self.monitors.wandb.name is None:
            self.monitors.wandb.name = self.run.name
        if self.monitors.prime is not None and self.monitors.prime.name is None:
            self.monitors.prime.name = self.run.name
        return self

    @model_validator(mode="after")
    def auto_setup_val(self):
        if not isinstance(self.val, ValConfig):
            return self
        for val_set in self.val.set:
            if val_set.seq_len is None:
                val_set.seq_len = self.data.seq_len
        longest = max(val_set.seq_len for val_set in self.val.set)
        if self.val.micro_batch_tokens is None:
            row_len = max(self.data.seq_len * self.data.micro_batch_size, longest)
            self.val.micro_batch_tokens = -(-row_len // self.model.cp_chunks) * self.model.cp_chunks
        elif self.val.micro_batch_tokens < longest:
            raise ValueError(f"val.micro_batch_tokens must be at least the longest set seq_len ({longest})")
        return self

    @model_validator(mode="after")
    def validate_cp_seq_len(self):
        if self.model.cp > 1:
            chunks = self.model.cp_chunks
            what = "CP degree" if chunks == self.model.cp else "2 * CP degree (model.cp_layout = 'zigzag')"
            if self.data.seq_len % chunks != 0:
                raise ValueError(f"Sequence length must be divisible by {what}")
            if isinstance(self.val, ValConfig) and self.val.micro_batch_tokens % chunks != 0:
                raise ValueError(f"val.micro_batch_tokens must be divisible by {what}")
            if isinstance(self.val, BaseValConfig) and self.val.data.seq_len % chunks != 0:
                raise ValueError(f"Validation sequence length must be divisible by {what}")
        return self

    @model_validator(mode="after")
    def resolve_mega_moe_max_tokens_per_rank(self):
        dispatch = self.model.moe.dispatch
        if dispatch.type == "mega_moe":
            row_lens = [self.data.micro_batch_size * self.data.seq_len]
            if isinstance(self.val, ValConfig):
                row_lens.append(self.val.micro_batch_tokens)
            elif self.val is not None:
                row_lens.append(self.val.data.micro_batch_size * self.val.data.seq_len)
            dispatch.max_tokens_per_rank = mega_moe_max_tokens_per_rank(
                dispatch.max_tokens_per_rank,
                max(row_lens),
                self.model.cp,
            )
        return self

    @model_validator(mode="after")
    def validate_cp_micro_batch_size(self):
        if self.model.cp > 1:
            if self.data.micro_batch_size != 1:
                raise ValueError("Micro batch size must be 1 when CP is enabled")
            if isinstance(self.val, BaseValConfig) and self.val.data.micro_batch_size != 1:
                raise ValueError("Validation micro batch size must be 1 when CP is enabled")
        return self
