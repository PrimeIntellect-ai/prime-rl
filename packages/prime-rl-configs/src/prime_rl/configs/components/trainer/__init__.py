from pathlib import Path

from pydantic import Field, model_validator

from prime_rl.configs.base import AdminTokenUse, ComponentConfig, LaunchPort, Placement, default_output_dir
from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.monitors import MonitorsConfig
from prime_rl.configs.blocks.transport import ZMQTransportConfig
from prime_rl.configs.blocks.weight_broadcast import FileSystemWeightBroadcastConfig, WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import BaseTrainerConfig, TrainerRunConfig, trainer_ports
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig, TrainerCheckpointSection
from prime_rl.configs.components.trainer.data import DataLoaderConfig
from prime_rl.configs.components.trainer.loss import IPOLossConfig, LossConfig
from prime_rl.configs.components.trainer.model import FROZEN_ENGRAM_MODELEXPRESS_ERROR, rl_micro_batch_multiple
from prime_rl.configs.components.trainer.moe import mega_moe_max_tokens_per_rank


class TrainerSection(BaseTrainerConfig):
    """The ``[trainer]`` block of the ``rl`` entrypoint."""

    # RL keeps the pretrained router.
    auto_freeze_moe_router = True
    # RL optimizes the reward objective, not a fixed dataset; L2 decay toward zero fights it.
    auto_weight_decay = 0.0

    data: DataLoaderConfig = DataLoaderConfig()
    """How the trainer loads the micro batches of each step."""

    loss: LossConfig = IPOLossConfig()
    """Loss config for the rl loss component (see ``setup_rl_loss_fn``). The ce / ref_kl components are fixed and do not read this."""

    annotations: bool = True
    """Write the trainer's recomputed per-token logprobs and entropies as trace annotations,
    so a trace can show trainer against sampler token by token. Needs ``monitors.file``.
    Each step gathers every trained token to the master rank before the optimizer step;
    disable with ``--no-annotations`` to skip that work."""

    warmup: bool = True
    """Before waiting for the first batch, run the training step's forward and backward on synthetic micro batches
    that train nothing, so compilation, kernel JIT and communicator setup happen while the trainer would idle. The
    warmup leaves the weights and the optimizer state unchanged."""

    enable_router_replay: bool = False
    """Return routed experts in the batch so the trainer can replay routing. Requires ``enable_return_routed_experts=true`` on the vLLM server (or ``--enable-return-routed-experts``) and is only supported for custom models."""

    ckpt: TrainerCheckpointSection | None = None
    """The checkpoint settings that only the trainer reads. They need the run's ``[ckpt]``, which turns
    checkpointing on and sets what the trainer and the orchestrator share."""

    @model_validator(mode="after")
    def resolve_mega_moe_max_tokens_per_rank(self):
        """RL micro batches are one packed sequence of up to ``model.seq_len`` tokens, padded to
        ``rl_micro_batch_multiple`` and split over the CP ranks."""
        dispatch = self.model.moe.dispatch
        if dispatch.type == "mega_moe":
            multiple = rl_micro_batch_multiple(self.model)
            micro_batch_tokens = -(-self.model.seq_len // multiple) * multiple
            dispatch.max_tokens_per_rank = mega_moe_max_tokens_per_rank(
                dispatch.max_tokens_per_rank, micro_batch_tokens, self.model.cp
            )
        return self

    @model_validator(mode="after")
    def validate_moe_balance_unsupported_in_rl(self):
        if self.model.moe_balance is not None:
            raise ValueError("model.moe_balance is only supported in supervised training (sft / pretrain).")
        return self

    @model_validator(mode="after")
    def validate_npo(self):
        if self.loss.type != "npo":
            return self
        # The anchor is a second copy of every weight, updated in place on the GPU after each optimizer step
        if self.model.lora is not None:
            raise ValueError('trainer.loss.type = "npo" does not support LoRA.')
        if self.model.offload == "full":
            raise ValueError('trainer.loss.type = "npo" does not support model.offload = "full".')
        return self


class TrainerConfig(TrainerSection, TrainerRunConfig, ComponentConfig):
    """Config of the RL trainer process. The ``rl`` launcher fills the fields it adds to ``TrainerSection``: the
    run-level settings of ``rl`` and the wiring to the other components."""

    role = "trainer"
    command = ["python", "-m", "prime_rl.components.torchrun", "prime_rl.trainer.rl.train"]
    kind = "task"

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse(checks=self.control.admin_token_var if self.control else None)

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return trainer_ports(self.control, self.weight_broadcast, placement)

    ckpt: TrainerCheckpointConfig | None = None
    """Checkpointing. If None, the run saves no checkpoints."""

    resume: ResumeConfig | None = None
    """Resume training from a checkpoint. None starts from scratch; an empty block resumes from the latest checkpoint, ``resume.step`` from that step, ``resume.dir`` from an external checkpoint step directory. Without ``ckpt`` the run loads but saves no new checkpoints. The checkpoint supplies the training state; the hyperparameters and the learning rate schedule come from this config."""

    rollout_transport: ZMQTransportConfig = ZMQTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to broadcast updated weights from trainer to inference."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """The run directory: checkpoints, weights, rollouts, and logs are written as subdirectories. The ``rl`` entrypoint sets it to its ``output_dir / run.name``. Standalone, it defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    @model_validator(mode="after")
    def validate_lora_broadcast(self):
        lora, broadcast = self.model.lora, self.weight_broadcast
        if lora is None:
            return self
        if not lora.merge_for_inference and broadcast.type in ("nccl", "modelexpress"):
            raise ValueError(
                "LoRA requires weight_broadcast.type = 'filesystem': vLLM loads adapters only from a "
                "PEFT-shaped directory on disk - in-memory transports have no disk artifact to load from. "
                "Set model.lora.merge_for_inference = true to send merged weights instead."
            )
        if lora.merge_for_inference and broadcast.type == "modelexpress" and broadcast.staging_mode == "IN_PLACE":
            raise ValueError(
                "model.lora.merge_for_inference needs a copying weight_broadcast.staging_mode: the merged weights "
                "are new tensors at every update, and IN_PLACE serves the trainer's own storage."
            )
        return self

    @model_validator(mode="after")
    def validate_frozen_engram_tables_broadcast(self):
        if self.model.freeze_engram_tables and self.weight_broadcast.type == "modelexpress":
            raise ValueError(FROZEN_ENGRAM_MODELEXPRESS_ERROR)
        return self

    @model_validator(mode="after")
    def validate_retain(self):
        if not self.rollout_transport.retain:
            return self
        if not (self.ckpt and self.ckpt.interval):
            raise ValueError("rollout_transport.retain needs ckpt.interval: only a checkpoint releases a retained step")
        if self.weight_broadcast.type != "filesystem":
            raise ValueError(
                f"rollout_transport.retain is not yet supported with weight_broadcast.type = "
                f"'{self.weight_broadcast.type}': a restarted trainer cannot rejoin its transfer group. "
                "Use weight_broadcast.type = 'filesystem'."
            )
        return self
