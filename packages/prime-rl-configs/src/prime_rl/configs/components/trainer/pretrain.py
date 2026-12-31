from typing import Annotated, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import AdminTokenUse, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection, trainer_ports, validate_lora_broadcast
from prime_rl.configs.components.trainer.data import PretrainDataConfig, ValConfig
from prime_rl.configs.components.trainer.model import InitConfig, ScratchInit, TrainerModelConfig
from prime_rl.configs.components.trainer.optim import (
    ConstantSchedulerConfig,
    CosineSchedulerConfig,
    LinearSchedulerConfig,
    SFTAdamWConfig,
    SFTDimuonConfig,
    SFTMuonConfig,
    SFTSignSGDConfig,
)


class PretrainAdamWConfig(SFTAdamWConfig):
    """AdamW optimizer, with a peak learning rate for pretraining."""

    lr: float = Field(1e-3, ge=0)
    """Peak learning rate."""


class PretrainMuonConfig(SFTMuonConfig):
    """Muon optimizer, with a peak learning rate for pretraining."""

    lr: float = Field(1e-3, ge=0)
    """Peak learning rate."""


class PretrainDimuonConfig(SFTDimuonConfig):
    """Dimuon optimizer, with a peak learning rate for pretraining."""

    lr: float = Field(1e-3, ge=0)
    """Peak learning rate."""


PretrainOptimizerConfig: TypeAlias = Annotated[
    PretrainAdamWConfig | PretrainMuonConfig | PretrainDimuonConfig | SFTSignSGDConfig, Field(discriminator="type")
]


class PretrainLinearSchedulerConfig(LinearSchedulerConfig):
    """Linear warmup to ``optim.lr``, a constant phase, then a linear decay to ``min_lr`` (WSD)."""

    decay_steps: int = Field(0, ge=0)
    """Steps to decay the learning rate during the final portion of training. A decay needs ``max_steps``."""


PretrainSchedulerConfig: TypeAlias = Annotated[
    ConstantSchedulerConfig | PretrainLinearSchedulerConfig | CosineSchedulerConfig, Field(discriminator="type")
]


class PretrainModelConfig(TrainerModelConfig):
    """The model to pretrain, its parallelism, precision and kernels."""

    init: InitConfig = ScratchInit()
    """Where the weights start. A resumed run loads its own checkpoint instead, whatever the type."""


class PretrainTrainerSection(SupervisedTrainerSection):
    """The pretraining trainer fields, at the top level of the ``pretrain`` entrypoint: next-token loss on tokenized
    shards, with the weights initialized from scratch by default."""

    model: PretrainModelConfig = PretrainModelConfig()
    """The model to train, its parallelism, precision and kernels."""

    data: PretrainDataConfig
    """Training shards and their batching."""

    val: ValConfig | None = None
    """Validation on held-out document sets. If None, no validation runs."""

    optim: PretrainOptimizerConfig = PretrainAdamWConfig()
    """Optimizer."""

    scheduler: PretrainSchedulerConfig = PretrainLinearSchedulerConfig()
    """Learning rate schedule. From a random init, Adam's first updates at the full learning rate are unstable, so
    warm up first."""

    @model_validator(mode="after")
    def validate_repetitions(self):
        if self.max_steps is None and any(source.repetitions is not None for source in self.data.source):
            raise ValueError(
                "data.source: repetitions sizes a source's subset by the run's tokens, so it needs max_steps"
            )
        return self


class PretrainTrainerConfig(PretrainTrainerSection, ComponentConfig):
    """Config of the pretraining trainer process. The ``pretrain`` launcher builds it from the top-level trainer
    fields."""

    role = "trainer"
    command = ["python", "-m", "prime_rl.components.torchrun", "prime_rl.trainer.pretrain.train"]
    kind = "task"

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse(checks=self.control.admin_token_var if self.control else None)

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return trainer_ports(self.control, self.weight_broadcast, placement)

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport for online evals. None without online evals."""

    @model_validator(mode="after")
    def validate_lora_broadcast(self):
        if self.weight_broadcast is not None:
            validate_lora_broadcast(self.model.lora, self.weight_broadcast)
        return self
