from typing import Annotated, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import ComponentConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection
from prime_rl.configs.components.trainer.data import PretrainDataConfig, ValConfig
from prime_rl.configs.components.trainer.model import InitConfig, ScratchInit, TrainerModelConfig
from prime_rl.configs.components.trainer.optim import (
    AdamWConfig,
    ConstantSchedulerConfig,
    CosineSchedulerConfig,
    LinearSchedulerConfig,
    MuonConfig,
    SignSGDConfig,
)


class PretrainAdamWConfig(AdamWConfig):
    lr: float = Field(1e-3, ge=0)
    """Peak learning rate. Defaults to PyTorch's AdamW default."""


class PretrainMuonConfig(MuonConfig):
    lr: float = Field(1e-3, ge=0)
    """Peak learning rate. Defaults to 1e-3, as for AdamW."""


PretrainOptimizerConfig: TypeAlias = Annotated[
    PretrainAdamWConfig | PretrainMuonConfig | SignSGDConfig, Field(discriminator="type")
]


class PretrainLinearSchedulerConfig(LinearSchedulerConfig):
    decay_steps: int = Field(0, ge=0)
    """Steps to decay the learning rate during the final portion of training. Defaults to 0: a decay needs
    ``max_steps``."""


PretrainSchedulerConfig: TypeAlias = Annotated[
    ConstantSchedulerConfig | PretrainLinearSchedulerConfig | CosineSchedulerConfig, Field(discriminator="type")
]


class PretrainModelConfig(TrainerModelConfig):
    init: InitConfig = ScratchInit()


class PretrainTrainerSection(SupervisedTrainerSection):
    """The pretraining trainer fields, at the top level of the ``pretrain`` entrypoint: next-token loss on tokenized
    shards, with the weights initialized from scratch by default."""

    model: PretrainModelConfig = PretrainModelConfig()

    data: PretrainDataConfig

    val: ValConfig | None = None
    """Validation on held-out document sets. If None, no validation runs."""

    optim: PretrainOptimizerConfig = PretrainAdamWConfig()

    scheduler: PretrainSchedulerConfig = PretrainLinearSchedulerConfig()
    """Learning rate schedule. Defaults to a linear warmup over 10 steps, then constant: from a random init, Adam's
    first updates at the full learning rate are unstable."""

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

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport for online evals. None without online evals."""
