from typing import Literal

from prime_rl.configs.components.pretrain_trainer import PretrainTrainerConfig, PretrainTrainerSection
from prime_rl.configs.entrypoints.supervised import SupervisedConfig
from prime_rl.utils.config import build_component_config


class PretrainConfig(PretrainTrainerSection, SupervisedConfig):
    """Pretraining: next-token loss on tokenized shards, with the weights initialized from scratch by default."""

    mode: Literal["pretrain"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run pretrain`` accepts only
    "pretrain" (or no mode)."""

    def trainer_config(self) -> PretrainTrainerConfig:
        # Inference servers on other nodes connect to the trainer's rendezvous.
        host = "0.0.0.0" if self.deployment.type == "multi_node" else "localhost"
        return build_component_config(PretrainTrainerConfig, self, weight_broadcast=self.weight_broadcast_config(host))
