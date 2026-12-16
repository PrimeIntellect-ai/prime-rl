from typing import Literal

from prime_rl.configs.base import build_component_config
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig, SFTTrainerSection
from prime_rl.configs.entrypoints._supervised import SupervisedConfig


class SFTConfig(SFTTrainerSection, SupervisedConfig):
    """Supervised fine-tuning, with optional online evals against a launcher-managed inference server."""

    mode: Literal["sft"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run sft`` accepts only
    "sft" (or no mode)."""

    def trainer_config(self) -> SFTTrainerConfig:
        # Inference servers on other nodes connect to the trainer's rendezvous.
        return build_component_config(SFTTrainerConfig, self, weight_broadcast=self.weight_broadcast_config())
