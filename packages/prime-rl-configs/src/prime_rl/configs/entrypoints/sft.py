from typing import Literal

from prime_rl.configs.components.sft_trainer import SFTTrainerConfig, SFTTrainerSection
from prime_rl.configs.entrypoints.supervised import SupervisedConfig
from prime_rl.utils.config import build_component_config


class SFTConfig(SFTTrainerSection, SupervisedConfig):
    """Supervised fine-tuning, with optional online evals against a launcher-managed inference server."""

    mode: Literal["sft"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run sft`` accepts only
    "sft" (or no mode)."""

    def trainer_config(self) -> SFTTrainerConfig:
        return build_component_config(SFTTrainerConfig, self)
