from pathlib import Path

import torch.nn as nn

from prime_rl.configs.blocks.weight_broadcast import FileSystemWeightBroadcastConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.lora import gather_adapter_state_dict, policy_state_dict, write_peft_adapter
from prime_rl.transports.weights.sender.base import WeightSender
from prime_rl.utils.weights import (
    convert_state_dict_to_hf,
    gather_weights_parallel,
    save_state_dict_parallel,
)


class FileSystemWeightSender(WeightSender):
    """Broadcast weights by saving a HF-compatible checkpoint (or, for LoRA
    runs, the PEFT-shaped adapter) to a shared filesystem."""

    def __init__(
        self,
        output_dir: Path,
        config: FileSystemWeightBroadcastConfig,
        lora_config: LoRAConfig | None = None,
    ):
        super().__init__(output_dir, config.timeout)
        self.lora_config = lora_config
        self.logger.debug("Initialized filesystem weight broadcast")

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self.lora_config is not None:
            state_dict = gather_adapter_state_dict()
            if state_dict is not None:
                self.logger.debug(f"Saving adapter to {step_dir}")
                write_peft_adapter(model, state_dict, step_dir, self.lora_config)
        else:
            state_dict = gather_weights_parallel(model, policy_state_dict(model))
            state_dict = convert_state_dict_to_hf(model, state_dict)
            self.logger.debug(f"Saving weights to {step_dir}")
            save_state_dict_parallel(state_dict, step_dir)
