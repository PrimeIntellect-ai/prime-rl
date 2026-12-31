from pathlib import Path

import torch.nn as nn

from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.lora import gather_adapter_state_dict, write_peft_adapter
from prime_rl.transports.weights.sender.base import WeightSender


class AdapterSender(WeightSender):
    """Writes the PEFT-shaped LoRA adapter to the run directory: vLLM loads adapters only from disk."""

    def __init__(self, output_dir: Path, timeout: int, lora_config: LoRAConfig):
        super().__init__(output_dir, timeout)
        self.lora_config = lora_config

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        state_dict = gather_adapter_state_dict()
        if state_dict is not None:
            self.logger.debug(f"Saving adapter to {step_dir}")
            write_peft_adapter(model, state_dict, step_dir, self.lora_config)
