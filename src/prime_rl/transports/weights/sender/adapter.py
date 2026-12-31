import time
from pathlib import Path

from torch import nn

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.lora import gather_adapter_state_dict, peft_config
from prime_rl.transports.weights.sender.host_memory import HostMemorySender
from prime_rl.utils.adapter_weights import ADAPTER_BUFFER, pack_adapter


class AdapterSender(HostMemorySender):
    """Offers the LoRA adapter, whole, in the host memory of the first rank."""

    def __init__(self, output_dir: Path, config: WeightBroadcastConfig, lora_config: LoRAConfig, *, model_name: str):
        super().__init__(output_dir, config, model_name=model_name)
        self.lora_config = lora_config

    def _write(self, model: nn.Module, step: int) -> None:
        start = time.perf_counter()
        state_dict = gather_adapter_state_dict()
        if state_dict is None:
            return
        config = peft_config(model, self.lora_config)
        memory = pack_adapter(state_dict, config, self._tensors.get(ADAPTER_BUFFER))
        self._tensors[ADAPTER_BUFFER] = memory
        seconds = time.perf_counter() - start
        self.logger.info(f"v{step} has an adapter of {memory.numel() / 1e9:.3f} GB (gathered in {seconds:.3f}s)")
