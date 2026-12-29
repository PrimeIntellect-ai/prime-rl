from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.transports.weights.sender.base import WeightSender
from prime_rl.transports.weights.sender.filesystem import FileSystemWeightSender

__all__ = ["WeightSender", "setup_weight_sender"]


def setup_weight_sender(
    output_dir: Path,
    config: WeightBroadcastConfig,
    lora_config: LoRAConfig | None = None,
    *,
    model_name: str | None = None,
) -> WeightSender:
    if config.type == "filesystem":
        # A merged adapter goes out inside the full weights
        sends_adapter = lora_config is not None and not lora_config.merge_for_inference
        return FileSystemWeightSender(output_dir, config, lora_config if sends_adapter else None)
    elif config.type == "modelexpress":
        from prime_rl.transports.weights.sender.modelexpress import ModelExpressWeightSender

        resolved_model_name = config.model_name or model_name
        if not resolved_model_name:
            raise ValueError("modelexpress requires model_name")
        return ModelExpressWeightSender(output_dir, config, model_name=resolved_model_name)
    else:
        raise ValueError(f"Invalid weight broadcast type: {config.type}")
