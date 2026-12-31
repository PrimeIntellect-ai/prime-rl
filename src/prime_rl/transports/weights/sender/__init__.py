from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.transports.weights.sender.base import WeightSender

__all__ = ["WeightSender", "setup_weight_sender"]


def setup_weight_sender(
    output_dir: Path,
    config: WeightBroadcastConfig,
    lora_config: LoRAConfig | None = None,
    *,
    model_name: str,
) -> WeightSender:
    if config.adapter_only:
        assert lora_config is not None
        from prime_rl.transports.weights.sender.adapter import AdapterSender

        return AdapterSender(output_dir, config, lora_config, model_name=model_name)
    if config.sparse:
        from prime_rl.transports.weights.sender.sparse_modelexpress import SparseModelExpressWeightSender

        return SparseModelExpressWeightSender(output_dir, config, model_name=model_name)
    from prime_rl.transports.weights.sender.modelexpress import ModelExpressWeightSender

    return ModelExpressWeightSender(output_dir, config, model_name=model_name)
