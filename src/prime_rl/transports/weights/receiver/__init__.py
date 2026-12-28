from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.transports.weights.receiver.filesystem import FileSystemWeightReceiver
from prime_rl.transports.weights.receiver.nccl import NCCLWeightReceiver

__all__ = ["WeightReceiver", "setup_weight_receiver"]


def setup_weight_receiver(
    broadcast_dir: Path,
    config: WeightBroadcastConfig,
    admin_plane: AdminPlane,
    model_name: str,
) -> WeightReceiver:
    if config.type == "nccl":
        return NCCLWeightReceiver(broadcast_dir, config, admin_plane, model_name)
    elif config.type == "filesystem":
        return FileSystemWeightReceiver(broadcast_dir, config, admin_plane, model_name)
    elif config.type == "modelexpress":
        from prime_rl.transports.weights.receiver.modelexpress import ModelExpressWeightReceiver

        return ModelExpressWeightReceiver(broadcast_dir, config, admin_plane, model_name)
    else:
        raise ValueError(f"Invalid weight broadcast type: {config.type}")
