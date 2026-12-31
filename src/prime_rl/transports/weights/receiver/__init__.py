from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.transports.weights.receiver.adapter import AdapterReceiver
from prime_rl.transports.weights.receiver.base import WeightReceiver

__all__ = ["WeightReceiver", "setup_weight_receiver"]


def setup_weight_receiver(
    broadcast_dir: Path,
    config: WeightBroadcastConfig,
    admin_plane: AdminPlane,
    model_name: str,
) -> WeightReceiver:
    if config.adapter_only:
        return AdapterReceiver(broadcast_dir, config, admin_plane, model_name)
    from prime_rl.transports.weights.receiver.modelexpress import ModelExpressWeightReceiver

    return ModelExpressWeightReceiver(broadcast_dir, config, admin_plane, model_name)
