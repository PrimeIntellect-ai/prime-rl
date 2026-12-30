from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastSection, WeightBroadcastSection


class ModelExpressServerConfig(ComponentConfig):
    """Config of the run-scoped ModelExpress server process and its Valkey metadata store."""

    role = "modelexpress"
    command = ["python", "-m", "prime_rl.entrypoints.modelexpress_server"]
    kind = "service"

    port: int = Field(ge=1, le=65535)
    """Port the server listens on: the port of the run's ``modelexpress`` weight broadcast."""

    log_dir: Path
    """Directory for the server's state and logs, which go to ``<log_dir>/modelexpress``."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return [LaunchPort(name="grpc", port=self.port)]


def modelexpress_server_config(
    weight_broadcast: WeightBroadcastSection | None, log_dir: Path
) -> ModelExpressServerConfig | None:
    """The config of a run's ModelExpress server, or None unless ``weight_broadcast`` uses ModelExpress."""
    if not isinstance(weight_broadcast, ModelExpressWeightBroadcastSection):
        return None
    return ModelExpressServerConfig(port=weight_broadcast.port, log_dir=log_dir)
