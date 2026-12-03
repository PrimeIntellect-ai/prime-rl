from pathlib import Path

from pydantic import ConfigDict, Field

from prime_rl.configs.shared import (
    FileSystemWeightBroadcastConfig,
    ModelExpressWeightBroadcastConfig,
    WeightBroadcastConfig,
)
from prime_rl.utils.config import BaseConfig


class ModelExpressServerConfig(BaseConfig):
    model_config = ConfigDict(extra="ignore")

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    port: int | None = Field(default=None, ge=1, le=65535)
    log_dir: Path = Path("/tmp")

    @property
    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        if isinstance(self.weight_broadcast, ModelExpressWeightBroadcastConfig):
            return self.weight_broadcast.port
        return ModelExpressWeightBroadcastConfig().port
