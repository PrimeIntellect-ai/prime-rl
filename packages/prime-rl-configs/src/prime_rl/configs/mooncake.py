from pathlib import Path

from pydantic import ConfigDict, Field

from prime_rl.configs.inference import (
    InferenceDeploymentConfig,
    KVCacheOffloadConfig,
    SingleNodeInferenceDeploymentConfig,
    resolve_kv_cache_offload_by_role,
)
from prime_rl.utils.config import BaseConfig


class MooncakeMasterEntrypointConfig(BaseConfig):
    model_config = ConfigDict(extra="ignore")

    kv_cache_offload: KVCacheOffloadConfig | None = None
    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()
    role_configs: list[Path] = Field(default_factory=list)

    @property
    def kv_cache_offload_by_role(self) -> dict[str, KVCacheOffloadConfig | None]:
        return resolve_kv_cache_offload_by_role(self.kv_cache_offload, self.deployment)
