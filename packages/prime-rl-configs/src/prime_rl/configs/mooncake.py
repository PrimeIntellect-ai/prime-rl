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


class MooncakeClientEntrypointConfig(BaseConfig):
    """``python -m prime_rl.entrypoints.mooncake_client``: one node's store client, from a resolved engine config."""

    model_config = ConfigDict(extra="ignore")

    kv_cache_offload: KVCacheOffloadConfig | None = None
    master_host: str
    """Host of the run's ``mooncake_master`` (RPC on 50051, HTTP metadata on 8080)."""
