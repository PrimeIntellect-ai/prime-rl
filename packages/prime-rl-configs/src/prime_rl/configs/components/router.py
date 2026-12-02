from pydantic import ConfigDict, Field

from prime_rl.configs.components.base import ComponentConfig
from prime_rl.configs.inference import (
    InferenceDeploymentConfig,
    RouterBackendConfig,
    ServerConfig,
    SingleNodeInferenceDeploymentConfig,
    VllmConfig,
    VllmRouterConfig,
)


class RouterConfig(ComponentConfig):
    model_config = ConfigDict(extra="ignore")

    server: ServerConfig = ServerConfig()
    router: RouterBackendConfig | None = Field(default_factory=VllmRouterConfig)
    vllm: VllmConfig = Field(default_factory=VllmConfig)
    deployment: InferenceDeploymentConfig = SingleNodeInferenceDeploymentConfig()
    worker_urls: list[str] = Field(default_factory=list)
    prefill_urls: list[str] = Field(default_factory=list)
    decode_urls: list[str] = Field(default_factory=list)
    intra_node_data_parallel_size: int | None = Field(default=None, ge=1)
    prometheus_port: int | None = Field(default=None, ge=1, le=65535)
