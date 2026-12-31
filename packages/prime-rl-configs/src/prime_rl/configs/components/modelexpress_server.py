from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import ComponentConfig, LaunchPort, Placement


class ModelExpressServerConfig(ComponentConfig):
    """Config of the run-scoped ModelExpress server process and its Valkey metadata store."""

    role = "modelexpress"
    command = ["python", "-m", "prime_rl.entrypoints.modelexpress_server"]
    kind = "service"

    port: int = Field(ge=1, le=65535)
    """Port the server listens on: the ``weight_broadcast.port`` of the run."""

    log_dir: Path
    """Directory for the server's state and logs, which go to ``<log_dir>/modelexpress``."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return [LaunchPort(name="grpc", port=self.port)]
