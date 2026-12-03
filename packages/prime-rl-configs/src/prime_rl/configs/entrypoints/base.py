from pydantic import Field

from prime_rl.configs.components.base import ComponentConfig
from prime_rl.utils.config import BaseConfig


class Placement(BaseConfig):
    """Where a launcher runs one component: ``replicas`` copies, each on ``nodes`` nodes with ``gpus_per_node`` GPUs
    per node."""

    replicas: int = Field(1, ge=1)
    nodes: int = Field(1, ge=1)
    gpus_per_node: int = Field(0, ge=0)


class EntrypointConfig(BaseConfig):
    """Config of a public entrypoint (``uv run rl``, ``sft``, ...): written by users in TOML and on the CLI."""

    def components(self) -> dict[str, ComponentConfig]:
        """The config of every component process the entrypoint launches, keyed by the stem of the JSON file
        that a launcher writes it to (e.g. ``trainer``, ``engine-prefill``, ``envs/train/<source>``)."""
        return {}

    def placement(self) -> dict[str, Placement]:
        """Where each component of ``components()`` runs, under the same keys."""
        return {}
