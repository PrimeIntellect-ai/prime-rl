import os
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field, ValidationError
from pydantic_config import BaseConfig

ModelT = TypeVar("ModelT", bound=BaseModel)


def default_output_dir() -> Path:
    """Default output directory: ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""
    return Path(os.environ.get("PRL_OUTPUT_DIR", "outputs"))


def dump_resolved_config(config: BaseModel) -> dict:
    """Dump a resolved config for a machine-written JSON artifact.

    Resolved configs are written as JSON, not TOML: JSON keeps nulls, so explicit None
    overrides (e.g. ``--trainer.optim.max-norm None``) round-trip exactly on re-parse.
    Hand-written configs stay TOML (sparse, commented); the format split is the marker.
    """
    return config.model_dump(mode="json")


class ComponentConfig(BaseConfig):
    """Config of a component process (trainer, orchestrator, router, ...): resolved by an entrypoint, or by an
    external launcher such as a Kubernetes operator, and read by one process."""


class Placement(BaseConfig):
    """Where a launcher runs one component: ``replicas`` copies, each on ``nodes`` nodes with ``gpus_per_node`` GPUs
    per node."""

    replicas: int = Field(1, ge=1)
    """Copies of the component."""

    nodes: int = Field(1, ge=1)
    """Nodes per copy."""

    gpus_per_node: int = Field(0, ge=0)
    """GPUs per node. 0 runs the component on CPU only."""


class EntrypointConfig(BaseConfig):
    """Config of a public entrypoint (``uv run rl``, ``sft``, ...): written by users in TOML and on the CLI."""

    def components(self) -> dict[str, ComponentConfig]:
        """The config of every component process the entrypoint launches, keyed by the stem of the JSON file
        that a launcher writes it to (e.g. ``trainer``, ``engine-prefill``, ``envs/train/<source>``)."""
        return {}

    def placement(self) -> dict[str, Placement]:
        """Where each component of ``components()`` runs, under the same keys."""
        return {}


def copy_validated(config: ModelT, **update: Any) -> ModelT:
    """A copy of ``config`` with ``update`` applied, validated like a new config. Unlike ``model_copy(update=...)``,
    the copy's validators see the updated values."""
    return type(config).model_validate({**dump_resolved_config(config), **update})


def build_component_config(cls: type[ModelT], section: BaseModel, **wired: Any) -> ModelT:
    """Build a component config from the public section it extends plus the fields a launcher fills.

    Takes the section fields that ``cls`` declares: a section can also hold settings of the launch (e.g. an
    inference ``deployment``) that the process does not read. Validates the result like a reload of its JSON,
    so the component's own validators run. A failure names the component and the path of each error, not the
    component's internal input. A wired config is copied, so two components never share one instance.
    """
    fields = cls.model_fields.keys()
    values = {key: value for key, value in dump_resolved_config(section).items() if key in fields}
    wired = {
        key: dump_resolved_config(value) if isinstance(value, BaseModel) else value for key, value in wired.items()
    }
    try:
        return cls.model_validate({**values, **wired})
    except ValidationError as error:
        problems = "; ".join(
            ".".join(map(str, problem["loc"] or ("config",))) + ": " + problem["msg"].removeprefix("Value error, ")
            for problem in error.errors()
        )
        raise ValueError(f"The {cls.__name__} that this config builds is invalid: {problems}") from None


def dump_components(config: "EntrypointConfig") -> dict[str, dict]:
    """The JSON of every component config that an entrypoint launches, keyed like ``config.components()``.

    Keeps arbitrary schema fields and explicit nulls. External launchers use it from the CPU-only configs
    distribution, like the local launchers.
    """
    return {name: dump_resolved_config(component) for name, component in config.components().items()}
