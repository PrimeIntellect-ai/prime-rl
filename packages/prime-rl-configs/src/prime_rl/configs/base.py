import json
import os
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple, TypeVar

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


class AdminTokenUse(NamedTuple):
    """How a component uses the run's admin token, by the variable it reads the token through."""

    sends: str | None = None
    """It calls guarded routes with the token in ``$<sends>``."""

    checks: str | None = None
    """It checks requests against the token in ``$<checks>``."""


class ComponentConfig(BaseConfig):
    """Config of a component process (trainer, orchestrator, router, ...): resolved by an entrypoint, or by an
    external launcher such as a Kubernetes operator, and read by one process."""

    command: ClassVar[list[str]]
    """How a launcher starts the component: ``<command> @ <path of its JSON>``."""

    kind: ClassVar[Literal["task", "service"]]
    """A task ends the run: the run succeeds when every task exits 0 on its first node. A service serves the
    tasks: the launcher stops it when the run ends, and a service that exits before then fails the run."""

    env_vars: dict[str, str] = {}
    """Environment variables the process sets for itself at startup, over its defaults."""

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse()

    def stop_grace_s(self) -> int:
        """Seconds the process may take to exit after SIGTERM, before a launcher kills it."""
        return DEFAULT_STOP_GRACE_S


class Placement(BaseConfig):
    """Where a launcher runs one component: ``replicas`` copies, each on ``nodes`` nodes with ``gpus_per_node`` GPUs
    per node."""

    replicas: int = Field(1, ge=1)
    """Copies of the component."""

    nodes: int = Field(1, ge=1)
    """Nodes per copy."""

    gpus_per_node: int = Field(0, ge=0)
    """GPUs per node. 0 runs the component on CPU only."""

    colocate: list[str] = []
    """Run on the nodes of these components, in this order, instead of nodes of its own. Its node ``i``
    (replica-major) is node ``colocate_node + i`` of theirs, wrapping around."""

    colocate_node: int = 0
    """The node of ``colocate`` that the component's first node shares. Negative counts from its last node."""


class EntrypointConfig(BaseConfig):
    """Config of a public entrypoint (``uv run rl``, ``sft``, ...): written by users in TOML and on the CLI."""

    entrypoint: ClassVar[str]
    """The entrypoint's command (``rl``, ``sft``, ...)."""

    def components(self) -> dict[str, ComponentConfig]:
        """The config of every component process the entrypoint launches, keyed by the stem of the JSON file
        that a launcher writes it to (e.g. ``trainer``, ``engine-prefill``, ``envs/train/<source>``)."""
        return {}

    def placement(self) -> dict[str, Placement]:
        """Where each component of ``components()`` runs, under the same keys."""
        return {}


def with_run_env(components: dict[str, ComponentConfig], env_vars: dict[str, str]) -> dict[str, ComponentConfig]:
    """``components`` with ``env_vars`` under each one's own ``env_vars``."""
    return {
        key: component.model_copy(update={"env_vars": {**env_vars, **component.env_vars}})
        for key, component in components.items()
    }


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


LAUNCH_VERSION = 1
LAUNCH_FILE = "launch.json"
DEFAULT_STOP_GRACE_S = 60


def dump_launch(config: "EntrypointConfig") -> dict[str, str]:
    """Every file a launcher needs to start the run of ``config``, by path.

    - ``launch.json``: how to start and stop each component (see ``ComponentConfig.command``, ``kind`` and
      ``stop_grace_s``) and where
      (``Placement``), the admin-token variables, and the init step to run once before them.
    - ``<key>.json``: the config of each component of ``config.components()``.
    - ``<entrypoint>.json``: the resolved entrypoint config, which the init step reads.

    Pure: an external launcher calls it from the CPU-only configs distribution and ships the files as they are.
    """
    name = config.entrypoint
    components = config.components()
    placement = config.placement()
    uses = [component.admin_token_use() for component in components.values()]
    token_vars = dict.fromkeys(var for use in uses for var in use if var is not None)
    launch = {
        "version": LAUNCH_VERSION,
        "admin_token_vars": list(token_vars),
        "init": {"command": ["prepare-attempt", name], "config": f"{name}.json"},
        "components": {
            key: {
                "command": type(component).command,
                "kind": type(component).kind,
                "stop_grace_s": component.stop_grace_s(),
                **placement[key].model_dump(),
            }
            for key, component in components.items()
        },
    }
    files = {LAUNCH_FILE: json.dumps(launch, indent=2), f"{name}.json": _dump_json(config)}
    files.update({f"{key}.json": _dump_json(component) for key, component in components.items()})
    return files


def _dump_json(config: BaseModel) -> str:
    return json.dumps(dump_resolved_config(config), indent=2)
