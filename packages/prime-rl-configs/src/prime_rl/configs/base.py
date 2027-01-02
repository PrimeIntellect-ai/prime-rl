import json
import os
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError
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


Role = Literal[
    "trainer", "orchestrator", "engine", "router", "env_worker_pool", "modelexpress", "mooncake", "online_eval"
]
"""What a component is, whatever key a run gives it."""


class AdminTokenUse(BaseModel, frozen=True):
    """How a component uses the run's admin token, by the variable it reads the token through."""

    sends: str | None = None
    """It calls guarded routes with the token in ``$<sends>``."""

    checks: str | None = None
    """It checks requests against the token in ``$<checks>``."""

    optional: bool = False
    """It checks only a token, or digest, that the launcher's environment supplies: a launcher makes none for it."""


class LaunchPort(BaseModel, frozen=True):
    """A port that a component listens on for its peers or for a metrics scraper."""

    name: str
    """What the port serves, unique within the component (e.g. ``http``, ``control``, ``rollouts``)."""

    port: int = Field(ge=1, le=65535)
    """The first port."""

    count: int = Field(1, ge=1)
    """Consecutive ports from ``port``: one per server, for a component that runs several on a node."""

    nodes: Literal["all", "first"] = "all"
    """The nodes that listen: every node of the component, or only the first node of each replica."""

    metrics: bool = False
    """Whether the port serves Prometheus metrics at ``/metrics``."""


class ComponentConfig(BaseConfig):
    """Config of a component process (trainer, orchestrator, router, ...): resolved by an entrypoint, or by an
    external launcher such as a Kubernetes operator, and read by one process."""

    role: ClassVar[Role]
    """What the component is (``engine-prefill`` and ``engine-decode`` are engines)."""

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

    def ports(self, placement: "Placement") -> list[LaunchPort]:
        """The ports the component listens on when it runs at ``placement``."""
        return []

    def replaceable(self) -> bool:
        """Whether the run goes on when a replica exits and all its nodes start again at the same hosts."""
        return False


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
    (replica-major) is node ``colocate_node + i`` of theirs, wrapping around.

    A hint for packing nodes, never a requirement: every process reaches its peers at their hosts in ``PRL_HOSTS``,
    so a launcher may run a component on nodes of its own instead (e.g. untrusted ones in sandboxed CPU pods)."""

    colocate_node: int = 0
    """The node of ``colocate`` that the component's first node shares. Negative counts from its last node."""


class EntrypointConfig(BaseConfig):
    """Config of a public entrypoint (``uv run rl``, ``sft``, ...): written by users in TOML and on the CLI."""

    entrypoint: ClassVar[str]
    """The entrypoint's command (``rl``, ``sft``, ...)."""

    launchable: ClassVar[bool] = True
    """Whether a launcher can start the run from its launch files (``dump_launch``). False for an entrypoint whose
    own process does the work, which no component of the launch files runs."""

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
"""The version of ``launch.json``. Readers ignore fields they do not know, so only a change that breaks a reader
bumps it."""

LAUNCH_FILE = "launch.json"
DEFAULT_STOP_GRACE_S = 60


class LaunchComponent(Placement):
    """How and where to start one component."""

    model_config = ConfigDict(extra="ignore")

    role: Role
    """``ComponentConfig.role``."""

    command: list[str]
    """``ComponentConfig.command``: the launcher runs ``<command> @ <key>.json``."""

    kind: Literal["task", "service"]
    """``ComponentConfig.kind``."""

    stop_grace_s: int = DEFAULT_STOP_GRACE_S
    """``ComponentConfig.stop_grace_s``: seconds between SIGTERM and SIGKILL when the launcher stops it."""

    admin_token: AdminTokenUse = AdminTokenUse()
    """How the component uses the run's admin token. A launcher gives the raw token in ``PRL_ADMIN_TOKEN`` only to a
    component that sends it, and its SHA-256 digest in ``PRL_ADMIN_TOKEN_SHA256`` to one that only checks it."""

    ports: list[LaunchPort] = []
    """``ComponentConfig.ports``: what the component listens on, for a launcher's services, network policies and
    metrics scrapers. A port that the OS assigns (an env worker pool's sample server) is not listed: the component
    tells its peers about it."""

    replaceable: bool = False
    """``ComponentConfig.replaceable``: when a node of a replica exits, a launcher may start the replica again, all its
    nodes at the same hosts, instead of failing the run."""


class LaunchStep(BaseModel):
    """A command that a launcher runs once, before it starts the components."""

    command: list[str]
    """The command, without its config."""

    config: str
    """The config file of the step, next to ``launch.json``: the command runs as ``<command> @ <config>``."""


class Launch(BaseModel):
    """``launch.json``: how and where to start each component of a run."""

    version: int
    """``LAUNCH_VERSION`` of the writer."""

    init: LaunchStep
    """The step that prepares the attempt (``prepare-attempt``)."""

    components: dict[str, LaunchComponent]
    """Each component, by the key of its config file (``<key>.json``)."""

    @property
    def admin_token_vars(self) -> list[str]:
        """Every variable that a component sends or checks the run's admin token through."""
        uses = (component.admin_token for component in self.components.values())
        names = (name for use in uses for name in (use.sends, use.checks) if name is not None)
        return list(dict.fromkeys(names))

    @property
    def sends_admin_token(self) -> bool:
        """Whether a component sends the token, so a launcher must hold the token itself, not only its digest."""
        return any(component.admin_token.sends is not None for component in self.components.values())

    @property
    def makes_admin_token(self) -> bool:
        """Whether a launcher makes a token when its environment supplies none: a component sends it, or checks it
        without ``optional``."""
        uses = [component.admin_token for component in self.components.values()]
        return any(use.sends is not None or (use.checks is not None and not use.optional) for use in uses)

    @classmethod
    def read(cls, path: Path) -> "Launch":
        launch = cls.model_validate_json(path.read_text())
        if launch.version != LAUNCH_VERSION:
            raise ValueError(f"{path} has launch version {launch.version}; this prime-rl reads {LAUNCH_VERSION}")
        return launch


def dump_launch(config: "EntrypointConfig") -> dict[str, str]:
    """Every file a launcher needs to start the run of ``config``, by path.

    - ``launch.json`` (``Launch``): how to start and stop each component (see ``ComponentConfig.role``, ``command``,
      ``kind`` and ``stop_grace_s``), where (``Placement``), how it uses the admin token, what it listens on, and the
      init step to run once before them.
    - ``<key>.json``: the config of each component of ``config.components()``.
    - ``<entrypoint>.json``: the resolved entrypoint config, which the init step reads.

    Pure: an external launcher calls it from the CPU-only configs distribution and ships the files as they are.
    """
    name = config.entrypoint
    if not type(config).launchable:
        raise ValueError(f"A launcher cannot start {name} from launch files: run `{name}` itself")
    components = config.components()
    placement = config.placement()
    launch = Launch(
        version=LAUNCH_VERSION,
        init=LaunchStep(command=["prepare-attempt", name], config=f"{name}.json"),
        components={
            key: LaunchComponent(
                role=type(component).role,
                command=type(component).command,
                kind=type(component).kind,
                stop_grace_s=component.stop_grace_s(),
                admin_token=component.admin_token_use(),
                ports=component.ports(placement[key]),
                replaceable=component.replaceable(),
                **placement[key].model_dump(),
            )
            for key, component in components.items()
        },
    )
    files = {LAUNCH_FILE: launch.model_dump_json(indent=2), f"{name}.json": _dump_json(config)}
    files.update({f"{key}.json": _dump_json(component) for key, component in components.items()})
    return files


def _dump_json(config: BaseModel) -> str:
    return json.dumps(dump_resolved_config(config), indent=2)
