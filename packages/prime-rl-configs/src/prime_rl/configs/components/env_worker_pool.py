import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import verifiers.v1 as vf
from pydantic import Field, SerializeAsAny, model_validator

from prime_rl.configs.base import (
    BaseConfig,
    ComponentConfig,
    LaunchPort,
    Placement,
    default_output_dir,
    dump_resolved_config,
)
from prime_rl.configs.blocks.log import LogConfig

if TYPE_CHECKING:
    from prime_rl.configs.components.orchestrator.sources import EnvConfig


class StaticPoolConfig(BaseConfig):
    """Fixed env worker pool: pre-spawn `num_workers` workers up front."""

    type: Literal["static"] = "static"
    num_workers: int = Field(4, ge=1)
    """Worker processes to pre-spawn."""


class ElasticPoolConfig(BaseConfig):
    """Start with one worker, grow on demand and retire idle workers."""

    type: Literal["elastic"] = "elastic"
    max_workers: int | None = Field(None, ge=1)
    """Upper bound on workers (None = unbounded)."""
    multiplex: int = Field(128, ge=1)
    """Episodes per worker for the scale-up trigger: add a worker once in-flight episodes
    reach 90% of `workers * multiplex`."""
    idle_timeout_s: float = Field(180.0, ge=0, allow_inf_nan=False)
    """Seconds an extra worker must be idle before it can retire. Zero disables retirement.
    The pool always waits out the late-cancellation window and keeps one worker ready."""

    def should_grow(self, workers: int, in_flight: int) -> bool:
        return (self.max_workers is None or workers < self.max_workers) and in_flight >= 0.9 * workers * self.multiplex


# Discriminated on `type` so the CLI selects with `--serve.pool.type static|elastic`.
PoolConfig = Annotated[StaticPoolConfig | ElasticPoolConfig, Field(discriminator="type")]


class ScoringConfig(BaseConfig):
    """How a replica's sample server scores kept samples with model calls (e.g. a
    teacher's prefill logprobs)."""

    max_concurrent: int | None = Field(None, ge=1)
    """Scoring calls in flight per replica (None = unbounded)."""
    attempts: int = Field(3, ge=1)
    """Tries of a sample's scoring before its rollout fails."""


class ServeConfig(BaseConfig):
    """The `[serve]` block: the worker pool, the ZMQ address, and each worker's
    episode bound."""

    pool: PoolConfig = Field(default_factory=ElasticPoolConfig)
    """Worker-pool sizing. `elastic` adjusts to demand. `static` pre-spawns a fixed `num_workers`."""
    address: str | None = None
    """ZMQ address the pool's broker binds (and clients connect to): a pool that the run does
    not start. None starts the pool with the run."""
    max_concurrent: int | None = Field(None, ge=1)
    """Episodes in flight per worker (None = unbounded). How many agent runs one episode
    carries is the env's own (`--env.max-concurrent-agents`, one at a time by default)."""
    scoring: ScoringConfig = ScoringConfig()
    """How the replica's sample server scores kept samples."""


class EnvWorkerPoolConfig(ComponentConfig):
    """``uv run env-worker-pool``: one source's env and its broker/worker pool replica.
    Launchers write one config per managed train/eval source. Each replica's broker binds
    ``port`` on its host; its workers execute episodes."""

    role = "env_worker_pool"
    command = ["env-worker-pool"]
    kind = "service"

    run_name: str | None = None
    """Name of the run the process belongs to. It labels the sandboxes the process starts."""

    env: SerializeAsAny[vf.EnvConfig] = vf.SingleAgentEnvConfig()
    """The environment — which env, its seed taskset, each agent, its knobs. Narrowed to the selected env's config class by the env id, else the taskset id."""

    serve: ServeConfig = ServeConfig()
    """How it's served: the worker pool, the bind address, each worker's episode bound."""

    port: int = Field(0, ge=0, le=65535)
    """Port the broker binds on its host when ``serve.address`` is unset. 0 binds an OS-assigned port. The run's
    launchers give each pool its own port, where the orchestrator finds the pool's replicas on the hosts in
    ``PRL_HOSTS``."""

    eval_only: bool = False
    """Run without the training sample store and scoring server. Set for managed eval pools."""

    store_dir: Path | None = None
    """Keep finished episodes' training arrays as files in a directory of this pool's
    under ``store_dir``, served by one rollout store for the whole pool, instead of in
    each worker's memory. The directory is local to the node and deleted when the pool
    exits; a pool that died without deleting it is cleaned up by the next pool that starts
    on the node. Set by the ``rl`` launcher for ``rollout_transport.retain``."""

    log: LogConfig = LogConfig()
    """Logging of the env worker pool process."""

    owner: str | None = None
    """The run that starts the pool, as its run directory. The pool names it in its health answer, so a client of
    the run finds out when another run's pool holds the port."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """The only directory under which the pool writes checkpoint files. ``rl`` sets it to the run's checkpoint directory, ``sft`` to the run directory. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_env(cls, data):
        """Narrow ``env`` to the selected env's config class."""
        return vf.resolve_env_field(data, vf.narrowed_env_annotation(cls))

    @property
    def env_id(self) -> str:
        return self.env.env_id or ""

    @model_validator(mode="after")
    def validate_env(self):
        if not self.env_id:
            raise ValueError('no env configured — set env = { taskset = { id = "<id>" } }')
        return self

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return [LaunchPort(name="broker", port=self.port)] if self.port else []


ROLLOUT_STORE_DIR = Path(tempfile.gettempdir()) / "prime-rl-rollout-store"
"""Node-local directory a retaining run's train pools keep their arrays in."""


ENV_WORKER_POOL_BASE_PORT = 7400
"""Default port of a run's first env worker pool."""


def env_worker_pool_config(
    source: "EnvConfig",
    log: LogConfig,
    output_dir: Path,
    port: int,
    *,
    run_name: str | None = None,
    owner: str | None = None,
    store_dir: Path | None = None,
) -> EnvWorkerPoolConfig:
    """The ``EnvWorkerPoolConfig`` that runs one source's env: its env and serve blocks;
    its other knobs (sampling, algo, name, ...) stay client-side. ``output_dir`` is the
    run's checkpoint root, where the pool keeps checkpoint files."""
    from prime_rl.configs.components.orchestrator.sources import EvalSourceConfig

    source_dict = dump_resolved_config(source)
    return EnvWorkerPoolConfig.model_validate(
        {
            "env": source_dict["env"],
            "serve": source_dict.get("serve") or {},
            "port": port,
            "owner": owner,
            "eval_only": isinstance(source, EvalSourceConfig),
            "log": {"level": log.level, "json_logging": log.json_logging},
            "output_dir": output_dir.as_posix(),
            "run_name": run_name,
            "store_dir": store_dir.as_posix() if store_dir is not None else None,
        }
    )


def env_worker_pool_placement(engines: dict[str, Placement], fallback: str) -> Placement:
    """Where an env worker pool runs: a replica on each node of ``engines``, or one next to ``fallback`` when the
    run starts no engines."""
    nodes = sum(where.replicas * where.nodes for where in engines.values())
    return Placement(replicas=max(nodes, 1), colocate=list(engines) or [fallback])


def env_worker_pool_key(split: str, name: str) -> str:
    """How a run names one of its env worker pools in ``components()``, ``placement()`` and ``PRL_HOSTS``."""
    return f"envs/{split}/{name}"


def env_worker_pool_ports(keys: list[str], base_port: int) -> dict[str, int]:
    """The port of each of a run's env worker pools, keyed like ``components()``, from ``base_port`` on."""
    return {key: base_port + index for index, key in enumerate(keys)}
