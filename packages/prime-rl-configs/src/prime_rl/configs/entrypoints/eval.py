import uuid
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import AliasChoices, Field, model_validator

from prime_rl.configs.base import BaseConfig, ComponentConfig, EntrypointConfig, Placement, default_output_dir
from prime_rl.configs.blocks.client import ClientConfig
from prime_rl.configs.blocks.log import PeriodicLogConfig
from prime_rl.configs.blocks.monitors import MonitorsConfig
from prime_rl.configs.blocks.run import RunConfig
from prime_rl.configs.components.env_worker_pool import (
    ENV_WORKER_POOL_BASE_PORT,
    ElasticPoolConfig,
    EnvWorkerPoolConfig,
    env_worker_pool_config,
    env_worker_pool_key,
    env_worker_pool_ports,
)
from prime_rl.configs.components.online_eval import ServedEvalConfig
from prime_rl.configs.components.orchestrator import ConcurrencyConfig


class EvalResumeConfig(BaseConfig):
    """Resume an interrupted eval run."""

    skip_checks: bool = False
    """Reuse saved episodes even when resolved configs differ or snapshots are missing."""


class EvalConfig(ServedEvalConfig, EntrypointConfig):
    """``uv run eval``: evaluate the configured sources once against a live inference
    pool, then exit. Every source's env worker pool is spawned by the eval process unless
    the source sets ``serve.address``. Defaults to Prime Inference (``PRIME_API_KEY`` or
    ``prime login``) with the concurrency pinned at 128."""

    entrypoint = "eval"
    launchable = False

    mode: Literal["eval"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run eval`` accepts only
    "eval" (or no mode)."""

    model: str = Field("deepseek/deepseek-v4.1-flash-1017", validation_alias=AliasChoices("model", "m"))
    """Model id — the ``model`` field of every eval request and the startup model check."""

    client: ClientConfig = Field(default_factory=ClientConfig)  # ty: ignore[incompatible-attribute-override]
    """Client of the inference server. Defaults to Prime Inference."""

    select: vf.SelectCLIConfig = vf.SelectCLIConfig()  # ty: ignore[incompatible-mutable-override]
    """Task selection that every source inherits (``-n`` sets ``limit``, ``-s`` sets
    ``shuffle``). Each field a source sets on its own ``select`` wins over this one."""

    concurrency: ConcurrencyConfig = ConcurrencyConfig(min_inflight=128, max_inflight=128)
    """In-flight episodes, pinned at 128 (``-c N`` repins). External APIs expose no vLLM
    ``/metrics`` to adapt to; against a vLLM server set ``min_inflight < max_inflight`` to
    let the band adapt to the engines' load like the orchestrator's."""

    group_size: int = Field(1, ge=1, validation_alias=AliasChoices("group_size", "r"))
    """Default rollouts per example. Can be overridden per env."""

    run: RunConfig = Field(default_factory=RunConfig)
    """Run metadata. ``run.name`` names the run directory under ``output_dir``."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory that groups related runs. Each run writes its artifacts (traces, logs,
    checkpoints) to ``output_dir / run.name``. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    clean: bool = False
    """Delete the run directory (``output_dir / run.name``) before starting. Required to
    overwrite a run directory that contains artifacts from a previous run when not resuming."""

    dry_run: bool = False
    """Resolve and write the config, then exit without evaluating."""

    env_worker_pool_port: int = Field(ENV_WORKER_POOL_BASE_PORT, ge=1, le=65535)
    """Port of the run's first env worker pool; its other pools take the next ports. Set another range to run two
    runs with env worker pools on one host."""

    dashboard: bool = True
    """Start (or reuse) the local dashboard daemon and print its URL."""

    resume: EvalResumeConfig | None = None
    """Continue the interrupted run named by ``run.name`` from its trace stream: the
    landed episodes rejoin the epoch and only the rollouts still owed run."""

    log: PeriodicLogConfig = PeriodicLogConfig()
    """Logging of the eval process, including its periodic pipeline log."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    @property
    def run_dir(self) -> Path:
        assert self.run.dir is not None  # resolved at construction
        return self.output_dir / self.run.dir

    @model_validator(mode="after")
    def auto_setup_run_identity(self):
        """Auto-generate the run name (``<envs>--<model>--<short-id>``) when unset and
        default the run directory, W&B run name and platform evaluation name to it."""
        if self.run.name is None:
            envs = "+".join(dict.fromkeys(source.resolved_name for source in self.source))
            model = self.model.split("/")[-1]
            self.run.name = f"{envs}--{model}--{uuid.uuid4().hex[:8]}".lower()
        if self.run.dir is None:
            self.run.dir = self.run.name
        if self.monitors.wandb is not None and self.monitors.wandb.name is None:
            self.monitors.wandb.name = self.run.name
        if self.monitors.prime is not None and self.monitors.prime.name is None:
            self.monitors.prime.name = self.run.name
        return self

    def components(self) -> dict[str, ComponentConfig]:
        """The env worker pool of every source without ``serve.address``, keyed ``envs/eval/<source name>``. The
        eval itself runs in the entrypoint process."""
        sources = {
            env_worker_pool_key("eval", source.resolved_name): source
            for source in self.source
            if source.serve.address is None
        }
        ports = env_worker_pool_ports(list(sources), self.env_worker_pool_port)
        components = {}
        for key, source in sources.items():
            component = env_worker_pool_config(
                source, self.log, self.run_dir, ports[key], run_name=self.run.name, owner=self.env_worker_pool_owner
            )
            pool = component.serve.pool
            # Only this one epoch feeds the pool. A manual target can exceed
            # the configured ceiling, but never the number of selected rollouts.
            limits = []
            if source.select.limit is not None:
                # Growth happens after forwarding a request. Growing on the
                # very last rollout leaves no work for the new worker.
                limits.append(max(0, source.select.limit * source.group_size - 1))
            if self.control is None and self.concurrency.max_inflight is not None:
                limits.append(self.concurrency.max_inflight)
            if isinstance(pool, ElasticPoolConfig) and limits and not pool.should_grow(1, min(limits)):
                pool.max_workers = 1
            components[key] = component
        return components

    def placement(self) -> dict[str, Placement]:
        return {name: Placement() for name in self.components()}

    @property
    def env_worker_pool_ports(self) -> dict[str, int]:
        """Port of each env worker pool that the eval starts, keyed like ``components()``."""
        ports: dict[str, int] = {}
        for key, pool in self.components().items():
            assert isinstance(pool, EnvWorkerPoolConfig)
            ports[key] = pool.port
        return ports

    @property
    def env_worker_pool_owner(self) -> str:
        """The owner that the eval's env worker pools name in their health answer: its run directory."""
        return self.run_dir.as_posix()
