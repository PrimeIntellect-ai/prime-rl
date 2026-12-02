import uuid
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import AliasChoices, Field, model_validator

from prime_rl.configs.monitors import MonitorsConfig
from prime_rl.configs.orchestrator import ConcurrencyConfig, EvalSourcesConfig, ScheduledEvalConfig
from prime_rl.configs.shared import (
    ClientConfig,
    ControlConfig,
    HeartbeatConfig,
    LogConfig,
    RunConfig,
    VLLMClientConfig,
    WeightBroadcastConfig,
)
from prime_rl.utils.config import BaseConfig, default_output_dir, resolve_client_roles


class ServedEvalConfig(EvalSourcesConfig):
    """Eval sources run against a live inference server: the server's client and the
    adaptive concurrency band."""

    client: VLLMClientConfig = Field(default_factory=VLLMClientConfig)
    """Client of the inference server evals run against."""

    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    """Adaptive in-flight episode concurrency, sized by the same controller as
    ``[orchestrator.concurrency]``. Set ``min_inflight = max_inflight`` to pin it."""

    inference_metrics_roles: list[Literal["prefill", "decode"]] | None = None
    """P/D role of each ``client.admin_base_url`` entry, in the same order: labels inference
    metrics and lets the concurrency controller read prefill and decode engines apart."""

    dispatch_per_minute: int | None = Field(None, ge=1)
    """Rate limit on episode dispatch: at most this many episodes start per minute. Each
    episode counts once, so a group of ``group_size`` episodes counts ``group_size``
    times. Use it for sandbox-backed environments to pace provisioning during
    autoscaling. None disables it."""

    control: ControlConfig | None = None
    """Serve the eval's control API, which reads and sets its concurrency while it runs
    (``GET``/``PUT /v1/concurrency``). If None, it takes no control requests."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat for the run: pinged by landed episodes — the first
    landed episode is the first beat, so the run's boot never shows up as a
    stale-prone silence. Pings are throttled to at most one every
    ``heartbeat.min_interval`` seconds. When episodes stop landing, the pings stop
    and the heartbeat goes stale on Better Stack after its grace period. Size that
    period + grace above the longest legitimate gap between episodes."""

    @model_validator(mode="after")
    def validate_inference_metrics_roles(self):
        # Without admin_base_url here, a launcher fills it in at runtime (multi-node SLURM).
        if self.inference_metrics_roles is not None and self.client.admin_base_url is not None:
            admin_urls = self.client.admin_base_url
            try:
                resolve_client_roles(len(admin_urls), self.inference_metrics_roles)
            except ValueError as err:
                raise ValueError(
                    f"inference_metrics_roles has {len(self.inference_metrics_roles)} role(s) but "
                    f"client.admin_base_url has {len(admin_urls)} URL(s): give one role per admin URL "
                    "(or one uniform block per pod under internal DP)"
                ) from err
        return self

    @property
    def env_addresses(self) -> dict[tuple[str, str], str | None]:
        """Where each eval source's env worker pool lives, keyed by ``("eval", resolved_name)``.
        Same contract as ``OrchestratorConfig.env_addresses``: an explicit ``serve.address``
        is an externally managed server; None means the launcher spawns the server and the
        eval learns its address from the file it publishes."""
        return {("eval", source.resolved_name): source.serve.address for source in self.source}


class EvalResumeConfig(BaseConfig):
    skip_checks: bool = False
    """Reuse saved episodes even when resolved configs differ or snapshots are missing."""


class EvalConfig(ServedEvalConfig):
    """``uv run eval``: evaluate the configured sources once against a live inference
    pool, then exit. Every source's env worker pool is spawned by the eval process unless
    the source sets ``serve.address``. Defaults to Prime Inference (``PRIME_API_KEY`` or
    ``prime login``) with the concurrency pinned at 128."""

    mode: Literal["eval"] | None = None
    """Run kind of this config. ``uv run launch`` picks the entrypoint from it; ``uv run eval`` accepts only
    "eval" (or no mode)."""

    model: str = Field("deepseek/deepseek-v4.1-flash-1017", validation_alias=AliasChoices("model", "m"))
    """Model id — the ``model`` field of every eval request and the startup model check."""

    client: ClientConfig = Field(default_factory=ClientConfig)
    """Client of the inference server. Defaults to Prime Inference."""

    select: vf.SelectCLIConfig = vf.SelectCLIConfig()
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

    dashboard: bool = True
    """Start (or reuse) the local dashboard daemon and print its URL."""

    resume: EvalResumeConfig | None = None
    """Continue the interrupted run named by ``run.name`` from its trace stream: the
    landed episodes rejoin the epoch and only the rollouts still owed run."""

    log: LogConfig = LogConfig()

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


class OnlineEvalControlConfig(ControlConfig):
    port: int = Field(8042, ge=1, le=65535)
    """Port of the control API. It differs from the trainer's (8040), which runs on the same node."""


class SFTOnlineEvalConfig(ScheduledEvalConfig, ServedEvalConfig):
    """The ``[eval]`` block of the ``sft`` entrypoint, and the config of the online-eval
    process the launcher spawns from it: interval-driven eval sources against the inference
    server that receives the trainer's weight broadcasts. The process watches the
    broadcasts directory, moves the inference server onto each broadcast, and runs the
    due sources against the updated weights. The launcher fills the run-level fields
    (``model``, ``weight_broadcast``, ``broadcasts_dir``, ``max_steps``, ``resume_step``,
    ``output_dir``, ``log``, ``monitors``) from the resolved SFT config."""

    control: OnlineEvalControlConfig | None = None
    """Serve the online eval's control API (see ``ServedEvalConfig.control``) on its own port."""

    cancel_on_new_checkpoint: bool = True
    """Cancel unfinished episodes when a newer trainer checkpoint is ready. Disable to
    finish every triggered eval epoch before loading later weights. The trainer can idle
    while it waits for slow evals."""

    model: str | None = None
    """Name the inference server serves the model under. The name stays fixed across
    weight updates (weights are swapped in place), so per-step results are told apart by
    ``eval/{env}/policy_version``."""

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport. None reloads weights from the filesystem broadcasts."""

    broadcasts_dir: Path | None = None
    """Directory to watch for ``step_{n}`` weight broadcasts. Defaults to
    ``<output_dir>/broadcasts``."""

    max_steps: int | None = None
    """Trainer step at which the run ends. The final checkpoint always fires every eval
    env, and the process exits after processing it. If None, runs until terminated."""

    resume_step: int | None = None
    """Trainer step the run resumed from. When set, the startup (base-model) eval is
    skipped; set ``retrigger_on_resume`` to re-fire interval-aligned evals at this step."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """The run directory, shared with the trainer. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    log: LogConfig = LogConfig()

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``): the
    trainer's, so the process logs to the trainer's W&B and Prime runs."""

    @model_validator(mode="after")
    def auto_setup_broadcasts_dir(self):
        if self.broadcasts_dir is None:
            self.broadcasts_dir = self.output_dir / "broadcasts"
        return self
