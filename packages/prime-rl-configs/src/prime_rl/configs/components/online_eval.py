from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from prime_rl.configs.base import AdminTokenUse, BaseConfig, ComponentConfig, LaunchPort, Placement, default_output_dir
from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.client import VLLMClientConfig, resolve_client_roles
from prime_rl.configs.blocks.endpoints import InferenceEndpoints
from prime_rl.configs.blocks.log import PeriodicLogConfig
from prime_rl.configs.blocks.monitors import MonitorsConfig
from prime_rl.configs.blocks.run import ControlConfig, HeartbeatConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.orchestrator import ConcurrencyConfig
from prime_rl.configs.components.orchestrator.sources import EvalSourcesConfig, ScheduledEvalConfig


class StragglerCapConfig(BaseConfig):
    """Online causal rollout straggler watchdog and hybrid survival-imputation reporting."""

    enabled: bool = False
    """Enable causal straggler capping and hybrid score reporting during evaluation."""

    sibling_multiplier: float = Field(2.0, gt=0)
    """Cap an in-flight rollout at this multiple of the median duration of finished siblings in its group."""

    min_siblings: int = Field(1, ge=1)
    """Minimum number of finished siblings in the same group before the sibling cap activates."""

    global_median_multiplier: float = Field(2.5, gt=0)
    """Multiplier on the per-environment running median duration for the global causal cap."""

    global_q90_multiplier: float = Field(1.25, gt=0)
    """Multiplier on the per-environment running 90th-percentile duration for the global causal cap."""

    warmup: int = Field(12, ge=1)
    """Minimum number of finished episodes in an environment before the global causal cap activates."""

    hard_cap_s: float | None = Field(None, gt=0)
    """Optional hard per-rollout elapsed wall-clock ceiling in seconds (None = no hard ceiling)."""

    tail_quantile: float = Field(0.75, ge=0.0, le=1.0)
    """Duration quantile of uncensored episodes used to compute the tail pass rate for hybrid imputation."""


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

    straggler_cap: StragglerCapConfig = Field(default_factory=StragglerCapConfig)
    """Online causal watchdog that caps straggler eval rollouts and reports hybrid survival-imputed scores."""

    @model_validator(mode="after")
    def validate_inference_metrics_roles(self):
        if self.inference_metrics_roles is not None:
            admin_urls = self.client.admin_base_url or []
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
        """The ``serve.address`` of each eval source, keyed by ``("eval", resolved_name)``: the address of an
        externally managed pool, else None for a pool that the run starts."""
        return {("eval", source.resolved_name): source.serve.address for source in self.source}


class SFTOnlineEvalSection(ScheduledEvalConfig, ServedEvalConfig):
    """The ``[eval]`` block of the ``sft`` entrypoint: interval-driven eval sources against the
    inference server that receives the trainer's weight broadcasts."""

    cancel_on_new_checkpoint: bool = True
    """Cancel unfinished episodes when a newer trainer checkpoint is ready. Disable to
    finish every triggered eval epoch before loading later weights. The trainer can idle
    while it waits for slow evals."""


class SFTOnlineEvalConfig(SFTOnlineEvalSection, ComponentConfig):
    """The config of the online-eval process the ``sft`` launcher spawns from ``[eval]``. The
    process watches the broadcasts directory, moves the inference server onto each broadcast,
    and runs the due sources against the updated weights. The launcher fills the fields below
    from the resolved SFT config."""

    role = "online_eval"
    command = ["python", "-m", "prime_rl.components.online_eval"]
    kind = "task"

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse(
            sends=self.client.admin_token_var, checks=self.control.admin_token_var if self.control else None
        )

    run_name: str | None = None
    """Name of the run the process belongs to. It labels the sandboxes the process starts."""

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return [] if self.control is None else [LaunchPort(name="control", port=self.control.port)]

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

    resume: ResumeConfig | None = None
    """The trainer's ``resume``. The process resumes at the step that the trainer resumes from."""

    ckpt_output_dir: Path | None = None
    """The trainer's checkpoint root (``ckpt.output_dir``, else the run directory). With ``resume`` and no step,
    the process resumes at the latest complete checkpoint under it."""

    resume_step: int | None = None
    """Trainer step the run resumed from. Takes precedence over ``resume``. When set, the startup (base-model)
    eval is skipped; set ``retrigger_on_resume`` to re-fire interval-aligned evals at this step."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """The run directory, shared with the trainer. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    log: PeriodicLogConfig = PeriodicLogConfig()
    """Logging of the online-eval process."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``): the
    trainer's, so the process logs to the trainer's W&B and Prime runs."""

    inference: InferenceEndpoints | None = None
    """The run's router and engines. When set, ``client`` keeps a default ``base_url`` only until the process
    starts: it then points at the router, and ``admin_base_url`` (if unset) at every engine API server, on the
    hosts in ``PRL_HOSTS``."""

    env_worker_pool_ports: dict[str, int] = {}
    """Port of each env worker pool the run starts, keyed ``envs/eval/<source name>``. Each pool's replicas run on
    the hosts in ``PRL_HOSTS``."""

    env_worker_pool_owner: str | None = None
    """The run directory that the run's env worker pools name in their health answer. A pool that names another
    run fails the start: another run's pool holds the port."""

    @model_validator(mode="after")
    def auto_setup_broadcasts_dir(self):
        if self.broadcasts_dir is None:
            self.broadcasts_dir = self.output_dir / "broadcasts"
        return self
