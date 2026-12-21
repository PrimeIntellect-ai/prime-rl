import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator
from renderers import AutoRendererConfig, RendererConfig
from verifiers.v1.configs.agent import agent_config_fields
from verifiers.v1.configs.runtime import NetworkPolicyConfig

from prime_rl.configs.base import (
    AdminTokenUse,
    BaseConfig,
    ComponentConfig,
    LaunchPort,
    Placement,
    copy_validated,
    default_output_dir,
)
from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.client import PolicyClientConfig
from prime_rl.configs.blocks.endpoints import InferenceEndpoints
from prime_rl.configs.blocks.log import PeriodicLogConfig
from prime_rl.configs.blocks.model import BaseModelConfig
from prime_rl.configs.blocks.monitors import FileMonitorTracesConfig, MonitorsConfig
from prime_rl.configs.blocks.run import ControlConfig, EnvVars, GCConfig, HeartbeatConfig
from prime_rl.configs.blocks.transport import ZMQTransportConfig
from prime_rl.configs.blocks.weight_broadcast import FileSystemWeightBroadcastConfig, WeightBroadcastConfig
from prime_rl.configs.components.orchestrator.ckpt import OrchestratorCheckpointConfig, OrchestratorCheckpointSection
from prime_rl.configs.components.orchestrator.sampling import TrainSamplingConfig
from prime_rl.configs.components.orchestrator.sources import EnvConfig, RLOnlineEvalConfig, TrainConfig
from prime_rl.utils.diff import Live


class OrchestratorModelConfig(BaseModelConfig):
    """The model being trained, plus the client of its live inference deployment."""

    client: PolicyClientConfig = Field(default_factory=PolicyClientConfig)
    """Client of the live deployment (``[orchestrator.model.client]``)."""


class ConcurrencyConfig(BaseConfig):
    """Adaptive in-flight concurrency control. The orchestrator sizes the
    in-flight episode cap from engine load; these fields only bound and
    seed it."""

    initial_inflight: Annotated[int | None, Live()] = Field(None, ge=1)
    """Optional initial in-flight episodes to start from. Set it when a good value is known to skip the initial ramp; otherwise auto-derive a pessimistic bound at runtime."""

    min_inflight: Annotated[int, Live()] = Field(1, ge=1)
    """Minimum number of in-flight episodes. Set ``min_inflight = max_inflight`` to recover fixed concurrency."""

    max_inflight: Annotated[int | None, Live()] = Field(None, ge=1)
    """Maximum number of in-flight episodes. None leaves the cap to the controller. Set it to bound other external resources the episodes hold (e.g. sandboxes)."""

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.max_inflight is not None:
            if self.initial_inflight is not None and self.initial_inflight > self.max_inflight:
                raise ValueError("concurrency.initial_inflight must not exceed concurrency.max_inflight")
            if self.min_inflight > self.max_inflight:
                raise ValueError("concurrency.min_inflight must not exceed concurrency.max_inflight")
        return self


# Top-k set on truncated policy sampling that has none: the kept ids of every sampled token travel to the
# trainer, and top-p alone can keep most of the vocabulary on a flat distribution.
TRAIN_TOP_K_DEFAULT = 10000


class OrchestratorControlConfig(ControlConfig):
    """Control API of the orchestrator."""

    port: int = Field(8041, ge=1, le=65535)
    """Port the control API listens on, next to the trainer's 8040 on a single node."""


class SpeculativeDecodingConfig(BaseConfig):
    """Draft model for speculative decoding on the policy engines."""

    draft: Annotated[Path, Live()]
    """Draft checkpoint the inference engines serve; at launch, the one they started with. A live update
    loads the new draft on every engine at the next policy weight sync. It must keep the served draft's
    architecture and tensor shapes. A failed load restores the previous draft and reverts this value."""


class OrchestratorMonitorsSection(BaseConfig):
    """The monitor settings that only the orchestrator reads. The ``rl`` run's ``[monitors]`` turns the monitors
    on and sets what the trainer and the orchestrator share."""

    file: FileMonitorTracesConfig = FileMonitorTracesConfig()
    """Which episode traces the file monitor writes. It applies while the run's ``monitors.file`` is on."""


class OrchestratorSecurityConfig(BaseConfig):
    """Opt-in containment guardrails and security telemetry alerts for the orchestrator."""

    require_restricted_network: bool = False
    """Reject training sources whose agent runtime is unrestricted (``allow = ["*"]`` with
    no blocklist) or does not enforce network policies (e.g. ``SubprocessConfig``)."""

    require_offline: bool = False
    """Reject training sources whose agent runtime does not enforce framework-only egress
    (``allow = []``). Implies ``require_restricted_network``."""

    warn_on_security_events: bool = True
    """Log a warning per step when rollouts report containment security events (egress blocks,
    capability mediations, or interception rate-limit trips)."""

    max_security_events_per_step: int | None = Field(None, ge=1)
    """Optional circuit breaker: halt the run before shipping a training batch if a step's
    rollouts report more than this many containment security events. None disables it."""


class OrchestratorSection(BaseConfig):
    """The orchestrator settings that a user writes: the ``[orchestrator]`` block of ``rl``."""

    model: OrchestratorModelConfig = OrchestratorModelConfig()
    """The model being trained: its model fields plus the client of the live
    vLLM deployment (``[orchestrator.model] name = ...`` with
    ``[orchestrator.model.client]``). Algorithm components reference it as
    ``"policy"``."""

    train: TrainConfig = TrainConfig()
    """Training sources and the defaults they inherit (``[orchestrator.train]``)."""

    renderer: RendererConfig = AutoRendererConfig()
    """Typed renderer config (``renderers.RendererConfig`` discriminated union), required —
    training is renderer-only. ``"auto"`` resolves from
    ``tokenizer.name_or_path`` via ``MODEL_RENDERER_MAP``. RL/OPD roll out through the renderer
    client; SFT uses it to backfill tokens for its chat-completions teacher."""

    eval: RLOnlineEvalConfig | None = None
    """Evaluation configuration."""

    log: PeriodicLogConfig = PeriodicLogConfig()
    """Logging of the orchestrator process."""

    env_vars: EnvVars = {}
    """Extra environment variables for the orchestrator process(es). Merged on top of the launcher defaults."""

    collect_inference_metrics: bool = True
    """Mirror inference-server metrics to W&B (requires wandb). The ``/metrics`` poll itself always runs — it feeds the concurrency controller."""

    inference_metrics_roles: list[Literal["prefill", "decode"]] | None = None
    """P/D role of each policy admin client: labels inference metrics, and prefill engines pause before decode engines on weight updates. If None, ``rl`` derives it from a disaggregated deployment."""

    dispatch_per_minute: int | None = Field(None, ge=1)
    """Rate limit on episode dispatch, shared by train and eval: at most this many episodes start per minute. Each episode counts once, so a group of ``group_size`` episodes counts ``group_size`` times. Recommended for sandbox-backed environments to pace provisioning during autoscaling. None disables it."""

    batch_size: Annotated[int, Live()] = Field(128, ge=1)
    """Samples to train on per step."""

    constant_trainer_batch_size: bool = True
    """Require each batch to reach its effective sample target."""

    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    """Adaptive in-flight concurrency control (``[orchestrator.concurrency]``)."""

    gc: GCConfig | None = GCConfig()
    """Garbage collection config. Freezes the startup heap, turns off automatic full collections (each one holds the GIL and stalls the event loop for as long as it takes to walk every held episode) and runs one every N steps instead. Young collections still run. Set to null to use Python's default GC behavior."""

    seq_len: int = 2048
    """Training sequence length. Shorter samples are padded; longer samples are truncated."""

    max_staleness: Annotated[int, Live()] = Field(16, ge=0)
    """Maximum token staleness: the version a batch trains on (v{step-1}) minus the policy version that sampled the token, queue time included. Engines label each sampled token with the policy step (vLLM ``weight_versions``); unlabelled tokens (Dynamo engines) count as old as their episode's dispatch version. Older tokens are masked out of every loss component; the rest of the sample still trains with its own advantage and inference logprobs. A sample is dropped only when nothing is left to train. Rollouts are never cancelled for staleness, unless ``strict_staleness`` is set. Higher values yield better throughput at the cost of noisier, more off-policy updates."""

    strict_staleness: Annotated[bool, Live()] = True
    """Bound the staleness of every KV a trained token attends to, not only of the trained tokens. A train rollout counts as old as the policy version it was dispatched with, since its prompt and early-turn KVs come from that version. The orchestrator drops whole rollouts past ``max_staleness``: queued rollouts at the queue sweep, and in-flight groups before each weight update, which also saves their inference. Fresher tokens of a dropped rollout never train."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    control: OrchestratorControlConfig | None = None
    """Serve the orchestrator's control API (pause or checkpoint at a step the trainer
    accepted, update the config live). If None, it takes no control requests."""

    speculative_decoding: SpeculativeDecodingConfig | None = None
    """Draft model served by the policy engines. Auto-filled by the ``rl`` entrypoint from the inference
    servers' speculative config; set it for standalone orchestrator runs that should swap drafts."""

    ckpt: OrchestratorCheckpointSection | None = None
    """The checkpoint settings that only the orchestrator reads. They need the run's ``[ckpt]``, which turns
    checkpointing on and sets what the trainer and the orchestrator share."""

    monitors: OrchestratorMonitorsSection = OrchestratorMonitorsSection()
    """The monitor settings that only the orchestrator reads."""

    security: OrchestratorSecurityConfig = OrchestratorSecurityConfig()
    """Opt-in network guardrails and containment security telemetry alerts."""

    def dynamo_sampling_conflict(self) -> str | None:
        """Why the policy sampling cannot run on Dynamo engines, or None. Dynamo's sidecar rejects
        prime-rl's request extensions (``extra_args``), which sampling replay and logprob heads use."""
        for sampling in self.policy_samplings:
            if sampling.truncates_distribution():
                return f"truncated sampling (top_p = {sampling.top_p}, top_k = {sampling.top_k}) needs sampling replay"
            if sampling.logprobs:
                return f"a logprob head (sampling.logprobs = {sampling.logprobs}, also set by score centering)"
        return None

    @model_validator(mode="after")
    def validate_dynamo_sampling(self):
        dynamo = self.model.client.dynamo
        if dynamo is not None and dynamo.enabled and (conflict := self.dynamo_sampling_conflict()):
            raise ValueError(f"Dynamo engines cannot serve {conflict}: their sidecar rejects prime-rl's extra_args")
        return self

    @model_validator(mode="after")
    def validate_draft_swaps(self):
        dynamo = self.model.client.dynamo
        if self.speculative_decoding is not None and dynamo is not None and dynamo.enabled:
            raise ValueError("Draft swaps use prime-rl's engine admin routes, which Dynamo deployments do not serve")
        return self

    @model_validator(mode="after")
    def validate_env_algorithms(self):
        """Let each algorithm reject environments it cannot score correctly."""
        for env_cfg in self.train.source:
            env_cfg.algo.validate_env(env_cfg.env)
        return self

    @model_validator(mode="after")
    def validate_security_guardrails(self):
        """Enforce opt-in run-level network policy guardrails across training sources."""
        if not (self.security.require_restricted_network or self.security.require_offline):
            return self
        for env_cfg in self.train.source:
            for agent_name, agent in agent_config_fields(env_cfg.env).items():
                runtime = agent.runtime
                if not isinstance(runtime, NetworkPolicyConfig):
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' uses runtime "
                        f"'{runtime.type}' which does not enforce network policies "
                        "(orchestrator.security requires a restricted network runtime)."
                    )
                if self.security.require_offline and runtime.allow != []:
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' allows external "
                        f"egress (allow={runtime.allow!r}), violating orchestrator.security.require_offline."
                    )
                if not runtime.network_restricted:
                    raise ValueError(
                        f"Training source '{env_cfg.resolved_name}' agent '{agent_name}' has unrestricted "
                        "egress (allow=['*']), violating orchestrator.security.require_restricted_network."
                    )
        return self

    @model_validator(mode="after")
    def validate_loss_aggregation(self):
        """The trainer divides the rl loss by the batch's summed rl weights, so token-mean (weight
        1 per token) and prompt-mean (weight 1 per group) envs can't share a batch."""
        algos = [env.algo for env in self.train.source if env.algo.action_loss_type == "rl"]
        aggregations = {algo.loss_aggregation if isinstance(algo, GRPOAlgoConfig) else "token" for algo in algos}
        if len(aggregations) > 1:
            raise ValueError(
                "All train envs with an rl loss must use the same loss_aggregation: a prompt-mean group "
                "would weigh as much as a single token of a token-mean env."
            )
        return self

    @model_validator(mode="after")
    def setup_truncated_sampling(self):
        """Truncated policy sampling trains with sampling replay (rollout
        logprobs are renormalized — see docs/inference.md, Sampling Replay).
        Owned here: every truncating config gets a top-k (bounds the replayed supports); opd/opsd
        is rejected (full-vocab prefill refs would mix normalizations). Frozen-source envs sample
        externally and are exempt."""
        truncating = [sampling for sampling in self.policy_samplings if sampling.truncates_distribution()]
        if not truncating:
            return self

        if any(sampling.temperature == 0 for sampling in truncating):
            raise ValueError(
                "Truncated train sampling (top_p/top_k) requires temperature > 0: greedy sampling has "
                "no truncated distribution to replay, and the inference server rejects such requests "
                "while sampling-mask capture is on."
            )

        algos = [env.algo for env in self.train.source] or [self.train.algo]
        if any(algo.type in ("opd", "opsd") for algo in algos):
            raise ValueError(
                "opd/opsd is not supported with truncated train sampling: reference logprobs are full-vocab "
                "prefill scores while trainer logprobs are renormalized over the sampling mask, biasing the "
                "ref_kl term. Remove the truncation (top_p/top_k) or the opd/opsd algo."
            )

        if any(sampling.top_k is None for sampling in truncating):
            warnings.warn(
                f"Truncated train sampling: defaulting top_k = {TRAIN_TOP_K_DEFAULT} so every replayed "
                "support is bounded. Set top_k explicitly to override.",
                stacklevel=2,
            )
            self.update_policy_samplings(
                lambda sampling: (
                    copy_validated(sampling, top_k=TRAIN_TOP_K_DEFAULT)
                    if sampling.truncates_distribution() and sampling.top_k is None
                    else sampling
                )
            )

        return self

    @property
    def policy_samplings(self) -> list[TrainSamplingConfig]:
        """Sampling of each train source that samples from the policy, else the group's when
        there are no sources."""
        if not self.train.source:
            return [self.train.sampling]
        return [env.sampling for env in self.train.source if env.algo.rollout_model == "policy"]

    def update_policy_samplings(self, update: Callable[[TrainSamplingConfig], TrainSamplingConfig]) -> None:
        """Replace each of ``policy_samplings`` with ``update(sampling)``. The group's sampling is
        a frozen field, so its config is copied rather than assigned."""
        if not self.train.source:
            self.train = copy_validated(self.train, sampling=update(self.train.sampling))
        for env in self.train.source:
            if env.algo.rollout_model == "policy":
                env.sampling = update(env.sampling)

    @property
    def any_policy_sourced(self) -> bool:
        """True when at least one train env samples rollouts from the live policy."""
        return any(env.algo.rollout_model == "policy" for env in self.train.source)

    @model_validator(mode="after")
    def validate_renderer_auto_resolves(self):
        """Reject the silent DefaultRenderer fallback at config time.

        When ``renderer.name='auto'`` and the model isn't in
        ``MODEL_RENDERER_MAP``, ``create_renderer`` would fall back to
        ``DefaultRenderer``. That fallback doesn't fix the
        position-dependent chat-template bug the renderer client exists
        to solve, and rejects envs that pass tools (the rollout dies
        with "RendererPool does not support tools") unless
        ``DefaultRendererConfig.tool_parser`` is configured. Surface at
        config time so ``--dry-run`` reports the error.
        """
        if self.renderer.name != "auto":
            return self
        from renderers.base import MODEL_RENDERER_MAP

        model_id = self.model.name
        if model_id in MODEL_RENDERER_MAP:
            return self
        raise ValueError(
            f"orchestrator.renderer.name='auto' but "
            f"{model_id!r} is not in renderers.base.MODEL_RENDERER_MAP, so it "
            f"would silently fall back to DefaultRenderer. Pick one: "
            f"(a) [orchestrator.renderer] name='default' — for fine-tunes / "
            f"vendored mirrors with custom chat templates (DefaultRenderer "
            f"calls apply_chat_template); set tool_parser=<name> if the env "
            f"uses tools. "
            f"(b) [orchestrator.renderer] name=<model-specific renderer> — "
            f"if {model_id!r} is template-identical to a mapped family "
            f"(and ideally also add it upstream to "
            f"renderers.base.MODEL_RENDERER_MAP)."
        )

    @model_validator(mode="after")
    def resolve_batching(self):
        group_sizes = [source.group_size for source in self.train.source] or [self.train.group_size]
        if any(self.batch_size % size for size in group_sizes):
            raise ValueError(
                f"Batch size {self.batch_size} must be divisible by every train source's group_size {sorted(set(group_sizes))}"
            )

        for field in ("max_inflight", "initial_inflight"):
            value = getattr(self.concurrency, field)
            if value is not None and value < max(group_sizes):
                raise ValueError(
                    f"concurrency.{field} must be at least the largest train group_size ({max(group_sizes)})"
                )

        return self

    @model_validator(mode="after")
    def resolve_sampling_replay(self):
        """Opt policy train sources into replay and keep eval sampling independent."""
        for env in self.train.source:
            # Only truncated policy sampling needs replay. Frozen-sourced rollouts may hit external
            # OAI endpoints, and policy engines without prime-rl's extension (Dynamo), that reject the flag.
            if env.algo.rollout_model == "policy" and env.sampling.truncates_distribution():
                extra_args = dict(env.sampling.extra_body.get("extra_args") or {})
                extra_args["prl_replay"] = True
                env.sampling.extra_body["extra_args"] = extra_args
        if self.eval is not None:
            for env in self.eval.source:
                if getattr(env.sampling, "top_k", None) is None:
                    env.sampling.top_k = -1
                env.sampling.logprobs = None
        return self

    @property
    def env_sources(self) -> list[tuple[str, EnvConfig]]:
        """Every ``(split, source)`` this run pulls from, train first then eval — the
        order used by the launcher to write per-source pool configs."""
        sources: list[tuple[str, EnvConfig]] = [("train", source) for source in self.train.source]
        if self.eval is not None:
            sources += [("eval", source) for source in self.eval.source]
        return sources

    @property
    def managed_env_sources(self) -> list[tuple[str, EnvConfig]]:
        """``(split, source)`` for every source whose env worker pool the run starts: those
        without ``serve.address``. A source with one is externally managed — its pool runs
        elsewhere and only the orchestrator connects to it."""
        return [(split, source) for split, source in self.env_sources if source.serve.address is None]

    @property
    def env_addresses(self) -> dict[tuple[str, str], str | None]:
        """The ``serve.address`` of each source, keyed by ``(split, resolved_name)``: the address of an externally
        managed pool, else None for a pool that the run starts."""
        return {(split, source.resolved_name): source.serve.address for split, source in self.env_sources}


class OrchestratorConfig(OrchestratorSection, ComponentConfig):
    """Config of the orchestrator process. The ``rl`` launcher fills the fields it adds to ``OrchestratorSection``:
    the run-level settings of ``rl`` and the wiring to the other components."""

    role = "orchestrator"
    command = ["orchestrator"]
    kind = "task"

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse(
            sends=self.model.client.admin_token_var, checks=self.control.admin_token_var if self.control else None
        )

    def ports(self, placement: Placement) -> list[LaunchPort]:
        ports = [LaunchPort(name="rollouts", port=self.rollout_transport.port)]
        if self.control is not None:
            ports.append(LaunchPort(name="control", port=self.control.port))
        return ports

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    run_name: str | None = None
    """Name of the run the process belongs to. It labels the sandboxes the process starts."""

    ckpt: OrchestratorCheckpointConfig | None = None
    """Checkpoint configuration."""

    resume: ResumeConfig | None = None
    """Resume the orchestrator from a checkpoint. None starts from scratch; an empty block resumes from the latest checkpoint, ``resume.step`` from that step, ``resume.dir`` from an external checkpoint step directory. Without ``ckpt`` the run loads but saves no new checkpoints."""

    rollout_transport: ZMQTransportConfig = ZMQTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    max_steps: int | None = None
    """Maximum training steps. If None, runs indefinitely."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to receive updated weights from the trainer."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """The run directory, shared with the trainer: checkpoints, rollouts, and logs are written as subdirectories. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    inference: InferenceEndpoints | None = None
    """The run's router and engines. When set, ``model.client`` keeps a default ``base_url`` only until the
    process starts: it then points at the router, ``admin_base_url`` (if unset) at every engine API server, and
    ``inference_metrics_roles`` (if unset) at their P/D roles, on the hosts in ``PRL_HOSTS``."""

    env_worker_pool_ports: dict[str, int] = {}
    """Port of each env worker pool the run starts, keyed ``envs/<split>/<source name>``. The orchestrator spreads
    a source's episodes over the pool's replicas, one per host in ``PRL_HOSTS``, least loaded first."""

    env_worker_pool_owner: str | None = None
    """The run directory that the run's env worker pools name in their health answer. A pool that names another
    run fails the start: another run's pool holds the port."""

    @model_validator(mode="after")
    def auto_setup_prime_monitor_name(self):
        """Default ``monitors.prime.name`` to the W&B run name when monitoring
        is enabled and the user hasn't named the platform run explicitly."""
        if self.monitors.prime is None or self.monitors.prime.name is not None:
            return self
        if self.monitors.wandb is not None and self.monitors.wandb.name:
            self.monitors.prime.name = self.monitors.wandb.name
        return self
