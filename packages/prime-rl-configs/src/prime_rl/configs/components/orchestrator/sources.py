from typing import Annotated, Any, Literal, get_args

import verifiers.v1 as vf
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    Field,
    SerializeAsAny,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from verifiers.v1.configs.agent import agent_config_fields

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.algorithm import AlgoConfig, GRPOAlgoConfig
from prime_rl.configs.components.env_worker_pool import ServeConfig
from prime_rl.configs.components.orchestrator.curriculum import CurriculumConfig
from prime_rl.configs.components.orchestrator.sampling import TrainSamplingConfig
from prime_rl.utils.diff import Frozen, Live

GroupSelectionStrategy = Literal["abs_adv", "variance", "uniform", "inv_pass_rate"]
RolloutSelectionStrategy = Literal["abs_adv", "adv_sq", "uniform", "best", "worst"]
PositionSelectionStrategy = Literal["uniform", "early", "late", "first", "last"]


class PrefixReplayTagConfig(BaseConfig):
    """Per-tag rollout prefix replay configuration."""

    ratio: float = Field(ge=0.0, le=1.0)
    """Probability of drawing a fork for this tag on a new task draw (sum across tags <= 1.0)."""

    group: GroupSelectionStrategy = "abs_adv"
    """Group weighting strategy across mixed groups: ``abs_adv`` (group std), ``variance``,
    ``uniform``, or ``inv_pass_rate`` (favors lower-pass-rate harder tasks)."""

    rollout: RolloutSelectionStrategy = "abs_adv"
    """Rollout selection strategy within a chosen group: ``abs_adv`` (50/50 pass/fail on binary),
    ``adv_sq`` (rare pass on hard tasks, rare fail on easy tasks), ``uniform``, ``best``, or ``worst``."""

    position: PositionSelectionStrategy = "uniform"
    """Fork-point selection strategy when a rollout emits multiple matching points:
    ``uniform``, ``early`` (linearly biased earlier), ``late`` (linearly biased later), ``first``, or ``last``."""

    user_message: str | list[str] | None = None
    """Optional follow-up user message (or non-empty list sampled uniformly per forked group)
    appended when resuming an idle/end-of-rollout fork point (e.g.
    ``"Check your work again to make sure."``)."""

    @field_validator("user_message")
    @classmethod
    def _validate_user_message(cls, value: str | list[str] | None) -> str | list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("`user_message` must be a non-empty string.")
            return value
        if not value:
            raise ValueError("`user_message` list must be non-empty.")
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Every entry in `user_message` must be a non-empty string.")
        return value


def _reject_bool_prefix_replay(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("`prefix_replay` must be a float in [0.0, 1.0] or a {tag: ratio | table} mapping.")
    if isinstance(value, dict):
        for tag, entry in value.items():
            if isinstance(entry, bool):
                raise ValueError(f"Fork tag {tag!r} ratio must be a float in [0.0, 1.0], got bool.")
            if isinstance(entry, dict) and isinstance(entry.get("ratio"), bool):
                raise ValueError(f"Fork tag {tag!r} ratio must be a float in [0.0, 1.0], got bool.")
    return value


def _validate_prefix_replay(
    value: float | dict[str, float | PrefixReplayTagConfig],
) -> float | dict[str, float | PrefixReplayTagConfig]:
    if isinstance(value, (int, float)):
        ratio = float(value)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"`prefix_replay` ratio must be in [0.0, 1.0], got {ratio}.")
        return ratio
    cleaned: dict[str, float | PrefixReplayTagConfig] = {}
    total = 0.0
    for tag, entry in value.items():
        if not tag:
            raise ValueError("Fork tag names in `prefix_replay` must be non-empty strings.")
        if isinstance(entry, PrefixReplayTagConfig):
            cleaned[tag] = entry
            total += entry.ratio
        else:
            ratio = float(entry)
            if not (0.0 <= ratio <= 1.0):
                raise ValueError(f"Fork tag {tag!r} ratio must be in [0.0, 1.0], got {ratio}.")
            cleaned[tag] = ratio
            total += ratio
    if total > 1.0 + 1e-9:
        raise ValueError(f"Sum of `prefix_replay` tag ratios must be <= 1.0, got {total:.4f}.")
    return cleaned


PrefixReplayConfig = Annotated[
    float | dict[str, float | PrefixReplayTagConfig],
    BeforeValidator(_reject_bool_prefix_replay),
    AfterValidator(_validate_prefix_replay),
]
"""Rollout prefix replay setting: either a single catch-all fork probability in ``[0.0, 1.0]``
or a ``{tag: probability | PrefixReplayTagConfig}`` mapping whose ratios sum to ``<= 1.0``
(``0.0`` / ``{}`` disables)."""


def prefix_replay_tag_configs(
    spec: float | dict[str, float | PrefixReplayTagConfig],
) -> dict[str | None, PrefixReplayTagConfig]:
    """Normalize a ``prefix_replay`` setting into an active ``tag -> PrefixReplayTagConfig`` table
    (``None`` matches any emitted fork point)."""
    if isinstance(spec, dict):
        result: dict[str | None, PrefixReplayTagConfig] = {}
        for tag, entry in spec.items():
            cfg = entry if isinstance(entry, PrefixReplayTagConfig) else PrefixReplayTagConfig(ratio=float(entry))
            if cfg.ratio > 0.0:
                result[tag] = cfg
        return result
    if spec > 0.0:
        return {None: PrefixReplayTagConfig(ratio=float(spec))}
    return {}


def prefix_replay_tag_ratios(spec: float | dict[str, float | PrefixReplayTagConfig]) -> dict[str | None, float]:
    """Normalize a ``prefix_replay`` setting into an active ``tag -> probability`` table
    (``None`` matches any emitted fork point)."""
    return {tag: cfg.ratio for tag, cfg in prefix_replay_tag_configs(spec).items()}


class EnvConfig(BaseConfig):
    """One environment a run pulls from: the verifiers blocks it composes (``env`` — what
    runs, ``serve`` — how it's hosted) plus this orchestrator's own per-env knobs."""

    env: SerializeAsAny[vf.EnvConfig] = vf.SingleAgentEnvConfig()
    """The verifiers environment — which env, its seed taskset, each agent, its knobs. Narrowed to the selected env's config class by the env id, else the taskset id."""

    serve: ServeConfig = ServeConfig()
    """How this source's env worker pool is hosted. Each replica has a broker endpoint
    and workers running the source's env configuration. An unset ``address`` lets the
    launcher start the pool and discover its bound address. Setting ``address`` selects
    one externally managed pool; the launcher neither writes its config nor starts it."""

    name: str | None = None
    """Display name for this environment in logs, metrics, and buffer keys. Defaults to the taskset id. Must be unique across all envs in the same group."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Which of the taskset's tasks this source uses: ``include``/``exclude`` by ``idx``, ``ids``, ``keys`` or ``names``, then ``shuffle``, ``skip`` and ``limit``, applied in that order."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_env(cls, data):
        """Narrow ``env`` to the selected env's config class."""
        return vf.resolve_env_field(data, vf.narrowed_env_annotation(cls))

    @property
    def env_id(self) -> str:
        return self.env.env_id or ""

    @property
    def resolved_name(self) -> str:
        return self.name or self.env_id

    @model_validator(mode="after")
    def validate_env(self):
        if not self.env_id:
            raise ValueError('no env configured — set env = { taskset = { id = "<id>" } }')
        if self.resolved_name == "agg":
            raise ValueError(
                'Environment name "agg" is reserved for cross-env metric aggregation. Use a different name or id.'
            )
        return self


def inherit_defaults(defaults: dict[str, Any], source: dict) -> dict:
    """Fill in one raw source with its group's ``defaults`` (field name to validated
    group value). A config block such as ``sampling`` is filled in key by key with
    ``vf.merge_defaults``; a plain value such as ``group_size`` is used only when the
    source leaves it unset. The source's own values always win, and a block that the
    source passes as an already-built config is kept as is."""
    merged = dict(source)
    for name, value in defaults.items():
        own = source.get(name)
        if isinstance(value, BaseModel):
            if own is None or isinstance(own, dict):
                merged[name] = vf.merge_defaults(value, own)
        elif name not in source:
            merged[name] = dict(value) if isinstance(value, dict) else value
    return merged


def raw_field(data: dict, name: str, field: FieldInfo) -> tuple[bool, Any]:
    """Whether raw ``data`` sets field ``name``, under its name or an alias (``-r``
    arrives as ``r``), and the value it sets."""
    alias = field.validation_alias
    keys = [name, *(alias.choices if isinstance(alias, AliasChoices) else [alias] if alias else [])]
    for key in keys:
        if isinstance(key, str) and key in data:
            return True, data[key]
    return False, None


_AUTO_CHECKPOINT_TAGS = ("end_of_rollout", "pre_compaction", "post_compaction")


class TrainSourceConfig(EnvConfig):
    """One training source: an environment plus its sampling, group size, algorithm and curriculum."""

    sampling: TrainSamplingConfig = TrainSamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level train sampling config."""

    ratio: Annotated[float, Live()] = Field(1.0, gt=0)
    """Sampling weight for this environment in the buffer. Relative weights are normalized to probabilities across envs (e.g. [1, 1] and [0.5, 0.5] are equivalent)."""

    group_size: Annotated[int, Live()] = Field(1, ge=1)
    """Rollouts generated per example for GRPO group-relative advantages. Overrides the
    train group's ``group_size`` for this env, so envs can use different sizes. A live
    change applies to groups drawn after it; open groups keep the size they started with."""

    algo: AlgoConfig = GRPOAlgoConfig()
    """Training algorithm for this env: sampling plus the per-token training signal
    (credit assignment and loss routing, fused — its ``type`` names the algorithm).
    Setting only some params keeps the group's algorithm; a different ``type`` is
    this env's own algorithm. Frozen except its live fields (the GRPO ``length_penalty``)."""

    curriculum: CurriculumConfig = CurriculumConfig()
    """Task sampler, admission gates and pass-rate window for this env. Setting only some
    fields keeps the group's curriculum for the rest."""

    prefix_replay: Annotated[PrefixReplayConfig, Live()] = 0.0
    """Per-env rollout prefix replay setting (float ratio or ``{tag: ratio}`` mapping).
    Inherits ``orchestrator.train.prefix_replay`` when omitted; setting it on a source
    replaces the group default for that env."""

    @model_validator(mode="after")
    def _enable_fork_checkpoints(self):
        if isinstance(self.prefix_replay, dict):
            tags = [tag for tag in _AUTO_CHECKPOINT_TAGS if tag in self.prefix_replay]
            if tags:
                for agent in agent_config_fields(self.env).values():
                    if agent.client is not None:
                        continue
                    ckpt = agent.checkpoint
                    if ckpt is None:
                        continue
                    for tag in tags:
                        if hasattr(ckpt, tag) and tag not in ckpt.model_fields_set:
                            setattr(ckpt, tag, True)
        return self

    @model_validator(mode="after")
    def validate_policy_sampling(self):
        if self.algo.rollout_model != "policy":
            return self
        # The source owns the distribution replayed by the trainer; agents may
        # change generation limits and rendering without changing that distribution.
        agent_options = {"max_tokens", "reasoning_effort", "chat_template_kwargs", "skip_special_tokens"}
        supported = (
            agent_options
            | TrainSamplingConfig.model_fields.keys()
            | {"min_p", "logprobs", "return_token_ids", "cache_salt"}
        )
        sampling = vf.SamplingConfig(**self.sampling.model_dump(exclude_none=True))
        if getattr(sampling, "extra_args", None) == {"prl_replay": self.sampling.truncates_distribution()}:
            supported.add("extra_args")
        if unsupported := sampling.model_dump(exclude_none=True).keys() - supported:
            raise ValueError(
                f"Policy source '{self.resolved_name}' has unsupported sampling parameters: {sorted(unsupported)}"
            )
        for name, agent in agent_config_fields(self.env).items():
            # An agent with its own client does not sample from the policy.
            if agent.sampling is None or agent.client is not None:
                continue
            if unsupported := agent.sampling.model_dump(exclude_unset=True).keys() - agent_options:
                raise ValueError(
                    f"Agent '{name}' in policy source '{self.resolved_name}' sets sampling {sorted(unsupported)}. "
                    "Set distribution parameters on the source's sampling config; agent sampling only supports "
                    f"{sorted(agent_options)}."
                )
        return self


class EvalSourceConfig(EnvConfig):
    """One evaluation source: an environment plus its sampling and group size."""

    sampling: vf.SamplingConfig = vf.SamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level eval sampling config."""

    group_size: int = Field(1, ge=1)
    """Rollouts generated per example. Used for pass@k estimation (e.g. ``group_size=8`` enables pass@1 through pass@8)."""


class OnlineEvalSourceConfig(EvalSourceConfig):
    """An eval source of a training run: evaluated on a step interval."""

    interval: Annotated[int, Live()] = Field(100, ge=1)
    """Step interval at which to evaluate this env."""


class SourceGroupConfig(BaseConfig):
    """A list of sources plus defaults for them.

    Any field that both the group and its source type declare (``env``, ``sampling``,
    ``select``, ``group_size``, ...) is a default. Before validation, each source gets
    the group's value for every such field that the group sets:

    - a field the source sets itself keeps the source's value;
    - a nested block is filled in key by key (``vf.merge_defaults``);
    - a block with a different ``type``/``id`` (e.g. another ``algo``) is the source's
      alone.

    A field the group leaves unset is not passed on, so each group field must default
    to the same value as the source field it feeds."""

    env: vf.SharedEnvConfig = vf.SharedEnvConfig()
    """Env knobs that every source inherits: the fields every env and taskset has, such
    as ``retries`` and ``timeout``."""

    @model_validator(mode="before")
    @classmethod
    def inherit_group_defaults(cls, data: Any) -> Any:
        """Pass the group's set defaults down into each raw source."""
        if not isinstance(data, dict) or not isinstance(data.get("source"), list):
            return data
        (source_type,) = get_args(cls.model_fields["source"].annotation)
        defaults: dict[str, Any] = {}
        for name, field in cls.model_fields.items():
            if name == "source" or name not in source_type.model_fields:
                continue
            is_set, raw = raw_field(data, name, field)
            if not is_set:
                continue
            try:
                defaults[name] = TypeAdapter(field.rebuild_annotation()).validate_python(raw)
            except ValidationError:
                continue  # the group field reports its own errors once, not once per source
        data["source"] = [
            inherit_defaults(defaults, source) if isinstance(source, dict) else source for source in data["source"]
        ]
        return data


class TrainConfig(SourceGroupConfig):
    """Training sources and the defaults they inherit."""

    source: list[TrainSourceConfig] = Field(default_factory=list)
    """Training sources."""

    sampling: Annotated[TrainSamplingConfig, Frozen()] = TrainSamplingConfig()
    """Sampling that every training source inherits."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Task selection that every training source inherits."""

    group_size: int = Field(1, ge=1)
    """Rollouts generated per example that every training source inherits unless it
    sets its own. ``batch_size`` must be divisible by every source's group size."""

    curriculum: Annotated[CurriculumConfig, Frozen()] = CurriculumConfig()
    """Curriculum that every training source inherits, field by field."""

    algo: Annotated[AlgoConfig, Frozen()] = GRPOAlgoConfig()
    """Training algorithm that every training source inherits."""

    prefix_replay: Annotated[PrefixReplayConfig, Live()] = 0.0
    """Default rollout prefix replay setting (float ratio or ``{tag: ratio}`` mapping)
    inherited by every training source unless overridden on that source."""

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [env.resolved_name for env in self.source]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate training environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class EvalSourcesConfig(SourceGroupConfig):
    """Eval sources and the defaults they inherit."""

    source: list[EvalSourceConfig] = Field(default_factory=list)
    """Evaluation sources."""

    sampling: vf.SamplingConfig = Field(default_factory=vf.SamplingConfig)
    """Sampling that every eval source inherits; can differ from training sampling."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Task selection that every eval source inherits, e.g. ``limit = 128`` to evaluate
    128 tasks of each taskset."""

    group_size: int = Field(1, ge=1)
    """Rollouts per example that every eval source inherits."""

    @model_validator(mode="after")
    def validate_non_empty_sources(self):
        if not self.source:
            raise ValueError(
                "At least one eval source is required. Add a source block "
                "(e.g. [[source]] or [[orchestrator.eval.source]]) or drop the eval block entirely to disable eval."
            )
        return self

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [source.resolved_name for source in self.source]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate evaluation environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class ScheduledEvalConfig(EvalSourcesConfig):
    """Eval sources evaluated on a step interval next to training."""

    source: list[OnlineEvalSourceConfig] = Field(default_factory=list)
    """Evaluation sources, each with its own step interval."""

    interval: int = Field(100, ge=1)
    """Step interval that every eval source inherits."""

    skip_first_step: bool = False
    """If True, skip the startup eval that otherwise runs before any
    train rollouts."""

    retrigger_on_resume: bool = False
    """If True, re-trigger evals at the checkpoint step on resume (e.g. after a
    crash that left in-flight evals unfinished). If False, assume a clean
    exit where all evals already completed."""

    @property
    def intervals(self) -> dict[str, int]:
        """Step interval per eval env, by resolved name."""
        return {source.resolved_name: source.interval for source in self.source}


class RLOnlineEvalConfig(ScheduledEvalConfig):
    """The ``[orchestrator.eval]`` block: online evals against the orchestrator's
    inference pool, on the policy the train rollouts see."""
