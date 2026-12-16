from typing import Annotated, Any, get_args

import verifiers.v1 as vf
from pydantic import AliasChoices, BaseModel, Field, SerializeAsAny, TypeAdapter, ValidationError, model_validator
from pydantic.fields import FieldInfo
from verifiers.v1.configs.agent import agent_config_fields

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.algorithm import AlgoConfig, GRPOAlgoConfig
from prime_rl.configs.components.env_worker_pool import ServeConfig
from prime_rl.configs.components.orchestrator.curriculum import CurriculumConfig
from prime_rl.configs.components.orchestrator.sampling import TrainSamplingConfig
from prime_rl.utils.diff import Frozen, Live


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
            merged[name] = value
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


class GroupEarlyStopConfig(BaseConfig):
    """Cancel a train group's remaining rollouts once enough of the group is done and its
    pass rate falls inside the source's ``[min_pass_rate, max_pass_rate]`` window.

    Once at least ``ceil(min_done_fraction * group_size)`` rollouts of a group have
    finished, the dispatcher checks the pass rate (fraction of trainable traces with
    ``reward >= 1.0``) every ``check_every`` completions. If the group is trainable and
    its pass rate is in ``[min_pass_rate, max_pass_rate]``, the remaining rollouts in the
    group are cancelled and the completed subset trains. Otherwise the group keeps waiting
    until either it enters the window or all ``group_size`` rollouts finish.

    When ``abort_infeasible`` is enabled, a group is also cancelled immediately (even before
    ``min_done_fraction``) as soon as its remaining rollouts can no longer bring the pass
    rate into ``[min_pass_rate, max_pass_rate]``.
    """

    min_done_fraction: float = Field(gt=0.0, lt=1.0)
    """Fraction of ``group_size`` that must complete before early stopping can trigger (0 < x < 1)."""

    check_every: int = Field(1, ge=1)
    """Check early-stop eligibility every N completions starting from ``ceil(min_done_fraction * group_size)``.
    Larger values reduce optional-stopping bias by checking only at discrete checkpoints."""

    abort_infeasible: bool = True
    """Cancel remaining rollouts immediately when it is provably impossible for the group
    to reach ``[min_pass_rate, max_pass_rate]`` (zero within-group bias on trained groups)."""

    max_solved_none_retries: int = Field(0, ge=0)
    """When a group finishes solved-none (no positive reward), immediately sample another
    fresh group for the same task up to this many extra times (finite tasksets only). 0 disables."""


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

    min_pass_rate: Annotated[float, Live()] = Field(0.0, ge=0.0, le=1.0)
    """Inclusive lower bound of the trainable pass-rate window (fraction of trainable traces
    with ``reward >= 1.0``). Groups outside ``[min_pass_rate, max_pass_rate]`` are skipped for
    training and used as the target range for ``early_stop``."""

    max_pass_rate: Annotated[float, Live()] = Field(1.0, ge=0.0, le=1.0)
    """Inclusive upper bound of the trainable pass-rate window (see ``min_pass_rate``)."""

    algo: AlgoConfig = GRPOAlgoConfig()
    """Training algorithm for this env: sampling plus the per-token training signal
    (credit assignment and loss routing, fused — its ``type`` names the algorithm).
    Setting only some params keeps the group's algorithm; a different ``type`` is
    this env's own algorithm. Frozen except its live fields (the GRPO ``length_penalty``)."""

    curriculum: CurriculumConfig | None = None
    """User-authored task sampler and admission gates. None uses the default difficulty-pool
    sampler on finite RL sources (excluding ``debug``), and the standard sampler on streaming
    tasksets, ``debug``, and distillation algorithms (``opd``, ``opsd``, ``sft``)."""

    early_stop: GroupEarlyStopConfig | None = None
    """Optional partial-group early stopping: cancel remaining rollouts once at least
    ``min_done_fraction`` of the group finishes and falls inside ``[min_pass_rate, max_pass_rate]``."""

    @model_validator(mode="after")
    def validate_pass_rate_window(self):
        if self.min_pass_rate > self.max_pass_rate:
            raise ValueError(
                f"Train source '{self.resolved_name}' has min_pass_rate={self.min_pass_rate} "
                f"> max_pass_rate={self.max_pass_rate}"
            )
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

    min_pass_rate: float = Field(0.0, ge=0.0, le=1.0)
    """Inclusive lower bound of the pass-rate window that every training source inherits."""

    max_pass_rate: float = Field(1.0, ge=0.0, le=1.0)
    """Inclusive upper bound of the pass-rate window that every training source inherits."""

    algo: Annotated[AlgoConfig, Frozen()] = GRPOAlgoConfig()
    """Training algorithm that every training source inherits."""

    early_stop: GroupEarlyStopConfig | None = None
    """Optional partial-group early stopping that every training source inherits unless it sets its own."""

    @model_validator(mode="after")
    def validate_pass_rate_window(self):
        if self.min_pass_rate > self.max_pass_rate:
            raise ValueError(
                f"Train config has min_pass_rate={self.min_pass_rate} > max_pass_rate={self.max_pass_rate}"
            )
        return self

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
