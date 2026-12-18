from typing import Annotated, Any, get_args

import verifiers.v1 as vf
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    SerializeAsAny,
    TypeAdapter,
    ValidationError,
    field_serializer,
    model_validator,
)
from pydantic.fields import FieldInfo
from verifiers.v1.configs.agent import agent_config_fields
from verifiers.v1.utils.generic import deep_merge

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.algorithm import AlgoConfig, GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import LengthPenaltyConfig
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
        if self.resolved_name in {"agg", "regime"}:
            raise ValueError(
                f'Environment name "{self.resolved_name}" is reserved for orchestrator metric aggregation. '
                "Use a different name or id."
            )
        return self


def _inherit_regime_length_penalties(data: Any) -> Any:
    """Fill partial regime ``length_penalty`` dicts from the block's ``algo.length_penalty``
    when the regime omits ``type`` or names the same ``type``."""
    if not isinstance(data, dict):
        return data
    regimes = data.get("regimes")
    if not isinstance(regimes, dict) or not regimes:
        return data
    algo = data.get("algo")
    base_lp: dict[str, Any] | BaseModel | None = None
    if isinstance(algo, BaseModel):
        base_lp = getattr(algo, "length_penalty", None)
    elif isinstance(algo, dict):
        base_lp = algo.get("length_penalty")
    if base_lp is None:
        return data
    base_type = (
        getattr(base_lp, "type", None)
        if isinstance(base_lp, BaseModel)
        else (base_lp.get("type") if isinstance(base_lp, dict) else None)
    )
    updated: dict[str, Any] = {}
    changed = False
    for name, regime in regimes.items():
        if isinstance(regime, dict) and isinstance(regime.get("length_penalty"), dict):
            lp = regime["length_penalty"]
            lp_type = lp.get("type")
            if lp_type is None or (base_type is not None and lp_type == base_type):
                merged_lp = (
                    vf.merge_defaults(base_lp, lp) if isinstance(base_lp, BaseModel) else deep_merge(base_lp, lp)
                )
                regime = {**regime, "length_penalty": merged_lp}
                changed = True
        updated[name] = regime
    if not changed:
        return data
    return {**data, "regimes": updated}


def _merge_regime_defaults(defaults: dict[str, "TrainRegimeConfig"], own: dict[str, Any]) -> dict[str, Any]:
    """Merge group-level ``regimes`` with a source's overrides key by key.

    An explicit empty dict (``regimes = {}``) opts the source out of group regimes.
    Otherwise, each shared regime merges field-by-field so a source can tweak a single
    knob (e.g. ``regimes.low.length_penalty.weight = 2e-6`` or ``regimes.med.weight = 0``)
    without duplicating the entire regime map.
    """
    if not own:
        return {}
    merged: dict[str, Any] = {name: cfg.model_copy(deep=True) for name, cfg in defaults.items()}
    for name, override in own.items():
        if name in defaults and isinstance(override, dict):
            base = defaults[name]
            # Switching between length_penalty and disable_length_penalty on a source override
            # replaces the group's mutually exclusive flag cleanly.
            if override.get("disable_length_penalty") is True and "length_penalty" not in override:
                base = base.model_copy(update={"length_penalty": None})
            elif override.get("length_penalty") is not None and "disable_length_penalty" not in override:
                base = base.model_copy(update={"disable_length_penalty": False})
            merged[name] = vf.merge_defaults(base, override)
        else:
            merged[name] = override
    return merged


def inherit_defaults(defaults: dict[str, Any], source: dict) -> dict:
    """Fill in one raw source with its group's ``defaults`` (field name to validated
    group value). A config block such as ``sampling`` is filled in key by key with
    ``vf.merge_defaults``; a map of config blocks such as ``regimes`` merges per entry;
    a plain value such as ``group_size`` is used only when the source leaves it unset.
    The source's own values always win, and a block that the source passes as an
    already-built config is kept as is."""
    merged = dict(source)
    for name, value in defaults.items():
        own = source.get(name)
        if isinstance(value, BaseModel):
            if own is None or isinstance(own, dict):
                merged[name] = vf.merge_defaults(value, own)
        elif isinstance(value, dict) and any(isinstance(v, BaseModel) for v in value.values()):
            if name not in source or own is None:
                merged[name] = {k: v.model_copy(deep=True) if isinstance(v, BaseModel) else v for k, v in value.items()}
            elif isinstance(own, dict):
                merged[name] = _merge_regime_defaults(value, own)
        elif name not in source:
            merged[name] = value
    return merged


class TrainRegimeConfig(BaseConfig):
    """One per-group training regime sampled when a group opens.

    Regimes vary per-group generation options (``reasoning_effort`` or ``sampling``),
    optional GRPO ``length_penalty``, and optional ``group_size`` without duplicating
    ``[[orchestrator.train.source]]`` or spawning extra env worker pools. All rollouts
    in a group share the regime sampled at draw time.
    """

    weight: Annotated[float, Live()] = Field(1.0, ge=0, allow_inf_nan=False)
    """Relative sampling weight among a source's regimes. ``0`` disables the regime on
    this source (or pauses it live) without removing it from the map."""

    reasoning_effort: Annotated[str | None, Live()] = None
    """Shorthand for ``sampling.reasoning_effort`` on groups drawn under this regime."""

    sampling: Annotated[vf.SamplingConfig | None, Live()] = None
    """Per-group sampling overrides merged onto the source's sampling config.
    For live-policy sources, restricted to the same non-distribution options as
    agent overrides (``max_tokens`` / ``max_completion_tokens``,
    ``reasoning_effort``, ``chat_template_kwargs``, ``skip_special_tokens``)."""

    length_penalty: Annotated[LengthPenaltyConfig | None, Live()] = None
    """Optional GRPO length penalty override for groups drawn under this regime.
    Unset inherits the source's ``algo.length_penalty`` (unless
    ``disable_length_penalty = true``). A partial dict inherits unset fields from
    the source's ``algo.length_penalty`` when its ``type`` matches or is omitted."""

    disable_length_penalty: Annotated[bool, Live()] = False
    """Disable length penalty for this regime even when the source configures
    ``algo.length_penalty`` (e.g. an unpenalized max-effort anchor)."""

    group_size: Annotated[int | None, Live()] = Field(None, ge=1)
    """Optional per-regime group size override; None inherits the source's ``group_size``."""

    @field_serializer("sampling")
    def _sampling_overrides(self, sampling: vf.SamplingConfig | None) -> dict | None:
        return sampling.model_dump(exclude_unset=True) if sampling is not None else None

    def sampling_overrides(self) -> dict[str, Any]:
        """Effective per-group sampling overrides, combining top-level ``reasoning_effort``
        and explicit ``sampling`` fields."""
        overrides: dict[str, Any] = {}
        if self.reasoning_effort is not None:
            overrides["reasoning_effort"] = self.reasoning_effort
        if self.sampling is not None:
            overrides.update(self.sampling.model_dump(exclude_unset=True))
        return overrides

    @model_validator(mode="after")
    def validate_regime_fields(self):
        if self.disable_length_penalty and self.length_penalty is not None:
            raise ValueError("Regime cannot set both 'length_penalty' and 'disable_length_penalty = true'.")
        if (
            self.reasoning_effort is not None
            and self.sampling is not None
            and "reasoning_effort" in self.sampling.model_fields_set
            and self.sampling.reasoning_effort != self.reasoning_effort
        ):
            raise ValueError(
                f"Conflicting reasoning_effort ({self.reasoning_effort!r}) and "
                f"sampling.reasoning_effort ({self.sampling.reasoning_effort!r})."
            )
        return self


def raw_field(data: dict, name: str, field: FieldInfo) -> tuple[bool, Any]:
    """Whether raw ``data`` sets field ``name``, under its name or an alias (``-r``
    arrives as ``r``), and the value it sets."""
    alias = field.validation_alias
    keys = [name, *(alias.choices if isinstance(alias, AliasChoices) else [alias] if alias else [])]
    for key in keys:
        if isinstance(key, str) and key in data:
            return True, data[key]
    return False, None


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

    regimes: dict[str, TrainRegimeConfig] = Field(default_factory=dict)
    """Per-group training regimes for this source, inherited key-by-key from
    ``[orchestrator.train.regimes]``. Set ``regimes = {}`` to opt a source out of
    group regimes, or override individual entries (e.g. ``regimes.low.weight = 0``
    or ``regimes.low.length_penalty.weight = 2e-6``)."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_regime_length_penalties(cls, data: Any) -> Any:
        return _inherit_regime_length_penalties(data)

    @model_validator(mode="after")
    def validate_regimes(self):
        if any(not name for name in self.regimes):
            raise ValueError(f"Source '{self.resolved_name}' has an empty regime name.")
        if self.regimes and sum(r.weight for r in self.regimes.values()) <= 0:
            raise ValueError(
                f"Source '{self.resolved_name}' must have at least one regime with weight > 0 "
                "(or set regimes = {} to disable regimes)."
            )
        if not isinstance(self.algo, GRPOAlgoConfig):
            for name, regime in self.regimes.items():
                if regime.length_penalty is not None or regime.disable_length_penalty:
                    raise ValueError(
                        f"Regime '{name}' on source '{self.resolved_name}' configures length_penalty, "
                        f"which is only supported for GRPO sources (got algo.type='{self.algo.type}')."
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
        for name, regime in self.regimes.items():
            if unsupported := regime.sampling_overrides().keys() - agent_options:
                raise ValueError(
                    f"Regime '{name}' in policy source '{self.resolved_name}' sets sampling "
                    f"{sorted(unsupported)}. Set distribution parameters on the source's sampling config; "
                    f"regime sampling only supports {sorted(agent_options)}."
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

    regimes: Annotated[dict[str, TrainRegimeConfig], Frozen()] = Field(default_factory=dict)
    """Per-group training regimes inherited key-by-key by every training source unless a
    source overrides individual entries or opts out with ``regimes = {}``."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_group_regime_length_penalties(cls, data: Any) -> Any:
        return _inherit_regime_length_penalties(data)

    @model_validator(mode="after")
    def validate_group_regimes(self):
        if any(not name for name in self.regimes):
            raise ValueError("Training regime names must be non-empty.")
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
