from copy import deepcopy
from typing import Annotated, Any

import verifiers.v1 as vf
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, field_serializer, field_validator, model_validator
from verifiers.v1.utils.generic import deep_merge

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.length_penalty import LengthPenaltyConfig
from prime_rl.utils.diff import Live

_LENGTH_PENALTY_HAS_TYPE = not (
    isinstance(LengthPenaltyConfig, type)
    and issubclass(LengthPenaltyConfig, BaseModel)
    and "type" not in LengthPenaltyConfig.model_fields
)


def _base_length_penalty(algo: Any) -> tuple[dict[str, Any] | BaseModel | None, str | None]:
    """Return ``(length_penalty, effective_type)`` from a raw or validated ``algo`` block.

    When ``LengthPenaltyConfig`` is a discriminated union keyed on ``type``, matches
    ``GRPOAlgoConfig.default_length_penalty_type`` (omitted ``type`` defaults to ``"linear"``).
    When ``LengthPenaltyConfig`` is a single unified model without ``type``, returns
    ``(base_lp, None)``.
    """
    base_lp: dict[str, Any] | BaseModel | None = None
    if isinstance(algo, BaseModel):
        base_lp = getattr(algo, "length_penalty", None)
    elif isinstance(algo, dict):
        base_lp = algo.get("length_penalty")
    if isinstance(base_lp, BaseModel):
        return base_lp, (getattr(base_lp, "type", None) if _LENGTH_PENALTY_HAS_TYPE else None)
    if isinstance(base_lp, dict):
        return base_lp, ((base_lp.get("type") or "linear") if _LENGTH_PENALTY_HAS_TYPE else None)
    return None, None


def inherit_regime_length_penalties(data: Any) -> Any:
    """Fill partial regime ``length_penalty`` dicts from the block's ``algo.length_penalty``
    (directly when ``LengthPenaltyConfig`` is a single model, or when the regime omits
    ``type`` or names the same ``type`` for a discriminated union)."""
    if not isinstance(data, dict):
        return data
    regimes = data.get("regimes")
    if not isinstance(regimes, dict) or not regimes:
        return data
    base_lp, base_type = _base_length_penalty(data.get("algo"))
    if base_lp is None or (_LENGTH_PENALTY_HAS_TYPE and base_type is None):
        return data
    updated: dict[str, Any] = {}
    changed = False
    for name, regime in regimes.items():
        if isinstance(regime, dict) and isinstance(regime.get("length_penalty"), dict):
            lp = regime["length_penalty"]
            if not _LENGTH_PENALTY_HAS_TYPE:
                merged_lp = (
                    vf.merge_defaults(base_lp, lp) if isinstance(base_lp, BaseModel) else deep_merge(base_lp, lp)
                )
                regime = {**regime, "length_penalty": merged_lp}
                changed = True
            else:
                lp_type = lp.get("type")
                if lp_type is None or lp_type == base_type:
                    merged_lp = (
                        vf.merge_defaults(base_lp, lp) if isinstance(base_lp, BaseModel) else deep_merge(base_lp, lp)
                    )
                    regime = {**regime, "length_penalty": {"type": base_type, **merged_lp}}
                    changed = True
        updated[name] = regime
    if not changed:
        return data
    return {**data, "regimes": updated}


def _merge_raw_regime_defaults(
    raw_defaults: dict[str, Any],
    raw_own: Any,
    *,
    group_base_lp_type: str | None = None,
) -> dict[str, Any]:
    """Merge raw group-level ``regimes`` with a source's overrides key by key before
    ``algo.length_penalty`` inheritance runs on each source.

    An explicit empty dict (``regimes = {}``) opts the source out of group regimes.
    Otherwise, each shared regime merges field-by-field so a source can tweak a single
    knob (e.g. ``regimes.low.length_penalty.weight = 2e-6`` or ``regimes.med.weight = 0``)
    without duplicating the entire regime map.
    """
    if isinstance(raw_own, dict) and not raw_own:
        return {}
    merged: dict[str, Any] = {
        name: cfg.model_copy(deep=True) if isinstance(cfg, BaseModel) else deepcopy(cfg)
        for name, cfg in raw_defaults.items()
    }
    if not isinstance(raw_own, dict):
        return merged
    for name, override in raw_own.items():
        if name not in raw_defaults or not isinstance(override, dict):
            merged[name] = override
            continue
        base = raw_defaults[name]
        ov_sampling = override.get("sampling")
        ov_has_sampling_effort = isinstance(ov_sampling, dict) and "reasoning_effort" in ov_sampling
        if isinstance(base, BaseModel):
            b_model = base
            if override.get("disable_length_penalty") is True and "length_penalty" not in override:
                b_model = b_model.model_copy(update={"length_penalty": None})
            elif override.get("length_penalty") is not None and "disable_length_penalty" not in override:
                b_model = b_model.model_copy(update={"disable_length_penalty": False})
            if "reasoning_effort" in override and not ov_has_sampling_effort and b_model.sampling is not None:
                s_dump = b_model.sampling.model_dump(exclude_unset=True)
                if "reasoning_effort" in s_dump:
                    s_dump.pop("reasoning_effort")
                    b_model = b_model.model_copy(
                        update={"sampling": vf.SamplingConfig.model_validate(s_dump) if s_dump else None}
                    )
            elif ov_has_sampling_effort and "reasoning_effort" not in override:
                b_model = b_model.model_copy(update={"reasoning_effort": None})
            merged[name] = vf.merge_defaults(b_model, override)
        elif isinstance(base, dict):
            b = deepcopy(base)
            # Switching between length_penalty and disable_length_penalty replaces the group's flag cleanly.
            if override.get("disable_length_penalty") is True and "length_penalty" not in override:
                b.pop("length_penalty", None)
            elif override.get("length_penalty") is not None and "disable_length_penalty" not in override:
                b.pop("disable_length_penalty", None)
            # Switching between reasoning_effort shorthand and sampling.reasoning_effort replaces cleanly.
            if "reasoning_effort" in override and not ov_has_sampling_effort and isinstance(b.get("sampling"), dict):
                b["sampling"].pop("reasoning_effort", None)
            elif ov_has_sampling_effort and "reasoning_effort" not in override:
                b.pop("reasoning_effort", None)
            # Switching length_penalty.type on a source replaces the group's penalty dict cleanly.
            if (
                _LENGTH_PENALTY_HAS_TYPE
                and isinstance(b.get("length_penalty"), dict)
                and isinstance(override.get("length_penalty"), dict)
            ):
                b_lp_type = b["length_penalty"].get("type") or group_base_lp_type or "linear"
                o_lp_type = override["length_penalty"].get("type")
                if o_lp_type is not None and o_lp_type != b_lp_type:
                    b.pop("length_penalty", None)
            merged[name] = deep_merge(b, override)
        else:
            merged[name] = override
    return merged


def prepare_group_regimes(data: Any) -> Any:
    """Resolve group-level ``regimes`` and propagate them key-by-key into raw sources."""
    if not isinstance(data, dict):
        return data
    raw_regimes = data.get("regimes")
    resolved = inherit_regime_length_penalties(data)
    if not isinstance(raw_regimes, dict) or not raw_regimes or not isinstance(data.get("source"), list):
        return resolved
    try:
        TypeAdapter(dict[str, TrainRegimeConfig]).validate_python(resolved["regimes"])
    except ValidationError:
        return resolved  # report group regime errors once on train.regimes, not once per source
    group_algo = data.get("algo")
    group_algo_type = (
        getattr(group_algo, "type", None)
        if isinstance(group_algo, BaseModel)
        else (group_algo.get("type") or "grpo")
        if isinstance(group_algo, dict)
        else "grpo"
    )
    _, group_base_lp_type = _base_length_penalty(group_algo)
    resolved_regimes = resolved["regimes"]
    sources = []
    for source in data["source"]:
        if not isinstance(source, dict):
            sources.append(source)
            continue
        # Use raw group regimes when the source keeps a compatible algo.length_penalty so
        # source-level algo.length_penalty overrides flow into partial regime penalties;
        # fall back to group-resolved regimes if the source clears or switches penalty type.
        src_algo = source.get("algo")
        src_clears_or_switches_lp = False
        if (isinstance(src_algo, dict) and "length_penalty" in src_algo) or isinstance(src_algo, BaseModel):
            src_base_lp, src_lp_type = _base_length_penalty(src_algo)
            if (
                isinstance(src_algo, dict)
                and src_algo.get("type") in (None, group_algo_type)
                and isinstance(src_base_lp, dict)
                and "type" not in src_base_lp
            ):
                src_lp_type = group_base_lp_type
            src_clears_or_switches_lp = src_base_lp is None or (
                _LENGTH_PENALTY_HAS_TYPE and group_base_lp_type is not None and src_lp_type != group_base_lp_type
            )
        defaults_for_source = resolved_regimes if src_clears_or_switches_lp else raw_regimes
        sources.append(
            {
                **source,
                "regimes": _merge_raw_regime_defaults(
                    defaults_for_source, source.get("regimes"), group_base_lp_type=group_base_lp_type
                ),
            }
        )
    return {**resolved, "source": sources}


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

    @field_validator("length_penalty", mode="before")
    @classmethod
    def default_length_penalty_type(cls, value: Any) -> Any:
        if _LENGTH_PENALTY_HAS_TYPE and isinstance(value, dict):
            return {"type": "linear", **value}
        return value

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
