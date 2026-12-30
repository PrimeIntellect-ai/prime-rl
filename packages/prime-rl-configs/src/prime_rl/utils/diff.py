"""Compare two configs for a live update: what changed, and which changes are frozen.

A field is frozen unless it is ``Annotated`` with ``Live()``. A live field changes freely
with everything below it, including swapping its value for None or for another config
class. An unmarked sub-config is compared field by field, and so are an unmarked list of
sub-configs of the same length (by position) and an unmarked dict of sub-configs with the
same keys (by key): live fields below them stay live. Any other change to an unmarked field
is frozen. A sub-config annotated with ``Frozen()`` is frozen with everything below it,
live fields included."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python


@dataclass(frozen=True)
class Live:
    """``Annotated`` marker for a field that may change while a run is going."""

    live: bool = True


@dataclass(frozen=True)
class Frozen:
    """``Annotated`` marker for a sub-config whose fields stay frozen, live ones included:
    e.g. a default that only seeds other fields when the config loads."""

    live: bool = False


def _live(info: FieldInfo, live: bool | None) -> bool | None:
    """Whether a field below a field whose state is ``live`` is live: True, False, or
    None while no marker has decided it."""
    if live is not None:
        return live
    for metadata in info.metadata:
        marked = getattr(metadata, "live", None)
        if marked is not None:
            return marked
    return None


class ConfigChange(BaseModel):
    path: str
    """Dotted path with list indices: ``train.source[0].sampling.temperature``."""
    old: Any
    new: Any


@dataclass
class ConfigDiff:
    changes: list[ConfigChange] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)
    """Paths of frozen fields the new config changes."""


def diff_config(old: BaseModel, new: BaseModel) -> ConfigDiff:
    diff = ConfigDiff()
    _diff_value(old, new, "", diff)
    return diff


def _diff_value(old: Any, new: Any, path: str, diff: ConfigDiff, live: bool | None = None) -> None:
    """``live``: True at or below a LIVE field, False at or below a FROZEN one."""
    if old == new:
        return
    if isinstance(old, BaseModel) and type(old) is type(new):
        for name, info in type(old).model_fields.items():
            field_path = f"{path}.{name}" if path else name
            _diff_value(getattr(old, name), getattr(new, name), field_path, diff, _live(info, live))
        return
    if (
        isinstance(old, list)
        and isinstance(new, list)
        and len(old) == len(new)
        and any(isinstance(item, BaseModel) for item in old + new)
    ):
        # Lists of configs (e.g. sources) compare by position; their identifying fields are frozen.
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            _diff_value(old_item, new_item, f"{path}[{index}]", diff, live)
        return
    if (
        isinstance(old, dict)
        and isinstance(new, dict)
        and old.keys() == new.keys()
        and any(isinstance(item, BaseModel) for item in (*old.values(), *new.values()))
    ):
        # Maps of configs (e.g. regimes) compare by key; adding or removing keys is frozen.
        for key in old:
            _diff_value(old[key], new[key], f"{path}.{key}" if path else str(key), diff, live)
        return
    if live:
        diff.changes.append(ConfigChange(path=path, old=to_jsonable_python(old), new=to_jsonable_python(new)))
    else:
        diff.frozen.append(path)


def frozen_raw_changes(
    model: BaseModel, dumped: dict, raw: dict, path: str = "", live: bool | None = None
) -> list[str]:
    """Paths of frozen fields that ``raw`` (a submitted config dict) changes from ``dumped``
    (``model`` dumped to JSON). Unlike ``diff_config``, this needs no validated new config,
    so it still reports frozen changes that also make the new config invalid."""
    changes = []
    for name, info in type(model).model_fields.items():
        field_live = _live(info, live)
        if name not in raw or raw[name] == dumped[name] or field_live:
            continue
        field_path = f"{path}.{name}" if path else name
        value, raw_value = getattr(model, name), raw[name]
        if isinstance(value, BaseModel) and isinstance(raw_value, dict):
            changes += frozen_raw_changes(value, dumped[name], raw_value, field_path, field_live)
        elif isinstance(value, list) and isinstance(raw_value, list) and len(value) == len(raw_value):
            for index, item in enumerate(value):
                item_path = f"{field_path}[{index}]"
                if isinstance(item, BaseModel) and isinstance(raw_value[index], dict):
                    changes += frozen_raw_changes(item, dumped[name][index], raw_value[index], item_path, field_live)
                elif raw_value[index] != dumped[name][index]:
                    changes.append(item_path)
        elif (
            isinstance(value, dict)
            and isinstance(raw_value, dict)
            and value.keys() == raw_value.keys()
            and any(isinstance(item, BaseModel) for item in value.values())
        ):
            for key, item in value.items():
                item_path = f"{field_path}.{key}"
                if isinstance(item, BaseModel) and isinstance(raw_value[key], dict):
                    changes += frozen_raw_changes(item, dumped[name][key], raw_value[key], item_path, field_live)
                elif raw_value[key] != dumped[name][key]:
                    changes.append(item_path)
        else:
            changes.append(field_path)
    return changes


def merge_resumed_config(base: Any, applied: Any, launch: Any) -> Any:
    """Merge dumped configs on resume: ``base`` is what the checkpointed run was launched
    with, ``applied`` what was live at the checkpoint, ``launch`` what this run is launched
    with. A value the launch config left as it was in ``base`` resumes from ``applied``; any
    value the launch config changed wins. Sources match by name, so a source that the
    launch config adds is used as launched."""
    if launch == base:
        return applied
    if isinstance(launch, dict) and isinstance(base, dict) and isinstance(applied, dict):
        return {
            key: merge_resumed_config(base.get(key, _MISSING), applied.get(key, value), value)
            for key, value in launch.items()
        }
    if isinstance(launch, list) and isinstance(base, list) and isinstance(applied, list) and len(base) == len(applied):
        keys = [_source_key(item) for item in base]
        if None not in keys:
            # Sources merge by identity, not position, so a source added, removed or moved on
            # resume never takes the live values of another source.
            resumed = dict(zip(keys, zip(base, applied)))
            return [
                merge_resumed_config(*resumed[key], item) if (key := _source_key(item)) in resumed else item
                for item in launch
            ]
        if len(launch) == len(base):
            return [merge_resumed_config(*values) for values in zip(base, applied, launch)]
    return launch


def _source_key(item: Any) -> str | None:
    """The identity of a dumped source config: its `resolved_name` (its name, else its env
    id), the key `TrainSource` restores curricula by. None for anything that is not a source."""
    if not isinstance(item, dict) or "name" not in item or not isinstance(item.get("env"), dict):
        return None
    if item["name"]:
        return item["name"]
    env = item["env"]
    taskset = env.get("taskset")
    taskset_id = taskset.get("id") if isinstance(taskset, dict) else None
    # As `vf.EnvConfig.env_id`.
    if taskset_id and env.get("id"):
        return f"{env['id']}+{taskset_id}"
    return taskset_id or env.get("id")


_MISSING = object()
