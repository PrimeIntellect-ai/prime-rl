from __future__ import annotations

import inspect
import types
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from prime_rl.configs.monitors import FileMonitorConfig

NO_DEFAULT = object()


def only_model(annotation: Any) -> type[BaseModel] | None:
    """The one model class an annotation such as ``FileMonitorConfig | None`` holds, or None."""
    if get_origin(annotation) is Annotated:
        return only_model(get_args(annotation)[0])
    if get_origin(annotation) in (Union, types.UnionType):
        models = [model for arg in get_args(annotation) if (model := only_model(arg)) is not None]
        return models[0] if len(models) == 1 else None
    return annotation if inspect.isclass(annotation) and issubclass(annotation, BaseModel) else None


def field_default(model: type[BaseModel], path: str) -> Any:
    """The JSON form of the class default of the field at dotted ``path``, or ``NO_DEFAULT``."""
    *parents, leaf = path.split(".")
    for name in parents:
        model = only_model(model.model_fields[name].annotation)
        if model is None:
            return NO_DEFAULT
    field = model.model_fields[leaf]
    if field.is_required():
        return NO_DEFAULT
    return to_jsonable_python(field.get_default(call_default_factory=True))


def propagate_shared_fields(data: Any, shared: type[BaseModel]) -> Any:
    """Propagate ``RLConfig``'s shared top-level fields into the matching sub-config
    dicts before sub-configs are constructed, so each sub-config's ``mode="after"``
    validators see the resolved values at construction time.

    Behaviour:
      - **Fill-if-absent**: an explicit sub-config value is never overwritten.
        The shared block acts as a default, not a stomper.
      - **Consistency mutex**: setting the same field at both the shared and
        sub-config level only raises when the values *disagree*. Matching
        values are accepted as a harmless no-op so that the materialized
        config (``model_dump`` writes both copies) round-trips through re-load.
        The original footgun the mutex was designed to catch — a sub-config
        value silently winning over a later CLI shared override — is still
        caught because that scenario produces *different* values.
      - **Defaults never conflict**: a shared value equal to its default in
        ``shared`` (the config class holding the shared fields) does not raise.
        A resolved config dumps every shared leaf, defaults included, so
        without this a re-loaded ``rl.json`` would see ``[ckpt] rollouts =
        false`` as conflicting with ``[orchestrator.ckpt] rollouts = true``.
    """
    if not isinstance(data, dict):
        return data

    def get(path: str) -> Any | None:
        node: Any = data
        for p in path.split("."):
            if not isinstance(node, dict) or p not in node:
                return None
            node = node[p]
        return node

    def fill(path: str, value: Any) -> None:
        parts = path.split(".")
        if parts[0] not in data or not isinstance(data[parts[0]], dict):
            return
        node = data
        for p in parts[:-1]:
            if not isinstance(node, dict):
                return
            node = node.setdefault(p, {})
        if isinstance(node, dict) and parts[-1] not in node:
            node[parts[-1]] = value

    conflicts: list[tuple[str, str]] = []

    def propagate(shared_path: str, *targets: str) -> None:
        """Verbatim shared → targets. Records *disagreeing* overlap into
        ``conflicts`` and fills each target if the shared value is set. Matching
        values are silently accepted so the materialized config round-trips
        through re-load.
        """
        value = get(shared_path)
        if value is None:
            return
        if value != field_default(shared, shared_path):
            for target in targets:
                sub_value = get(target)
                if sub_value is not None and sub_value != value:
                    conflicts.append((shared_path, target))
        for target in targets:
            fill(target, value)

    # [model] → trainer / orchestrator / inference.
    propagate(
        "model.name",
        "trainer.model.name",
        "inference.vllm.model",
        "orchestrator.model.name",
    )
    propagate("model.vlm", "trainer.model.vlm")
    propagate("model.init", "trainer.model.init")

    # [log]
    propagate("log.level", "trainer.log.level", "orchestrator.log.level", "inference.log.level")
    propagate(
        "log.json_logging",
        "trainer.log.json_logging",
        "orchestrator.log.json_logging",
        "inference.log.json_logging",
    )

    # [ckpt] leaves. (Bare empty ``[ckpt]`` block enablement is at the end.)
    for leaf in ("output_dir", "interval", "keep_last", "keep_interval"):
        propagate(f"ckpt.{leaf}", f"trainer.ckpt.{leaf}", f"orchestrator.ckpt.{leaf}")
    propagate("ckpt.rollouts", "orchestrator.ckpt.rollouts")
    propagate("ckpt.rollouts_save_timeout", "orchestrator.ckpt.rollouts_save_timeout")
    propagate("ckpt.async_save", "trainer.ckpt.async_save")
    propagate("ckpt.remote", "trainer.ckpt.remote")

    # [monitors.wandb] leaves. (Bare empty ``[monitors.wandb]`` block enablement is at the end.)
    # ``monitors.wandb.name`` flows verbatim to both sub-configs: the rl entrypoint
    # always runs W&B in shared mode, so both log to one run.
    for leaf in ("project", "entity", "name", "group", "tags", "offline"):
        propagate(
            f"monitors.wandb.{leaf}",
            f"trainer.monitors.wandb.{leaf}",
            f"orchestrator.monitors.wandb.{leaf}",
        )

    # [monitors.file] leaves. (Bare empty ``[monitors.file]`` block enablement is at the end.)
    for leaf in FileMonitorConfig.model_fields:
        propagate(f"monitors.file.{leaf}", f"trainer.monitors.file.{leaf}", f"orchestrator.monitors.file.{leaf}")

    # [monitors.prime] leaf.
    propagate("monitors.prime.name", "trainer.monitors.prime.name", "orchestrator.monitors.prime.name")

    # [tokenizer]. ``name`` also flows to ``inference.vllm`` (vLLM's ``--tokenizer``, which also picks its "auto"
    # parsers) and ``chat_template`` too (vLLM's ``--chat-template``); ``trust_remote_code`` can legitimately differ
    # between sub-configs (auto-derived from model names, which may differ for FP8-quantized inference variants).
    propagate("tokenizer.name", "trainer.tokenizer.name", "orchestrator.tokenizer.name", "inference.vllm.tokenizer")
    propagate(
        "tokenizer.trust_remote_code",
        "trainer.tokenizer.trust_remote_code",
        "orchestrator.tokenizer.trust_remote_code",
    )
    propagate(
        "tokenizer.chat_template",
        "trainer.tokenizer.chat_template",
        "orchestrator.tokenizer.chat_template",
        "inference.vllm.chat_template",
    )

    propagate("resume", "trainer.resume", "orchestrator.resume")

    # [rollout_transport] → both sub-configs (host is launcher-injected for zmq multi-node).
    propagate("rollout_transport", "trainer.rollout_transport", "orchestrator.rollout_transport")

    # Top-level scalars.
    propagate("max_steps", "trainer.max_steps", "orchestrator.max_steps")
    propagate("seq_len", "trainer.model.seq_len", "orchestrator.seq_len")

    # [deployment] gpus_per_node → inference: the nested inference deployment sizes its
    # engines per node from its own copy.
    propagate("deployment.gpus_per_node", "inference.deployment.gpus_per_node")

    # [slurm] → inference: a multi-node RL run drives its inference deployment under
    # the same SLURM allocation, so the nested inference inherits [slurm]. This is
    # what lets the nested InferenceConfig's multi-node / disaggregated SLURM check
    # pass (the per-rank inference.toml drops slurm, so each rank still runs locally).
    propagate("slurm", "inference.slurm")

    # Cascade trainer.tokenizer.chat_template → inference.vllm.chat_template
    # (vLLM ``--chat-template``). Read trainer's value *after* the shared
    # propagation above so we cover both:
    #   - shared ``[tokenizer] chat_template`` (already filled all three above,
    #     this re-fill is a no-op via fill-if-absent), and
    #   - ``[trainer.tokenizer] chat_template`` set directly without shared
    #     (only path that reaches inference; ``RLConfig.validate_shared_configs``
    #     would otherwise complain about the missing inference value).
    trainer_chat_template = get("trainer.tokenizer.chat_template")
    if trainer_chat_template is not None:
        fill("inference.vllm.chat_template", trainer_chat_template)

    # Bare ``[ckpt]`` / ``[monitors.wandb]`` block: presence-only signal that
    # enables the section with defaults on both sub-configs. Necessary because
    # ``trainer.ckpt`` / ``orchestrator.ckpt`` are Optional[None] by default —
    # without this an empty shared block would be a no-op. Leaf-level conflicts
    # (e.g. shared ``ckpt.interval`` vs ``trainer.ckpt.interval``) are already
    # caught above; the bare block is exempt because ``[ckpt]`` +
    # ``[trainer.ckpt] skip_optimizer = true`` is a legitimate "enable + customise
    # per side" pattern. CLI ``--no-ckpt`` / ``--no-monitors.wandb`` land as the
    # *string* ``"None"`` until ``BaseConfig``'s parent-class validator converts
    # it, which happens after this one — the disable must propagate too, since
    # the monitor sub-configs default to enabled.
    presence_targets = {
        "ckpt": ("trainer", "orchestrator"),
        "monitors.wandb": ("trainer", "orchestrator"),
        "monitors.file": ("trainer", "orchestrator"),
        "monitors.prime": ("trainer", "orchestrator"),
    }
    for key, targets in presence_targets.items():
        value = get(key)
        if isinstance(value, dict):
            for target in targets:
                fill(f"{target}.{key}", {})
        elif value == "None":
            for target in targets:
                fill(f"{target}.{key}", "None")

    if conflicts:
        lines = [
            "Shared config conflicts with matching sub-config field(s). Pick one place "
            "to set each value — duplicating it is ambiguous and the sub-config "
            "would silently shadow any later shared-level override (e.g. on the CLI):",
        ]
        for shared, sub in conflicts:
            lines.append(f"  - [{shared!r}] is set, but [{sub!r}] is also set")
        raise ValueError("\n".join(lines))

    return data
