from __future__ import annotations

from typing import Any


def propagate_shared_fields(data: Any) -> Any:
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

    propagate("seq_len", "trainer.model.seq_len", "orchestrator.seq_len")

    # [deployment] gpus_per_node → inference: the nested inference deployment sizes its
    # engines per node from its own copy.
    propagate("deployment.gpus_per_node", "inference.deployment.gpus_per_node")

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
