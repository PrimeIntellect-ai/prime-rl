"""Turn-level behavioral cost detection and token-localized advantage assignment."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import verifiers.v1 as vf

from prime_rl.configs.blocks.behavioral_cost import BehavioralCostConfig
from prime_rl.orchestrator.trajectories import iter_trainable_branches

if TYPE_CHECKING:
    from verifiers.v1.types import Message

TURN_COSTS_INFO_KEY = "_turn_costs"
"""Transient ``trace.info`` key carrying per-branch turn costs from ``score_episode`` to ``TraceHead``."""

_LEAKED_TOOL_RE = re.compile(r"<tool_call>\s*\{|<\|tool_call\|>|<function=[a-zA-Z0-9_.:-]+>")


def is_empty_turn(message: Message) -> bool:
    """Whether an assistant message emitted neither structured tool calls nor non-whitespace content."""
    if not isinstance(message, vf.AssistantMessage):
        return False
    return not message.tool_calls and not (message.content or "").strip()


def has_malformed_tool_call(message: Message) -> bool:
    """Structural check for malformed function tool calls or leaked unparsed tool-call markup."""
    if not isinstance(message, vf.AssistantMessage):
        return False
    if message.tool_calls:
        for call in message.tool_calls:
            if not call.name or not call.name.strip():
                return True
            if call.type == "function":
                try:
                    parsed = json.loads(call.arguments)
                except (TypeError, ValueError):
                    return True
                if not isinstance(parsed, dict):
                    return True
        return False
    content = message.content or ""
    return bool(_LEAKED_TOOL_RE.search(content))


def _normalize_arguments(raw: str) -> str:
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return raw.strip()
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"))


def tool_call_signature(message: Message) -> tuple[tuple[str, str, str], ...] | None:
    """Canonical signature of an assistant turn's tool calls, or None when it made none."""
    if not isinstance(message, vf.AssistantMessage) or not message.tool_calls:
        return None
    return tuple((call.type, call.name.strip(), _normalize_arguments(call.arguments)) for call in message.tool_calls)


def _intercepted_nodes(trace: vf.Trace, handlers: list[str] | None) -> set[int]:
    allowed = set(handlers) if handlers is not None else None
    nodes: set[int] = set()
    for record in (*trace.request_rewrites, *trace.response_rewrites):
        if record.node is None:
            continue
        if allowed is None or record.handler in allowed:
            nodes.add(record.node)
    return nodes


def _custom_node_costs(trace: vf.Trace, detector_fn: Callable[[vf.Trace], dict[int, float]]) -> dict[int, float]:
    raw = detector_fn(trace)
    if not isinstance(raw, dict):
        raise ValueError(
            f"behavioral_cost detector must return dict[int, float] mapping node index to cost, got {type(raw).__name__}"
        )
    num_nodes = len(trace.nodes)
    costs: dict[int, float] = {}
    for node_idx, cost in raw.items():
        if not isinstance(node_idx, int) or node_idx < 0 or node_idx >= num_nodes:
            raise ValueError(
                f"behavioral_cost detector returned out-of-range node index {node_idx!r} (nodes={num_nodes})"
            )
        value = float(cost)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"behavioral_cost detector returned invalid cost {cost!r} for node {node_idx}")
        if value > 0.0:
            costs[node_idx] = value
    return costs


def compute_turn_costs(
    trace: vf.Trace,
    config: BehavioralCostConfig,
    detector_fn: Callable[[vf.Trace], dict[int, float]] | None = None,
) -> tuple[dict[int, list[float]], dict[str, float]]:
    """Evaluate turn-level behavioral costs aligned 1-to-1 with ``trainable_token_layout(trace)``.

    Returns ``(turn_costs_by_branch, metrics)``. When every trainable turn is clean,
    ``turn_costs_by_branch`` is ``{}`` so clean traces carry zero extra head payload.
    """
    node_to_index = {id(node): idx for idx, node in enumerate(trace.nodes)}
    intercepted = _intercepted_nodes(trace, config.intercept_handlers) if config.intercept_cost > 0.0 else set()
    custom = _custom_node_costs(trace, detector_fn) if detector_fn is not None else {}

    turn_costs: dict[int, list[float]] = {}
    total_turns = 0
    total_tokens = 0
    violation_turns = 0
    violation_tokens = 0
    raw_total = 0.0
    any_nonzero = False

    empty_turns = 0
    malformed_turns = 0
    repeated_turns = 0
    intercept_turns = 0
    long_turns = 0
    detector_turns = 0

    for branch, mask in iter_trainable_branches(trace):
        branch_costs: list[float] = []
        offset = 0
        prev_sig: tuple[tuple[str, str, str], ...] | None = None
        for node in branch.nodes:
            span = len(node.mask)
            count = int(np.count_nonzero(mask[offset : offset + span]))
            offset += span
            sig = tool_call_signature(node.message) if node.sampled else None
            if count:
                node_idx = node_to_index.get(id(node))
                cost = 0.0
                if config.empty_turn_cost > 0.0 and is_empty_turn(node.message):
                    cost += config.empty_turn_cost
                    empty_turns += 1
                if config.malformed_tool_call_cost > 0.0 and has_malformed_tool_call(node.message):
                    cost += config.malformed_tool_call_cost
                    malformed_turns += 1
                if config.repeated_tool_call_cost > 0.0 and sig is not None and sig == prev_sig:
                    cost += config.repeated_tool_call_cost
                    repeated_turns += 1
                if config.intercept_cost > 0.0 and node_idx in intercepted:
                    cost += config.intercept_cost
                    intercept_turns += 1
                if (
                    config.long_turn_cost > 0.0
                    and config.long_turn_tokens is not None
                    and count >= config.long_turn_tokens
                ):
                    cost += config.long_turn_cost
                    long_turns += 1
                if node_idx is not None and node_idx in custom:
                    cost += custom[node_idx]
                    detector_turns += 1

                branch_costs.append(cost)
                total_turns += 1
                total_tokens += count
                if cost > 0.0:
                    any_nonzero = True
                    violation_turns += 1
                    violation_tokens += count
                    raw_total += cost
            if node.sampled:
                prev_sig = sig
        turn_costs[branch.index] = branch_costs

    metrics: dict[str, float] = {
        "behavioral_cost/violation_turns": float(violation_turns),
        "behavioral_cost/violation_turn_frac": violation_turns / total_turns if total_turns else 0.0,
        "behavioral_cost/violation_token_frac": violation_tokens / total_tokens if total_tokens else 0.0,
        "behavioral_cost/raw_total": raw_total,
    }
    if config.empty_turn_cost > 0.0:
        metrics["behavioral_cost/empty_turns"] = float(empty_turns)
    if config.malformed_tool_call_cost > 0.0:
        metrics["behavioral_cost/malformed_tool_calls"] = float(malformed_turns)
    if config.repeated_tool_call_cost > 0.0:
        metrics["behavioral_cost/repeated_tool_calls"] = float(repeated_turns)
    if config.intercept_cost > 0.0:
        metrics["behavioral_cost/intercepts"] = float(intercept_turns)
    if config.long_turn_cost > 0.0:
        metrics["behavioral_cost/long_turns"] = float(long_turns)
    if detector_fn is not None:
        metrics["behavioral_cost/detector_turns"] = float(detector_turns)

    return (turn_costs if any_nonzero else {}), metrics


def capped_turn_costs(
    turn_costs: dict[int, list[float]],
    token_layout: dict[int, list[int]],
    max_cost: float | None,
) -> tuple[dict[int, list[float]], float]:
    """Align per-branch turn costs with ``token_layout`` and proportionally cap total trace cost."""
    aligned: dict[int, list[float]] = {}
    total = 0.0
    for branch, counts in token_layout.items():
        raw = turn_costs.get(branch)
        if raw is None:
            aligned[branch] = [0.0] * len(counts)
            continue
        if len(raw) != len(counts):
            raise ValueError(
                f"turn_costs for branch {branch} must align with token_layout: got {len(raw)}, expected {len(counts)}"
            )
        costs = [float(c) for c in raw]
        aligned[branch] = costs
        total += sum(costs)
    if total <= 0.0:
        return aligned, 0.0
    if max_cost is not None and total > max_cost:
        scale = max_cost / total
        aligned = {branch: [c * scale for c in costs] for branch, costs in aligned.items()}
        total = max_cost
    return aligned, total


def localized_branch_advantages(
    base_advantage: float,
    turn_costs: dict[int, list[float]],
    token_layout: dict[int, list[int]],
    *,
    mass_matched: bool,
    max_mass_scale: float,
) -> tuple[dict[int, np.ndarray], float, dict[str, float]]:
    """Build per-branch float32 token advantages where only violating turns pay behavioral cost."""
    total_tokens = sum(sum(counts) for counts in token_layout.values())
    total_cost = sum(sum(costs) for costs in turn_costs.values())

    scale = 1.0
    if mass_matched and total_cost > 0.0 and total_tokens > 0:
        raw_violation_mass = sum(
            cost * count
            for branch, counts in token_layout.items()
            for cost, count in zip(turn_costs[branch], counts, strict=True)
            if cost > 0.0
        )
        if raw_violation_mass > 0.0:
            scale = min(max_mass_scale, (total_cost * total_tokens) / raw_violation_mass)

    branch_advs: dict[int, np.ndarray] = {}
    clean_tokens = 0
    clean_sum = 0.0
    viol_tokens = 0
    viol_sum = 0.0

    for branch, counts in token_layout.items():
        parts: list[np.ndarray] = []
        for cost, count in zip(turn_costs[branch], counts, strict=True):
            adv = base_advantage - cost * scale if cost > 0.0 else base_advantage
            parts.append(np.full(count, adv, dtype=np.float32))
            if cost > 0.0:
                viol_tokens += count
                viol_sum += adv * count
            else:
                clean_tokens += count
                clean_sum += adv * count
        branch_advs[branch] = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    metrics: dict[str, float] = {"behavioral_cost/mass_scale": float(scale)}
    if clean_tokens:
        metrics["behavioral_cost/clean_turn_advantage"] = clean_sum / clean_tokens
    if viol_tokens:
        metrics["behavioral_cost/violation_turn_advantage"] = viol_sum / viol_tokens
    return branch_advs, scale, metrics
