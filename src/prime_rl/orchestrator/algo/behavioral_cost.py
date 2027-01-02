"""Turn-level behavioral cost alignment and localized advantage assignment."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from prime_rl.orchestrator.trajectories import iter_trainable_branches

if TYPE_CHECKING:
    import verifiers.v1 as vf

    from prime_rl.configs.blocks.behavioral_cost import BehavioralCostConfig

TURN_COSTS_INFO_KEY = "_turn_costs"
"""Internal ``trace.info`` key transporting aligned per-branch turn costs from env workers to ``TraceHead``."""


def _validate_node_costs(raw: object, *, source: str) -> dict[int, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{source} must be a dict[int, float], got {type(raw).__name__}")
    out: dict[int, float] = {}
    for key, value in raw.items():
        try:
            node_idx = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source} keys must be integer node indices, got {key!r}") from exc
        cost = float(value)
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError(f"{source} cost for node {node_idx} must be finite and >= 0, got {value!r}")
        if cost > 0.0:
            out[node_idx] = out.get(node_idx, 0.0) + cost
    return out


def collect_turn_costs(
    trace: vf.Trace,
    config: BehavioralCostConfig,
    detector: Callable[[vf.Trace], dict[int, float]] | None = None,
) -> tuple[dict[int, list[float]], dict[str, float]]:
    """Collect per-node costs from ``trace.info[config.source_key]`` and/or ``detector``,
    aligned 1:1 with ``trainable_token_layout(trace)``.

    Non-trainable nodes are ignored; shared prefix nodes across forked branches are counted
    once on the first branch that owns them, matching ``trainable_token_layout``.
    """
    node_costs = _validate_node_costs(trace.info.get(config.source_key), source=f"trace.info[{config.source_key!r}]")
    if detector is not None:
        for node_idx, cost in _validate_node_costs(detector(trace), source="behavioral_cost.detector").items():
            node_costs[node_idx] = node_costs.get(node_idx, 0.0) + cost

    node_index_by_id = {id(node): idx for idx, node in enumerate(trace.nodes)}
    aligned: dict[int, list[float]] = {}
    raw_total = 0.0
    violating_turns = 0
    violating_tokens = 0
    for branch, mask in iter_trainable_branches(trace):
        costs: list[float] = []
        offset = 0
        for node in branch.nodes:
            count = int(np.count_nonzero(mask[offset : offset + len(node.mask)]))
            offset += len(node.mask)
            if count:
                node_idx = node_index_by_id.get(id(node))
                cost = node_costs.get(node_idx, 0.0) if node_idx is not None else 0.0
                costs.append(cost)
                if cost > 0.0:
                    raw_total += cost
                    violating_turns += 1
                    violating_tokens += count
        aligned[branch.index] = costs

    metrics = {
        "behavioral_cost/raw_total": raw_total,
        "behavioral_cost/violating_turns": float(violating_turns),
        "behavioral_cost/violating_tokens": float(violating_tokens),
    }
    return (aligned if raw_total > 0.0 else {}), metrics


def capped_turn_costs(
    turn_costs: dict[int, list[float]],
    layout: dict[int, list[int]],
    max_cost: float | None,
) -> tuple[dict[int, list[float]], float]:
    """Align per-branch turn costs to ``layout`` and proportionally scale if total exceeds ``max_cost``."""
    aligned: dict[int, list[float]] = {}
    total = 0.0
    for branch, counts in layout.items():
        raw = turn_costs.get(branch)
        if raw is None:
            costs = [0.0] * len(counts)
        else:
            if len(raw) != len(counts):
                raise ValueError(
                    f"turn_costs length mismatch on branch {branch}: got {len(raw)}, expected {len(counts)}"
                )
            costs = [max(0.0, float(c)) for c in raw]
        aligned[branch] = costs
        total += sum(costs)

    if max_cost is not None and total > max_cost and total > 0.0:
        scale = max_cost / total
        aligned = {branch: [c * scale for c in costs] for branch, costs in aligned.items()}
        total = max_cost
    return aligned, total


def localized_branch_advantages(
    base_advantage: float,
    aligned_costs: dict[int, list[float]],
    layout: dict[int, list[int]],
) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """Build per-branch token advantages: clean turns keep ``base_advantage``; charged turns
    subtract their turn cost."""
    branch_advantages: dict[int, np.ndarray] = {}
    clean_sum = 0.0
    clean_tokens = 0
    viol_sum = 0.0
    viol_tokens = 0

    for branch, counts in layout.items():
        costs = aligned_costs[branch]
        parts: list[np.ndarray] = []
        for count, cost in zip(counts, costs, strict=True):
            if count == 0:
                continue
            turn_adv = base_advantage - cost
            parts.append(np.full(count, turn_adv, dtype=np.float32))
            if cost > 0.0:
                viol_sum += turn_adv * count
                viol_tokens += count
            else:
                clean_sum += turn_adv * count
                clean_tokens += count
        branch_advantages[branch] = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    metrics: dict[str, float] = {}
    if clean_tokens:
        metrics["behavioral_cost/clean_turn_advantage"] = clean_sum / clean_tokens
    if viol_tokens:
        metrics["behavioral_cost/violation_turn_advantage"] = viol_sum / viol_tokens
    return branch_advantages, metrics
