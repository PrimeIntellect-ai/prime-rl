"""Unified linear cost and critical-path time accounting over a trace's causal execution DAG.

``extract_execution_graph(trace)`` runs in the env worker (``prime_rl.env.heads``) to distill a
full ``vf.Trace`` into a compact ``ExecutionGraph(calls, edges)`` (~1-2 KB) on ``TraceHead``.
``evaluate_budget(graph, config)`` runs on the orchestrator (``GRPOAlgorithm.score_group``) so
every rate-card parameter and penalty weight is ``Live()``-tunable without restarting env workers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf
from pydantic import BaseModel, Field
from verifiers.v1.types import AssistantMessage, ToolMessage

from prime_rl.configs.blocks.length_penalty import (
    DynamicLengthPenaltyConfig,
    LengthPenaltyConfig,
    ModelPricingConfig,
)
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.credit import BUDGET_COST_KEY, BUDGET_REVISION_KEY, BUDGET_TIME_KEY
from prime_rl.transports.batch.types import UNLABELED

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead

TOOL_EVENTS_INFO_KEY = "tool_events"
"""Optional ``Trace.info`` key where a harness, environment, or tool wrapper may attach
structured per-tool cost/latency/background-job overrides."""

_IGNORED_SEMANTIC_TYPES = frozenset({"subagent_cancel", "format_violation"})
_RETURN_SEMANTIC_TYPES = frozenset({"subagent_return", "subagent_failed", "agent_message"})


class ToolEvent(BaseModel):
    """One logical tool charge or latency event emitted by a model call."""

    kind: str
    """Tool name or harness-defined logical kind (e.g. ``"web_search"``, ``"bash:pytest"``)."""
    count: float = 1.0
    """Quantity billed against ``tools.costs[kind]`` (e.g. queries or sub-calls)."""
    cost: float | None = None
    """Optional harness-supplied direct cost for this call (used when ``kind`` is not in ``tools.costs``)."""
    latency_s: float | None = None
    """Optional harness-supplied modeled latency in seconds (used when ``kind`` is not in ``tools.latencies``)."""


class CallNode(BaseModel):
    """One committed model call in the trace's causal execution skeleton."""

    node: int
    model: str | None = None
    uncached_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    is_cancelled: bool = False
    tools: list[ToolEvent] = Field(default_factory=list)


class Edge(BaseModel):
    """One directed causal dependency in the execution DAG (``dst=None`` = trailing leaf tool)."""

    src: int
    dst: int | None = None
    actual_gap_s: float = 0.0
    """Checkpoint-freeze-adjusted actual wall-clock gap on this edge."""
    tool_refs: list[tuple[int, int]] = Field(default_factory=list)
    """``(call_idx, tool_event_idx)`` pairs whose latency governs this edge."""
    explicit_tools_only: bool = False
    """If True (parent edge overlapped by an in-trace subagent wait), take
    ``max(gap, explicit_latencies)`` and never let ``default_latency_seconds`` override."""


class ExecutionGraph(BaseModel):
    """Compact causal execution DAG ``(V, E)`` carried on ``TraceHead``."""

    calls: list[CallNode] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    trace_tools: list[ToolEvent] = Field(default_factory=list)
    """Trace-level metered resource charges (e.g. sandbox GPU-seconds) billed in cost without
    perturbing any turn's causal latency."""


@dataclass(frozen=True)
class TraceBudget:
    """Evaluated additive cost and critical-path duration for one trace."""

    cost: float = 0.0
    time: float = 0.0
    model_cost: float = 0.0
    tool_cost: float = 0.0
    model_cp_time: float = 0.0
    tool_cp_time: float = 0.0


@dataclass(frozen=True)
class _RawHarnessEvent:
    event: ToolEvent
    job_id: str | None = None
    awaits_job_id: str | None = None
    job_duration_s: float | None = None


def _checkpoint_freezes(trace: vf.Trace) -> list[tuple[float, float]]:
    """Return merged ``(start, end)`` intervals during which the VM was frozen for checkpoints."""
    raw: list[tuple[float, float]] = []
    for ckpt in trace.checkpoints:
        start = ckpt.time.start
        end = ckpt.time.end
        if end > start > 0.0:
            raw.append((start, end))
        elif ckpt.held > 0.0 and start > 0.0:
            raw.append((start, start + ckpt.held))
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[float, float]] = [raw[0]]
    for start, end in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _adjusted_gap(start: float, end: float, freezes: list[tuple[float, float]]) -> float:
    """Wall-clock gap ``max(0, end - start)`` minus any overlapping VM checkpoint freeze time."""
    if end <= start or start <= 0.0 or end <= 0.0:
        return 0.0
    frozen = 0.0
    for f_start, f_end in freezes:
        if f_end <= start:
            continue
        if f_start >= end:
            break
        frozen += min(end, f_end) - max(start, f_start)
    return max(0.0, (end - start) - frozen)


def _parse_harness_tool_events(
    raw_events: Any,
    node_to_idx: dict[int, int],
    orig_call_idx_to_idx: dict[int, int],
) -> tuple[dict[str, list[_RawHarnessEvent]], dict[int, list[_RawHarnessEvent]], list[ToolEvent]]:
    """Parse optional harness-supplied ``trace.info["tool_events"]`` entries.

    Entries may target a ``tool_call_id`` (replacing the default ``ToolEvent`` for that native
    tool call), attach to a ``call_node`` / ``call_index``, or omit all call targets to record a
    trace-level metered resource charge (e.g. sandbox GPU-seconds) billed purely into cost.
    """
    by_tool_call_id: dict[str, list[_RawHarnessEvent]] = {}
    by_call_idx: dict[int, list[_RawHarnessEvent]] = {}
    trace_level: list[ToolEvent] = []
    if not isinstance(raw_events, list):
        return by_tool_call_id, by_call_idx, trace_level

    for item in raw_events:
        if isinstance(item, ToolEvent):
            trace_level.append(item)
            continue
        if not isinstance(item, dict) or not item.get("kind"):
            continue
        tc_id = item.get("tool_call_id")
        call_node = item.get("call_node")
        call_index = item.get("call_index")
        job_id = item.get("job_id")
        awaits_job_id = item.get("awaits_job_id")
        job_duration_s = item.get("job_duration_s")
        event = ToolEvent.model_validate(
            {
                k: v
                for k, v in item.items()
                if k not in {"tool_call_id", "call_node", "call_index", "job_id", "awaits_job_id", "job_duration_s"}
            }
        )
        raw = _RawHarnessEvent(
            event=event,
            job_id=str(job_id) if job_id else None,
            awaits_job_id=str(awaits_job_id) if awaits_job_id else None,
            job_duration_s=float(job_duration_s) if job_duration_s is not None else None,
        )
        if isinstance(tc_id, str) and tc_id:
            by_tool_call_id.setdefault(tc_id, []).append(raw)
        elif isinstance(call_node, int) and call_node in node_to_idx:
            by_call_idx.setdefault(node_to_idx[call_node], []).append(raw)
        elif isinstance(call_index, int) and call_index in orig_call_idx_to_idx:
            by_call_idx.setdefault(orig_call_idx_to_idx[call_index], []).append(raw)
        elif tc_id is None and call_node is None and call_index is None:
            trace_level.append(event)
    return by_tool_call_id, by_call_idx, trace_level


def _nearest_ancestor_call(
    nodes: list[vf.MessageNode],
    node_id: int,
    node_to_idx: dict[int, int],
) -> tuple[int | None, list[int]]:
    """Walk ``MessageNode.parent`` from ``node_id`` to its nearest committed ancestor call,
    returning ``(ancestor_call_idx, intervening_node_ids)``."""
    intervening: list[int] = []
    visited = {node_id}
    cursor = nodes[node_id].parent
    while cursor is not None and 0 <= cursor < len(nodes) and cursor not in visited:
        if cursor in node_to_idx:
            return node_to_idx[cursor], intervening
        visited.add(cursor)
        intervening.append(cursor)
        cursor = nodes[cursor].parent
    return None, intervening


def _is_tool_roundtrip(nodes: list[vf.MessageNode], anc_node_id: int, intervening: list[int]) -> bool:
    """True iff ``intervening`` consists strictly of ``ToolMessage``s answering ``anc_node_id``."""
    anc_msg = nodes[anc_node_id].message
    if not isinstance(anc_msg, AssistantMessage) or not anc_msg.tool_calls or not intervening:
        return False
    tool_call_ids = {tc.id for tc in anc_msg.tool_calls if tc.id}
    if not tool_call_ids:
        return False
    return all(
        isinstance(nodes[nid].message, ToolMessage) and nodes[nid].message.tool_call_id in tool_call_ids
        for nid in intervening
    )


def _build_chains(same_agent_prev: list[int | None]) -> tuple[list[list[int]], dict[int, list[int]]]:
    """Group calls into chronological chains connected by ``same_agent_prev``."""
    n = len(same_agent_prev)
    children_of: dict[int, list[int]] = {}
    for idx, prev in enumerate(same_agent_prev):
        if prev is not None:
            children_of.setdefault(prev, []).append(idx)

    visited = [False] * n
    chains: list[list[int]] = []
    chain_by_root: dict[int, list[int]] = {}
    for idx in range(n):
        if same_agent_prev[idx] is None and not visited[idx]:
            chain: list[int] = []
            stack = [idx]
            while stack:
                cur = stack.pop()
                if visited[cur]:
                    continue
                visited[cur] = True
                chain.append(cur)
                stack.extend(reversed(children_of.get(cur, [])))
            chain.sort()
            chains.append(chain)
            chain_by_root[chain[0]] = chain
    return chains, chain_by_root


def _resolve_causal_structure(
    nodes: list[vf.MessageNode],
    selected: list[tuple[int, vf.ModelCall]],
    node_to_idx: dict[int, int],
    phys_prev: list[int | None],
    intervening_nodes: list[list[int]],
) -> tuple[list[int | None], list[int | None], list[set[int]], list[set[int]], list[bool], dict[int, list[int]]]:
    """Infer agent chains, subagent spawns/returns, cross-agent edges, and cancelled contexts."""
    n = len(selected)
    same_agent_prev: list[int | None] = [None] * n
    spawn_parent: list[int | None] = [None] * n
    return_parents: list[set[int]] = [set() for _ in range(n)]
    other_cross_parents: list[set[int]] = [set() for _ in range(n)]
    compaction_attempts_by_parent: dict[int, list[int]] = {}
    cancelled_nodes: set[int] = set()
    nodes_with_semantic: set[int] = set()

    # 1. Explicit ACP semantic_parents (rlm, prime_agent, peer-to-peer multi-agent).
    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        for link in nodes[call.node].semantic_parents:
            if link.type == "subagent_cancel":
                cancelled_nodes.add(idx)
                nodes_with_semantic.add(idx)
                continue
            if link.type in _IGNORED_SEMANTIC_TYPES:
                continue
            src_idx = node_to_idx.get(link.node)
            if src_idx is None or src_idx >= idx:
                continue  # ignore missing nodes and back-edges so the DAG stays acyclic
            nodes_with_semantic.add(src_idx)
            nodes_with_semantic.add(idx)
            if link.type == "compaction_attempt":
                compaction_attempts_by_parent.setdefault(src_idx, []).append(idx)
            elif link.type in {"continuation", "compaction"}:
                if same_agent_prev[idx] is None or src_idx > same_agent_prev[idx]:
                    same_agent_prev[idx] = src_idx
            elif link.type == "subagent_call":
                if spawn_parent[idx] is None or src_idx > spawn_parent[idx]:
                    spawn_parent[idx] = src_idx
            elif link.type in _RETURN_SEMANTIC_TYPES:
                return_parents[idx].add(src_idx)
            else:
                other_cross_parents[idx].add(src_idx)

    # Chain sequential compaction_attempt retries for the same parent chronologically.
    for parent_idx, attempts in compaction_attempts_by_parent.items():
        attempts.sort()
        prev = parent_idx
        for att_idx in attempts:
            if same_agent_prev[att_idx] is None:
                same_agent_prev[att_idx] = prev
            prev = att_idx

    # 2. Physical MessageNode.parent fallback (linear loops, forked subagents, unlinked compaction).
    existing_same_agent_succ = {prev for prev in same_agent_prev if prev is not None}
    phys_children_by_anc: dict[int, list[int]] = {}
    for idx in range(n):
        if same_agent_prev[idx] is None and spawn_parent[idx] is None:
            anc = phys_prev[idx]
            if anc is not None and anc < idx:
                phys_children_by_anc.setdefault(anc, []).append(idx)

    phys_fork_parent: dict[int, int] = {}
    deferred_multi_groups: list[tuple[int, list[int]]] = []
    for anc, children in phys_children_by_anc.items():
        if anc in existing_same_agent_succ:
            for c in children:
                phys_fork_parent[c] = anc
            continue
        if len(children) == 1:
            same_agent_prev[children[0]] = anc
            continue
        anc_node_id = selected[anc][1].node
        assert anc_node_id is not None
        rt_children = [c for c in children if _is_tool_roundtrip(nodes, anc_node_id, intervening_nodes[c])]
        if rt_children:
            # Latest tool-roundtrip child continues the parent; other siblings are forked subagents.
            c_main = rt_children[-1]
            same_agent_prev[c_main] = anc
            for c in children:
                if c != c_main:
                    phys_fork_parent[c] = anc
        else:
            deferred_multi_groups.append((anc, children))

    if deferred_multi_groups:
        _, partial_chain_by_root = _build_chains(same_agent_prev)
        for anc, children in deferred_multi_groups:
            branch_spans = [
                (
                    c,
                    partial_chain_by_root.get(c, [c])[-1],
                    selected[c][1].time.start,
                    max(selected[k][1].time.end for k in partial_chain_by_root.get(c, [c])),
                )
                for c in children
            ]
            overlaps = any(
                branch_spans[i][3] > branch_spans[i + 1][2] and branch_spans[i + 1][2] > 0.0
                for i in range(len(branch_spans) - 1)
            )
            if overlaps:
                for c in children:
                    phys_fork_parent[c] = anc
            else:
                # Non-overlapping retries off the same prefix (e.g. unlinked bash compaction attempts).
                prev = anc
                for c, c_last, _, _ in branch_spans:
                    same_agent_prev[c] = prev
                    prev = c_last

    # 3. Wall-clock fallback for unlinked chains (Claude Code, Codex, bash compaction).
    # Pass 3a: merge sequential compaction continuations first (chains starting strictly after an
    # earlier chain ended and not enclosed by any chain), updating chains in place so Pass 3b sees
    # full post-compaction chains when resolving fork-join subagents.
    chains, _ = _build_chains(same_agent_prev)

    def _is_unlinked_candidate(chain: list[int]) -> bool:
        root = chain[0]
        return not (
            root == 0
            or same_agent_prev[root] is not None
            or spawn_parent[root] is not None
            or return_parents[root]
            or other_cross_parents[root]
            or any(k in nodes_with_semantic for k in chain)
        )

    def _find_best_enclosing(
        cid: int, chain: list[int], cur_chains: list[list[int]]
    ) -> tuple[int, float, int, int] | None:
        root = chain[0]
        c_start = selected[root][1].time.start
        c_end = max(selected[k][1].time.end for k in chain)
        if c_start <= 0.0 or c_end <= 0.0:
            return None
        best: tuple[int, float, int, int] | None = None
        for other_cid, other_chain in enumerate(cur_chains):
            if other_cid == cid or other_chain[0] >= root:
                continue
            latest_u: int | None = None
            earliest_v: int | None = None
            for k in other_chain:
                t_end = selected[k][1].time.end
                t_start = selected[k][1].time.start
                if 0.0 < t_end <= c_start and k < root:
                    latest_u = k
                if t_start >= c_end and k > chain[-1] and earliest_v is None:
                    earliest_v = k
            if latest_u is not None and earliest_v is not None:
                is_adj = same_agent_prev[earliest_v] == latest_u
                span = selected[earliest_v][1].time.start - selected[latest_u][1].time.end
                cand = (0 if is_adj else 1, span, latest_u, earliest_v)
                if best is None or cand < best:
                    best = cand
        return best

    def _phys_fork_join_start(fork_chain: list[int], cur_chains: list[list[int]]) -> float | None:
        """Start time of the earliest parent-chain call that a physical fork joins back to, if any."""
        u = phys_fork_parent.get(fork_chain[0])
        if u is None:
            return None
        f_end = max(selected[k][1].time.end for k in fork_chain)
        if f_end <= 0.0:
            return None
        parent_chain = next((ch for ch in cur_chains if u in ch), None)
        if parent_chain is None:
            return None
        for k in parent_chain:
            if k > fork_chain[-1] and selected[k][1].time.start >= f_end:
                return selected[k][1].time.start
        return None

    # Track tails that Pass 3a extends (mapping tail -> latest claimer end time) so Pass 3b can
    # still anchor overlapping parallel continuations that started after those tails ended without
    # serializing unrelated roots or stealing outgoing edges from physical-fork leaves.
    pass3a_claimed_tails: dict[int, float] = {}
    merged_any = True
    while merged_any:
        merged_any = False
        for cid, chain in enumerate(chains):
            root = chain[0]
            if root in phys_fork_parent or not _is_unlinked_candidate(chain):
                continue
            c_start = selected[root][1].time.start
            c_end = max(selected[k][1].time.end for k in chain)
            if c_start <= 0.0 or c_end <= 0.0:
                continue
            if _find_best_enclosing(cid, chain, chains) is not None:
                continue
            best_prev: tuple[float, int] | None = None
            for other_cid, other_chain in enumerate(chains):
                if other_cid == cid or other_chain[0] >= root:
                    continue
                if other_chain[0] in phys_fork_parent:
                    # Only attach a compaction continuation inside a joining physical fork if
                    # it finishes before the fork's parent join; otherwise keep the join intact.
                    join_start = _phys_fork_join_start(other_chain, chains)
                    if join_start is not None and c_end > join_start:
                        continue
                other_last = other_chain[-1]
                other_end = selected[other_last][1].time.end
                if 0.0 < other_end <= c_start and other_last < root:
                    if best_prev is None or other_end > best_prev[0]:
                        best_prev = (other_end, other_last)
            if best_prev is not None:
                same_agent_prev[root] = best_prev[1]
                pass3a_claimed_tails[best_prev[1]] = max(pass3a_claimed_tails.get(best_prev[1], 0.0), c_end)
                chains, _ = _build_chains(same_agent_prev)
                merged_any = True
                break

    # Pass 3b: link physical forks, wall-clock-enclosed subagents, and any unlinked parallel
    # continuations whose predecessor tail was already claimed by an overlapping chain in Pass 3a.
    chain_of_node = {k: chain for chain in chains for k in chain}
    for cid, chain in enumerate(chains):
        root = chain[0]
        if not _is_unlinked_candidate(chain):
            continue
        c_start = selected[root][1].time.start
        c_end = max(selected[k][1].time.end for k in chain)

        if root in phys_fork_parent:
            u = phys_fork_parent[root]
            spawn_parent[root] = u
            if c_end > 0.0:
                for k in chain_of_node.get(u, ()):
                    if k > chain[-1] and selected[k][1].time.start >= c_end:
                        return_parents[k].add(chain[-1])
                        break
            continue

        best_enclosing = _find_best_enclosing(cid, chain, chains)
        if best_enclosing is not None:
            _, _, u, v = best_enclosing
            spawn_parent[root] = u
            return_parents[v].add(chain[-1])
            continue

        if c_start > 0.0 and pass3a_claimed_tails:
            best_spawn: tuple[float, int] | None = None
            for k, claimer_end in pass3a_claimed_tails.items():
                if k >= root:
                    continue
                k_end = selected[k][1].time.end
                if 0.0 < k_end <= c_start < claimer_end:
                    if best_spawn is None or k_end > best_spawn[0]:
                        best_spawn = (k_end, k)
            if best_spawn is not None:
                spawn_parent[root] = best_spawn[1]

    # Rebuild finalized chains and propagate cancellation across each cancelled agent chain.
    chains, chain_by_root = _build_chains(same_agent_prev)
    is_cancelled = [False] * n
    for chain in chains:
        if any(k in cancelled_nodes for k in chain):
            for k in chain:
                is_cancelled[k] = True

    return same_agent_prev, spawn_parent, return_parents, other_cross_parents, is_cancelled, chain_by_root


def extract_execution_graph(trace: vf.Trace) -> ExecutionGraph:
    """Extract a compact causal execution skeleton ``(calls, edges)`` from a finalized ``vf.Trace``."""
    nodes = trace.nodes
    agent_start = trace.timing.agent.start

    # Select committed active-attempt calls; if retries committed the same node, keep the last.
    latest_by_node: dict[int, tuple[int, vf.ModelCall]] = {}
    for orig_idx, call in enumerate(trace.calls):
        if call.node is None or not (0 <= call.node < len(nodes)):
            continue
        if agent_start > 0.0 and call.time.start > 0.0 and call.time.start < agent_start:
            continue
        latest_by_node[call.node] = (orig_idx, call)

    if not latest_by_node:
        _, _, trace_tools = _parse_harness_tool_events(trace.info.get(TOOL_EVENTS_INFO_KEY), {}, {})
        return ExecutionGraph(trace_tools=trace_tools)

    selected = sorted(latest_by_node.values(), key=lambda pair: (pair[1].time.start, pair[0]))
    node_to_idx: dict[int, int] = {}
    orig_call_idx_to_idx: dict[int, int] = {}
    for idx, (orig_idx, call) in enumerate(selected):
        assert call.node is not None
        node_to_idx[call.node] = idx
        orig_call_idx_to_idx[orig_idx] = idx

    n = len(selected)
    freezes = _checkpoint_freezes(trace)
    harness_by_tc_id, harness_by_call_idx, trace_tools = _parse_harness_tool_events(
        trace.info.get(TOOL_EVENTS_INFO_KEY),
        node_to_idx,
        orig_call_idx_to_idx,
    )

    # 1. Physical prefix ancestors, deterministic cached/uncached token split, and tool events.
    phys_prev: list[int | None] = [None] * n
    intervening_nodes: list[list[int]] = [[] for _ in range(n)]
    uncached_in = [0] * n
    cached_in = [0] * n
    output_toks = [0] * n
    tools_per_call: list[list[ToolEvent]] = [[] for _ in range(n)]
    tc_id_to_emitter: dict[str, tuple[int, list[int]]] = {}
    job_launcher: dict[str, int] = {}
    # (call_idx, tool_idx, awaits_job_id, job_duration_s)
    await_specs: list[list[tuple[int, str, float | None]]] = [[] for _ in range(n)]

    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        anc_idx, between = _nearest_ancestor_call(nodes, call.node, node_to_idx)
        phys_prev[idx] = anc_idx
        intervening_nodes[idx] = between

        in_toks = call.usage.input_tokens if call.usage is not None else 0
        out_toks = call.usage.completion_tokens if call.usage is not None else 0
        prev_total = 0
        if anc_idx is not None and selected[anc_idx][1].usage is not None:
            prev_total = selected[anc_idx][1].usage.total_tokens
        uncached = max(0, in_toks - prev_total)
        uncached_in[idx] = uncached
        cached_in[idx] = max(0, in_toks - uncached)
        output_toks[idx] = out_toks

        msg = nodes[call.node].message
        raw_list: list[_RawHarnessEvent] = []
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                start_ti = len(raw_list)
                if tc.id in harness_by_tc_id:
                    raw_list.extend(harness_by_tc_id[tc.id])
                else:
                    kind = f"{tc.namespace}:{tc.name}" if tc.namespace else tc.name
                    raw_list.append(_RawHarnessEvent(event=ToolEvent(kind=kind)))
                if tc.id:
                    tc_id_to_emitter[tc.id] = (idx, list(range(start_ti, len(raw_list))))
        if idx in harness_by_call_idx:
            raw_list.extend(harness_by_call_idx[idx])

        events: list[ToolEvent] = []
        for ti, raw in enumerate(raw_list):
            ev = raw.event
            if raw.job_id:
                job_launcher[raw.job_id] = idx
            if raw.awaits_job_id:
                await_specs[idx].append((ti, raw.awaits_job_id, raw.job_duration_s))
            events.append(ev)
        tools_per_call[idx] = events

    # 2. Resolve causal structure (chains, subagent spawns/returns, forks, compaction, cancellations).
    same_agent_prev, spawn_parent, return_parents, other_cross_parents, is_cancelled, chain_by_root = (
        _resolve_causal_structure(nodes, selected, node_to_idx, phys_prev, intervening_nodes)
    )

    # 3. Emit ONE unified Edge list covering all causal dependencies.
    edges: list[Edge] = []
    has_outgoing = [False] * n

    # 3a. Native async tool_call_id edges (ToolMessage arriving on a later turn than emitter+1).
    async_excluded_by_src: dict[int, set[int]] = {}
    for idx in range(n):
        for nid in intervening_nodes[idx]:
            msg = nodes[nid].message
            if not isinstance(msg, ToolMessage) or not msg.tool_call_id:
                continue
            emitter = tc_id_to_emitter.get(msg.tool_call_id)
            if emitter is None:
                continue
            src_idx, tis = emitter
            if src_idx < idx and src_idx != same_agent_prev[idx]:
                async_excluded_by_src.setdefault(src_idx, set()).update(tis)
                edges.append(
                    Edge(
                        src=src_idx,
                        dst=idx,
                        actual_gap_s=_adjusted_gap(selected[src_idx][1].time.end, selected[idx][1].time.start, freezes),
                        tool_refs=[(src_idx, ti) for ti in tis],
                    )
                )
                has_outgoing[src_idx] = True

    # 3b. Subagent spawn & sequential/staged sibling-wave edges inside the same parent turn.
    spawned_by: dict[int, list[int]] = {}
    for idx, p in enumerate(spawn_parent):
        if p is not None:
            spawned_by.setdefault(p, []).append(idx)

    for p, child_roots in spawned_by.items():
        p_end = selected[p][1].time.end
        spans = [
            (
                r,
                chain_by_root.get(r, [r])[-1],
                selected[r][1].time.start,
                max(selected[k][1].time.end for k in chain_by_root.get(r, [r])),
            )
            for r in child_roots
        ]
        for r, _, c_start, _ in spans:
            earlier = [
                (er, elast, e_end) for er, elast, _, e_end in spans if er != r and elast < r and 0.0 < e_end <= c_start
            ]
            if earlier:
                inter_gap = _adjusted_gap(max(e_end for _, _, e_end in earlier), c_start, freezes)
                for _, elast, _ in earlier:
                    edges.append(Edge(src=elast, dst=r, actual_gap_s=inter_gap))
                    has_outgoing[elast] = True
            else:
                edges.append(Edge(src=p, dst=r, actual_gap_s=_adjusted_gap(p_end, c_start, freezes)))
                has_outgoing[p] = True

    # 3c. Same-agent transitions, background-job edges, and return / peer-message cross edges.
    matched_await_by_call: dict[int, set[int]] = {}
    for idx, (_, call) in enumerate(selected):
        u = same_agent_prev[idx]
        post_join_tail = 0.0
        subagent_wait_overlap = False

        if u is not None:
            u_end = selected[u][1].time.end
            v_start = call.time.start
            overlapping_returns = [
                r for r in return_parents[idx] if selected[r][1].time.end > u_end and selected[r][1].time.end <= v_start
            ]
            if overlapping_returns:
                max_r_end = max(selected[r][1].time.end for r in overlapping_returns)
                post_join_tail = _adjusted_gap(max_r_end, v_start, freezes)
                subagent_wait_overlap = True

            # Emit launcher -> idx edges for background jobs awaited on turn u.
            matched_awaits: set[int] = set()
            for ti, job_id, job_duration_s in await_specs[u]:
                launcher = job_launcher.get(job_id)
                if launcher is not None and launcher < idx:
                    matched_awaits.add(ti)
                    ev = tools_per_call[u][ti]
                    if ev.latency_s is None and job_duration_s is not None:
                        tools_per_call[u][ti] = ev.model_copy(update={"latency_s": job_duration_s})
                    edges.append(
                        Edge(
                            src=launcher,
                            dst=idx,
                            actual_gap_s=_adjusted_gap(selected[launcher][1].time.end, v_start, freezes),
                            tool_refs=[(u, ti)],
                        )
                    )
                    has_outgoing[launcher] = True
            if matched_awaits:
                matched_await_by_call[u] = matched_awaits

            excluded = async_excluded_by_src.get(u, set()) | matched_awaits
            blocking_refs = [(u, ti) for ti in range(len(tools_per_call[u])) if ti not in excluded]
            if subagent_wait_overlap:
                edges.append(
                    Edge(
                        src=u,
                        dst=idx,
                        actual_gap_s=post_join_tail,
                        tool_refs=blocking_refs,
                        explicit_tools_only=True,
                    )
                )
            elif not blocking_refs and matched_awaits:
                # Turn u only awaited background job(s); launcher -> idx edges enforce their wait.
                edges.append(Edge(src=u, dst=idx, actual_gap_s=0.0))
            else:
                edges.append(
                    Edge(
                        src=u,
                        dst=idx,
                        actual_gap_s=_adjusted_gap(u_end, v_start, freezes),
                        tool_refs=blocking_refs,
                    )
                )
            has_outgoing[u] = True

        # Return / agent_message cross edges.
        if return_parents[idx]:
            if u is not None:
                ret_gap = post_join_tail if subagent_wait_overlap else 0.0
            else:
                prior_ends = [selected[r][1].time.end for r in return_parents[idx] if selected[r][1].time.end > 0.0]
                ret_gap = _adjusted_gap(max(prior_ends), call.time.start, freezes) if prior_ends else 0.0
            for r in sorted(return_parents[idx]):
                if r < idx:
                    edges.append(Edge(src=r, dst=idx, actual_gap_s=ret_gap))
                    has_outgoing[r] = True

        for p in sorted(other_cross_parents[idx]):
            if p < idx:
                edges.append(Edge(src=p, dst=idx, actual_gap_s=0.0))
                has_outgoing[p] = True

    # 3d. Trailing hung/timeout tool edges and terminal background-job awaits on leaves (dst=None).
    agent_end = trace.timing.agent.end
    for idx, (_, call) in enumerate(selected):
        if not has_outgoing[idx] and tools_per_call[idx]:
            leaf_awaits: set[int] = set()
            for ti, job_id, job_duration_s in await_specs[idx]:
                launcher = job_launcher.get(job_id)
                if launcher is not None and launcher <= idx:
                    leaf_awaits.add(ti)
                    ev = tools_per_call[idx][ti]
                    if ev.latency_s is None and job_duration_s is not None:
                        tools_per_call[idx][ti] = ev.model_copy(update={"latency_s": job_duration_s})
                    bg_gap = (
                        _adjusted_gap(selected[launcher][1].time.end, agent_end, freezes)
                        if agent_end > selected[launcher][1].time.end > 0.0
                        else 0.0
                    )
                    edges.append(Edge(src=launcher, dst=None, actual_gap_s=bg_gap, tool_refs=[(idx, ti)]))

            excluded = async_excluded_by_src.get(idx, set()) | matched_await_by_call.get(idx, set()) | leaf_awaits
            blocking_refs = [(idx, ti) for ti in range(len(tools_per_call[idx])) if ti not in excluded]
            if blocking_refs or not leaf_awaits:
                trailing_gap = (
                    _adjusted_gap(call.time.end, agent_end, freezes) if agent_end > call.time.end > 0.0 else 0.0
                )
                edges.append(Edge(src=idx, dst=None, actual_gap_s=trailing_gap, tool_refs=blocking_refs))

    call_nodes = [
        CallNode(
            node=call.node,  # type: ignore[arg-type]
            model=call.model,
            uncached_input_tokens=uncached_in[idx],
            cached_input_tokens=cached_in[idx],
            output_tokens=output_toks[idx],
            is_cancelled=is_cancelled[idx],
            tools=tools_per_call[idx],
        )
        for idx, (_, call) in enumerate(selected)
    ]
    return ExecutionGraph(calls=call_nodes, edges=edges, trace_tools=trace_tools)


def _model_call_cost(call: CallNode, pricing: ModelPricingConfig) -> float:
    return (
        call.uncached_input_tokens * pricing.input_cost_per_million
        + call.cached_input_tokens * pricing.cached_input_cost_per_million
        + call.output_tokens * pricing.output_cost_per_million
    ) / 1_000_000.0


def _model_call_time(call: CallNode, pricing: ModelPricingConfig) -> float:
    t = pricing.overhead_seconds
    if pricing.input_tokens_per_second:
        t += call.uncached_input_tokens / pricing.input_tokens_per_second
    if pricing.cached_input_tokens_per_second:
        t += call.cached_input_tokens / pricing.cached_input_tokens_per_second
    if pricing.output_tokens_per_second:
        t += call.output_tokens / pricing.output_tokens_per_second
    return t


def _resolve_tool_cost(event: ToolEvent, config: LengthPenaltyConfig) -> float:
    if event.kind in config.tools.costs:
        return event.count * config.tools.costs[event.kind]
    if event.cost is not None:
        return event.cost
    return event.count * config.tools.default_cost


def _resolve_tool_latency(event: ToolEvent, config: LengthPenaltyConfig) -> float | None:
    if event.kind in config.tools.latencies:
        return config.tools.latencies[event.kind]
    if event.latency_s is not None:
        return event.latency_s
    return config.tools.default_latency_seconds


def _clip_gap(gap_s: float, config: LengthPenaltyConfig) -> float:
    cap = config.tools.max_actual_gap_seconds
    return min(gap_s, cap) if cap is not None else gap_s


def _edge_weight(edge: Edge, calls: list[CallNode], config: LengthPenaltyConfig) -> float:
    """Unified hybrid weight for any causal edge in ``ExecutionGraph``."""
    gap = 0.0 if config.tools.default_latency_seconds is not None else _clip_gap(edge.actual_gap_s, config)
    if not edge.tool_refs:
        return gap

    if edge.explicit_tools_only:
        best = gap
        for ci, ti in edge.tool_refs:
            ev = calls[ci].tools[ti]
            if ev.kind in config.tools.latencies:
                best = max(best, config.tools.latencies[ev.kind])
            elif ev.latency_s is not None:
                best = max(best, ev.latency_s)
        return best

    resolved: list[float] = []
    for ci, ti in edge.tool_refs:
        lat = _resolve_tool_latency(calls[ci].tools[ti], config)
        if lat is None:
            return gap
        resolved.append(lat)
    return max(resolved, default=0.0)


def evaluate_budget(graph: ExecutionGraph, config: LengthPenaltyConfig) -> TraceBudget:
    """Evaluate additive total cost and critical-path duration over ``graph``."""
    tool_cost = sum(_resolve_tool_cost(ev, config) for ev in graph.trace_tools)
    calls = graph.calls
    if not calls:
        return TraceBudget(cost=tool_cost, tool_cost=tool_cost)

    n = len(calls)

    # 1. Total additive cost across every model call, turn tool event, and trace-level resource event.
    model_cost = 0.0
    t_models = [0.0] * n
    for idx, call in enumerate(calls):
        pricing = config.model_overrides.get(call.model or "", config.model)
        model_cost += _model_call_cost(call, pricing)
        t_models[idx] = _model_call_time(call, pricing)
        for ev in call.tools:
            tool_cost += _resolve_tool_cost(ev, config)

    # 2. Index incoming causal edges and trailing leaf tool edges.
    incoming: list[list[Edge]] = [[] for _ in range(n)]
    trailing: list[Edge] = []
    for edge in graph.edges:
        if edge.dst is None:
            if 0 <= edge.src < n:
                trailing.append(edge)
        elif 0 <= edge.src < edge.dst < n:
            incoming[edge.dst].append(edge)

    # 3. Critical-path DP in topological (chronological) order.
    finish = [0.0] * n
    cp_model = [0.0] * n
    cp_tool = [0.0] * n
    for idx in range(n):
        best_start = 0.0
        best_model = 0.0
        best_tool = 0.0
        for edge in incoming[idx]:
            w = _edge_weight(edge, calls, config)
            cand = finish[edge.src] + w
            if cand > best_start:
                best_start = cand
                best_model = cp_model[edge.src]
                best_tool = cp_tool[edge.src] + w
        finish[idx] = best_start + t_models[idx]
        cp_model[idx] = best_model + t_models[idx]
        cp_tool[idx] = best_tool

    # 4. Critical-path completion (including trailing leaf tools; excluding dangling cancelled leaves).
    has_non_cancelled = any(not c.is_cancelled for c in calls)
    total_time = 0.0
    total_model_cp = 0.0
    total_tool_cp = 0.0
    for idx, call in enumerate(calls):
        if has_non_cancelled and call.is_cancelled:
            continue
        if finish[idx] >= total_time:
            total_time = finish[idx]
            total_model_cp = cp_model[idx]
            total_tool_cp = cp_tool[idx]
    for edge in trailing:
        if has_non_cancelled and (
            calls[edge.src].is_cancelled
            or (edge.tool_refs and all(calls[owner_idx].is_cancelled for owner_idx, _ in edge.tool_refs))
        ):
            continue
        w = _edge_weight(edge, calls, config)
        end_t = finish[edge.src] + w
        if end_t >= total_time:
            total_time = end_t
            total_model_cp = cp_model[edge.src]
            total_tool_cp = cp_tool[edge.src] + w

    return TraceBudget(
        cost=model_cost + tool_cost,
        time=total_time,
        model_cost=model_cost,
        tool_cost=tool_cost,
        model_cp_time=total_model_cp,
        tool_cp_time=total_tool_cp,
    )


def penalty_for_trace(
    graph: ExecutionGraph,
    config: LengthPenaltyConfig,
    *,
    stop_condition: str | None = None,
    lambda_cost: float | None = None,
    lambda_time: float | None = None,
) -> tuple[float, TraceBudget]:
    """Compute ``(penalty, budget)`` for one trace under ``config``."""
    budget = evaluate_budget(graph, config)
    if stop_condition is not None and stop_condition in config.skip_stop_conditions:
        return 0.0, budget
    eff_cost = config.lambda_cost if lambda_cost is None else lambda_cost
    eff_time = config.lambda_time if lambda_time is None else lambda_time
    penalty = eff_cost * budget.cost + eff_time * budget.time
    if config.max_penalty is not None:
        penalty = min(penalty, config.max_penalty)
    return max(0.0, penalty), budget


_INTERNAL_MAGNITUDE_FLOOR = 1e-3
_LOG_EPS = 1e-9


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(1.0 - 1e-12, max(1e-12, p))
    return math.log(clamped / (1.0 - clamped))


def _clip(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def trace_min_version(episode: EpisodeHead, trace: TraceHead) -> int | None:
    """Oldest policy version that sampled any token in ``trace`` (None if unknown/frozen)."""
    policy = (
        episode.run.work.policy
        if isinstance(episode.run, vf.TrainRunInfo) and isinstance(episode.run.work, vf.TrainWorkInfo)
        else None
    )
    fallback = policy.start if policy is not None else None
    concrete: list[int] = []
    for version in trace.versions:
        resolved = fallback if version == UNLABELED else version
        if resolved is not None:
            concrete.append(resolved)
    if concrete:
        return min(concrete)
    return fallback


class DynamicBudgetController:
    """Version-gated factored-2D ``rho``-ray controller for ``LengthPenaltyConfig``.

    Tracks ``(m, theta)`` where ``m`` is the total reward penalty at target budgets and
    ``alpha = sigmoid(theta)`` is the cost share along the 2D cost/time ray:
    ``lambda_cost = alpha * m / target_cost`` and ``lambda_time = (1 - alpha) * m / target_time``.

    After any update that changes ``(lambda_cost, lambda_time)``, the controller closes its
    observation gate until ``settle_steps`` batches containing traces scored under the new
    revision have shipped, then admits only traces whose oldest sampled token comes from
    policy version ``>= gate_version``. This eliminates stale-rollout integral windup under
    extreme asynchronous training (e.g. ``max_async_level = 128+``).
    """

    def __init__(self, config: LengthPenaltyConfig) -> None:
        if config.dynamic is None:
            raise ValueError("DynamicBudgetController requires LengthPenaltyConfig.dynamic to be set")
        self.config = config
        dyn = config.dynamic
        self._log_floor, self._log_ceil = self._magnitude_log_bounds(dyn)
        self._theta_min = _logit(dyn.min_cost_share)
        self._theta_max = _logit(1.0 - dyn.min_cost_share)

        w_c0 = config.lambda_cost * dyn.target_cost if dyn.target_cost is not None else 0.0
        w_t0 = config.lambda_time * dyn.target_time if dyn.target_time is not None else 0.0
        if dyn.init_weight is not None:
            m0 = dyn.init_weight
        elif w_c0 + w_t0 > 0.0:
            m0 = _clip(w_c0 + w_t0, dyn.min_weight, dyn.max_weight)
        else:
            m0 = _clip(0.05, dyn.min_weight, dyn.max_weight)

        self.at_zero_floor = dyn.min_weight == 0.0 and m0 <= 0.0
        self.log_magnitude = (
            self._log_floor
            if self.at_zero_floor
            else _clip(math.log(max(m0, math.exp(self._log_floor))), self._log_floor, self._log_ceil)
        )

        if dyn.target_cost is not None and dyn.target_time is not None:
            alpha0 = (w_c0 / (w_c0 + w_t0)) if (w_c0 > 0.0 and w_t0 > 0.0) else dyn.init_cost_share
            self.theta = _clip(_logit(alpha0), self._theta_min, self._theta_max)
        else:
            self.theta = 0.0

        self.revision = 0
        self.updates = 0
        self.gate_version: int | None = 0
        self.settled_batches = 0
        self.fresh_count = 0
        self.fresh_cost_sum = 0.0
        self.fresh_time_sum = 0.0
        self.last_mean_cost: float | None = None
        self.last_mean_time: float | None = None

    @staticmethod
    def _magnitude_log_bounds(dyn: DynamicLengthPenaltyConfig) -> tuple[float, float]:
        floor = (
            dyn.min_weight
            if dyn.min_weight > 0.0
            else max(1e-12, min(_INTERNAL_MAGNITUDE_FLOOR, dyn.max_weight * 0.01))
        )
        ceil = max(dyn.max_weight, floor)
        return math.log(floor), math.log(ceil)

    @property
    def dynamic(self) -> DynamicLengthPenaltyConfig:
        assert self.config.dynamic is not None
        return self.config.dynamic

    @property
    def magnitude(self) -> float:
        if self.at_zero_floor and self.dynamic.min_weight == 0.0:
            return 0.0
        return _clip(math.exp(self.log_magnitude), self.dynamic.min_weight, self.dynamic.max_weight)

    @property
    def cost_share(self) -> float:
        dyn = self.dynamic
        if dyn.target_cost is not None and dyn.target_time is None:
            return 1.0
        if dyn.target_time is not None and dyn.target_cost is None:
            return 0.0
        return _sigmoid(self.theta)

    @property
    def effective_lambda_cost(self) -> float:
        dyn = self.dynamic
        if dyn.target_cost is None:
            return self.config.lambda_cost
        return (self.cost_share * self.magnitude) / dyn.target_cost

    @property
    def effective_lambda_time(self) -> float:
        dyn = self.dynamic
        if dyn.target_time is None:
            return self.config.lambda_time
        return ((1.0 - self.cost_share) * self.magnitude) / dyn.target_time

    def reconfigure(self, config: LengthPenaltyConfig) -> None:
        """Adopt a live ``LengthPenaltyConfig`` update while preserving lambda continuity."""
        if config.dynamic is None:
            raise ValueError("DynamicBudgetController.reconfigure requires LengthPenaltyConfig.dynamic")
        old_config = self.config
        old_dyn = self.dynamic
        old_lc, old_lt = self.effective_lambda_cost, self.effective_lambda_time
        old_has_cost = old_dyn.target_cost is not None
        old_has_time = old_dyn.target_time is not None

        self.config = config
        new_dyn = config.dynamic
        self._log_floor, self._log_ceil = self._magnitude_log_bounds(new_dyn)
        self._theta_min = _logit(new_dyn.min_cost_share)
        self._theta_max = _logit(1.0 - new_dyn.min_cost_share)

        new_has_cost = new_dyn.target_cost is not None
        new_has_time = new_dyn.target_time is not None
        w_c = ((old_lc if old_has_cost else config.lambda_cost) * new_dyn.target_cost) if new_has_cost else 0.0
        w_t = ((old_lt if old_has_time else config.lambda_time) * new_dyn.target_time) if new_has_time else 0.0

        if new_has_cost and new_has_time:
            if w_c > 0.0 and w_t > 0.0:
                self.theta = _clip(_logit(w_c / (w_c + w_t)), self._theta_min, self._theta_max)
            elif old_has_cost and old_has_time:
                self.theta = _clip(self.theta, self._theta_min, self._theta_max)
            else:
                self.theta = _clip(_logit(new_dyn.init_cost_share), self._theta_min, self._theta_max)
        else:
            self.theta = 0.0

        m_proj = w_c + w_t
        if m_proj <= 0.0 and new_dyn.min_weight == 0.0:
            self.at_zero_floor = True
            self.log_magnitude = self._log_floor
        else:
            m_clamped = _clip(m_proj if m_proj > 0.0 else new_dyn.min_weight, new_dyn.min_weight, new_dyn.max_weight)
            self.at_zero_floor = False
            self.log_magnitude = _clip(
                math.log(max(m_clamped, math.exp(self._log_floor))),
                self._log_floor,
                self._log_ceil,
            )

        if (
            (old_dyn.target_cost, old_dyn.target_time) != (new_dyn.target_cost, new_dyn.target_time)
            or old_config.model != config.model
            or old_config.model_overrides != config.model_overrides
            or old_config.tools != config.tools
        ):
            self.fresh_count = 0
            self.fresh_cost_sum = 0.0
            self.fresh_time_sum = 0.0

        new_lc, new_lt = self.effective_lambda_cost, self.effective_lambda_time
        if abs(new_lc - old_lc) > 1e-12 or abs(new_lt - old_lt) > 1e-12:
            self.revision += 1
            self.gate_version = None
            self.settled_batches = 0
            self.fresh_count = 0
            self.fresh_cost_sum = 0.0
            self.fresh_time_sum = 0.0

    def on_batch_shipped(self, step: int, episodes: list[EpisodeHead]) -> None:
        """Advance the version gate once ``settle_steps`` batches scored under ``self.revision`` ship."""
        if self.gate_version is not None:
            return
        if any(
            trace.info.get(BUDGET_REVISION_KEY) == self.revision for episode in episodes for trace in episode.traces
        ):
            self.settled_batches += 1
            if self.settled_batches >= self.dynamic.settle_steps:
                # Batch `step` trains on weight version `step - 1` and produces version `step`.
                self.gate_version = step

    def observe_group(self, episodes: list[EpisodeHead]) -> bool:
        """Accumulate fresh post-gate traces from a finalized group; return True if an update fired."""
        if self.gate_version is None:
            return False

        admitted = 0
        for episode, trace in iter_trainable_traces(episodes):
            version = trace_min_version(episode, trace)
            if version is not None and version < self.gate_version:
                continue
            cost = trace.info.get(BUDGET_COST_KEY)
            time_s = trace.info.get(BUDGET_TIME_KEY)
            if cost is None or time_s is None:
                budget = evaluate_budget(trace.execution_graph, self.config)
                cost = budget.cost
                time_s = budget.time
            self.fresh_count += 1
            self.fresh_cost_sum += float(cost)
            self.fresh_time_sum += float(time_s)
            admitted += 1

        if admitted and self.fresh_count >= self.dynamic.min_samples:
            return self._step_update()
        return False

    def _step_update(self) -> bool:
        dyn = self.dynamic
        mean_cost = self.fresh_cost_sum / self.fresh_count
        mean_time = self.fresh_time_sum / self.fresh_count
        self.last_mean_cost = mean_cost
        self.last_mean_time = mean_time
        self.fresh_count = 0
        self.fresh_cost_sum = 0.0
        self.fresh_time_sum = 0.0

        old_lc, old_lt = self.effective_lambda_cost, self.effective_lambda_time

        u_cost = (
            _clip(math.log(max(mean_cost, _LOG_EPS) / dyn.target_cost), -dyn.max_log_error, dyn.max_log_error)
            if dyn.target_cost is not None
            else None
        )
        u_time = (
            _clip(math.log(max(mean_time, _LOG_EPS) / dyn.target_time), -dyn.max_log_error, dyn.max_log_error)
            if dyn.target_time is not None
            else None
        )

        # 1. Update 2D rho-ray angle theta toward whichever axis is further above target.
        if u_cost is not None and u_time is not None and dyn.rho_step_size > 0.0:
            u_tilt = _clip(u_cost - u_time, -dyn.max_log_error, dyn.max_log_error)
            self.theta = _clip(self.theta + dyn.rho_step_size * u_tilt, self._theta_min, self._theta_max)

        # 2. Compute effective ray error and apply symmetric deadband before updating magnitude m.
        alpha = self.cost_share
        if u_cost is not None and u_time is not None:
            u_eff = alpha * u_cost + (1.0 - alpha) * u_time
        elif u_cost is not None:
            u_eff = u_cost
        else:
            assert u_time is not None
            u_eff = u_time

        if u_eff > dyn.deadband:
            u_dead = u_eff - dyn.deadband
        elif u_eff < -dyn.deadband:
            u_dead = u_eff + dyn.deadband
        else:
            u_dead = 0.0

        if u_dead != 0.0:
            next_log_m = self.log_magnitude + dyn.step_size * u_dead
            if dyn.min_weight == 0.0 and next_log_m <= self._log_floor and u_dead < 0.0:
                self.log_magnitude = self._log_floor
                self.at_zero_floor = True
            else:
                self.log_magnitude = _clip(next_log_m, self._log_floor, self._log_ceil)
                if u_dead > 0.0:
                    self.at_zero_floor = False

        new_lc, new_lt = self.effective_lambda_cost, self.effective_lambda_time
        if abs(new_lc - old_lc) > 1e-12 or abs(new_lt - old_lt) > 1e-12:
            self.revision += 1
            self.updates += 1
            self.gate_version = None
            self.settled_batches = 0
            return True
        return False

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "length_penalty/lambda_cost": self.effective_lambda_cost,
            "length_penalty/lambda_time": self.effective_lambda_time,
            "length_penalty/magnitude": self.magnitude,
            "length_penalty/cost_share": self.cost_share,
            "length_penalty/fresh_samples": float(self.fresh_count),
            "length_penalty/updates": float(self.updates),
            "length_penalty/gate_open": 1.0 if self.gate_version is not None else 0.0,
        }
        if self.gate_version is not None:
            out["length_penalty/gate_version"] = float(self.gate_version)
        if self.last_mean_cost is not None:
            out["length_penalty/last_mean_cost"] = self.last_mean_cost
        if self.last_mean_time is not None:
            out["length_penalty/last_mean_time"] = self.last_mean_time
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "log_magnitude": self.log_magnitude,
            "at_zero_floor": self.at_zero_floor,
            "theta": self.theta,
            "revision": self.revision,
            "updates": self.updates,
            "gate_version": self.gate_version,
            "settled_batches": self.settled_batches,
            "fresh_count": self.fresh_count,
            "fresh_cost_sum": self.fresh_cost_sum,
            "fresh_time_sum": self.fresh_time_sum,
            "last_mean_cost": self.last_mean_cost,
            "last_mean_time": self.last_mean_time,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.log_magnitude = _clip(float(state["log_magnitude"]), self._log_floor, self._log_ceil)
        self.at_zero_floor = bool(state.get("at_zero_floor", False)) and self.dynamic.min_weight == 0.0
        self.theta = _clip(float(state["theta"]), self._theta_min, self._theta_max)
        self.revision = int(state["revision"])
        self.updates = int(state["updates"])
        gv = state.get("gate_version")
        self.gate_version = int(gv) if gv is not None else None
        self.settled_batches = int(state.get("settled_batches", 0))
        self.fresh_count = int(state.get("fresh_count", 0))
        self.fresh_cost_sum = float(state.get("fresh_cost_sum", 0.0))
        self.fresh_time_sum = float(state.get("fresh_time_sum", 0.0))
        lmc = state.get("last_mean_cost")
        lmt = state.get("last_mean_time")
        self.last_mean_cost = float(lmc) if lmc is not None else None
        self.last_mean_time = float(lmt) if lmt is not None else None
