"""Unified linear cost and critical-path time accounting over a trace's causal execution DAG.

``extract_execution_graph(trace)`` runs in the env worker (``prime_rl.env.heads``) to distill a
full ``vf.Trace`` into a compact ``ExecutionGraph`` (~1-3 KB) on ``TraceHead``.
``evaluate_budget(graph, config)`` runs on the orchestrator (``GRPOAlgorithm.score_group``) so
every rate-card parameter and penalty weight is ``Live()``-tunable without restarting env workers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import verifiers.v1 as vf
from pydantic import BaseModel, Field
from verifiers.v1.types import AssistantMessage, ToolMessage

from prime_rl.configs.blocks.length_penalty import LengthPenaltyConfig, ModelPricingConfig

TOOL_EVENTS_INFO_KEY = "tool_events"
"""Optional ``Trace.info`` key where a harness, environment, or tool wrapper may attach
structured per-tool cost/latency/background-job overrides."""

_IGNORED_SEMANTIC_TYPES = frozenset({"subagent_cancel", "format_violation"})
_RETURN_SEMANTIC_TYPES = frozenset({"subagent_return", "subagent_failed", "agent_message"})


class ToolEvent(BaseModel):
    """One logical tool charge or execution event emitted by a model call."""

    kind: str
    """Tool name or harness-defined logical kind (e.g. ``"web_search"``, ``"bash:pytest"``)."""
    count: float = 1.0
    """Quantity billed against ``tools.costs[kind]`` (e.g. queries or sub-calls)."""
    cost: float | None = None
    """Optional harness-supplied direct cost for this call (used when ``kind`` is not in ``tools.costs``)."""
    latency_s: float | None = None
    """Optional harness-supplied modeled latency in seconds (used when ``kind`` is not in ``tools.latencies``)."""
    job_id: str | None = None
    """Optional background job identifier launched by this tool call."""
    awaits_job_id: str | None = None
    """Optional background job identifier awaited/joined by this tool call."""
    job_duration_s: float | None = None
    """Optional total duration in seconds of the awaited background job (from launch to completion)."""


class CrossEdge(BaseModel):
    """One causal edge crossing agent boundaries (subagent spawn/return, sequential wave, message)."""

    src: int
    gap_s: float = 0.0
    """Checkpoint-adjusted actual wall-clock gap on this edge (e.g. pre-spawn or post-join local work)."""


class AsyncToolEdge(BaseModel):
    """A native ``tool_call_id`` issued by ``src`` whose ``ToolMessage`` arrived before ``dst``."""

    src: int
    dst: int
    tool_index: int
    actual_elapsed_s: float = 0.0


class CallNode(BaseModel):
    """One committed model call in the trace's causal execution skeleton."""

    node: int
    model: str | None = None
    uncached_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    wall_start: float = 0.0
    wall_end: float = 0.0
    same_agent_prev: int | None = None
    cross_edges: list[CrossEdge] = Field(default_factory=list)
    actual_gap_s: float = 0.0
    subagent_wait_overlap: bool = False
    trailing_gap_s: float = 0.0
    has_trailing_tools: bool = False
    is_cancelled: bool = False
    tools: list[ToolEvent] = Field(default_factory=list)


class ExecutionGraph(BaseModel):
    """Compact causal execution DAG carried on ``TraceHead``."""

    calls: list[CallNode] = Field(default_factory=list)
    async_tool_edges: list[AsyncToolEdge] = Field(default_factory=list)


@dataclass(frozen=True)
class TraceBudget:
    """Evaluated total cost and critical-path duration for one trace."""

    cost: float = 0.0
    time: float = 0.0
    model_cost: float = 0.0
    tool_cost: float = 0.0
    model_cp_time: float = 0.0
    tool_cp_time: float = 0.0


def _checkpoint_freezes(trace: vf.Trace) -> list[tuple[float, float]]:
    """Merged ``(start, end)`` intervals during which the sandbox was frozen for checkpoints."""
    raw = sorted(
        (c.time.start, c.time.start + c.held) for c in trace.checkpoints if c.held > 0.0 and c.time.start > 0.0
    )
    if not raw:
        return []
    merged: list[tuple[float, float]] = [raw[0]]
    for start, end in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _adjusted_gap(t0: float, t1: float, freezes: list[tuple[float, float]]) -> float:
    """Wall-clock duration ``t1 - t0`` minus any checkpoint freeze overlap."""
    if t0 <= 0.0 or t1 <= 0.0 or t1 <= t0:
        return 0.0
    overlap = 0.0
    for f0, f1 in freezes:
        if f1 <= t0:
            continue
        if f0 >= t1:
            break
        overlap += min(t1, f1) - max(t0, f0)
    return max(0.0, (t1 - t0) - overlap)


def _parse_harness_tool_events(
    raw_events: Any,
    node_to_idx: dict[int, int],
    orig_call_idx_to_idx: dict[int, int],
) -> tuple[dict[str, list[ToolEvent]], dict[int, list[ToolEvent]]]:
    """Parse optional harness-published ``trace.info['tool_events']`` overrides.

    Events may target a specific ``tool_call_id`` (replacing the default ``ToolEvent`` for that
    tool call) or a model call via ``call_node`` / ``call_index`` (appended to that call's tools).
    """
    by_tool_call_id: dict[str, list[ToolEvent]] = {}
    by_call_idx: dict[int, list[ToolEvent]] = {}
    if not isinstance(raw_events, list):
        return by_tool_call_id, by_call_idx

    for item in raw_events:
        if isinstance(item, ToolEvent):
            continue  # needs a routing key to bind to a call
        if not isinstance(item, dict):
            continue
        tool_call_id = item.get("tool_call_id")
        call_node = item.get("call_node")
        call_index = item.get("call_index")
        payload = {k: v for k, v in item.items() if k not in {"tool_call_id", "call_node", "call_index"}}
        event = ToolEvent.model_validate(payload)
        if isinstance(tool_call_id, str) and tool_call_id:
            by_tool_call_id.setdefault(tool_call_id, []).append(event)
        elif isinstance(call_node, int) and call_node in node_to_idx:
            by_call_idx.setdefault(node_to_idx[call_node], []).append(event)
        elif isinstance(call_index, int) and call_index in orig_call_idx_to_idx:
            by_call_idx.setdefault(orig_call_idx_to_idx[call_index], []).append(event)
    return by_tool_call_id, by_call_idx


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


def _is_tool_roundtrip(
    nodes: list[vf.MessageNode],
    anc_node_id: int,
    intervening: list[int],
) -> bool:
    """True iff ``intervening`` consists strictly of ``ToolMessage``s answering ``anc_node_id``."""
    anc_msg = nodes[anc_node_id].message
    if not isinstance(anc_msg, AssistantMessage) or not anc_msg.tool_calls or not intervening:
        return False
    tool_call_ids = {tc.id for tc in anc_msg.tool_calls if tc.id}
    if not tool_call_ids:
        return False
    for nid in intervening:
        msg = nodes[nid].message
        if not isinstance(msg, ToolMessage) or msg.tool_call_id not in tool_call_ids:
            return False
    return True


def _build_chains(same_agent_prev: list[int | None]) -> tuple[list[list[int]], dict[int, list[int]]]:
    """Group calls into chains connected by ``same_agent_prev``."""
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


def extract_execution_graph(trace: vf.Trace) -> ExecutionGraph:
    """Extract a compact causal execution skeleton from a finalized ``vf.Trace``."""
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
        return ExecutionGraph()

    selected = sorted(
        latest_by_node.values(),
        key=lambda pair: (pair[1].time.start, pair[0]),
    )
    node_to_idx: dict[int, int] = {}
    orig_call_idx_to_idx: dict[int, int] = {}
    for idx, (orig_idx, call) in enumerate(selected):
        assert call.node is not None
        node_to_idx[call.node] = idx
        orig_call_idx_to_idx[orig_idx] = idx

    n = len(selected)
    freezes = _checkpoint_freezes(trace)
    harness_by_tc_id, harness_by_call_idx = _parse_harness_tool_events(
        trace.info.get(TOOL_EVENTS_INFO_KEY),
        node_to_idx,
        orig_call_idx_to_idx,
    )

    # Physical prefix ancestors & deterministic cached/uncached token split.
    phys_prev: list[int | None] = [None] * n
    intervening_nodes: list[list[int]] = [[] for _ in range(n)]
    uncached_in: list[int] = [0] * n
    cached_in: list[int] = [0] * n
    output_toks: list[int] = [0] * n

    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        anc_idx, between = _nearest_ancestor_call(nodes, call.node, node_to_idx)
        phys_prev[idx] = anc_idx
        intervening_nodes[idx] = between

        in_toks = call.usage.input_tokens if call.usage is not None else 0
        out_toks = call.usage.completion_tokens if call.usage is not None else 0
        prev_total = 0
        if anc_idx is not None:
            anc_usage = selected[anc_idx][1].usage
            if anc_usage is not None:
                prev_total = anc_usage.total_tokens
        uncached = max(0, in_toks - prev_total)
        uncached_in[idx] = uncached
        cached_in[idx] = max(0, in_toks - uncached)
        output_toks[idx] = out_toks

    # Extract tool events per call and map native tool_call_ids to (call_idx, tool_event_idx).
    tools_per_call: list[list[ToolEvent]] = [[] for _ in range(n)]
    tc_id_to_emitter: dict[str, tuple[int, int]] = {}
    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        msg = nodes[call.node].message
        events: list[ToolEvent] = []
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                start_event_idx = len(events)
                if tc.id in harness_by_tc_id:
                    events.extend(harness_by_tc_id[tc.id])
                else:
                    kind = f"{tc.namespace}:{tc.name}" if tc.namespace else tc.name
                    events.append(ToolEvent(kind=kind))
                if tc.id:
                    tc_id_to_emitter[tc.id] = (idx, start_event_idx)
        if idx in harness_by_call_idx:
            events.extend(harness_by_call_idx[idx])
        tools_per_call[idx] = events

    # Build causal DAG edges from explicit semantic_parents first.
    same_agent_prev: list[int | None] = [None] * n
    spawn_parent: list[int | None] = [None] * n
    return_parents: list[set[int]] = [set() for _ in range(n)]
    other_cross_parents: list[set[int]] = [set() for _ in range(n)]
    compaction_attempts_by_parent: dict[int, list[int]] = {}
    cancelled_nodes: set[int] = set()

    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        for link in nodes[call.node].semantic_parents:
            if link.type == "subagent_cancel":
                cancelled_nodes.add(idx)
                continue
            if link.type in _IGNORED_SEMANTIC_TYPES:
                continue
            src_idx = node_to_idx.get(link.node)
            if src_idx is None or src_idx >= idx:
                continue  # ignore missing nodes and back-edges so the DAG stays acyclic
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

    # Physical MessageNode.parent fallback when continuation links are absent.
    # Handles both linear chats and physical forks (forked subagents sharing parent KV prefix,
    # and unlinked bash-style compaction attempts branching off the same pre-compaction turn).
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
            # The latest tool-roundtrip child is the parent's continuation; other physical siblings
            # are forked subagent branches sharing anc's prefix.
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
            branch_spans: list[tuple[int, int, float, float]] = []
            for c in children:
                ch = partial_chain_by_root.get(c, [c])
                b_start = selected[c][1].time.start
                b_end = max(selected[k][1].time.end for k in ch)
                branch_spans.append((c, ch[-1], b_start, b_end))
            overlaps = any(
                branch_spans[i][3] > branch_spans[i + 1][2] and branch_spans[i + 1][2] > 0.0
                for i in range(len(branch_spans) - 1)
            )
            if overlaps:
                # Concurrent physical forks (e.g. parallel forked subagents off a non-tool turn).
                for c in children:
                    phys_fork_parent[c] = anc
            else:
                # Strictly sequential retries off the same prefix (e.g. unlinked bash compaction
                # attempts C1 -> C2): chain chronologically on the same agent.
                prev = anc
                for c, c_last, _, _ in branch_spans:
                    same_agent_prev[c] = prev
                    prev = c_last

    # Native async tool_call_id matching (ToolMessage arriving on a later turn than emitter+1).
    async_tool_edges: list[AsyncToolEdge] = []
    for idx in range(n):
        for nid in intervening_nodes[idx]:
            msg = nodes[nid].message
            if not isinstance(msg, ToolMessage) or not msg.tool_call_id:
                continue
            emitter = tc_id_to_emitter.get(msg.tool_call_id)
            if emitter is None:
                continue
            src_idx, tool_idx = emitter
            if src_idx < idx and src_idx != same_agent_prev[idx]:
                elapsed = _adjusted_gap(
                    selected[src_idx][1].time.end,
                    selected[idx][1].time.start,
                    freezes,
                )
                async_tool_edges.append(
                    AsyncToolEdge(
                        src=src_idx,
                        dst=idx,
                        tool_index=tool_idx,
                        actual_elapsed_s=elapsed,
                    )
                )

    # Wall-clock containment fallback for unlinked branches (e.g. Claude Code / Codex multi-agent
    # subagents, forked subagents without semantic_parents, or bash compaction).
    chains, chain_by_root = _build_chains(same_agent_prev)
    chain_of_node = {k: chain for chain in chains for k in chain}
    for cid, chain in enumerate(chains):
        root = chain[0]
        if (
            root == 0
            or same_agent_prev[root] is not None
            or spawn_parent[root] is not None
            or return_parents[root]
            or other_cross_parents[root]
        ):
            continue
        c_start = selected[root][1].time.start
        c_end = max(selected[k][1].time.end for k in chain)

        # Known physical fork parent: pin spawn_parent to the exact fork point and attach
        # return_parents to the earliest enclosing turn on that parent's chain (if any).
        if root in phys_fork_parent:
            u = phys_fork_parent[root]
            spawn_parent[root] = u
            parent_chain = chain_of_node.get(u, ())
            if c_end > 0.0:
                for k in parent_chain:
                    if k > chain[-1] and selected[k][1].time.start >= c_end:
                        return_parents[k].add(chain[-1])
                        break
            continue

        if c_start <= 0.0 or c_end <= 0.0:
            continue

        # Look for tightest enclosing (u, v) on an earlier chain (fork-join subagent).
        best_enclosing: tuple[int, float, int, int] | None = None
        for other_cid, other_chain in enumerate(chains):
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
                if best_enclosing is None or cand < best_enclosing:
                    best_enclosing = cand

        if best_enclosing is not None:
            _, _, u, v = best_enclosing
            spawn_parent[root] = u
            return_parents[v].add(chain[-1])
        else:
            # No later turn encloses this chain: check if it sequentially continues an earlier
            # finished chain (e.g. bash harness context compaction).
            best_prev: tuple[float, int] | None = None
            for other_cid, other_chain in enumerate(chains):
                if other_cid == cid or other_chain[0] >= root:
                    continue
                other_last = other_chain[-1]
                other_end = selected[other_last][1].time.end
                if 0.0 < other_end <= c_start and other_last < root:
                    if best_prev is None or other_end > best_prev[0]:
                        best_prev = (other_end, other_last)
            if best_prev is not None:
                same_agent_prev[root] = best_prev[1]

    # Rebuild chains after compaction linking so every subagent root knows its last call
    # and cancelled contexts propagate across their entire chain.
    chains, chain_by_root = _build_chains(same_agent_prev)
    is_cancelled = [False] * n
    for chain in chains:
        if any(k in cancelled_nodes for k in chain):
            for k in chain:
                is_cancelled[k] = True

    # Resolve cross-agent edges with pre-spawn / inter-wave / post-join wall-clock gaps.
    # Sibling subagents spawned by the SAME parent turn (e.g. inside one ipython script):
    # - Overlapping siblings run in parallel (both attach to parent with pre-spawn gap).
    # - Non-overlapping siblings (S2.start >= S1.end) chain as sequential waves
    #   (earlier_last -> later_first with inter-wave gap), capturing sequential subagent calls
    #   and local Python work between them without sibling wall-clock pollution.
    cross_edges_map: list[dict[int, float]] = [{} for _ in range(n)]

    def add_cross_edge(dst: int, src: int, gap_s: float) -> None:
        if src < dst:
            prev_gap = cross_edges_map[dst].get(src)
            if prev_gap is None or gap_s > prev_gap:
                cross_edges_map[dst][src] = gap_s

    spawned_by: dict[int, list[int]] = {}
    for idx, p in enumerate(spawn_parent):
        if p is not None:
            spawned_by.setdefault(p, []).append(idx)

    for p, child_roots in spawned_by.items():
        p_end = selected[p][1].time.end
        spans: list[tuple[int, int, float, float]] = []
        for r in child_roots:
            chain = chain_by_root.get(r, [r])
            last_idx = chain[-1]
            c_start = selected[r][1].time.start
            c_end = max(selected[k][1].time.end for k in chain)
            spans.append((r, last_idx, c_start, c_end))

        for r, _, c_start, _ in spans:
            earlier = [
                (er, elast, e_end) for er, elast, _, e_end in spans if er != r and elast < r and 0.0 < e_end <= c_start
            ]
            if earlier:
                max_prev_end = max(e_end for _, _, e_end in earlier)
                inter_gap = _adjusted_gap(max_prev_end, c_start, freezes)
                for _, elast, _ in earlier:
                    add_cross_edge(r, elast, inter_gap)
            else:
                spawn_gap = _adjusted_gap(p_end, c_start, freezes)
                add_cross_edge(r, p, spawn_gap)

    # Compute checkpoint-adjusted inter-call gaps, return edges, and trailing hung/timeout gaps.
    actual_gaps = [0.0] * n
    subagent_wait_overlaps = [False] * n
    for idx, (_, call) in enumerate(selected):
        prev = same_agent_prev[idx]
        post_join_tail = 0.0
        if prev is not None:
            u_end = selected[prev][1].time.end
            v_start = call.time.start
            overlapping_returns = [
                r for r in return_parents[idx] if selected[r][1].time.end > u_end and selected[r][1].time.end <= v_start
            ]
            if overlapping_returns:
                max_r_end = max(selected[r][1].time.end for r in overlapping_returns)
                post_join_tail = _adjusted_gap(max_r_end, v_start, freezes)
                actual_gaps[idx] = post_join_tail
                subagent_wait_overlaps[idx] = True
            else:
                actual_gaps[idx] = _adjusted_gap(u_end, v_start, freezes)

        for r in return_parents[idx]:
            add_cross_edge(idx, r, post_join_tail if subagent_wait_overlaps[idx] else 0.0)
        for p in other_cross_parents[idx]:
            add_cross_edge(idx, p, 0.0)

    has_same_agent_successor = [False] * n
    has_cross_successor = [False] * n
    for idx in range(n):
        prev = same_agent_prev[idx]
        if prev is not None:
            has_same_agent_successor[prev] = True
        for src in cross_edges_map[idx]:
            has_cross_successor[src] = True

    agent_end = trace.timing.agent.end
    call_nodes: list[CallNode] = []
    for idx, (_, call) in enumerate(selected):
        assert call.node is not None
        has_trailing_tools = False
        trailing_gap = 0.0
        if not has_same_agent_successor[idx] and not has_cross_successor[idx] and tools_per_call[idx]:
            has_trailing_tools = True
            if agent_end > call.time.end > 0.0:
                trailing_gap = _adjusted_gap(call.time.end, agent_end, freezes)

        call_nodes.append(
            CallNode(
                node=call.node,
                model=call.model,
                uncached_input_tokens=uncached_in[idx],
                cached_input_tokens=cached_in[idx],
                output_tokens=output_toks[idx],
                wall_start=call.time.start,
                wall_end=call.time.end,
                same_agent_prev=same_agent_prev[idx],
                cross_edges=[CrossEdge(src=src, gap_s=gap) for src, gap in sorted(cross_edges_map[idx].items())],
                actual_gap_s=actual_gaps[idx],
                subagent_wait_overlap=subagent_wait_overlaps[idx],
                trailing_gap_s=trailing_gap,
                has_trailing_tools=has_trailing_tools,
                is_cancelled=is_cancelled[idx],
                tools=tools_per_call[idx],
            )
        )

    return ExecutionGraph(calls=call_nodes, async_tool_edges=async_tool_edges)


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


def _explicit_turn_tool_time(
    call: CallNode,
    config: LengthPenaltyConfig,
    *,
    excluded_tool_indices: set[int] | None = None,
    active_job_ids: set[str] | None = None,
) -> float:
    """Max explicit modeled latency on ``call`` (``tools.latencies`` or harness ``latency_s``),
    ignoring ``default_latency_seconds`` so in-trace subagents are not floored by a default."""
    best = 0.0
    for ti, ev in enumerate(call.tools):
        if excluded_tool_indices is not None and ti in excluded_tool_indices:
            continue
        is_matched_await = (
            ev.awaits_job_id is not None
            and active_job_ids is not None
            and ev.awaits_job_id in active_job_ids
            and ev.latency_s is None
            and ev.kind not in config.tools.latencies
        )
        if is_matched_await:
            continue
        if ev.kind in config.tools.latencies:
            best = max(best, config.tools.latencies[ev.kind])
        elif ev.latency_s is not None:
            best = max(best, ev.latency_s)
    return best


def _turn_tool_time(
    call: CallNode,
    actual_gap_s: float,
    config: LengthPenaltyConfig,
    *,
    excluded_tool_indices: set[int] | None = None,
    active_job_ids: set[str] | None = None,
) -> float:
    """Hybrid tool batch latency for the transition after ``call``.

    If every blocking tool event on ``call`` resolves to a modeled latency (via ``tools.latencies``,
    harness-supplied ``event.latency_s``, or ``tools.default_latency_seconds``), return the max
    across those parallel tool calls. Otherwise return the clipped actual gap.
    """
    clipped_actual = _clip_gap(actual_gap_s, config)
    has_matched_await = False
    blocking_events: list[ToolEvent] = []
    for ti, ev in enumerate(call.tools):
        if excluded_tool_indices is not None and ti in excluded_tool_indices:
            continue
        is_matched_await = (
            ev.awaits_job_id is not None
            and active_job_ids is not None
            and ev.awaits_job_id in active_job_ids
            and ev.latency_s is None
            and ev.kind not in config.tools.latencies
        )
        if is_matched_await:
            has_matched_await = True
            continue
        blocking_events.append(ev)

    if not blocking_events:
        if has_matched_await:
            # The turn only awaited background job(s); their wait is enforced by launcher -> next edges.
            return 0.0
        return 0.0 if config.tools.default_latency_seconds is not None else clipped_actual

    resolved: list[float] = []
    for ev in blocking_events:
        lat = _resolve_tool_latency(ev, config)
        if lat is None:
            return clipped_actual
        resolved.append(lat)
    return max(resolved, default=0.0)


def evaluate_budget(graph: ExecutionGraph, config: LengthPenaltyConfig) -> TraceBudget:
    """Evaluate additive total cost and critical-path duration over ``graph``."""
    calls = graph.calls
    if not calls:
        return TraceBudget()

    n = len(calls)

    # 1. Total additive cost across every model call and tool event.
    model_cost = 0.0
    tool_cost = 0.0
    for call in calls:
        pricing = config.model_overrides.get(call.model or "", config.model)
        model_cost += _model_call_cost(call, pricing)
        for ev in call.tools:
            tool_cost += _resolve_tool_cost(ev, config)

    # 2. Index async tool edges and background job launchers.
    async_by_dst: dict[int, list[AsyncToolEdge]] = {}
    async_excluded_by_src: dict[int, set[int]] = {}
    for edge in graph.async_tool_edges:
        async_by_dst.setdefault(edge.dst, []).append(edge)
        async_excluded_by_src.setdefault(edge.src, set()).add(edge.tool_index)

    job_launcher: dict[str, int] = {}
    for idx, call in enumerate(calls):
        for ev in call.tools:
            if ev.job_id:
                job_launcher[ev.job_id] = idx
    active_job_ids = set(job_launcher)

    # 3. Critical-path DP in topological (chronological) order.
    finish = [0.0] * n
    cp_model = [0.0] * n
    cp_tool = [0.0] * n

    for idx, call in enumerate(calls):
        pricing = config.model_overrides.get(call.model or "", config.model)
        t_model = _model_call_time(call, pricing)

        best_start = 0.0
        best_model = 0.0
        best_tool = 0.0

        def consider(src_idx: int, edge_tool_s: float) -> None:
            nonlocal best_start, best_model, best_tool
            cand = finish[src_idx] + edge_tool_s
            if cand > best_start:
                best_start = cand
                best_model = cp_model[src_idx]
                best_tool = cp_tool[src_idx] + edge_tool_s

        post_join_tail = (
            0.0 if config.tools.default_latency_seconds is not None else _clip_gap(call.actual_gap_s, config)
        )

        if call.same_agent_prev is not None:
            u = call.same_agent_prev
            if call.subagent_wait_overlap:
                explicit_lat = _explicit_turn_tool_time(
                    calls[u],
                    config,
                    excluded_tool_indices=async_excluded_by_src.get(u),
                    active_job_ids=active_job_ids,
                )
                w = max(post_join_tail, explicit_lat)
            else:
                w = _turn_tool_time(
                    calls[u],
                    call.actual_gap_s,
                    config,
                    excluded_tool_indices=async_excluded_by_src.get(u),
                    active_job_ids=active_job_ids,
                )
            consider(u, w)

            # Background jobs awaited on turn u complete before this call starts.
            for ev in calls[u].tools:
                if ev.awaits_job_id and ev.awaits_job_id in job_launcher:
                    launcher = job_launcher[ev.awaits_job_id]
                    if launcher < idx:
                        if ev.kind in config.tools.latencies:
                            d_bg = config.tools.latencies[ev.kind]
                        elif ev.job_duration_s is not None:
                            d_bg = ev.job_duration_s
                        elif config.tools.default_latency_seconds is not None:
                            d_bg = config.tools.default_latency_seconds
                        else:
                            raw_elapsed = max(0.0, call.wall_start - calls[launcher].wall_end)
                            d_bg = _clip_gap(raw_elapsed, config)
                        consider(launcher, d_bg)

        for edge in call.cross_edges:
            if edge.src < idx:
                w = 0.0 if config.tools.default_latency_seconds is not None else _clip_gap(edge.gap_s, config)
                consider(edge.src, w)

        for edge in async_by_dst.get(idx, ()):
            if edge.src < idx:
                ev = calls[edge.src].tools[edge.tool_index]
                lat = _resolve_tool_latency(ev, config)
                d_async = lat if lat is not None else _clip_gap(edge.actual_elapsed_s, config)
                consider(edge.src, d_async)

        finish[idx] = best_start + t_model
        cp_model[idx] = best_model + t_model
        cp_tool[idx] = best_tool

    # 4. Critical-path completion including any hung/timeout trailing tool calls on leaves.
    # Dangling cancelled subagent chains still pay full cost above, but do not inflate total_time
    # past the non-cancelled rollout's finish time.
    has_non_cancelled = any(not c.is_cancelled for c in calls)
    total_time = 0.0
    total_model_cp = 0.0
    total_tool_cp = 0.0
    for idx, call in enumerate(calls):
        if has_non_cancelled and call.is_cancelled:
            continue
        trail = (
            _turn_tool_time(
                call,
                call.trailing_gap_s,
                config,
                excluded_tool_indices=async_excluded_by_src.get(idx),
                active_job_ids=active_job_ids,
            )
            if call.has_trailing_tools
            else 0.0
        )
        end_t = finish[idx] + trail
        if end_t >= total_time:
            total_time = end_t
            total_model_cp = cp_model[idx]
            total_tool_cp = cp_tool[idx] + trail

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
) -> tuple[float, TraceBudget]:
    """Compute ``(penalty, budget)`` for one trace under ``config``."""
    budget = evaluate_budget(graph, config)
    if stop_condition is not None and stop_condition in config.skip_stop_conditions:
        return 0.0, budget
    penalty = config.lambda_cost * budget.cost + config.lambda_time * budget.time
    if config.max_penalty is not None:
        penalty = min(penalty, config.max_penalty)
    return max(0.0, penalty), budget
