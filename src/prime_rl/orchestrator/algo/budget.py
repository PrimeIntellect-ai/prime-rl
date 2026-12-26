"""Unified linear cost and critical-path time accounting over a trace's causal execution DAG.

``extract_execution_graph(trace)`` runs in the env worker (``prime_rl.env.heads``) to distill a
full ``vf.Trace`` into a compact ``ExecutionGraph(calls, edges)`` (~1-2 KB) on ``TraceHead``.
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
    reaches_agent_end: bool = False
    """True when this model call itself ran up to ``trace.timing.agent.end``."""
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
    gap_to_agent_end: float = 0.0
    """For trailing leaf edges (``dst=None``), the freeze-adjusted gap from the edge's anchor
    (``call.time.end`` or ``launcher.time.end``) to ``trace.timing.agent.end``."""
    suppress_if_descendant_reaches_end: bool = False
    """If True on a root leaf's trailing edge, zero ``actual_gap_s`` in ``evaluate_budget`` when
    a transitive descendant reaches ``agent_end`` under the active config."""
    delegator_if_suppressed: bool = False
    """Value of ``explicit_tools_only`` to use when ``suppress_if_descendant_reaches_end`` fires."""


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
    """Merge checkpoint freezes and the downtime between a snapshot and its restore."""
    raw: list[tuple[float, float]] = []
    for i, ckpt in enumerate(trace.checkpoints):
        start = ckpt.time.start
        if start <= 0.0:
            continue
        # `ckpt.held` is the actual VM pause; `ckpt.time.end` includes async durability upload.
        end = start + ckpt.held if ckpt.held > 0.0 else ckpt.time.end
        if ckpt.restored:
            # Only the latest attempt has a recorded start. For an earlier restore, the
            # next snapshot's cumulative agent time gives the active interval since resume.
            resume = trace.timing.agent.start
            following = trace.checkpoints[i + 1] if i + 1 < len(trace.checkpoints) else None
            if (
                following is not None
                and start < following.time.start
                and (resume <= 0.0 or following.time.start < resume)
            ):
                resume = following.time.start - max(0.0, following.agent_time - ckpt.agent_time)
            elif resume <= 0.0:
                # Scoring/finalize-only restore leaves agent.start == 0; fall back to the
                # earliest post-restore stage start if present.
                for stage_start in (trace.timing.finalize.start, trace.timing.scoring.start):
                    if stage_start > start:
                        resume = stage_start
                        break
            if resume > start:
                # Never keep an async upload tail (`ckpt.time.end`) that outlasts `resume`.
                end = max(start + ckpt.held, resume) if ckpt.held > 0.0 else resume
        if end > start:
            raw.append((start, end))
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
    freezes: list[tuple[float, float]],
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
                span = _adjusted_gap(selected[latest_u][1].time.end, selected[earliest_v][1].time.start, freezes)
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

    def _parent_waiting_for_forks(fork_chain: list[int], c_start: float, cur_chains: list[list[int]]) -> bool:
        """True if the fork's parent still has no continuation and all of its forks finished by ``c_start``."""
        u = phys_fork_parent.get(fork_chain[0])
        if u is None:
            return False
        parent_chain = next((ch for ch in cur_chains if u in ch), None)
        if parent_chain is None or parent_chain[-1] != u:
            return False
        for ch in cur_chains:
            if phys_fork_parent.get(ch[0]) != u:
                continue
            ch_end = max(selected[k][1].time.end for k in ch)
            if ch_end <= 0.0 or ch_end > c_start:
                return False
        return True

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
                    # it finishes before the fork's parent join; also leave a waiting parent's
                    # post-fork resume free to attach to the parent so Pass 3b links all joins.
                    join_start = _phys_fork_join_start(other_chain, chains)
                    if join_start is not None and c_end > join_start:
                        continue
                    if _parent_waiting_for_forks(other_chain, c_start, chains):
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

    # Rewind unlinks discarded calls but keeps the sampled prefix from earlier attempts.
    latest_by_node: dict[int, tuple[int, vf.ModelCall]] = {}
    for orig_idx, call in enumerate(trace.calls):
        if call.node is None or not (0 <= call.node < len(nodes)):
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
    job_launcher: dict[str, tuple[int, int]] = {}
    # (tool_idx, awaits_job_id, job_duration_s)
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
                job_launcher[raw.job_id] = (idx, ti)
            if raw.awaits_job_id:
                await_specs[idx].append((ti, raw.awaits_job_id, raw.job_duration_s))
            events.append(ev)
        tools_per_call[idx] = events

    # 2. Resolve causal structure (chains, subagent spawns/returns, forks, compaction, cancellations).
    same_agent_prev, spawn_parent, return_parents, other_cross_parents, is_cancelled, chain_by_root = (
        _resolve_causal_structure(nodes, selected, node_to_idx, phys_prev, intervening_nodes, freezes)
    )

    # 3. Emit ONE unified Edge list covering all causal dependencies.
    edges: list[Edge] = []
    has_continuation = [False] * n
    has_return = [False] * n
    downstream_of: dict[int, set[int]] = {}
    other_cross_sources: set[int] = set()
    awaited_launcher_tis: dict[int, set[int]] = {}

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
                downstream_of.setdefault(src_idx, set()).add(idx)
                edges.append(
                    Edge(
                        src=src_idx,
                        dst=idx,
                        actual_gap_s=_adjusted_gap(selected[src_idx][1].time.end, selected[idx][1].time.start, freezes),
                        tool_refs=[(src_idx, ti) for ti in tis],
                    )
                )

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
                    downstream_of.setdefault(elast, set()).add(r)
            else:
                edges.append(Edge(src=p, dst=r, actual_gap_s=_adjusted_gap(p_end, c_start, freezes)))
            downstream_of.setdefault(p, set()).add(r)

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
                launch_info = job_launcher.get(job_id)
                if launch_info is not None and launch_info[0] < idx:
                    launcher, launcher_ti = launch_info
                    matched_awaits.add(ti)
                    awaited_launcher_tis.setdefault(launcher, set()).add(launcher_ti)
                    downstream_of.setdefault(launcher, set()).add(idx)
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
            has_continuation[u] = True
            downstream_of.setdefault(u, set()).add(idx)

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
                    has_return[r] = True
                    downstream_of.setdefault(r, set()).add(idx)

        for p in sorted(other_cross_parents[idx]):
            if p < idx:
                edges.append(Edge(src=p, dst=idx, actual_gap_s=0.0))
                other_cross_sources.add(p)
                downstream_of.setdefault(p, set()).add(idx)

    # 3d. Trailing hung/timeout tool edges and terminal background-job awaits on leaves (dst=None).
    chain_root_of: dict[int, int] = {}
    for root, members in chain_by_root.items():
        for member in members:
            chain_root_of[member] = root

    agent_end = trace.timing.agent.end
    leaf_awaits_by_call: dict[int, set[int]] = {}
    for idx in range(n):
        if not has_continuation[idx] and not has_return[idx] and tools_per_call[idx]:
            is_root_agent = spawn_parent[chain_root_of.get(idx, idx)] is None
            leaf_awaits: set[int] = set()
            for ti, job_id, job_duration_s in await_specs[idx]:
                launch_info = job_launcher.get(job_id)
                if launch_info is not None and launch_info[0] <= idx:
                    launcher, launcher_ti = launch_info
                    leaf_awaits.add(ti)
                    awaited_launcher_tis.setdefault(launcher, set()).add(launcher_ti)
                    if launcher < idx:
                        downstream_of.setdefault(launcher, set()).add(idx)
                    ev = tools_per_call[idx][ti]
                    if ev.latency_s is None and job_duration_s is not None:
                        ev = ev.model_copy(update={"latency_s": job_duration_s})
                        tools_per_call[idx][ti] = ev
                    launcher_end = selected[launcher][1].time.end
                    full_bg_gap = (
                        _adjusted_gap(launcher_end, agent_end, freezes) if agent_end > launcher_end > 0.0 else 0.0
                    )
                    bg_gap = full_bg_gap if is_root_agent else 0.0
                    edges.append(
                        Edge(
                            src=launcher,
                            dst=None,
                            actual_gap_s=bg_gap,
                            tool_refs=[(idx, ti)],
                            gap_to_agent_end=full_bg_gap,
                        )
                    )
            if leaf_awaits:
                leaf_awaits_by_call[idx] = leaf_awaits

    leaf_blocking_refs: dict[int, list[tuple[int, int]]] = {}
    for idx in range(n):
        if not has_continuation[idx] and not has_return[idx] and tools_per_call[idx]:
            excluded = (
                async_excluded_by_src.get(idx, set())
                | matched_await_by_call.get(idx, set())
                | leaf_awaits_by_call.get(idx, set())
                | awaited_launcher_tis.get(idx, set())
            )
            blocking_refs = [(idx, ti) for ti in range(len(tools_per_call[idx])) if ti not in excluded]
            if blocking_refs:
                leaf_blocking_refs[idx] = blocking_refs

    for idx, blocking_refs in leaf_blocking_refs.items():
        call = selected[idx][1]
        is_root_agent = spawn_parent[chain_root_of.get(idx, idx)] is None
        is_in_trace_delegator = idx in spawned_by or idx in other_cross_sources
        trailing_gap = _adjusted_gap(call.time.end, agent_end, freezes) if agent_end > call.time.end > 0.0 else 0.0
        if is_root_agent:
            has_downstream = bool(downstream_of.get(idx))
            edges.append(
                Edge(
                    src=idx,
                    dst=None,
                    actual_gap_s=trailing_gap,
                    tool_refs=blocking_refs,
                    gap_to_agent_end=trailing_gap,
                    suppress_if_descendant_reaches_end=has_downstream,
                    delegator_if_suppressed=has_downstream and is_in_trace_delegator,
                )
            )
        else:
            # Non-root background/fire-and-forget subagent ending on a tool with no return edge:
            # do not stretch unmodeled tools across later parent work to rollout-wide agent_end,
            # while still honoring modeled/default tool latencies (unless delegating in-trace).
            edges.append(
                Edge(
                    src=idx,
                    dst=None,
                    actual_gap_s=0.0,
                    tool_refs=blocking_refs,
                    explicit_tools_only=is_in_trace_delegator,
                    gap_to_agent_end=trailing_gap,
                )
            )

    call_nodes = [
        CallNode(
            node=call.node,  # type: ignore[arg-type]
            model=call.model,
            uncached_input_tokens=uncached_in[idx],
            cached_input_tokens=cached_in[idx],
            output_tokens=output_toks[idx],
            is_cancelled=is_cancelled[idx],
            reaches_agent_end=(
                agent_end > 0.0 and call.time.end > 0.0 and _adjusted_gap(call.time.end, agent_end, freezes) <= 1e-6
            ),
            tools=tools_per_call[idx],
        )
        for idx, (_, call) in enumerate(selected)
    ]
    return ExecutionGraph(calls=call_nodes, edges=edges, trace_tools=trace_tools)


def _model_call_cost(call: CallNode, pricing: ModelPricingConfig) -> float:
    return (
        pricing.overhead_cost
        + (
            call.uncached_input_tokens * pricing.input_cost_per_million
            + call.cached_input_tokens * pricing.cached_input_cost_per_million
            + call.output_tokens * pricing.output_cost_per_million
        )
        / 1_000_000.0
    )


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


def _effective_tool_latency(
    event: ToolEvent, config: LengthPenaltyConfig, *, explicit_only: bool = False
) -> float | None:
    if event.kind in config.tools.latencies:
        return config.tools.latencies[event.kind]
    if event.latency_s is not None:
        return event.latency_s
    return None if explicit_only else config.tools.default_latency_seconds


def _clip_gap(gap_s: float, config: LengthPenaltyConfig) -> float:
    cap = config.tools.max_actual_gap_seconds
    return min(gap_s, cap) if cap is not None else gap_s


def _edge_weight(
    edge: Edge,
    calls: list[CallNode],
    config: LengthPenaltyConfig,
    *,
    actual_gap_override: float | None = None,
    explicit_tools_only_override: bool | None = None,
) -> float:
    """Unified hybrid weight for any causal edge in ``ExecutionGraph``."""
    raw_gap = edge.actual_gap_s if actual_gap_override is None else actual_gap_override
    explicit_only = edge.explicit_tools_only if explicit_tools_only_override is None else explicit_tools_only_override
    gap = 0.0 if config.tools.default_latency_seconds is not None else _clip_gap(raw_gap, config)
    if not edge.tool_refs:
        return gap

    if explicit_only:
        best = gap
        for ci, ti in edge.tool_refs:
            lat = _effective_tool_latency(calls[ci].tools[ti], config, explicit_only=True)
            if lat is not None:
                best = max(best, lat)
        return best

    resolved: list[float] = []
    has_unresolved = False
    for ci, ti in edge.tool_refs:
        lat = _effective_tool_latency(calls[ci].tools[ti], config, explicit_only=False)
        if lat is None:
            has_unresolved = True
        else:
            resolved.append(lat)
    if has_unresolved:
        if edge.dst is None and raw_gap == 0.0:
            return max(resolved, default=gap)
        return gap
    return max(resolved, default=0.0)


def _trailing_edge_reaches_agent_end(
    edge: Edge,
    calls: list[CallNode],
    config: LengthPenaltyConfig,
    *,
    suppressed: bool,
) -> bool:
    """True iff trailing edge ``edge`` accounts for reaching ``agent_end`` under ``config``."""
    if edge.gap_to_agent_end <= 0.0:
        return False
    raw_gap = 0.0 if suppressed else edge.actual_gap_s
    explicit_only = edge.delegator_if_suppressed if suppressed else edge.explicit_tools_only
    if not edge.tool_refs:
        return raw_gap > 0.0 and config.tools.default_latency_seconds is None
    lats = [
        _effective_tool_latency(calls[ci].tools[ti], config, explicit_only=explicit_only) for ci, ti in edge.tool_refs
    ]
    if any(lat is not None and lat >= edge.gap_to_agent_end - 1e-6 for lat in lats):
        return True
    return raw_gap > 0.0 and any(lat is None for lat in lats)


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
    downstream: list[set[int]] = [set() for _ in range(n)]
    trailing: list[Edge] = []
    for edge in graph.edges:
        if edge.dst is None:
            if 0 <= edge.src < n:
                trailing.append(edge)
                for owner_idx, _ in edge.tool_refs:
                    if edge.src < owner_idx < n:
                        downstream[edge.src].add(owner_idx)
        elif 0 <= edge.src < edge.dst < n:
            incoming[edge.dst].append(edge)
            downstream[edge.src].add(edge.dst)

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

    # 4. Resolve config-dependent trailing-gap suppression so live/configured tool latencies
    #    agree with whether a descendant leaf actually accounts for reaching `agent_end`.
    has_non_cancelled = any(not c.is_cancelled for c in calls)
    trailing_by_owner: list[list[Edge]] = [[] for _ in range(n)]
    for edge in trailing:
        if has_non_cancelled and (
            calls[edge.src].is_cancelled
            or (edge.tool_refs and all(calls[owner_idx].is_cancelled for owner_idx, _ in edge.tool_refs))
        ):
            continue
        owner = edge.tool_refs[0][0] if edge.tool_refs else edge.src
        if 0 <= owner < n:
            trailing_by_owner[owner].append(edge)

    descendant_reaches_end = [False] * n
    reaches_end = [False] * n
    for idx in range(n - 1, -1, -1):
        desc_reaches = any(reaches_end[dst] for dst in downstream[idx])
        descendant_reaches_end[idx] = desc_reaches
        if has_non_cancelled and calls[idx].is_cancelled:
            reaches_end[idx] = desc_reaches
            continue
        self_reaches = calls[idx].reaches_agent_end or any(
            _trailing_edge_reaches_agent_end(
                edge,
                calls,
                config,
                suppressed=edge.suppress_if_descendant_reaches_end and desc_reaches,
            )
            for edge in trailing_by_owner[idx]
        )
        reaches_end[idx] = desc_reaches or self_reaches

    # 5. Critical-path completion (including trailing leaf tools; excluding dangling cancelled leaves).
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
        if edge.suppress_if_descendant_reaches_end and descendant_reaches_end[edge.src]:
            w = _edge_weight(
                edge,
                calls,
                config,
                actual_gap_override=0.0,
                explicit_tools_only_override=edge.delegator_if_suppressed,
            )
        else:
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
) -> tuple[float, TraceBudget]:
    """Compute ``(penalty, budget)`` for one trace under ``config``."""
    budget = evaluate_budget(graph, config)
    if stop_condition is not None and stop_condition in config.skip_stop_conditions:
        return 0.0, budget
    penalty = config.lambda_cost * budget.cost + config.lambda_time * budget.time
    if config.max_penalty is not None:
        penalty = min(penalty, config.max_penalty)
    return max(0.0, penalty), budget
