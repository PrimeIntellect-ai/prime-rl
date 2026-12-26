"""Turn a v1 `Trace` into training samples, in the env worker that ran it.

The trace is a message graph (`trace.nodes`); each `trace.branches` entry (a root→leaf path)
carries its own flat token sequence (`branch.token_ids` / `branch.sampled_mask` /
`branch.logprobs`), so a trainable branch yields one training sample directly. The worker keeps
each sample's columns (`prime_rl.transports.payload`); the orchestrator only ever sees references
to them, and the trainer fetches them.

Multimodal RL keeps the inline image URLs on the messages and pairs them with vLLM's expanded
image-token runs here.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import verifiers.v1 as vf

from prime_rl.transports.batch import MMImageRef, MMRefs
from prime_rl.transports.batch.types import (
    KV_MUTATION_PROGRAM_INFO_KEY,
    KV_MUTATION_PROGRAMS_INFO_KEY,
    KV_UNIT_BLOCK_SIZE_INFO_KEY,
    PAYLOAD_INFO_KEY,
    UNLABELED,
    UNVERSIONED,
)
from prime_rl.utils.logger import get_logger


def _image_urls(branch: vf.Branch) -> list[str]:
    urls: list[str] = []
    for node in branch.nodes:
        content = node.message.content
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, "type", None) == "image_url":
                urls.append(part.image_url.url)
    return urls


def _image_runs(token_types: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, token_type in enumerate([*token_types, 0]):
        if token_type == 1 and start is None:
            start = index
        elif token_type != 1 and start is not None:
            runs.append((start, index - start))
            start = None
    return runs


def _build_mm_refs(urls: list[str], token_types: list[int]) -> MMRefs | None:
    runs = _image_runs(token_types)
    if len(urls) != len(runs):
        raise ValueError(
            f"Inline image count does not match expanded placeholder runs: images={len(urls)}, runs={len(runs)}"
        )
    if not urls:
        return None
    return MMRefs(
        images=[
            MMImageRef(url=url, offset=offset, length=length) for url, (offset, length) in zip(urls, runs, strict=True)
        ]
    )


def iter_trainable_branches(trace: vf.Trace) -> Iterator[tuple[vf.Branch, np.ndarray]]:
    """Yield each branch that yields a training sample, with its trainable-token mask.

    Branches excluded by trace semantics are skipped before shared-node accounting.
    The mask is `branch.sampled_mask` except that a sampled node shared by several branches
    (a mid-trajectory fork) is trainable only in the first branch containing it; later
    branches carry its tokens as context (mask False). Branches left with no trainable
    tokens are skipped, so consumers pairing branches with `trace_to_samples` output
    (e.g. echo's observation weighting) must filter through here to stay aligned.
    """
    trained_nodes: set[int] = set()
    for branch in trace.branches:
        if not branch.trainable:
            continue
        parts: list[np.ndarray] = []
        for node in branch.nodes:
            node_mask = np.asarray(node.mask, dtype=bool)
            if node.sampled and node_mask.any() and id(node) in trained_nodes:
                parts.append(np.zeros(len(node_mask), dtype=bool))
            else:
                if node.sampled and node_mask.any():
                    trained_nodes.add(id(node))
                parts.append(node_mask)
        mask = np.concatenate(parts) if parts else np.zeros(0, dtype=bool)
        if mask.any():
            yield branch, mask


def _loss_weights(branch: vf.Branch, name: str, trained_nodes: set[int]) -> np.ndarray | None:
    """Flatten one graph-native loss stream (float32), training each shared node once."""
    parts: list[np.ndarray] = []
    for node in branch.nodes:
        node_weights = (node.loss_weights or {}).get(name)
        if node_weights is None or id(node) in trained_nodes:
            parts.append(np.zeros(len(node.token_ids), dtype=np.float32))
            continue
        if len(node_weights) != len(node.token_ids):
            raise ValueError(
                f"loss weight stream {name!r} must align with node token_ids: "
                f"got {len(node_weights)}, expected {len(node.token_ids)}"
            )
        node_weights = np.asarray(node_weights, dtype=np.float32)
        parts.append(node_weights)
        if node_weights.any():
            trained_nodes.add(id(node))
    weights = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return weights if weights.any() else None


def token_versions(branch: vf.Branch) -> np.ndarray:
    """The int32 policy version that sampled each of the branch's tokens, from the engine's
    ``weight_versions`` labels: ``UNLABELED`` on a sampled token without a step label (engines
    whose updates bypass ``/update_weights``, e.g. Dynamo), ``UNVERSIONED`` on context."""
    parts = []
    for node in branch.nodes:
        versions = np.full(len(node.token_ids), UNVERSIONED, dtype=np.int32)
        sampled = int(np.count_nonzero(node.mask)) if node.sampled else 0
        offset = len(node.mask) - sampled
        if node.weight_versions:
            for span in node.weight_versions:
                version = int(span.version) if span.version.isdigit() else UNLABELED
                versions[offset + span.start : offset + span.end] = version
        elif sampled:
            versions[offset : offset + sampled] = UNLABELED
        parts.append(versions)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)


def trainable_token_layout(trace: vf.Trace) -> dict[int, list[int]]:
    """The trainable tokens of each of the trace's training samples, by branch index: one
    count per sampled node of the branch that trains in it, in order. A sampled node shared
    by several branches trains only in the first."""
    payload = trace.info.get(PAYLOAD_INFO_KEY)
    if payload is not None and any("token_layout" in summary for summary in payload["branches"].values()):
        return {int(index): summary["token_layout"] for index, summary in payload["branches"].items()}
    layout: dict[int, list[int]] = {}
    for branch, mask in iter_trainable_branches(trace):
        counts, offset = [], 0
        for node in branch.nodes:
            count = int(np.count_nonzero(mask[offset : offset + len(node.mask)]))
            offset += len(node.mask)
            if count:
                counts.append(count)
        layout[branch.index] = counts
    return layout


@dataclass
class BranchSample:
    """One trainable branch's per-token columns, before the orchestrator's credit and
    staleness: ``mask`` marks the tokens that train, ``sampled`` every model-sampled token."""

    branch: vf.Branch
    token_ids: np.ndarray
    mask: np.ndarray
    sampled: np.ndarray
    logprobs: np.ndarray
    versions: np.ndarray
    rl_weights: np.ndarray | None
    ce_weights: np.ndarray | None
    ref_kl_weights: np.ndarray | None
    ref_logprobs: np.ndarray | None
    mm_token_type_ids: np.ndarray | None
    mm_refs: MMRefs | None
    mutation_program: str | None = None
    kv_unit_block_size: int | None = None
    branches: list[vf.Branch] | None = None


def _concat_optional_streams(
    streams: list[np.ndarray | None], lengths: list[int], dtype: np.dtype
) -> np.ndarray | None:
    if not any(s is not None for s in streams):
        return None
    parts = [
        np.asarray(s, dtype=dtype) if s is not None else np.zeros(n, dtype=dtype)
        for s, n in zip(streams, lengths, strict=True)
    ]
    return np.concatenate(parts) if parts else None


def _segment_computed_len(seg: Any) -> int:
    """Exact computed-token length of one `TurnSegment` (matches `mvcc.segment_computed_tokens`)."""
    gen_len = len(seg.generated_token_ids)
    eff_gen = (gen_len - 1) if (seg.dropped_trailing_token and gen_len > 0) else gen_len
    return len(seg.input_token_ids) + eff_gen


def _validate_mutation_program_for_sample(
    prog: Any,
    expected_tokens: int,
) -> tuple[bool, str]:
    """Validate that a `MutationProgram` matches `expected_tokens` and has an acyclic closed DAG.

    Mirrors `_build_dag_event_schedule` in `mvcc.py` (unique `(agent_id, turn_idx)` keys,
    closed fork/import refs, and Kahn's topological sort acyclicity check) so any malformed
    program is caught and logged at the orchestrator boundary instead of crashing a
    distributed trainer step.
    """
    from collections import deque

    agents = list(prog.agents) if prog.agents else []
    if not agents:
        if not prog.segments:
            return True, ""
        segs = list(prog.segments)
        seen_turns: set[int] = set()
        for s in segs:
            t_idx = int(s.turn_idx)
            if t_idx in seen_turns:
                return False, f"duplicate turn_idx={t_idx} in single-agent MutationProgram"
            seen_turns.add(t_idx)
        computed = sum(_segment_computed_len(s) for s in segs)
        if computed != expected_tokens:
            return False, f"computed_tokens={computed} != seq_len={expected_tokens}"
        return True, ""

    segs_by_key: dict[tuple[str, int], Any] = {}
    seen_agents: set[str] = set()
    computed = 0
    for a in agents:
        if a.agent_id in seen_agents:
            return False, f"duplicate agent_id {a.agent_id!r} in MutationProgram"
        seen_agents.add(a.agent_id)
        for s in a.segments:
            key = (a.agent_id, int(s.turn_idx))
            if key in segs_by_key:
                return False, f"duplicate (agent_id, turn_idx)={key} in MutationProgram"
            segs_by_key[key] = s
            computed += _segment_computed_len(s)

    if computed != expected_tokens:
        return False, f"computed_tokens={computed} != seq_len={expected_tokens}"

    for a in agents:
        if a.fork_from is not None:
            key = (a.fork_from.parent_agent_id, int(a.fork_from.parent_turn_idx))
            if key not in segs_by_key:
                return False, f"missing fork_from parent {key} for agent {a.agent_id!r}"
            for fop in a.fork_from.fork_edits:
                if fop.op == "import_span_kv" and fop.src_agent_id and fop.src_turn_idx is not None:
                    ikey = (fop.src_agent_id, int(fop.src_turn_idx))
                    if ikey not in segs_by_key:
                        return False, f"missing fork_edit import_span_kv src {ikey} for agent {a.agent_id!r}"
        for s in a.segments:
            for op in s.edits_after_turn:
                if op.op == "import_span_kv" and op.src_agent_id and op.src_turn_idx is not None:
                    ikey = (op.src_agent_id, int(op.src_turn_idx))
                    if ikey not in segs_by_key:
                        return (
                            False,
                            f"missing import_span_kv src {ikey} on agent {a.agent_id!r} turn {s.turn_idx}",
                        )

    # Mirror `_build_dag_event_schedule` Kahn's topological sort to guarantee DAG acyclicity
    def _state_event(agent_id: str, turn_idx: int, edit_count: int | None) -> tuple[Any, ...]:
        seg = segs_by_key[(agent_id, int(turn_idx))]
        ec = len(seg.edits_after_turn) if edit_count is None else int(edit_count)
        if ec <= 0:
            return ("turn", agent_id, int(turn_idx))
        return ("edit", agent_id, int(turn_idx), ec - 1)

    events: list[tuple[Any, ...]] = []
    deps: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for a in agents:
        aid = a.agent_id
        prev_ev: tuple[Any, ...] | None = None
        if a.fork_from is not None:
            fspec = a.fork_from
            f_deps = [_state_event(fspec.parent_agent_id, fspec.parent_turn_idx, fspec.parent_edit_idx)]
            for fop in fspec.fork_edits:
                if fop.op == "import_span_kv" and fop.src_agent_id and fop.src_turn_idx is not None:
                    f_deps.append(_state_event(fop.src_agent_id, fop.src_turn_idx, fop.src_edit_idx))
            fork_ev = ("fork", aid)
            events.append(fork_ev)
            deps[fork_ev] = f_deps
            prev_ev = fork_ev

        for s in a.segments:
            t_idx = int(s.turn_idx)
            turn_ev = ("turn", aid, t_idx)
            events.append(turn_ev)
            deps[turn_ev] = [prev_ev] if prev_ev is not None else []
            prev_ev = turn_ev
            for e_i, op in enumerate(s.edits_after_turn):
                e_deps = [prev_ev]
                if op.op == "import_span_kv" and op.src_agent_id and op.src_turn_idx is not None:
                    if op.src_agent_id != aid or int(op.src_turn_idx) != t_idx:
                        e_deps.append(_state_event(op.src_agent_id, op.src_turn_idx, op.src_edit_idx))
                edit_ev = ("edit", aid, t_idx, e_i)
                events.append(edit_ev)
                deps[edit_ev] = e_deps
                prev_ev = edit_ev

    indeg: dict[tuple[Any, ...], int] = {ev: 0 for ev in events}
    children: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {ev: [] for ev in events}
    for ev in events:
        for d in deps[ev]:
            if d in indeg:
                indeg[ev] += 1
                children[d].append(ev)

    ready = deque([ev for ev in events if indeg[ev] == 0])
    visited = 0
    while ready:
        cur = ready.popleft()
        visited += 1
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if visited != len(events):
        return False, "cycle detected in multi-agent MutationProgram DAG"

    return True, ""


def _copack_dag_samples(
    trace: vf.Trace,
    *,
    branch_entries: list[tuple[vf.Branch, np.ndarray]],
    kv_prog_json: str | dict,
    kv_unit_block_size: int | None,
    trained_loss_nodes: dict[str, set[int]],
) -> list[BranchSample] | None:
    """Co-pack KV-connected multi-agent branches into one `BranchSample` per connected component.

    Returns `None` if `kv_prog_json` has no cross-agent KV edges (caller falls back to
    independent per-branch samples, i.e. Level 1 isolated mode).
    """
    import json as _json

    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram

    prog_str = _json.dumps(kv_prog_json) if isinstance(kv_prog_json, dict) else kv_prog_json
    try:
        prog = MutationProgram.from_json(prog_str)
    except Exception:
        return None
    if not prog.is_multi_agent():
        return None

    # Build undirected adjacency for KV-connected components
    agent_ids = [a.agent_id for a in prog.agents]
    adj: dict[str, set[str]] = {aid: set() for aid in agent_ids}
    has_cross_edge = False
    for a in prog.agents:
        if a.fork_from is not None and a.fork_from.parent_agent_id in adj:
            p = a.fork_from.parent_agent_id
            adj[a.agent_id].add(p)
            adj[p].add(a.agent_id)
            has_cross_edge = True
        for seg in a.segments:
            for op in seg.edits_after_turn:
                if op.op == "import_span_kv" and op.src_agent_id and op.src_agent_id in adj:
                    if op.src_agent_id != a.agent_id:
                        adj[a.agent_id].add(op.src_agent_id)
                        adj[op.src_agent_id].add(a.agent_id)
                        has_cross_edge = True
        if a.fork_from is not None:
            for fop in a.fork_from.fork_edits:
                if fop.op == "import_span_kv" and fop.src_agent_id and fop.src_agent_id in adj:
                    if fop.src_agent_id != a.agent_id:
                        adj[a.agent_id].add(fop.src_agent_id)
                        adj[fop.src_agent_id].add(a.agent_id)
                        has_cross_edge = True

    if not has_cross_edge:
        return None

    # Map each branch_index to (branch, mask)
    by_bidx: dict[int, tuple[vf.Branch, np.ndarray]] = {b.index: (b, m) for b, m in branch_entries}
    # Map each agent_id to its branch_index
    agent_to_bidx: dict[str, int] = {}
    used_bidx: set[int] = set()
    for a in prog.agents:
        if a.branch_index is not None and int(a.branch_index) in by_bidx:
            agent_to_bidx[a.agent_id] = int(a.branch_index)
            used_bidx.add(int(a.branch_index))
    # Fallback matching by exact token count + Turn-0 prefix if branch_index wasn't stamped
    remaining = [(b.index, b) for b, _ in branch_entries if b.index not in used_bidx]
    for a in prog.agents:
        if a.agent_id in agent_to_bidx or not a.segments:
            continue
        first_in = a.segments[0].input_token_ids
        expected_len = sum(_segment_computed_len(s) for s in a.segments)
        for bidx, br in remaining:
            if bidx in used_bidx:
                continue
            btoks = br.token_ids.tolist() if hasattr(br.token_ids, "tolist") else list(br.token_ids)
            if len(btoks) == expected_len and len(btoks) >= len(first_in) and btoks[: len(first_in)] == first_in:
                agent_to_bidx[a.agent_id] = bidx
                used_bidx.add(bidx)
                break

    # Partition agents into connected components preserving declaration order
    visited: set[str] = set()
    components: list[list[str]] = []
    for aid in agent_ids:
        if aid in visited:
            continue
        comp_set: set[str] = set()
        stack = [aid]
        while stack:
            cur = stack.pop()
            if cur in comp_set:
                continue
            comp_set.add(cur)
            for nb in adj[cur]:
                if nb not in comp_set:
                    stack.append(nb)
        visited.update(comp_set)
        components.append([x for x in agent_ids if x in comp_set])

    agents_by_id = {a.agent_id: a for a in prog.agents}
    samples: list[BranchSample] = []
    for comp in components:
        comp_agents = [agents_by_id[aid] for aid in comp if aid in agent_to_bidx]
        if not comp_agents:
            continue
        if len(comp_agents) != len(comp):
            missing = [aid for aid in comp if aid not in agent_to_bidx]
            get_logger().error(
                f"Dropping incomplete KV DAG component on trace={trace.id} "
                f"(stop={trace.stop_condition}, branches={len(trace.branches)}): "
                f"missing branch mapping for agents={missing} in component={comp}"
            )
            continue
        comp_branches = [by_bidx[agent_to_bidx[a.agent_id]] for a in comp_agents]
        lengths = [len(b.token_ids) for b, _ in comp_branches]

        tok_ids = np.concatenate([np.asarray(b.token_ids, dtype=np.int32) for b, _ in comp_branches])
        mask = np.concatenate([m for _, m in comp_branches])
        logprobs = np.concatenate([np.asarray(b.logprobs, dtype=np.float32) for b, _ in comp_branches])
        ref_lps = _concat_optional_streams(
            [b.reference_logprobs for b, _ in comp_branches], lengths, np.dtype(np.float32)
        )
        rl_streams = [_loss_weights(b, "rl", trained_loss_nodes["rl"]) for b, _ in comp_branches]
        rl_w = (
            np.concatenate([
                stream if stream is not None else member_mask.astype(np.float32)
                for stream, (_, member_mask) in zip(rl_streams, comp_branches, strict=True)
            ])
            if any(stream is not None for stream in rl_streams)
            else None
        )
        ce_w = _concat_optional_streams(
            [_loss_weights(b, "ce", trained_loss_nodes["ce"]) for b, _ in comp_branches],
            lengths,
            np.dtype(np.float32),
        )
        kl_w = _concat_optional_streams(
            [_loss_weights(b, "ref_kl", trained_loss_nodes["ref_kl"]) for b, _ in comp_branches],
            lengths,
            np.dtype(np.float32),
        )
        comp_prog = MutationProgram(
            rollout_id=prog.rollout_id,
            agents=comp_agents,
            metadata=dict(prog.metadata),
            detach_cross_agent_kv=prog.detach_cross_agent_kv,
        )
        ok, reason = _validate_mutation_program_for_sample(comp_prog, len(tok_ids))
        if not ok:
            get_logger().error(
                f"Dropping mismatched KV DAG sample on trace={trace.id} "
                f"branch={comp_branches[0][0].index} (stop={trace.stop_condition}, "
                f"branches={len(trace.branches)}, comp={comp}): {reason}"
            )
            continue
        samples.append(
            BranchSample(
                branch=comp_branches[0][0],
                branches=[b for b, _ in comp_branches],
                token_ids=tok_ids,
                mask=mask,
                logprobs=logprobs,
                sampled=np.concatenate([b.sampled_mask for b, _ in comp_branches]),
                versions=np.concatenate([token_versions(b) for b, _ in comp_branches]),
                ref_logprobs=ref_lps,
                mm_refs=None,
                mm_token_type_ids=None,
                rl_weights=rl_w,
                ce_weights=ce_w,
                ref_kl_weights=kl_w,
                mutation_program=comp_prog.to_json(),
                kv_unit_block_size=int(kv_unit_block_size) if kv_unit_block_size is not None else None,
            )
        )

    return samples


def trace_to_samples(trace: vf.Trace) -> list[BranchSample]:
    """One sample per trainable branch: the branch's flat token sequence, ``mask`` marking the
    trainable (model-sampled) tokens; the context tokens between completions stay masked out.
    A branch carrying images gets raw image refs paired with expanded placeholder ranges and
    ``mm_token_type_ids``. Branches with no sampled tokens yield nothing."""
    import json as _json

    samples: list[BranchSample] = []
    kv_progs_by_branch = trace.info.get(KV_MUTATION_PROGRAMS_INFO_KEY) or {}
    kv_prog_default = trace.info.get(KV_MUTATION_PROGRAM_INFO_KEY)
    kv_unit_block_size = trace.info.get(KV_UNIT_BLOCK_SIZE_INFO_KEY)
    trained_loss_nodes: dict[str, set[int]] = {"rl": set(), "ce": set(), "ref_kl": set()}
    branch_entries = list(iter_trainable_branches(trace))

    if kv_prog_default is not None and len(branch_entries) > 1:
        copacked = _copack_dag_samples(
            trace,
            branch_entries=branch_entries,
            kv_prog_json=kv_prog_default,
            kv_unit_block_size=int(kv_unit_block_size) if kv_unit_block_size is not None else None,
            trained_loss_nodes=trained_loss_nodes,
        )
        if copacked is not None:
            return copacked

    # Parse `kv_prog_default` once if present so we can detect multi-agent DAG programs
    # and never accidentally attach a multi-agent DAG onto a single branch.
    parsed_default_prog = None
    if kv_prog_default is not None:
        try:
            from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram

            default_str = _json.dumps(kv_prog_default) if isinstance(kv_prog_default, dict) else kv_prog_default
            if isinstance(default_str, str):
                parsed_default_prog = MutationProgram.from_json(default_str)
        except Exception:
            parsed_default_prog = None

    for branch, mask in branch_entries:
        token_ids = branch.token_ids
        mm_token_type_ids: np.ndarray | None = None
        mm_refs: MMRefs | None = None
        image_urls = _image_urls(branch)
        if image_urls:
            mm_token_type_ids = branch.mm_token_type_ids
            if mm_token_type_ids is None:
                raise ValueError("Inline images have no expanded multimodal prompt tokens")
            mm_refs = _build_mm_refs(image_urls, mm_token_type_ids)
        bkey = str(branch.index)
        if bkey in kv_progs_by_branch:
            raw_prog = kv_progs_by_branch[bkey]
        elif parsed_default_prog is not None and parsed_default_prog.is_multi_agent():
            # Never fall back to a multi-agent DAG on a single branch; check if a standalone
            # agent in the DAG uniquely matches this branch without cross-agent edges.
            matched_agent = next(
                (a for a in parsed_default_prog.agents if a.branch_index == branch.index),
                None,
            )
            if matched_agent is not None:
                from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram

                raw_prog = MutationProgram(
                    rollout_id=parsed_default_prog.rollout_id,
                    agents=[matched_agent],
                    metadata=dict(parsed_default_prog.metadata),
                    detach_cross_agent_kv=parsed_default_prog.detach_cross_agent_kv,
                ).to_json()
            else:
                get_logger().error(
                    f"Dropping single-branch sample on trace={trace.id} branch={branch.index}: "
                    f"missing from kv_mutation_programs (keys={sorted(kv_progs_by_branch.keys())}) "
                    f"and default program is multi-agent (agents={[a.agent_id for a in parsed_default_prog.agents]}, "
                    f"stop={trace.stop_condition}, branches={len(trace.branches)})"
                )
                continue
        else:
            raw_prog = kv_prog_default

        if isinstance(raw_prog, dict):
            mutation_program = _json.dumps(raw_prog)
        elif isinstance(raw_prog, str):
            mutation_program = raw_prog
        else:
            mutation_program = None

        if mutation_program is not None:
            from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram

            try:
                parsed_prog = MutationProgram.from_json(mutation_program)
                ok, reason = _validate_mutation_program_for_sample(parsed_prog, len(token_ids))
            except Exception as exc:
                ok, reason = False, f"invalid JSON: {exc}"
            if not ok:
                get_logger().error(
                    f"Dropping mismatched KV sample on trace={trace.id} branch={branch.index} "
                    f"(stop={trace.stop_condition}, branches={len(trace.branches)}, "
                    f"by_branch_keys={sorted(kv_progs_by_branch.keys())}): {reason}"
                )
                continue

        samples.append(
            BranchSample(
                branch=branch,
                token_ids=branch.token_ids,
                mask=mask,
                sampled=branch.sampled_mask,
                logprobs=branch.logprobs,
                versions=token_versions(branch),
                rl_weights=_loss_weights(branch, "rl", trained_loss_nodes["rl"]),
                ce_weights=_loss_weights(branch, "ce", trained_loss_nodes["ce"]),
                ref_kl_weights=_loss_weights(branch, "ref_kl", trained_loss_nodes["ref_kl"]),
                ref_logprobs=branch.reference_logprobs,
                mm_token_type_ids=mm_token_type_ids,
                mm_refs=mm_refs,
                mutation_program=mutation_program,
                kv_unit_block_size=int(kv_unit_block_size) if kv_unit_block_size is not None else None,
            )
        )
    if not samples:
        get_logger().warning(
            f"No trainable samples (error={trace.has_error}, stop={trace.stop_condition}, num_turns={trace.num_turns})."
        )
    return samples
