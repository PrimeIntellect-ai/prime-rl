"""Lightweight, JSON-serializable MutationProgram for deterministic RL replay.

Instead of shipping gigabytes of mutated KV tensors from vLLM rollout workers to the
RL trainer, each rollout records a tiny serialized `MutationProgram` (typically <2 KB)
capturing the exact sequence of turns, generated tokens, rollout logprobs, and
deterministic KV-edit operations applied between turns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

MutationOpType = Literal[
    "scale_kv",
    "affine_kv",
    "copy_span_kv",
    "import_span_kv",
    "evict_blocks",
    "evict_and_compact_tokens",
]


@dataclass
class MutationOp:
    """One deterministic, replayable KV-cache edit operation."""

    op: MutationOpType
    scope: str = "all_attn"
    positions: list[int] | None = None
    blocks: list[int] | None = None
    layer_ids: list[int] | None = None
    passes: list[int] | None = None
    heads: list[int] | None = None
    # Parameters for scale / affine / copy_span / import_span ops
    k_scale: float = 1.0
    v_scale: float = 1.0
    k_bias: float = 0.0
    v_bias: float = 0.0
    src_positions: list[int] | None = None
    alpha: float = 1.0
    # Cross-agent / snapshot provenance for `import_span_kv`
    src_agent_id: str | None = None
    src_turn_idx: int | None = None
    src_edit_idx: int | None = None
    src_snapshot_id: str | None = None
    append: bool = False

    # First physically resident slot for (source before, destination
    # before, destination after). Absent on pre-window-metadata journals.
    swa_starts: list[int] | None = None
    sconv_starts: list[int] | None = None
    # [K/V shards, hidden stream shards]. Only needed for rank-local
    # head selectors on Inkling's packed short-convolution cache.
    sconv_tp_layout: list[int] | None = None

    def record_layout(self, details: dict[str, Any]) -> None:
        """Snapshot the physical cache layout returned for this operation."""
        for name in ("swa_starts", "sconv_starts", "sconv_tp_layout"):
            setattr(self, name, list(details[name]) if name in details else None)
        self._validate_layout()

    def __post_init__(self) -> None:
        if self.op not in get_args(MutationOpType):
            raise ValueError(f"Unknown KV operation: {self.op!r}")
        if self.scope not in ("all_attn", "swa_attn", "full_attn", "sconv", "all"):
            raise ValueError(f"Unknown KV scope: {self.scope!r}")
        self._validate_layout()

    def _validate_layout(self) -> None:
        for starts in (self.swa_starts, self.sconv_starts):
            if starts is not None and (
                not isinstance(starts, list) or len(starts) != 3 or any(type(i) is not int or i < 0 for i in starts)
            ):
                raise ValueError("Cache residency must be three nonnegative token offsets")
        layout = self.sconv_tp_layout
        if layout is not None and (
            not isinstance(layout, list) or len(layout) != 2 or any(type(i) is not int or i < 1 for i in layout)
            or layout[1] not in (1, layout[0])
        ):
            raise ValueError("Invalid short-convolution tensor-parallel layout")

    def to_dict(self) -> dict[str, Any]:
        # All vector fields are flat lists of integers. Preserve snapshot
        # semantics without walking every position through dataclasses.asdict.
        result = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None and name in ("swa_starts", "sconv_starts", "sconv_tp_layout"):
                continue
            result[name] = value.copy() if isinstance(value, list) else value
        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MutationOp":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ForkSpec:
    """Describes a CoW fork edge from a parent agent's parked KV state (plus optional pre-spawn edits)."""

    parent_agent_id: str
    # Fork snapshot was taken immediately after `parent_turn_idx` and its first `parent_edit_idx`
    # committed edits (`None` means after all edits in `parent_turn_idx.edits_after_turn`).
    parent_turn_idx: int
    parent_edit_idx: int | None = None
    # Exact edits committed to the editable CoW snapshot before the child's Turn 0.
    fork_edits: list[MutationOp] = field(default_factory=list)
    snapshot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_agent_id": self.parent_agent_id,
            "parent_turn_idx": int(self.parent_turn_idx),
            "parent_edit_idx": self.parent_edit_idx,
            "fork_edits": [e.to_dict() for e in self.fork_edits],
            "snapshot_id": self.snapshot_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ForkSpec":
        return cls(
            parent_agent_id=str(d["parent_agent_id"]),
            parent_turn_idx=int(d["parent_turn_idx"]),
            parent_edit_idx=d.get("parent_edit_idx"),
            fork_edits=[MutationOp.from_dict(x) for x in d.get("fork_edits", [])],
            snapshot_id=d.get("snapshot_id"),
        )


@dataclass
class AgentTraceProgram:
    """Per-agent KV timeline inside a multi-agent rollout DAG."""

    agent_id: str
    branch_index: int | None = None
    fork_from: ForkSpec | None = None
    segments: list[TurnSegment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "branch_index": self.branch_index,
            "fork_from": self.fork_from.to_dict() if self.fork_from is not None else None,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentTraceProgram":
        raw_fork = d.get("fork_from")
        return cls(
            agent_id=str(d["agent_id"]),
            branch_index=d.get("branch_index"),
            fork_from=ForkSpec.from_dict(raw_fork) if isinstance(raw_fork, dict) else None,
            segments=[TurnSegment.from_dict(s) for s in d.get("segments", [])],
        )


@dataclass
class TurnSegment:
    """One turn in a multi-turn rollout, plus any KV edits applied immediately after it."""

    turn_idx: int
    # Tokens appended to the session to start this turn (prompt on turn 0, tool/user delta on turn >=1)
    input_token_ids: list[int]
    # Tokens sampled by the rollout policy on this turn (excluding EOS if not included, or exact generated ids)
    generated_token_ids: list[int]
    # Exact per-token rollout logprobs for `generated_token_ids`
    rollout_logprobs: list[float]
    # Whether Turn `turn_idx` ended on a stop/EOS token that vLLM's `_update_request_as_session` drops
    dropped_trailing_token: bool = True
    # Deterministic KV edits executed while parked after this turn (before turn_idx + 1)
    edits_after_turn: list[MutationOp] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "input_token_ids": list(self.input_token_ids),
            "generated_token_ids": list(self.generated_token_ids),
            "rollout_logprobs": list(self.rollout_logprobs),
            "dropped_trailing_token": self.dropped_trailing_token,
            "edits_after_turn": [e.to_dict() for e in self.edits_after_turn],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TurnSegment":
        d2 = dict(d)
        d2["edits_after_turn"] = [MutationOp.from_dict(x) for x in d.get("edits_after_turn", [])]
        return cls(**d2)


@dataclass
class MutationProgram:
    """Complete serialized rollout trajectory + deterministic KV-mutation program (chain or multi-agent DAG)."""

    rollout_id: str
    segments: list[TurnSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    agents: list[AgentTraceProgram] = field(default_factory=list)
    detach_cross_agent_kv: bool = False

    def is_multi_agent(self) -> bool:
        return bool(self.agents)

    def to_json(self) -> str:
        payload: dict[str, Any] = {
            "rollout_id": self.rollout_id,
            "segments": [s.to_dict() for s in self.segments],
            "metadata": self.metadata,
        }
        if self.agents:
            payload["agents"] = [a.to_dict() for a in self.agents]
        if self.detach_cross_agent_kv:
            payload["detach_cross_agent_kv"] = True
        return json.dumps(payload, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> "MutationProgram":
        import msgspec

        try:
            data = msgspec.json.decode(payload)
        except msgspec.DecodeError:
            # Older journals can contain non-standard -Infinity log probabilities.
            data = json.loads(payload)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MutationProgram":
        return cls(
            rollout_id=d["rollout_id"],
            segments=[TurnSegment.from_dict(s) for s in d.get("segments", [])],
            metadata=d.get("metadata", {}),
            agents=[AgentTraceProgram.from_dict(a) for a in d.get("agents", [])],
            detach_cross_agent_kv=bool(d.get("detach_cross_agent_kv", False)),
        )

    def unsafe_cuts(self) -> list[tuple[int, int]]:
        """Open intervals where a prefix would keep a KV reader but cut off its producer.

        A co-packed parent can import from a child serialized *after* the parent.
        A cut exactly at a turn boundary retains its tokens but strips its edits.
        """
        if not self.agents:
            return []
        ends: dict[tuple[str, int], tuple[int, int]] = {}
        reads: list[tuple[int, str, int, int | None]] = []

        def add_imports(offset: int, ops: list[MutationOp]) -> None:
            for op in ops:
                if op.op == "import_span_kv" and op.src_agent_id is not None and op.src_turn_idx is not None:
                    reads.append((offset, op.src_agent_id, int(op.src_turn_idx), op.src_edit_idx))

        offset = 0
        for agent in self.agents:
            if fork := agent.fork_from:
                reads.append((offset, fork.parent_agent_id, int(fork.parent_turn_idx), fork.parent_edit_idx))
                add_imports(offset, fork.fork_edits)
            for seg in agent.segments:
                offset += segment_computed_length(seg)
                ends[(agent.agent_id, int(seg.turn_idx))] = (offset, len(seg.edits_after_turn))
                add_imports(offset, seg.edits_after_turn)

        intervals: set[tuple[int, int]] = set()
        for reader_start, producer, turn, count in reads:
            end, edits = ends[(producer, turn)]
            required = min(offset, end + int((edits if count is None else int(count)) > 0))
            if reader_start + 1 < required:
                intervals.add((reader_start, required))
        # Descending starts let a single pass walk back transitive dependencies.
        return sorted(intervals, reverse=True)

    def truncate(self, max_tokens: int) -> "MutationProgram":
        """Return the largest causally closed prefix up to max_tokens."""
        if self.agents:
            total = sum(segment_computed_length(seg) for a in self.agents for seg in a.segments)
            if max_tokens >= total:
                # A final producer's edits can still be read by earlier packed agents.
                from copy import deepcopy

                return deepcopy(self)
            max_tokens = safe_kv_cut(max_tokens, self.unsafe_cuts())
        if max_tokens <= 0:
            return MutationProgram(
                rollout_id=self.rollout_id,
                segments=[],
                metadata=dict(self.metadata),
                agents=[],
                detach_cross_agent_kv=self.detach_cross_agent_kv,
            )

        def _truncate_seg(seg: TurnSegment, remaining: int) -> tuple[TurnSegment, int, bool]:
            n_in = len(seg.input_token_ids)
            n_gen_raw = len(seg.generated_token_ids)
            n_gen_comp = n_gen_raw - 1 if (seg.dropped_trailing_token and n_gen_raw > 0) else n_gen_raw
            seg_len = n_in + n_gen_comp
            if seg_len <= remaining:
                is_exact_end = seg_len == remaining
                kept = TurnSegment(
                    turn_idx=seg.turn_idx,
                    input_token_ids=list(seg.input_token_ids),
                    generated_token_ids=list(seg.generated_token_ids),
                    rollout_logprobs=list(seg.rollout_logprobs),
                    dropped_trailing_token=seg.dropped_trailing_token,
                    edits_after_turn=[] if is_exact_end else list(seg.edits_after_turn),
                )
                return kept, remaining - seg_len, is_exact_end
            # Truncate strictly inside this segment
            if remaining <= n_in:
                kept = TurnSegment(
                    turn_idx=seg.turn_idx,
                    input_token_ids=list(seg.input_token_ids[:remaining]),
                    generated_token_ids=[],
                    rollout_logprobs=[],
                    dropped_trailing_token=False,
                    edits_after_turn=[],
                )
            else:
                keep_gen = remaining - n_in
                kept = TurnSegment(
                    turn_idx=seg.turn_idx,
                    input_token_ids=list(seg.input_token_ids),
                    generated_token_ids=list(seg.generated_token_ids[:keep_gen]),
                    rollout_logprobs=list(seg.rollout_logprobs[:keep_gen]),
                    dropped_trailing_token=False,
                    edits_after_turn=[],
                )
            return kept, 0, True

        remaining = int(max_tokens)
        if not self.is_multi_agent():
            new_segs: list[TurnSegment] = []
            for seg in self.segments:
                if remaining <= 0:
                    break
                kept, remaining, hit_cut = _truncate_seg(seg, remaining)
                new_segs.append(kept)
                if hit_cut:
                    break
            return MutationProgram(
                rollout_id=self.rollout_id,
                segments=new_segs,
                metadata=dict(self.metadata),
                agents=[],
                detach_cross_agent_kv=self.detach_cross_agent_kv,
            )

        new_agents: list[AgentTraceProgram] = []
        for agent in self.agents:
            if remaining <= 0:
                break
            a_segs: list[TurnSegment] = []
            hit_cut = False
            for seg in agent.segments:
                if remaining <= 0:
                    break
                kept, remaining, hit_cut = _truncate_seg(seg, remaining)
                a_segs.append(kept)
                if hit_cut:
                    break
            if a_segs:
                new_agents.append(
                    AgentTraceProgram(
                        agent_id=agent.agent_id,
                        branch_index=agent.branch_index,
                        fork_from=agent.fork_from,
                        segments=a_segs,
                    )
                )
            if hit_cut:
                break

        return MutationProgram(
            rollout_id=self.rollout_id,
            segments=[],
            metadata=dict(self.metadata),
            agents=new_agents,
            detach_cross_agent_kv=self.detach_cross_agent_kv,
        )

    def serialized_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))


def safe_kv_cut(length: int, intervals: list[tuple[int, int]]) -> int:
    """Find a closed prefix from the descending intervals returned by unsafe_cuts."""
    for start, required in intervals:
        if start < length < required:
            length = start
    return length


def segment_computed_length(seg: TurnSegment) -> int:
    n = len(seg.generated_token_ids)
    return len(seg.input_token_ids) + n - int(seg.dropped_trailing_token and n > 0)


def program_agents(prog: MutationProgram) -> list[AgentTraceProgram]:
    """Normalize a single-agent or multi-agent `MutationProgram` into a list of `AgentTraceProgram`s."""
    if prog.agents:
        return list(prog.agents)
    agent_id = str(prog.metadata.get("agent_id", "root"))
    return [AgentTraceProgram(agent_id=agent_id, segments=list(prog.segments))]


def program_computed_length(prog: MutationProgram) -> int:
    """Return total computed tokens across all segments of a single- or multi-agent `MutationProgram`."""
    return sum(segment_computed_length(seg) for agent in program_agents(prog) for seg in agent.segments)


def build_event_schedule(
    prog: MutationProgram,
    base: int,
    sl: int,
    *,
    allow_padding: bool = True,
) -> tuple[
    list[tuple[Any, ...]],
    dict[tuple[str, int], tuple[int, int, int]],
    dict[str, AgentTraceProgram],
    dict[tuple[str, int], TurnSegment],
    int,
]:
    """Topologically order all fork/turn/edit events for one packed rollout DAG.

    Returns:
      - `ordered_events`: causal list of events:
          - `("fork", agent_id)`
          - `("turn", agent_id, turn_idx)`
          - `("edit", agent_id, turn_idx, edit_idx)`  (0-based index into `seg.edits_after_turn`)
      - `turn_layout`: `(agent_id, turn_idx) -> (tok_start, tok_end, epoch_id)`
      - `agents_by_id`: `agent_id -> AgentTraceProgram`
      - `segs_by_key`: `(agent_id, turn_idx) -> TurnSegment`
      - `num_epochs`: total distinct turn epochs in this document
    """
    from collections import deque

    agents = program_agents(prog)
    agents_by_id: dict[str, AgentTraceProgram] = {a.agent_id: a for a in agents}
    if len(agents_by_id) != len(agents):
        raise ValueError("Duplicate agent id in MutationProgram")
    segs_by_key: dict[tuple[str, int], TurnSegment] = {}
    turn_layout: dict[tuple[str, int], tuple[int, int, int]] = {}

    tok_cursor = base
    epoch_id = 0
    for a_i, agent in enumerate(agents):
        for s_i, seg in enumerate(agent.segments):
            seg_len = segment_computed_length(seg)
            seg_start = tok_cursor
            tok_cursor += seg_len
            # Fold any trailing loss-masked padding tokens onto the final turn of the final agent
            if allow_padding and a_i == len(agents) - 1 and s_i == len(agent.segments) - 1 and tok_cursor < base + sl:
                tok_cursor = base + sl
            key = (agent.agent_id, int(seg.turn_idx))
            if key in segs_by_key:
                raise ValueError(f"Duplicate turn in MutationProgram: {key}")
            segs_by_key[key] = seg
            turn_layout[key] = (seg_start, tok_cursor, epoch_id)
            epoch_id += 1

    if tok_cursor != base + sl:
        raise ValueError(f"MutationProgram computed_tokens={tok_cursor - base} != seq_len={sl}")

    # Helper to resolve the causal event that produces state `(agent_id, turn_idx, edit_count)`
    def _state_event(agent_id: str, turn_idx: int, edit_count: int | None) -> tuple[Any, ...]:
        seg = segs_by_key.get((agent_id, int(turn_idx)))
        if seg is None:
            raise ValueError(f"Missing checkpoint for {agent_id} turn {turn_idx}")
        ec = len(seg.edits_after_turn) if edit_count is None else int(edit_count)
        if not 0 <= ec <= len(seg.edits_after_turn):
            raise ValueError(f"Invalid edit count {ec} for {agent_id} turn {turn_idx}")
        if ec == 0:
            return ("turn", agent_id, int(turn_idx))
        return ("edit", agent_id, int(turn_idx), ec - 1)

    def _import_dependencies(op: MutationOp) -> list[tuple[Any, ...]]:
        if op.op != "import_span_kv" or (op.src_agent_id is None and op.src_turn_idx is None):
            return []
        if not op.src_agent_id or op.src_turn_idx is None:
            raise ValueError("Incomplete import_span_kv checkpoint")
        return [_state_event(op.src_agent_id, op.src_turn_idx, op.src_edit_idx)]

    events: list[tuple[Any, ...]] = []
    deps: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}

    def _add_event(ev: tuple[Any, ...], ev_deps: list[tuple[Any, ...]]) -> None:
        events.append(ev)
        deps[ev] = ev_deps

    for agent in agents:
        aid = agent.agent_id
        prev_ev: tuple[Any, ...] | None = None
        if agent.fork_from is not None:
            fspec = agent.fork_from
            f_deps = [_state_event(fspec.parent_agent_id, fspec.parent_turn_idx, fspec.parent_edit_idx)]
            for fop in fspec.fork_edits:
                f_deps.extend(_import_dependencies(fop))
            fork_ev = ("fork", aid)
            _add_event(fork_ev, f_deps)
            prev_ev = fork_ev

        for seg in agent.segments:
            t_idx = int(seg.turn_idx)
            turn_ev = ("turn", aid, t_idx)
            _add_event(turn_ev, [prev_ev] if prev_ev is not None else [])
            prev_ev = turn_ev
            for e_i, op in enumerate(seg.edits_after_turn):
                e_deps = [prev_ev]
                # A same-turn reference must point to an earlier checkpoint.
                # Leaving it out hides cycles until the trainer reads a missing KV version.
                e_deps.extend(_import_dependencies(op))
                edit_ev = ("edit", aid, t_idx, e_i)
                _add_event(edit_ev, e_deps)
                prev_ev = edit_ev

    # Kahn's topological sort (preserving declaration order among ready events)
    indeg: dict[tuple[Any, ...], int] = {ev: 0 for ev in events}
    children: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {ev: [] for ev in events}
    for ev in events:
        for d in deps[ev]:
            indeg[ev] += 1
            children[d].append(ev)

    ready = deque([ev for ev in events if indeg[ev] == 0])
    ordered: list[tuple[Any, ...]] = []
    while ready:
        cur = ready.popleft()
        ordered.append(cur)
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if len(ordered) != len(events):
        raise ValueError("Cycle detected in multi-agent MutationProgram DAG!")

    return ordered, turn_layout, agents_by_id, segs_by_key, max(1, epoch_id)
