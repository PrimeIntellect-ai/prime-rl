"""Lightweight, JSON-serializable MutationProgram for deterministic RL replay.

Instead of shipping gigabytes of mutated KV tensors from vLLM rollout workers to the
RL trainer, each rollout records a tiny serialized `MutationProgram` (typically <2 KB)
capturing the exact sequence of turns, generated tokens, rollout logprobs, and
deterministic KV-edit operations applied between turns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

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

    def to_dict(self) -> dict[str, Any]:
        # All vector fields are flat lists of integers. Preserve snapshot
        # semantics without walking every position through dataclasses.asdict.
        result = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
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

    def truncate(self, max_tokens: int) -> "MutationProgram":
        """Return a prefix copy whose total computed tokens equal ``min(total, max_tokens)``.

        Matches `mvcc.segment_computed_tokens` accounting so that when `prepare_sample`
        truncates a packed `TrainingSample` to `seq_len`, the `MutationProgram` stays
        aligned with `len(input_ids)` and only retains KV edits strictly before the cut.
        """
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
        kept_keys: set[tuple[str, int]] = set()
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
                kept_keys.add((agent.agent_id, int(kept.turn_idx)))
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

        # Drop any cross-agent import_span_kv edits referencing turns pruned by truncation
        for agent in new_agents:
            for seg in agent.segments:
                if seg.edits_after_turn:
                    seg.edits_after_turn = [
                        op
                        for op in seg.edits_after_turn
                        if not (
                            op.op == "import_span_kv"
                            and op.src_agent_id is not None
                            and op.src_turn_idx is not None
                            and (op.src_agent_id, int(op.src_turn_idx)) not in kept_keys
                        )
                    ]

        return MutationProgram(
            rollout_id=self.rollout_id,
            segments=[],
            metadata=dict(self.metadata),
            agents=new_agents,
            detach_cross_agent_kv=self.detach_cross_agent_kv,
        )

    def serialized_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))
