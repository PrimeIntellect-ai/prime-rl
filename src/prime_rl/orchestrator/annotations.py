"""What the orchestrator knows about an episode, recorded as it learns it.

An episode is serialized once, by the env worker that ran it, so a trace's later facts cannot
be implied by where its record sits. The worker stamps the kind of work and the step that
dispatched it; what the orchestrator learns later becomes an append-only update the reader
folds back on: when the episode came back, and what a batch adds when it takes the episode.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from prime_rl import monitors
from prime_rl.monitors.base import Kind
from prime_rl.monitors.file.traces.update import make_update
from prime_rl.orchestrator.credit import (
    branch_token_advantages,
    trace_advantage,
    trace_length_penalty,
    trace_shaped_reward,
)

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, EpisodeRecord


def stamp_arrival(episode: EpisodeHead, record: EpisodeRecord | None, kind: Kind, step: int) -> list[dict[str, Any]]:
    """Stamp when an episode's traces came back, and at which step: into its record's index
    row, and as updates over its record."""
    arrival = {"arrival": {"step": step, "time": time.time()}}
    if record is not None:
        for trace in record.index.get("traces") or []:
            trace["info"] = {**(trace.get("info") or {}), **arrival}
    return [
        make_update(trace.id, info={"kind": kind, **arrival, "span": trace.span, "call_time": trace.call_time})
        for trace in episode.traces
    ]


async def log_arrival(episode: EpisodeHead, kind: Kind, step: int) -> None:
    """Log an arrived episode's record, stamped with its arrival, then the arrival's updates
    over it. The record goes first: under a trace sample, the file monitor annotates only the
    traces it wrote. An episode no monitor keeps a record of has nothing to annotate."""
    record = episode.take_record()
    if record is None:
        return
    updates = stamp_arrival(episode, record, kind, step)
    await monitors.log_records([(episode, record)], step, kind)
    await monitors.log_annotations(updates)


def stamp_effective_traces(trace_ids: list[str], step: int) -> list[dict[str, Any]]:
    """Ship-time annotations for effective eval traces, built from trace IDs alone."""
    now = time.time()
    info: dict[str, Any] = {"effective": True, "ship": {"step": step, "time": now}}
    return [make_update(trace_id, info=dict(info)) for trace_id in trace_ids]


def stamp_batch(episodes: list[EpisodeHead], step: int) -> list[dict[str, Any]]:
    """The updates a batched cohort adds over its arrival records: membership, the step
    it ties to, and the trace's advantage with the branches it credits; for a trace credited
    per token, each branch's advantages over its trainable tokens."""
    now = time.time()
    updates = []
    for episode in episodes:
        for trace in episode.traces:
            info: dict[str, Any] = {"effective": True, "ship": {"step": step, "time": now}}
            branches = {}
            if (advantage := trace_advantage(trace)) is not None:
                info["advantage"] = advantage
                info["advantage_branches"] = trace.trainable_branches
                if (values := branch_token_advantages(trace)) is not None:
                    branches = {branch: {"token_advantages": v} for branch, v in values.items()}
            if (shaped_reward := trace_shaped_reward(trace)) is not None:
                info["shaped_reward"] = shaped_reward
            if (length_penalty := trace_length_penalty(trace)) is not None:
                info["length_penalty"] = length_penalty
            updates.append(make_update(trace.id, info=info, branches=branches))
    return updates
