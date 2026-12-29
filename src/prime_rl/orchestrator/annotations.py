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
    trace_baseline,
    trace_rl_weight,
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
    return [make_update(trace.id, info={"kind": kind, **arrival}) for trace in episode.traces]


async def log_arrival(episode: EpisodeHead | list[EpisodeHead], kind: Kind, step: int) -> None:
    """Write ready records in arrival order, then their annotations. Under a trace
    sample the file monitor annotates only the traces it already wrote."""
    records, updates = [], []
    episodes = episode if isinstance(episode, list) else (episode,)
    for item in episodes:
        if (record := item.take_record()) is not None:
            records.append((item, record))
            updates.extend(stamp_arrival(item, record, kind, step))
    if not records:
        return
    await monitors.log_records(records, step, kind)
    del records
    await monitors.log_annotations(updates)


def stamp_effective_traces(trace_ids: list[str], step: int) -> list[dict[str, Any]]:
    """Ship-time annotations for effective eval traces, built from trace IDs alone."""
    now = time.time()
    info: dict[str, Any] = {"effective": True, "ship": {"step": step, "time": now}}
    return [make_update(trace_id, info=dict(info)) for trace_id in trace_ids]


def stamp_batch(episodes: list[EpisodeHead], step: int) -> list[dict[str, Any]]:
    """The updates a batched cohort adds over its arrival records: membership, the step
    it ties to, and the trace's assigned credit provenance (``advantage``,
    ``shaped_reward``, ``baseline``, ``rl_weight``) with the branches it credits; for a
    trace credited per token, each branch's advantages over its trainable tokens. These
    fields record orchestrator-assigned trace-level credit for retained effective traces,
    not final per-token loss weights after zero-advantage or staleness masking."""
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
            if (baseline := trace_baseline(trace)) is not None:
                info["baseline"] = baseline
            if (rl_weight := trace_rl_weight(trace)) is not None:
                info["rl_weight"] = rl_weight
            updates.append(make_update(trace.id, info=info, branches=branches))
    return updates
