"""Harness-agnostic fork points for rollout prefix replay.

An environment or harness emits one or more :class:`ForkPoint` entries on a
``verifiers.v1.Trace`` (via :func:`emit_fork_point`) whenever a rollout reaches
a state worth replaying in the next RL step — for example, right after context
compaction or at the end of a rollout with an appended reflection prompt.

When the orchestrator selects a fork point for step ``t + 1``, the env worker
exposes it to the forked rollout through :func:`current_fork_point`, optionally
restores a pinned sandbox checkpoint via ``restore_path``, and masks pre-fork
prefix nodes out of the training loss.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
import verifiers.v1 as vf
from pydantic import BaseModel, Field

FORK_POINTS_KEY = "prime_rl.fork_points"
"""Key in ``Trace.info`` holding the list of serialized :class:`ForkPoint` dicts."""

FORK_DEPTH_KEY = "prime_rl.fork_depth"
"""Key in ``Trace.info`` recording how many times a trace was forked (0 = fresh)."""

FORK_APPLIED_KEY = "prime_rl.fork_applied"
"""Optional boolean key in ``Trace.info`` acknowledging a message-only fork was consumed."""

FORK_PREFIX_NODES_KEY = "prime_rl.fork_prefix_nodes"
"""Internal key in ``Trace.info`` recording the number of pre-fork prefix nodes so
rollout-checkpoint resume masks only the original prefix and keeps post-fork tokens trainable."""

_current_fork_point: ContextVar[ForkPoint | None] = ContextVar("prime_rl_current_fork_point", default=None)
_fork_point_acknowledged: ContextVar[list[bool] | None] = ContextVar("prime_rl_fork_point_acknowledged", default=None)


class ForkPoint(BaseModel):
    """A point in a rollout from which a later RL step may fork a group of rollouts."""

    messages: list[dict[str, Any]] | None = None
    """Conversation prefix messages (e.g. post-compaction history or end-of-rollout + reflection prompt)."""
    snapshot: dict[str, Any] | None = None
    """Optional verifiers runtime snapshot dict so prime-rl can discard it via ``SnapshotLedger``."""
    snapshots: list[dict[str, Any]] = Field(default_factory=list)
    """Optional list of verifiers runtime snapshot dicts (preserved when ``restore`` is spilled to disk)."""
    restore_path: str | None = None
    """Optional path to a ``.restore`` file containing a ``verifiers.v1.restore`` point."""
    restore: dict[str, Any] | None = None
    """Optional inline ``verifiers.v1.restore`` point (single-trace or ``EpisodeRestorePoint``).
    Automatically spilled to ``<output_dir>/prefix_replay/<id>.restore`` by ``EnvWorker`` before
    shipping ``EpisodeHead`` over ZMQ."""
    tag: str = ""
    """Optional semantic label (e.g. ``"post_compaction"``, ``"end_of_rollout"``)."""
    prefix_nodes: int | None = None
    """Optional number of leading trace nodes belonging to the prefix (masked out of loss)."""
    depth: int = 0
    """Fork chain depth stamped on dispatch (0 = fresh, 1 = first fork, 2 = fork of fork, ...)."""
    user_message: str | None = None
    """Optional follow-up user message stamped at dispatch (from ``prefix_replay.<tag>.user_message``)
    and appended when continuing an idle/end-of-rollout checkpoint or message-only fork."""
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Optional env-specific payload forwarded to the forked rollout."""

    def all_snapshots(self) -> list[dict[str, Any]]:
        """Every verifiers runtime snapshot dict referenced by this fork point (deduplicated by id)."""
        found: dict[str, dict[str, Any]] = {}

        def _add(snap: Any) -> None:
            if isinstance(snap, dict) and isinstance(snap.get("id"), str):
                found.setdefault(snap["id"], snap)

        _add(self.snapshot)
        for snap in self.snapshots:
            _add(snap)
        if isinstance(self.restore, dict):
            for snap in self.restore.get("snapshots") or ():
                _add(snap)
            for ckpt in self.restore.get("checkpoints") or ():
                if isinstance(ckpt, dict):
                    _add(ckpt.get("snapshot"))
                    snaps = ckpt.get("snapshots")
                    if isinstance(snaps, dict):
                        for snap in snaps.values():
                            _add(snap)
                    elif isinstance(snaps, list):
                        for snap in snaps:
                            _add(snap)
        return list(found.values())


def emit_fork_point(target: vf.Trace | dict[str, Any], fork_point: ForkPoint | dict[str, Any]) -> ForkPoint:
    """Attach a :class:`ForkPoint` to a ``Trace`` (or its ``info`` dict).

    Returns the validated :class:`ForkPoint`.
    """
    fp = fork_point if isinstance(fork_point, ForkPoint) else ForkPoint.model_validate(fork_point)
    info = target if isinstance(target, dict) else target.info
    entries = info.setdefault(FORK_POINTS_KEY, [])
    entries.append(fp.model_dump(mode="json", exclude_none=True))
    return fp


def extract_fork_points(info: dict[str, Any]) -> list[ForkPoint]:
    """Parse any :class:`ForkPoint` entries stored in a trace's ``info`` dict."""
    raw = info.get(FORK_POINTS_KEY)
    if not raw:
        return []
    return [ForkPoint.model_validate(entry) for entry in raw]


def current_fork_point() -> ForkPoint | None:
    """Return the active :class:`ForkPoint` when running inside a forked rollout, else ``None``."""
    return _current_fork_point.get()


def acknowledge_fork_point() -> None:
    """Mark the active message-only :class:`ForkPoint` as consumed by the environment/harness.

    Required when a fork point has no ``restore_path`` so the worker knows the env
    rebuilt the prefix before applying :func:`mask_prefix_nodes` and stamping
    ``FORK_DEPTH_KEY``. Envs may alternatively set ``trace.info[FORK_APPLIED_KEY] = True``.
    """
    box = _fork_point_acknowledged.get()
    if box is not None:
        box[0] = True


def is_fork_point_acknowledged() -> bool:
    """Whether the active rollout acknowledged consuming its :class:`ForkPoint`."""
    box = _fork_point_acknowledged.get()
    return bool(box and box[0])


@contextmanager
def fork_point_scope(fork_point: ForkPoint | None) -> Iterator[None]:
    """Bind ``fork_point`` for the duration of a forked rollout."""
    fp_token = _current_fork_point.set(fork_point)
    ack_token = _fork_point_acknowledged.set([False])
    try:
        yield
    finally:
        _current_fork_point.reset(fp_token)
        _fork_point_acknowledged.reset(ack_token)


def mask_prefix_nodes(episode: vf.Episode, prefix_nodes: int, *, trace_id: str | None = None) -> None:
    """Zero out the loss mask on the first ``prefix_nodes`` nodes of the forked root trace.

    Pre-fork tokens are conditioned on, never trained on (``loss_mask = 0``), while
    any post-fork subagent traces remain untouched. Clears ``weight_versions`` on masked
    prefix nodes so pre-fork tokens do not count toward policy staleness.
    """
    if prefix_nodes <= 0 or not episode.traces:
        return
    targets = (
        [trace for trace in episode.traces if trace.id == trace_id] if trace_id is not None else [episode.traces[0]]
    )
    for trace in targets:
        for node in trace.nodes[:prefix_nodes]:
            if len(node.mask):
                node.mask = np.zeros(len(node.mask), dtype=bool)
            node.sampled = False
            if getattr(node, "weight_versions", None):
                node.weight_versions = []
