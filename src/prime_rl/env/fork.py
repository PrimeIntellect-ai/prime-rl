"""Harness-agnostic fork points for rollout prefix replay.

An environment or harness emits one or more :class:`ForkPoint` entries on a
``verifiers.v1.Trace`` (via :func:`emit_fork_point` or a durable pinned
``verifiers.v1.trace.Checkpoint`` carrying ``session["fork_tag"]``) whenever a
rollout reaches a state worth replaying in the next RL step — for example, right
after context compaction or at the end of a rollout with an appended reflection
prompt.

When the orchestrator selects a fork point for step ``t + 1``, the env worker
restores its checkpoint via ``restore_path``, injects any configured
``user_message`` into idle checkpoint sessions, and masks pre-fork prefix nodes
out of the training loss.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import verifiers.v1 as vf
from pydantic import BaseModel, Field, PrivateAttr

from prime_rl.env.encoding import unpack
from prime_rl.utils.pathing import confined, save_root

FORK_POINTS_KEY = "prime_rl.fork_points"
"""Key in ``Trace.info`` holding the list of serialized :class:`ForkPoint` dicts."""

FORK_DEPTH_KEY = "prime_rl.fork_depth"
"""Key in ``Trace.info`` recording how many times a trace was forked (0 = fresh)."""

FORK_PREFIX_NODES_KEY = "prime_rl.fork_prefix_nodes"
"""Internal key in ``Trace.info`` recording the number of pre-fork prefix nodes so
rollout-checkpoint resume masks only the original prefix and keeps post-fork tokens trainable."""


def _extract_restore_snapshots(point: Any, add: Callable[[Any], None]) -> None:
    """Recursively collect snapshot dicts from a single-trace or episode restore payload."""
    if not isinstance(point, dict):
        return
    snaps = point.get("snapshots")
    if isinstance(snaps, dict):
        for snap in snaps.values():
            add(snap)
    elif isinstance(snaps, list):
        for snap in snaps:
            add(snap)
    for ckpt in point.get("checkpoints") or ():
        if isinstance(ckpt, dict):
            add(ckpt.get("snapshot"))
            ckpt_snaps = ckpt.get("snapshots")
            if isinstance(ckpt_snaps, dict):
                for snap in ckpt_snaps.values():
                    add(snap)
            elif isinstance(ckpt_snaps, list):
                for snap in ckpt_snaps:
                    add(snap)
    for call in point.get("calls") or ():
        if isinstance(call, dict):
            _extract_restore_snapshots(call.get("trace"), add)


def _read_restore_file_snapshots(restore_path: str) -> list[dict[str, Any]]:
    """Best-effort extraction of snapshot dicts stored inside a confined local ``.restore`` file.

    Requires ``save_root()`` to be set (the worker run directory) so untrusted ``restore_path``
    values received by an orchestrator without a save root never open arbitrary local files.
    """
    try:
        path = confined(restore_path)
        if path.suffix != ".restore" or not path.is_file():
            return []
        saved = unpack(path.read_bytes())
    except Exception:  # noqa: BLE001 - missing/unreadable/out-of-root file yields no extra refs
        return []
    point = saved.get("restore") if isinstance(saved, dict) and isinstance(saved.get("restore"), dict) else saved
    found: dict[str, dict[str, Any]] = {}

    def _add(snap: Any) -> None:
        if isinstance(snap, dict) and isinstance(snap.get("id"), str):
            found.setdefault(snap["id"], snap)

    _extract_restore_snapshots(point, _add)
    return list(found.values())


class ForkPoint(BaseModel):
    """A point in a rollout from which a later RL step may fork a group of rollouts."""

    snapshot: dict[str, Any] | None = None
    """Optional verifiers runtime snapshot dict so prime-rl can discard it via ``SnapshotLedger``."""
    snapshots: list[dict[str, Any]] = Field(default_factory=list)
    """Optional list of verifiers runtime snapshot dicts (preserved when ``restore`` is spilled to disk)."""
    restore_path: str | None = None
    """Path to a ``.restore`` file containing a ``verifiers.v1.restore`` point."""
    restore: dict[str, Any] | None = None
    """Optional inline ``verifiers.v1.restore`` point (single-trace or ``EpisodeRestorePoint``).
    Automatically spilled to ``<output_dir>/prefix_replay/<id>.restore`` by ``EnvWorker`` before
    shipping ``EpisodeHead`` over ZMQ."""
    tag: str = ""
    """Semantic label (e.g. ``"post_compaction"``, ``"end_of_rollout"``)."""
    prefix_nodes: int | None = None
    """Optional number of leading trace nodes belonging to the prefix (masked out of loss)."""
    depth: int = 0
    """Fork chain depth stamped on dispatch (0 = fresh, 1 = first fork, 2 = fork of fork, ...)."""
    user_message: str | None = None
    """Optional follow-up user message stamped at dispatch (from ``prefix_replay.<tag>.user_message``)
    and injected into ``checkpoint.session["resume_messages"]`` when continuing an idle checkpoint."""

    _restore_path_cache: tuple[tuple[str, str], list[dict[str, Any]]] | None = PrivateAttr(default=None)

    def all_snapshots(self) -> list[dict[str, Any]]:
        """Every verifiers runtime snapshot dict referenced by this fork point (deduplicated by id)."""
        found: dict[str, dict[str, Any]] = {}

        def _add(snap: Any) -> None:
            if isinstance(snap, dict) and isinstance(snap.get("id"), str):
                found.setdefault(snap["id"], snap)

        _add(self.snapshot)
        for snap in self.snapshots:
            _add(snap)
        _extract_restore_snapshots(self.restore, _add)
        if self.restore_path is not None and self.restore is None:
            root = save_root()
            if root is not None:
                cache_key = (str(root), self.restore_path)
                cached = self._restore_path_cache
                if cached is None or cached[0] != cache_key:
                    cached = (cache_key, _read_restore_file_snapshots(self.restore_path))
                    self._restore_path_cache = cached
                for snap in cached[1]:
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
