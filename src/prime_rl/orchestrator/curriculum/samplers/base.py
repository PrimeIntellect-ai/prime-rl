"""Task sampler interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead


class TaskSampler(Iterator[vf.Task], ABC):
    """Base class for user-authored task selection policies."""

    @abstractmethod
    def __next__(self) -> vf.Task:
        """Choose the next task."""
        raise NotImplementedError

    def next_with_rollouts(
        self,
        *,
        step: int,
        default_group_size: int,
        group_id: str | None = None,
    ) -> tuple[vf.Task, int]:
        """Choose the next task and its rollout count."""
        return next(self), default_group_size

    def on_group_opened(
        self,
        group_id: str,
        *,
        task_key: str | None,
        rollouts: int,
        step: int | None = None,
    ) -> None:
        """Record an already-selected group (e.g. reopened or adopted on resume)."""

    def on_group_closed(self, group_id: str, *, task_key: str | None, rollouts: int) -> None:
        """Release any per-group state when a group closes (shipped, dropped, or cancelled)."""

    def find_task(self, key: str) -> vf.Task | None:
        """Return the task with this key, or ``None`` if the sampler cannot find it by key."""
        return None

    def observe(self, group: list[EpisodeHead]) -> None:
        """Update sampling state from a finalized group. A resume re-runs the groups
        that had not shipped, so a group observed before the checkpoint can come back
        once more, with new rollouts."""

    def state_dict(self) -> dict[str, Any]:
        """Return checkpoint state owned by this sampler."""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore checkpoint state before sampling resumes."""

    def metrics(self) -> dict[str, float]:
        """Return metrics relative to this sampler's namespace."""
        return {}
