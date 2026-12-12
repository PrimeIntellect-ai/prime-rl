"""Shared orchestrator data carriers."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from prime_rl.orchestrator.eval_tasks import TaskRef
from prime_rl.transports.batch.types import SampleRef

if TYPE_CHECKING:
    import verifiers.v1 as vf

    from prime_rl.env.encoding import PackedTask
    from prime_rl.env.types import RestoreRef
    from prime_rl.orchestrator.metrics import EvalAccumulator, TrainEpisodes


@dataclass
class Policy:
    """Mutable shared view of the policy. Passed by reference so observers
    see new versions immediately."""

    version: int = 0
    model_name: str = ""


@dataclass
class Progress:
    """Persistent counters; ``step`` is the trainer-aligned step (1-indexed)."""

    step: int = 1
    total_tokens: int = 0
    total_samples: int = 0
    total_problems: int = 0
    rollout_window: int = 0


WorkKind = Literal["train", "eval"]

CancelReason = Literal["overload", "superseded", "shutdown", "stale"]


@dataclass
class GroupCancellation:
    """Terminal marker for a dropped group: one message covering every episode
    the group still owed the sink (in-flight and never-dispatched), so
    count-to-``group_size`` finalization still fires. ``reason`` distinguishes
    pipeline decisions (overload cut, superseded eval, shutdown, stale) from episode errors."""

    kind: WorkKind
    env_name: str
    group_id: str
    step: int
    count: int
    reason: CancelReason


@dataclass(frozen=True)
class DispatchFailure:
    """An environment request that failed before producing an episode."""

    kind: WorkKind
    env_name: str
    group_id: str
    step: int
    policy_version: int
    task_type: str
    task_key: str
    task_hash: str
    error: vf.Error


if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

    DispatchResult: TypeAlias = EpisodeHead | DispatchFailure | GroupCancellation
else:
    DispatchResult: TypeAlias = Any


@dataclass(frozen=True)
class TaskRequest:
    """A task selected by a train or eval source with its pinned run step."""

    env_name: str
    selected: vf.Task | TaskRef
    step: int
    rollouts: int | None = None
    """Rollouts of the task this request asks for; None is the env's group size."""
    group_id: str | None = None
    """The group these rollouts join (a resume completing a task's landed group); None mints one."""

    @property
    def task(self) -> vf.Task:
        return self.selected.store[self.selected.index] if isinstance(self.selected, TaskRef) else self.selected


@dataclass
class LiveTrace:
    stage: str = "pending"
    turns: int = 0
    prev_input: int | None = None
    """Input tokens of the trace's last model call that reported cached tokens; None
    before the first one or after a call that did not report them."""


@dataclass
class InflightEpisode:
    """Scheduling state for one in-flight environment run."""

    kind: WorkKind
    env_name: str
    group_id: uuid.UUID
    task: vf.Task | TaskRef
    policy_version: int
    step: int
    client_config: vf.ClientConfig | None = None
    started_at: float = 0.0
    """``time.monotonic()`` at dispatch; feeds episode-duration estimates."""
    dispatch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    """Names the episode on the live view from dispatch until its first trace streams,
    and its run on the env worker pool's wire (the ``request_id``)."""
    live: dict[str, LiveTrace] = field(default_factory=dict)
    """The episode's in-flight traces by id, as far as the env worker pool's stream has
    told: which phase each is in and how many turns it has committed."""
    calls: int = 0
    """Model calls the episode's traces streamed so far."""


@dataclass
class OpenEpisode:
    """A train episode that was in flight when a checkpoint was written, for a resumed
    run to dispatch again."""

    group_id: uuid.UUID
    restore: RestoreRef | None = None
    """The restore point the episode continues from; None starts it over."""
    owned: bool = True
    """Whether this run deletes the restore point's snapshots. False for one taken over
    from another run's checkpoint (``resume.dir``), which that run still owns."""
    foreign: frozenset[str] = frozenset()
    """Ids of the restore point's snapshots that another run owns: a point taken in this
    run can still continue a call from a snapshot of the checkpoint it resumed from."""


@dataclass
class GroupState:
    """Per-group dispatcher state with its pinned run step."""

    kind: WorkKind
    env_name: str
    task: vf.Task | TaskRef
    """The group's task — its data is shipped on every dispatch."""
    step: int
    episodes_to_schedule: int
    target_episodes: int
    emitted: int = 0
    policy_version_at_start: int = 0
    group_id: uuid.UUID | None = None

    @cached_property
    def packed_task(self) -> PackedTask:
        from prime_rl.env.encoding import PackedTask

        assert isinstance(self.task, TaskRef)
        return PackedTask(self.task.store.wire_data(self.task.index), repeat=self.target_episodes > 1)


@dataclass
class TrainBatch:
    """Exactly the shipped cohort and its samples, by reference."""

    cohort: TrainEpisodes
    samples: list[SampleRef]


@dataclass
class EvalBatch:
    """One env's completed eval epoch as numeric aggregates, without retained episode heads."""

    env_name: str
    step: int
    accumulator: EvalAccumulator


class VersionObserver(Protocol):
    """Notified around each policy update; walked by the watcher.

    ``on_version_pending`` fires *before* the inference engines are paused for
    the weight update; ``on_new_version`` fires *after* the new weights are live
    and ``Policy`` has been mutated."""

    async def on_version_pending(self, step: int) -> None: ...

    async def on_new_version(self, step: int) -> None: ...
