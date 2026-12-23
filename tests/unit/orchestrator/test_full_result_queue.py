"""The step loop takes no dispatcher results while it waits for the watcher's policy update
(``FINISHING``) or for a trainer blocked in its broadcast (``SHIPPING``). The update must go
through then, also when it drops groups and ``out_q`` is full."""

import asyncio
import uuid
from collections import Counter, deque
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator import orchestrator as orchestrator_module
from prime_rl.orchestrator.dispatcher import Dispatcher, DispatcherMetrics, GroupState
from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.step_loop import Phase, StepLoop
from prime_rl.orchestrator.types import DispatchFailure, GroupCancellation, Policy
from prime_rl.orchestrator.watcher import WeightWatcher

QUEUE_SIZE = 8
STALE_GROUPS = 3
TIMEOUT_S = 5


class Receiver:
    """Offers one version."""

    def __init__(self, version: int) -> None:
        self.version = version

    def next_version(self, current: int) -> int:
        return self.version

    async def wait_published(self, step: int, cancelled) -> None:
        pass

    async def receive(self, step: int) -> None:
        pass


class TrainSink:
    def __init__(self) -> None:
        self.cancelled = Counter()

    async def cancel(self, item: GroupCancellation) -> None:
        self.cancelled[item.group_id] += item.count

    def discard_queued(self) -> None:
        pass


def cancellation(group_id: str) -> GroupCancellation:
    return GroupCancellation(kind="train", env_name="env", group_id=group_id, step=1, count=1, reason="overload")


def eval_failure() -> DispatchFailure:
    return DispatchFailure(
        kind="eval",
        env_name="env",
        group_id="eval",
        step=2,
        policy_version=2,
        task_type="Task",
        task_key="0",
        task_hash="0",
        error=vf.Error(type="Error", message="", traceback=""),
    )


def pipeline(phase: Phase, step: int, version: int) -> tuple[Orchestrator, WeightWatcher, set[str]]:
    """An orchestrator in ``phase`` at ``step`` with a full ``out_q`` and stale open groups, and
    the watcher that applies ``version``. Also returns the ids of every group owed to the sink."""
    policy = Policy(version=version - 1, model_name="m")

    d = Dispatcher.__new__(Dispatcher)
    d.train_envs = SimpleNamespace(get=lambda name: SimpleNamespace(uses_live_policy=True))
    d.eval_source = None
    d.min_version = lambda: version
    d.on_pause = d.on_resume = None
    d.metrics = DispatcherMetrics()
    d.dispatch_allowed = asyncio.Event()
    d.scheduling_lock = asyncio.Lock()
    d._wakeup = asyncio.Event()
    d.inflight = {}
    d.emitting = []
    d.out_q = asyncio.Queue(maxsize=QUEUE_SIZE)
    for i in range(QUEUE_SIZE):
        d.out_q.put_nowait(cancellation(f"queued-{i}"))
    d.groups = {
        uuid.uuid4(): GroupState(
            kind="train",
            env_name="env",
            task=None,
            step=step,
            episodes_to_schedule=1,
            target_episodes=1,
            policy_version_at_start=version - 1,
        )
        for _ in range(STALE_GROUPS)
    }
    owed = {f"queued-{i}" for i in range(QUEUE_SIZE)} | {str(group_id) for group_id in d.groups}

    o = Orchestrator.__new__(Orchestrator)
    o.config = SimpleNamespace(max_steps=2, max_staleness=0, weight_broadcast=SimpleNamespace(timeout=3600))
    o.progress = SimpleNamespace(step=step)
    o.policy = policy
    o.dispatcher = d
    o.train_sink = TrainSink()
    o.eval_sink = None
    o.heart = None
    o.staged = deque()
    o.component_tasks = []
    o.sink_lock = asyncio.Lock()
    o.version_advanced = asyncio.Event()
    o.last_batch_at = None
    o.step_loop = StepLoop(phase=phase)
    o._report_progress = lambda: None

    watcher = WeightWatcher(Receiver(version), policy=policy, observers=[d], ckpt_step=version - 1, poll_interval=0)
    watcher.on_update(o.on_policy_update)
    return o, watcher, owed


def test_the_final_policy_applies_with_a_full_result_queue():
    async def run():
        o, watcher, owed = pipeline(Phase.FINISHING, step=3, version=2)
        evaluated = []
        o.eval_sink = SimpleNamespace(fail=evaluated.append)
        emits = []

        async def final_eval(step: int) -> None:
            emits.append(asyncio.create_task(o.dispatcher.emit(eval_failure())))

        watcher.on_update(final_eval)
        watching = asyncio.create_task(watcher.start())
        try:
            await asyncio.wait_for(o.main_loop(), TIMEOUT_S)
        finally:
            watching.cancel()

        assert o.policy.version == 2
        assert o.step_loop.phase is Phase.STOPPED
        assert o.train_sink.cancelled == dict.fromkeys(owed, 1)
        assert evaluated == [eval_failure()]

    asyncio.run(run())


def test_the_trainer_takes_its_batch_with_a_full_result_queue(monkeypatch):
    class Taken(Exception):
        pass

    async def run():
        o, watcher, owed = pipeline(Phase.COLLECTING, step=2, version=1)
        o.take_rollout_metrics = lambda: {}
        applied = asyncio.Event()

        async def on_update(step: int) -> None:
            applied.set()

        async def send(batch) -> None:
            # The trainer asks for a step once its broadcast of the previous policy completed.
            await applied.wait()
            raise Taken

        async def log_annotations(annotations) -> None:
            pass

        watcher.on_update(on_update)
        o.sender = SimpleNamespace(send=send)
        monkeypatch.setattr(orchestrator_module.monitors, "log_annotations", log_annotations)
        effective = SimpleNamespace(num_traces=0, records=[], trimmed_episodes=[])
        o.step_loop.move(Phase.SHIPPING, SimpleNamespace(samples=["s"], cohort=SimpleNamespace(effective=effective)))

        watching = asyncio.create_task(watcher.start())
        try:
            with pytest.raises(Taken):
                await asyncio.wait_for(o.main_loop(), TIMEOUT_S)
        finally:
            watching.cancel()

        assert o.dispatcher.out_q.qsize() == QUEUE_SIZE
        results = [await asyncio.wait_for(o.dispatcher.get(), TIMEOUT_S) for _ in owed]
        assert Counter(result.group_id for result in results) == dict.fromkeys(owed, 1)
        assert not o.dispatcher.queued_results()

    asyncio.run(run())
