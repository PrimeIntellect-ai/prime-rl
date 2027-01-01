"""A rollout checkpoint saves the train pipeline (the unshipped episodes, the open groups
and the episodes in flight), and a resumed run continues it."""

import asyncio
import dataclasses
import pickle
import shutil
import sys
import uuid
from collections import deque
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.orchestrator.ckpt import OrchestratorCheckpointConfig
from prime_rl.configs.components.orchestrator.curriculum import CurriculumConfig
from prime_rl.configs.components.orchestrator.sources import TrainSourceConfig
from prime_rl.env.heads import EpisodeHead, recorded_head
from prime_rl.env.types import RestoreRef
from prime_rl.orchestrator import orchestrator as orchestrator_module
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.routing import assign_advantages
from prime_rl.orchestrator.ckpt import (
    ARRAYS_DIR,
    RESUMED_DIR,
    CheckpointManager,
    SnapshotLedger,
    build_state,
    count_open_work,
    owned_snapshots,
    persist_open_work,
    read_open_work,
    wait_for_writer,
    write_open_work,
    write_state,
)
from prime_rl.orchestrator.dispatcher import Dispatcher, DispatcherMetrics
from prime_rl.orchestrator.envs import Env, TrainEnv
from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.step_loop import Phase, StepLoop
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import (
    DispatchFailure,
    GroupCancellation,
    GroupState,
    InflightEpisode,
    OpenEpisode,
    Policy,
    Progress,
    TrainBatch,
)
from prime_rl.transports import payload
from prime_rl.transports.payload import delete_payloads, wait_for_deletes
from prime_rl.transports.payload_hook import PayloadHook
from prime_rl.utils import pathing
from prime_rl.utils.pathing import kept_ckpt_steps
from tests.unit.orchestrator.test_train_sink import episode, trace, whole_episode


@pytest.fixture(autouse=True)
def run_directory(tmp_path, monkeypatch):
    """The env workers of a test keep checkpoint files only under its `tmp_path`."""
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))


# Samples hold numpy streams; encode them as lists to compare them byte for byte.
ENCODER = msgspec.msgpack.Encoder(enc_hook=lambda value: value.tolist())


def sink(*, batch_size=100, names=("test",), group_size=None) -> TrainSink:
    config = OrchestratorConfig(batch_size=batch_size, max_staleness=8)
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=1, curriculum=CurriculumConfig()),
        sampling_at=lambda step: vf.SamplingConfig(temperature=1.0),
        requires_sampling_masks=False,
        requires_sampler_logprobs=False,
        algorithm=Algorithm(GRPOAlgoConfig(), None),
    )
    return TrainSink(
        config,
        train_envs=SimpleNamespace(get=lambda name: env, names=list(names)),
        progress=Progress(),
        batch_size=batch_size,
        on_result=lambda group: True,
        group_size=group_size,
    )


def open_work(**fields) -> dict:
    """An open work with nothing in it but ``fields``."""
    empty = sink().state_dict()
    return {
        "sink": empty,
        "results": [],
        "batch": None,
        "groups": [],
        "episodes": [],
        "open_groups": {},
        "reopened": [],
        "max_inflight": 8,
    } | fields


def kept(hook: PayloadHook) -> vf.Trace:
    """A trace whose arrays an env worker kept."""
    t = trace()
    for node in t.nodes:
        node.routed_experts = np.ones((len(node.token_ids), 2, 2), dtype=np.uint8)
    hook.keep(whole_episode([t]), "rl")
    return t


def restore_ref(episode_id: str, directory="/ckpt") -> RestoreRef:
    return RestoreRef(
        episode_id=episode_id, path=f"{directory}/{episode_id}.restore", snapshots=[{"id": f"s-{episode_id}"}]
    )


def test_the_sink_state_round_trips_through_the_checkpoint_file(tmp_path):
    async def run():
        sizes = {"open": 2}
        s = sink(group_size=sizes.get)
        await s.add(episode([trace()], group="queued"))
        await s.add(episode([trace()], group="open"))
        assert list(s.pending_groups["open"]) and len(s.pending_batch) == 1

        write_open_work(open_work(sink=s.state_dict()), tmp_path)
        loaded = read_open_work(tmp_path, "file:///arrays")

        resumed = sink(group_size=sizes.get)
        resumed.load_state_dict(loaded["sink"])
        assert list(resumed.pending_batch) == list(s.pending_batch)
        for trace_id, samples in s.pending_batch.items():
            restored = [
                dataclasses.replace(x, ref=msgspec.structs.replace(x.ref, url="file:///arrays")) for x in samples
            ]
            assert ENCODER.encode(resumed.pending_batch[trace_id]) == ENCODER.encode(restored)
            assert isinstance(resumed.episode_by_trace[trace_id], EpisodeHead)
            assert resumed.episode_by_trace[trace_id].id == s.episode_by_trace[trace_id].id
        assert [e.id for e in resumed.pending_groups["open"]] == [e.id for e in s.pending_groups["open"]]
        # The open group finalizes with its last episode after the resume.
        await resumed.add(episode([trace()], group="open"))
        assert "open" not in resumed.pending_groups
        assert len(resumed.pending_batch) == 3

    asyncio.run(run())


def test_the_sink_drops_the_state_of_envs_it_no_longer_trains_on():
    async def run():
        s = sink(group_size={"open": 2}.get)
        await s.add(episode([trace()], group="queued"))
        await s.add(episode([trace()], group="open"))
        resumed = sink(names=["other"])
        resumed.load_state_dict(s.state_dict())
        assert not resumed.pending_groups and not resumed.pending_batch and not resumed.episode_by_trace

    asyncio.run(run())


def test_open_work_round_trips_through_the_checkpoint_file(tmp_path):
    group_id = uuid.uuid4()
    task = vf.Task(vf.TaskData(idx=3, prompt="task 3"))
    failure = DispatchFailure(
        kind="train",
        env_name="test",
        group_id="gf",
        step=2,
        policy_version=1,
        task_type="Task",
        task_key=task.key,
        task_hash=task.hash,
        error=vf.Error(type="Boom", message="failed"),
    )
    cancellation = GroupCancellation(kind="train", env_name="test", group_id="gc", step=2, count=2, reason="overload")
    # A result the orchestrator has not taken yet still holds the record it logs on arrival.
    queued = recorded_head(whole_episode([trace()], group="gq"))
    record = queued._record
    assign_advantages(queued.traces[0], 0, [0.5, -0.5])
    work = open_work(
        results=[queued, failure, cancellation],
        groups=[
            GroupState(
                kind="train",
                env_name="test",
                task=task,
                step=2,
                episodes_to_schedule=1,
                target_episodes=4,
                emitted=1,
                policy_version_at_start=1,
                group_id=group_id,
            )
        ],
        episodes=[OpenEpisode(group_id, restore_ref("t1")), OpenEpisode(group_id)],
        open_groups={str(group_id): ("test", task.key, 4)},
        reopened=[("test", task.key)],
    )
    assert count_open_work(work) == {"in_queue": 1, "restorable": 1, "restart": 1}
    write_open_work(work, tmp_path)
    loaded = read_open_work(tmp_path, "file:///arrays")

    first, second, third = loaded["results"]
    assert isinstance(first, EpisodeHead) and first.id == queued.id and first.group.id == "gq"
    assert first.run.work.type == "train"
    assert first.take_record() == record and first.traces[0].branch_advantages[0].tolist() == [0.5, -0.5]
    assert second == failure and third == cancellation
    (group,) = loaded["groups"]
    assert group == {**vars(work["groups"][0]), "task": task.data.model_dump(mode="json")}
    assert loaded["episodes"] == work["episodes"]
    assert loaded["open_groups"] == work["open_groups"] and loaded["reopened"] == work["reopened"]
    assert loaded["max_inflight"] == 8 and loaded["batch"] is None


class EnvData(vf.TaskData):
    answer: int


class EnvTaskConfig(vf.TaskConfig):
    strict: bool = False


class EnvTask(vf.Task[EnvData, vf.State, EnvTaskConfig]):
    """A task type that only its env defines."""


@pytest.mark.parametrize("legacy", [False, True])
def test_a_resumed_group_gets_its_envs_own_task_back(tmp_path, legacy):
    task = EnvTask(EnvData(idx=3, prompt="task 3", answer=7), EnvTaskConfig(strict=True))
    saved = dataclasses.replace(group(to_schedule=1), task=task)
    removed = dataclasses.replace(saved, env_name="removed", group_id=uuid.uuid4())
    write_open_work(open_work(groups=[saved, removed]), tmp_path)
    if legacy:
        checkpoint = tmp_path / "open_work.pkl"
        with checkpoint.open("rb") as f:
            dumped = pickle.load(f)
        for item in dumped["groups"]:
            item.pop("sampling")
        with checkpoint.open("wb") as f:
            pickle.dump(dumped, f)

    env = Env(SimpleNamespace(env=SimpleNamespace(taskset=SimpleNamespace(task=task.config))), [])
    env.task_cls = EnvTask
    o = orchestrator()
    o.train_sink = sink()
    o.train_envs = SimpleNamespace(names=["test"], get={"test": env}.__getitem__)
    o.train_source = SimpleNamespace(adopt_open_groups=lambda *args: None)
    resumed = []
    o.dispatcher = SimpleNamespace(resume_open_work=lambda groups, episodes: resumed.extend(groups))
    o.resume_open_work(read_open_work(tmp_path, "file:///arrays"))
    (restored,) = resumed
    assert type(restored.task) is EnvTask
    assert restored.task.data == task.data and restored.task.config == task.config
    assert dataclasses.replace(restored, task=task) == saved


def test_open_work_refuses_other_types_before_importing_them(tmp_path, monkeypatch):
    (tmp_path / "open_work_marker.py").write_text("")
    monkeypatch.syspath_prepend(tmp_path)
    # Protocol 0 names a global as text. The second is a pydantic model, but none that open work holds.
    for module, name in [("open_work_marker", "Marker"), (EnvData.__module__, EnvData.__qualname__)]:
        (tmp_path / "open_work.pkl").write_bytes(f"c{module}\n{name}\n.".encode())
        with pytest.raises(pickle.UnpicklingError, match=f"{module}.{name}"):
            read_open_work(tmp_path, "file:///arrays")
    assert "open_work_marker" not in sys.modules


def test_an_unshipped_batch_keeps_its_arrays_in_the_checkpoint(tmp_path):
    async def run():
        hook = PayloadHook()
        s = sink(batch_size=1)
        batch = await s.add(episode([kept(hook)], group="shipping", keep=False))
        assert isinstance(batch, TrainBatch)
        (sample,) = batch.samples
        worker_url = sample.url
        assert worker_url == hook.server.url
        work = open_work(batch=batch)

        assert await persist_open_work(work, tmp_path) == (1, 1)
        arrays = tmp_path / ARRAYS_DIR
        assert (arrays / sample.id).is_file()
        write_open_work(work, tmp_path)
        # The run goes on reading from the env worker.
        assert sample.url == worker_url
        assert batch.cohort.episodes[0].traces[0].info[payload.PAYLOAD_INFO_KEY]["url"] == worker_url

        loaded = read_open_work(tmp_path, arrays.as_uri())["batch"]
        (resumed,) = loaded.samples
        assert resumed.url == arrays.as_uri() and resumed.id == sample.id
        assert ENCODER.encode(msgspec.structs.replace(resumed, url=worker_url)) == ENCODER.encode(sample)
        assert loaded.cohort.sampled_trace_ids == batch.cohort.sampled_trace_ids
        assert [e.id for e in loaded.cohort.episodes] == [e.id for e in batch.cohort.episodes]
        assert loaded.cohort.episodes[0].traces[0].info[payload.PAYLOAD_INFO_KEY]["url"] == arrays.as_uri()

        # The trainer reads the file as it reads the env worker, and its DELETE leaves the file.
        url = f"{resumed.url}/{resumed.id}"
        fetched = payload._fetch(url)
        assert fetched is not None and fetched == payload._fetch(f"{worker_url}/{sample.id}")
        delete_payloads([url])
        wait_for_deletes()
        assert (arrays / sample.id).is_file()
        assert payload._fetch(f"{arrays.as_uri()}/missing") is None

        # The next checkpoint of the resumed run links the arrays from the files.
        assert await persist_open_work(open_work(batch=loaded), tmp_path / "next") == (1, 1)
        assert (tmp_path / "next" / ARRAYS_DIR / sample.id).samefile(arrays / sample.id)

    asyncio.run(run())


def test_arrays_a_worker_no_longer_holds_are_reported_missing(tmp_path):
    async def run():
        hook = PayloadHook()
        s = sink(batch_size=1)
        batch = await s.add(episode([kept(hook)], group="shipping", keep=False))
        hook.server.delete(batch.samples[0].id)
        assert await persist_open_work(open_work(batch=batch), tmp_path) == (1, 0)

    asyncio.run(run())


def test_credit_for_a_resumed_sample_leaves_the_checkpoint_as_it_was(tmp_path):
    """A group the resumed run scores credits its samples per token in the files the resumed
    run linked from the checkpoint: the credit lands in a new file, so the checkpoint can
    resume again as it was written."""
    hook = PayloadHook()
    key = kept(hook).info[payload.PAYLOAD_INFO_KEY]["branches"]["0"]["id"]
    checkpoint, resumed = tmp_path / "step_1" / ARRAYS_DIR, tmp_path / RESUMED_DIR
    assert payload.persist_payloads(hook.server.url, checkpoint, [key]) == [key]
    resumed.mkdir()
    assert payload.link_or_copy(checkpoint / key, resumed / key)
    written = (checkpoint / key).read_bytes()

    assert payload.write_advantages(f"{resumed.as_uri()}/{key}", np.array([0.5, -0.5]))
    assert (checkpoint / key).read_bytes() == written
    credited = payload._fetch(f"{resumed.as_uri()}/{key}")
    assert np.frombuffer(credited.advantages, np.float32).tolist() == [0.0, 0.0, 0.5, -0.5]
    assert not payload.write_advantages(f"{resumed.as_uri()}/gone", np.array([0.5]))


def test_a_carried_restore_file_moves_to_the_new_checkpoint(tmp_path):
    async def run():
        old, new = tmp_path / "old", tmp_path / "new"
        old.mkdir()
        new.mkdir()
        (old / "t1.restore").write_bytes(b"point")
        group_id = uuid.uuid4()
        carried = OpenEpisode(group_id, restore_ref("t1", old))
        lost = OpenEpisode(group_id, restore_ref("t2", old))
        await persist_open_work(open_work(episodes=[carried, lost]), new)
        assert carried.restore.path == str(new / "t1.restore") and (new / "t1.restore").read_bytes() == b"point"
        # Its file is gone: the episode starts over.
        assert lost.restore is None

    asyncio.run(run())


class FakeEnv:
    uses_live_policy = False

    def __init__(self) -> None:
        self.runs: list[dict] = []

        async def finish_sessions(session_ids: list[str]) -> None:
            pass

        self.clients = SimpleNamespace(train_client=None, model_name="m", finish_sessions=finish_sessions)

    def sampling_at(self, step: int) -> vf.SamplingConfig:
        return vf.SamplingConfig()

    async def run(self, **kwargs) -> None:
        self.runs.append(kwargs)
        await asyncio.Event().wait()


def dispatcher(env: FakeEnv) -> Dispatcher:
    d = Dispatcher.__new__(Dispatcher)
    d.foreign = set()
    d.train_envs = SimpleNamespace(get=lambda name: env)
    d.eval_envs = None
    d.train_scheduling_disabled = False
    d.policy = Policy(version=3, model_name="m")
    d.policy_weights_change = True
    d.run_id, d.run_name = "run", None
    d.cache_salt_prefix = "salt"
    d.rate_limiter = None
    d.current_inflight = 0
    d.admissions_in_window = 0
    d.inflight = {}
    d._completed = deque()
    d._wakeup = asyncio.Event()
    d.groups = {}
    d.resumed = deque()
    d.emitting = []
    d.live_events = []
    d._live_write = None
    d.out_q = asyncio.Queue()
    return d


def test_live_overflow_preserves_discards_and_order(monkeypatch):
    monkeypatch.setattr("prime_rl.orchestrator.dispatcher.LIVE_EVENT_CAP", 4)
    d = dispatcher(FakeEnv())
    d.live_dropped = False
    d._live_deltas = 0
    for i in range(3):
        d.queue_live({"delta": {"trace": str(i)}})
    discard = {"delta": {"trace": "2", "discard": True}}
    d.queue_live(discard)
    d.queue_live({"delta": {"trace": "3"}})
    d.live_events.append({"done": "3"})
    assert not d.live_dropped
    d.queue_live({"delta": {"trace": "4"}})
    assert d.live_events == [discard, {"delta": {"trace": "3"}}, {"done": "3"}, {"delta": {"trace": "4"}}]


def test_shutdown_waits_for_the_active_live_write_without_replaying_it(monkeypatch):
    async def run():
        d = dispatcher(FakeEnv())
        d._live_deltas = 0
        d.live_events = [{"done": "first"}]
        started, release = asyncio.Event(), asyncio.Event()
        writes = []

        async def write(events):
            started.set()
            await release.wait()
            writes.append(events)

        monkeypatch.setattr("prime_rl.monitors.log_live", write)
        flush = asyncio.create_task(d.flush_live())
        await started.wait()
        d.live_events.append({"done": "last"})
        # Cancel twice so the first flush abandons its join; the follow-up flush
        # must still wait for the shielded write before writing cleanup events.
        flush.cancel()
        await asyncio.sleep(0)
        assert not flush.done()
        flush.cancel()
        await asyncio.gather(flush, return_exceptions=True)
        assert flush.cancelled()

        final = asyncio.create_task(d.flush_live())
        await asyncio.sleep(0)
        assert writes == []
        assert not final.done()
        release.set()
        await final
        assert writes == [[{"done": "first"}], [{"done": "last"}]]

    asyncio.run(run())


def group(*, to_schedule: int, emitted: int = 0, kind="train") -> GroupState:
    return GroupState(
        kind=kind,
        env_name="test",
        task=vf.Task(vf.TaskData(idx=0, prompt="task")),
        step=3,
        episodes_to_schedule=to_schedule,
        target_episodes=4,
        emitted=emitted,
        policy_version_at_start=2,
        group_id=uuid.uuid4(),
    )


def test_a_resumed_dispatcher_continues_the_inflight_episodes_first():
    async def run():
        env = FakeEnv()
        d = dispatcher(env)
        resumed, fresh = group(to_schedule=1, emitted=1), group(to_schedule=4)
        removed = uuid.uuid4()
        d.resume_open_work(
            [fresh, resumed],
            [
                OpenEpisode(resumed.group_id, restore_ref("t1")),
                OpenEpisode(removed, restore_ref("t9")),
                OpenEpisode(resumed.group_id),
            ],
        )
        # One never dispatched, two that were in flight.
        assert resumed.episodes_to_schedule == 3
        assert [e.group_id for e in d.resumed] == [resumed.group_id, resumed.group_id]

        for _ in range(3):
            assert await d.try_schedule("train")
        await asyncio.sleep(0)
        assert [run["restore"] for run in env.runs] == ["/ckpt/t1.restore", None, None]
        # Then the open groups continue in their order, as without a resume.
        assert [meta.group_id for meta in d.inflight.values()] == [resumed.group_id, resumed.group_id, fresh.group_id]
        assert [run["request_id"] for run in env.runs] == [meta.dispatch_id for meta in d.inflight.values()]
        assert not d.resumed and resumed.episodes_to_schedule == 1 and fresh.episodes_to_schedule == 3

        tasks = list(d.inflight)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_dropping_a_resumed_group_wakes_dispatcher_without_a_second_result():
    async def run():
        d = dispatcher(FakeEnv())
        d.metrics = DispatcherMetrics()
        resumed = group(to_schedule=2, emitted=2)
        d.resume_open_work([resumed], [])
        assert await d.try_schedule("train")
        await asyncio.sleep(0)
        assert not d._wakeup.is_set()

        assert await d.drop_group(resumed.group_id, reason="stale") == 2
        assert d._wakeup.is_set() and not d._completed
        assert d.current_inflight == 0
        (result,) = d.queued_results()
        assert isinstance(result, GroupCancellation) and result.count == 2

    asyncio.run(run())


def test_open_work_holds_the_open_groups_and_the_inflight_episodes():
    env = FakeEnv()
    d = dispatcher(env)
    a, b, evaluated = group(to_schedule=2), group(to_schedule=0, emitted=3), group(to_schedule=1, kind="eval")
    # A fresh group has no id of its own; the dispatcher keys it.
    a_id, a.group_id = a.group_id, None
    d.groups = {a_id: a, b.group_id: b, evaluated.group_id: evaluated}

    def inflight(group_id: uuid.UUID, kind="train") -> InflightEpisode:
        return InflightEpisode(kind=kind, env_name="test", group_id=group_id, task=a.task, policy_version=2, step=3)

    saved, restarted, last, eval_run = inflight(a_id), inflight(a_id), inflight(b.group_id), inflight(a_id, "eval")
    d.inflight = {object(): saved, object(): restarted, object(): last, object(): eval_run}
    # An episode this run resumed and has not dispatched yet: counted as still to schedule.
    waiting = OpenEpisode(a_id, restore_ref("t0"))
    d.resumed.append(waiting)
    restores = {
        saved.dispatch_id: restore_ref("t1"),
        last.dispatch_id: restore_ref("t3"),
        "finished-meanwhile": restore_ref("t4"),
        eval_run.dispatch_id: restore_ref("t5"),
    }

    groups, episodes = d.open_work(restores)
    by_id = {g.group_id: g for g in groups}
    assert set(by_id) == {a_id, b.group_id}
    assert by_id[a_id].episodes_to_schedule == 1 and by_id[b.group_id].episodes_to_schedule == 0
    assert [(e.group_id, e.restore and e.restore.episode_id) for e in episodes] == [
        (a_id, "t0"),
        (a_id, "t1"),
        (a_id, None),
        (b.group_id, "t3"),
    ]
    # What continues no train episode in flight is left for the caller to delete.
    assert {ref.episode_id for ref in restores.values()} == {"t4", "t5"}
    # Writing the checkpoint moves or drops a restore point: the waiting episode keeps its own.
    episodes[0].restore.path = "/elsewhere"
    episodes[0].restore = None
    assert list(d.resumed) == [waiting] and waiting.restore.path == restore_ref("t0").path
    # The dispatcher's own groups are untouched.
    assert a.episodes_to_schedule == 2 and a.group_id is None

    # Every episode the group still owes is dispatched again after a resume.
    resumed = dispatcher(env)
    resumed.resume_open_work(groups, episodes)
    for g in resumed.groups.values():
        assert g.emitted + g.episodes_to_schedule == g.target_episodes


def test_a_forked_run_never_owns_the_snapshots_a_restore_point_carries_over():
    """An episode continued from another run's checkpoint is saved again before it
    reaches a call: its new restore point still holds the other run's snapshot, which
    this run neither records nor deletes."""

    async def run():
        env = FakeEnv()
        d = dispatcher(env)
        resumed = group(to_schedule=0, emitted=1)
        d.resume_open_work([resumed], [OpenEpisode(resumed.group_id, restore_ref("parent"), owned=False)])
        assert await d.try_schedule("train")
        (meta,) = d.inflight.values()
        carried = restore_ref("e1")
        carried.snapshots = [{"id": "s-parent"}, {"id": "s-e1"}]

        _, (episode,) = d.open_work({meta.dispatch_id: carried})
        assert episode.foreign == {"s-parent"}
        assert owned_snapshots({"episodes": [episode]}) == [{"id": "s-e1"}]
        assert Orchestrator.own_snapshots(SimpleNamespace(dispatcher=d), [carried]) == [{"id": "s-e1"}]

        for task in list(d.inflight):
            task.cancel()
        await asyncio.gather(*d.inflight, return_exceptions=True)

    asyncio.run(run())


def test_results_on_their_way_into_a_full_queue_are_queued_results():
    async def run():
        d = dispatcher(FakeEnv())
        d.out_q = asyncio.Queue(maxsize=1)
        await d.emit("first")
        blocked = asyncio.create_task(d.emit("second"))
        await asyncio.sleep(0)
        assert d.queued_results() == ["first", "second"]
        assert d.out_q.get_nowait() == "first"
        await blocked
        assert d.queued_results() == ["second"] and not d.emitting

    asyncio.run(run())


def orchestrator() -> Orchestrator:
    o = Orchestrator.__new__(Orchestrator)
    o.step_loop = StepLoop()
    o.controller = None
    o._last_report = 0.0
    o.component_tasks = []
    o.sink_lock = asyncio.Lock()
    o.staged = deque()
    o.resume_step = 4
    return o


def barrier_orchestrator(tmp_path, monkeypatch, events: list) -> Orchestrator:
    """An orchestrator whose rollout checkpoint saves one rollout of one env and writes
    nothing: ``persist_open_work`` and ``finish_rollout_ckpt`` are the test's."""
    o = orchestrator()
    o.config = SimpleNamespace(ckpt=SimpleNamespace(rollouts=True, interval=1, rollouts_save_timeout=5), max_steps=None)
    o.ckpt_task = None
    o.gc = object()
    o.control_steps = set()
    o.progress = o.train_source = None
    o.config_state = lambda: {}
    restore = RestoreRef(episode_id="e1", path=str(tmp_path / "e1.restore"), snapshots=[{"id": "s1"}])

    class Env:
        orphan_snapshots: list = []

        async def save(self, directory: str, timeout: float) -> dict:
            events.append(("save", timeout))
            return {"r1": restore}

        async def release(self) -> None:
            events.append("release")

    o.train_envs = [Env()]
    o.dispatcher = SimpleNamespace(inflight_train_count=1, foreign=set())
    ledger = SimpleNamespace(record=lambda step, snapshots: events.append(("record", step)), orphan=lambda _: None)
    o.ckpt_manager = SimpleNamespace(
        get_ckpt_path=lambda step: tmp_path / f"step_{step}",
        clear=lambda step: None,
        snapshots=ledger,
        fork_writer=lambda state, work, step, freeze: 42,
    )
    o.open_work = lambda restores: {"restores": restores, "batch": None}
    monkeypatch.setattr(orchestrator_module, "build_state", lambda *args: {})
    return o


def test_the_publish_barrier_ends_before_the_arrays_are_written(tmp_path, monkeypatch):
    """The hook at the publish barrier records the pipeline and lets the saved
    rollouts go on. It writes the arrays of the cut batch before it returns: the
    trainer frees them once it took the batch. The other training arrays are written
    afterwards, with the sink still locked."""

    async def run():
        events: list = []
        o = barrier_orchestrator(tmp_path, monkeypatch, events)
        batch = SimpleNamespace(samples=[SimpleNamespace(url="http://worker", id="a")])
        o.open_work = lambda restores: {"restores": restores, "batch": batch}
        persisting, written = asyncio.Event(), asyncio.Event()

        async def persist_arrays(refs: dict, rollouts) -> int:
            events.append(("batch", {url: sorted(ids) for url, ids in refs.items()}))
            return 1

        async def persist(work: dict, rollouts, skip) -> tuple[int, int]:
            assert skip == {"http://worker": {"a"}}
            persisting.set()
            await written.wait()
            return 1, 1

        monkeypatch.setattr(orchestrator_module, "persist_arrays", persist_arrays)
        monkeypatch.setattr(orchestrator_module, "persist_open_work", persist)
        finished = []

        async def finish(step, pid, work, unused, seconds) -> None:
            finished.append((step, pid, sorted(seconds)))

        o.finish_rollout_ckpt = finish
        await asyncio.wait_for(o.checkpoint_rollouts(1), 1)
        assert events == [("save", 5), ("record", 1), "release", ("batch", {"http://worker": ["a"]})]
        await persisting.wait()
        assert o.sink_lock.locked() and not o.ckpt_task.done()
        written.set()
        await o.ckpt_task
        assert not o.sink_lock.locked()
        assert finished == [(1, 42, ["persist", "save", "snapshot"])]

    asyncio.run(run())


def test_a_barrier_that_cannot_record_the_pipeline_fails_and_lets_the_rollouts_go_on(tmp_path, monkeypatch):
    async def run():
        events: list = []
        o = barrier_orchestrator(tmp_path, monkeypatch, events)

        def open_work(restores):
            raise RuntimeError("no open work")

        o.open_work = open_work
        with pytest.raises(RuntimeError, match="no open work"):
            await o.checkpoint_rollouts(1)
        assert events[-1] == "release" and not o.sink_lock.locked()
        with pytest.raises(RuntimeError, match="no open work"):
            await o.ckpt_task

    asyncio.run(run())


def test_progress_throttles_counters_but_reports_phase_changes_immediately(monkeypatch):
    from unittest.mock import Mock

    o = orchestrator()
    o.controller = Mock()
    o.admin_plane = None
    o.progress = SimpleNamespace(step=4)
    o.dispatcher = SimpleNamespace(inflight_train_count=3, inflight_eval_count=0)
    o.train_sink = SimpleNamespace(batch_progress=lambda: (5, 8))
    o.eval_sink = None
    o.step_loop.since = 1.0
    clock = Mock(return_value=1.0)
    monkeypatch.setattr(orchestrator_module, "time", SimpleNamespace(perf_counter=clock))

    o._report_progress()
    o._report_progress()
    o.controller.progress.report.assert_called_once()

    clock.return_value = 1.01
    o.step_loop = StepLoop(phase=Phase.SHIPPING, since=clock.return_value, batch="batch")
    o._report_progress()
    assert o.controller.progress.report.call_count == 2
    assert o.controller.progress.report.call_args.args == (Phase.SHIPPING,)


def test_a_resumed_step_loop_ships_the_batch_then_the_saved_results_then_new_ones():
    async def run():
        o = orchestrator()
        out_q = asyncio.Queue()
        o.dispatcher = SimpleNamespace(out_q=out_q, get=out_q.get, is_idle=False)
        out_q.put_nowait("new")
        o.staged.extend(["saved 1", "saved 2"])
        o.step_loop.move(Phase.SHIPPING, "batch")
        seen = []

        async def ship(batch) -> None:
            seen.append(batch)
            o.step_loop.move(Phase.COLLECTING)

        async def ingest(item) -> None:
            assert o.sink_lock.locked()
            seen.append(item)
            if item == "new":
                o.step_loop.phase = Phase.STOPPED

        o.ship = ship
        o.ingest = ingest
        await o.main_loop()
        assert seen == ["batch", "saved 1", "saved 2", "new"]
        assert not o.sink_lock.locked() and o.step_loop.batch is None

    asyncio.run(run())


def test_the_orchestrator_saves_and_resumes_its_unshipped_work(tmp_path):
    async def run():
        s = sink(batch_size=1)
        batch = await s.add(episode([trace()], group="shipping"))
        staged, queued = episode([trace()], group="staged"), episode([trace()], group="queued")
        evaluated = episode([trace()], group="eval")
        evaluated.run = vf.TrainRunInfo(id="run", work=vf.EvalWorkInfo(step=1, policy=vf.PolicySpan(start=0, end=0)))
        failure = GroupCancellation(kind="eval", env_name="test", group_id="ge", step=1, count=1, reason="superseded")

        o = orchestrator()
        o.train_sink = s
        o.staged.append(staged)
        o.step_loop.move(Phase.SHIPPING, batch)
        o.dispatcher = SimpleNamespace(
            open_work=lambda restores: ([], []), queued_results=lambda: [evaluated, queued, failure]
        )
        o.train_source = SimpleNamespace(open_groups={"shipping": ("test", "k", 1)}, reopened=[])
        o.concurrency = SimpleNamespace(max_inflight=16.0)
        work = o.open_work({})
        # Eval work is not checkpointed.
        assert [result.group.id for result in work["results"]] == ["staged", "queued"]
        assert work["batch"] is batch and work["max_inflight"] == 16
        write_open_work(work, tmp_path)

        resumed = orchestrator()
        resumed.train_sink = sink(batch_size=1)
        resumed.train_envs = SimpleNamespace(names=["test"])
        adopted, dispatched = [], []
        resumed.train_source = SimpleNamespace(adopt_open_groups=lambda *args: adopted.append(args))
        resumed.dispatcher = SimpleNamespace(resume_open_work=lambda *args: dispatched.append(args))
        resumed.resume_open_work(read_open_work(tmp_path, "file:///arrays"))
        assert [result.group.id for result in resumed.staged] == ["staged", "queued"]
        restored = [msgspec.structs.replace(sample, url="file:///arrays") for sample in batch.samples]
        assert resumed.step_loop.phase is Phase.SHIPPING
        assert ENCODER.encode(resumed.step_loop.batch.samples) == ENCODER.encode(restored)
        assert [e.id for e in resumed.step_loop.batch.cohort.episodes] == [e.id for e in batch.cohort.episodes]
        assert resumed.step_loop.batch.cohort.sampled_trace_ids == batch.cohort.sampled_trace_ids
        assert adopted == [({"shipping": ("test", "k", 1)}, [])] and dispatched == [([], [])]
        # A checkpoint written before the step loop took the batch still holds it.
        resumed.dispatcher.open_work = lambda restores: ([], [])
        resumed.dispatcher.queued_results = lambda: []
        resumed.train_source = o.train_source
        resumed.concurrency = o.concurrency
        assert resumed.open_work({})["batch"] is resumed.step_loop.batch

    asyncio.run(run())


@pytest.mark.parametrize("resume_temperature", [1.5, 0.8])
def test_rollout_checkpoint_preserves_sampling_for_open_and_finished_groups(tmp_path, resume_temperature):
    def config(temperature):
        return TrainSourceConfig(
            name="test",
            env={"taskset": {"id": "harbor"}},
            sampling={"temperature": temperature, "max_completion_tokens": 64 if temperature == 0.5 else 128},
        )

    def make_env(temperature):
        source = config(temperature)
        env = TrainEnv(source, [], FakeEnv().clients, None, Algorithm(source.algo, None))
        calls = []

        async def run(**kwargs):
            calls.append(kwargs)
            head = episode([trace()], group=kwargs["group_id"])
            task = env.build_task(kwargs["task_data"])
            head.task.key, head.task.hash = task.key, task.hash
            return head

        env.run = run
        return env, calls

    def make_orchestrator(env, sizes):
        o = orchestrator()
        o.resume_step = 3
        o.train_envs = SimpleNamespace(names=["test"], get=lambda name: env)
        o.train_sink = sink(group_size=sizes.get)
        o.train_sink.train_envs = o.train_envs
        o.dispatcher = dispatcher(env)
        o.dispatcher.queued_train_rollouts = o.dispatcher.finished_train_rollouts = 0
        o.train_source = SimpleNamespace(open_groups={}, reopened=[], adopt_open_groups=lambda *args: None)
        o.concurrency = SimpleNamespace(max_inflight=8)
        return o

    async def finish(d, task):
        head = await task
        meta = d.inflight.pop(task)
        await d.emit_episode(meta, d.groups[meta.group_id], head)
        return d.out_q.get_nowait()

    async def dispatch(d, g, resumed=False):
        d.groups[g.group_id] = g
        assert await d.schedule_group_episode(g.group_id, g, resumed=resumed)
        return next(task for task, meta in d.inflight.items() if meta.group_id == g.group_id)

    async def run():
        env, calls = make_env(0.5)
        old = dataclasses.replace(group(to_schedule=2), target_episodes=2)
        staged = dataclasses.replace(group(to_schedule=1), step=4, target_episodes=1)
        fresh = dataclasses.replace(group(to_schedule=1), step=4, target_episodes=1)
        sizes = {str(g.group_id): g.target_episodes for g in (old, staged, fresh)}
        o = make_orchestrator(env, sizes)

        first = await finish(o.dispatcher, await dispatch(o.dispatcher, old))
        assert calls[-1]["sampling"].temperature == 0.5
        await o.train_sink.add(first)
        env.reconfigure(config(1.5), step=4)
        o.staged.append(await finish(o.dispatcher, await dispatch(o.dispatcher, staged)))
        assert calls[-1]["sampling"].temperature == 1.5

        # The older group's last episode is in flight when the checkpoint is taken.
        task = await dispatch(o.dispatcher, old)
        restore = restore_ref("old")
        work = o.open_work({o.dispatcher.inflight[task].dispatch_id: restore})
        write_open_work(work, tmp_path)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        env, calls = make_env(resume_temperature)
        resumed = make_orchestrator(env, sizes)
        resumed.resume_open_work(read_open_work(tmp_path, "file:///arrays"))

        restored_group = resumed.dispatcher.groups[old.group_id]
        last = await finish(resumed.dispatcher, await dispatch(resumed.dispatcher, restored_group, resumed=True))
        assert calls[-1]["restore"] == restore.path
        assert calls[-1]["sampling"].temperature == 0.5
        assert calls[-1]["sampling"].max_tokens == 64
        await resumed.train_sink.add(last)
        await resumed.train_sink.add(resumed.staged.popleft())
        new = await finish(resumed.dispatcher, await dispatch(resumed.dispatcher, fresh))
        assert calls[-1]["sampling"].temperature == resume_temperature
        assert calls[-1]["sampling"].max_tokens == 128
        await resumed.train_sink.add(new)

        temperatures = {
            trace_id: [sample.ref.temperature for sample in samples]
            for trace_id, samples in resumed.train_sink.pending_batch.items()
        }
        assert temperatures[first.traces[0].id] == [0.5]
        assert temperatures[last.traces[0].id] == [0.5]
        assert sorted(temperatures.values()) == sorted([[0.5], [0.5], [1.5], [resume_temperature]])

    asyncio.run(run())


def train_env(name: str, num_tasks: int = 4) -> SimpleNamespace:
    tasks = [vf.Task(vf.TaskData(idx=i, prompt=f"task {i}")) for i in range(num_tasks)]
    config = SimpleNamespace(ratio=1.0, curriculum=CurriculumConfig(), group_size=2)
    return SimpleNamespace(name=name, tasks=iter(tasks), num_tasks=num_tasks, config=config)


def test_a_checkpoint_with_rollouts_continues_its_open_groups_instead_of_rerunning_them(tmp_path):
    source = TrainSource([train_env("a")])
    request = source.next_task(step=1)
    episodes = [OpenEpisode(uuid.UUID(request.group_id), restore_ref("t1", "/elsewhere"))]
    work = open_work(episodes=episodes, open_groups=dict(source.open_groups))

    def checkpoint(output_dir, rollouts: bool) -> CheckpointManager:
        manager = CheckpointManager(output_dir, OrchestratorCheckpointConfig(rollouts=rollouts))
        ckpt_path = manager.get_ckpt_path(6)
        (ckpt_path / "rollouts" / ARRAYS_DIR).mkdir(parents=True)
        (ckpt_path / "rollouts" / ARRAYS_DIR / "blob").write_bytes(b"arrays")
        (ckpt_path / "rollouts" / "t1.restore").write_bytes(b"point")
        write_open_work(work, ckpt_path / "rollouts")
        write_state({**build_state(Progress(step=7), source, {}), "rollouts": True}, ckpt_path)
        return manager

    manager = checkpoint(tmp_path / "run", rollouts=True)
    resumed = TrainSource([train_env("a")])
    progress = Progress()
    loaded = manager.load(progress, resumed, step=6)
    assert progress.step == 7 and not resumed.reopened
    resumed.adopt_open_groups(loaded["open_groups"], loaded["reopened"])
    assert resumed.open_groups == source.open_groups
    # The restore file is found where the checkpoint is now, and read in this run.
    (restored,) = loaded["episodes"]
    assert restored.restore.path == str((manager.ckpt_dir / RESUMED_DIR / "t1.restore").resolve())
    assert owned_snapshots(loaded) == [{"id": "s-t1"}]
    # The arrays and the restore file outlive the checkpoint directory.
    shutil.rmtree(manager.get_ckpt_path(6))
    assert (manager.ckpt_dir / RESUMED_DIR / "blob").read_bytes() == b"arrays"
    assert (manager.ckpt_dir / RESUMED_DIR / "t1.restore").read_bytes() == b"point"

    # A fork of the checkpoint leaves the snapshots to the run that took them.
    fork = CheckpointManager(tmp_path / "fork", OrchestratorCheckpointConfig(rollouts=True))
    source_path = checkpoint(tmp_path / "other", rollouts=True).get_ckpt_path(6)
    forked = fork.load(Progress(), TrainSource([train_env("a")]), step=6, path=source_path)
    assert owned_snapshots(forked) == []
    assert forked["episodes"][0].restore.path == str((fork.ckpt_dir / RESUMED_DIR / "t1.restore").resolve())

    # Without ckpt.rollouts the open groups re-run whole, as from a checkpoint without rollouts.
    manager = checkpoint(tmp_path / "off", rollouts=False)
    rerun = TrainSource([train_env("a")])
    assert manager.load(Progress(), rerun, step=6) is None
    assert [(env_name, task.key) for env_name, task, _ in rerun.reopened] == [("a", request.task.key)]


def test_a_forked_writer_completes_the_checkpoint(tmp_path):
    async def run():
        s = sink(group_size={"open": 2}.get)
        await s.add(episode([trace()], group="open"))
        source = TrainSource([train_env("a")])
        manager = CheckpointManager(tmp_path, OrchestratorCheckpointConfig(rollouts=True))
        work = open_work(sink=s.state_dict())
        state = build_state(Progress(step=7), source, {})
        pid = manager.fork_writer(state, work, step=6, freeze=False)
        # The writer holds the work as of the fork.
        s.pending_groups["open"].clear()
        assert await wait_for_writer(pid) >= 0.0

        loaded = manager.load(Progress(), TrainSource([train_env("a")]), step=6)
        assert [e.id for e in loaded["sink"]["pending_groups"]["open"]] == [
            e.id for e in work["sink"]["pending_groups"]["open"]
        ]
        # An earlier attempt's checkpoint of the step is cleared before it is written again.
        manager.clear(6)
        assert not (manager.get_ckpt_path(6) / "progress.pt").exists()
        assert not (manager.get_ckpt_path(6) / "rollouts").exists()

    asyncio.run(run())


def test_the_ledger_deletes_the_snapshots_of_pruned_steps(tmp_path):
    async def run():
        ckpt_dir = tmp_path / "checkpoints"
        refused: set[str] = set()
        deleted: list[str] = []

        async def discard(snapshots: list[dict]) -> list[str]:
            ids = [snapshot["id"] for snapshot in snapshots if snapshot["id"] not in refused]
            deleted.extend(ids)
            return ids

        def snapshot(name: str) -> dict:
            return {"id": name}

        ledger = SnapshotLedger(ckpt_dir / "rollout_snapshots.json")
        for step in (2, 4):
            (ckpt_dir / f"step_{step}").mkdir(parents=True)
        ledger.record(2, [snapshot("a"), snapshot("shared")])
        ledger.record(4, [snapshot("b"), snapshot("shared")])
        # Every checkpoint on disk keeps its snapshots.
        assert await ledger.sweep(ckpt_dir, discard) == 0 and deleted == []

        # The trainer's cleanup removed step 2: its snapshots go, except the one step 4 holds too.
        shutil.rmtree(ckpt_dir / "step_2")
        refused.add("a")
        assert await ledger.sweep(ckpt_dir, discard) == 0 and deleted == []
        # A refused snapshot stays in the ledger, also for a resumed run, until a sweep deletes it.
        ledger = SnapshotLedger(ckpt_dir / "rollout_snapshots.json")
        assert ledger.orphans == [snapshot("a")] and set(ledger.steps) == {4}
        refused.clear()
        assert await ledger.sweep(ckpt_dir, discard) == 1 and deleted == ["a"]
        assert ledger.orphans == []

        # A snapshot that restores nothing, and those of a step written again, go right away.
        ledger.orphan([snapshot("unused")])
        ledger.record(4, [snapshot("c"), snapshot("shared")])
        assert await ledger.sweep(ckpt_dir, discard) == 2 and deleted == ["a", "unused", "b"]
        assert SnapshotLedger(ckpt_dir / "rollout_snapshots.json").steps == {4: [snapshot("c"), snapshot("shared")]}

    asyncio.run(run())


def test_the_last_sweep_deletes_the_snapshots_of_steps_the_trainer_still_removes(tmp_path):
    async def run():
        ckpt_dir = tmp_path / "checkpoints"
        deleted: list[str] = []

        async def discard(snapshots: list[dict]) -> list[str]:
            deleted.extend(snapshot["id"] for snapshot in snapshots)
            return [snapshot["id"] for snapshot in snapshots]

        ledger = SnapshotLedger(ckpt_dir / "rollout_snapshots.json")
        # Step 10 is the run's last: it holds no rollouts, and the trainer removes
        # step 3 only after it saved step 10, when the orchestrator is gone.
        for step in (3, 6, 9, 10):
            (ckpt_dir / f"step_{step}").mkdir(parents=True)
        for step in (3, 6, 9):
            ledger.record(step, [{"id": f"s{step}"}])

        def kept(recorded: list[int]) -> set[int]:
            return kept_ckpt_steps([*recorded, 10], keep_last=3, keep_interval=None)

        assert await ledger.sweep(ckpt_dir, discard) == 0
        assert await ledger.sweep(ckpt_dir, discard, kept) == 1 and deleted == ["s3"]
        assert set(ledger.steps) == {6, 9}

    asyncio.run(run())


def test_checkpoint_retention_keeps_the_newest_and_the_interval_steps():
    steps = [3, 6, 9, 10, 20]
    assert kept_ckpt_steps(steps, None, None) == set(steps)
    assert kept_ckpt_steps(steps, 2, None) == {10, 20}
    assert kept_ckpt_steps(steps, None, 10) == {10, 20}
    assert kept_ckpt_steps(steps, 1, 3) == {3, 6, 9, 20}
