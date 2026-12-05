"""An env worker saves each running episode as a restore file, and tells whose run each
restore point continues."""

import asyncio
import pickle
import time
from collections import deque
from types import SimpleNamespace

import verifiers.v1 as vf
from verifiers.v1.env import RunSlot
from verifiers.v1.restore import EpisodeCalls

from prime_rl.env import worker
from prime_rl.env.types import SKIP_CLOSED, SKIP_FINISHED, SKIP_NOT_READY, RestoreRef, SaveRequest
from prime_rl.env.worker import EnvWorker, read_restore
from prime_rl.utils import pathing


def point(trace_id: str, tools: tuple[str, ...] = ()) -> dict:
    """A saved trace: the session data is on the entry of its checkpoint, which holds the
    snapshots of the box and of its tool server VMs."""
    snapshots = {"workspace": {"id": f"s-{trace_id}"}}
    snapshots |= {f"tool:{name}": {"id": f"s-{trace_id}-{name}"} for name in tools}
    checkpoint = {"id": f"c-{trace_id}", "snapshots": snapshots, "session": {}}
    return {"id": trace_id, "checkpoints": [checkpoint]}


def legacy_point(trace_id: str) -> dict:
    """A saved trace of a verifiers whose checkpoint holds one snapshot."""
    checkpoint = {"id": f"c-{trace_id}", "snapshot": {"id": f"s-{trace_id}"}, "session": {}}
    return {"id": trace_id, "checkpoints": [checkpoint]}


def episode_point(episode_id: str, *traces: dict) -> dict:
    """An episode's restore point that continues the running calls of `traces`."""
    calls = [{"seat": "agent", "n": n, "state": "running", "trace": trace} for n, trace in enumerate(traces)]
    snapshots = [snapshot for call in calls for snapshot in call["trace"]["checkpoints"][0]["snapshots"].values()]
    return {
        "episode_point": 1,
        "episode_id": episode_id,
        "calls": calls,
        "snapshots": snapshots,
    }


def test_save_writes_one_restore_point_per_episode_and_deletes_the_snapshots_of_the_rest(tmp_path, monkeypatch):
    discarded: list[str] = []

    class Backend:
        @staticmethod
        async def discard(snapshots) -> list[str]:
            discarded.extend(snapshot.id for snapshot in snapshots)
            # Prime refuses the newest snapshot of a box that still runs: t3's episode goes on.
            return [snapshot.id for snapshot in snapshots if snapshot.id != "s-t3"]

    async def save_all(*, hold: bool, watchdog: bool, timeout: float | None) -> list[dict]:
        # t9's run ended while the checkpoints were taken.
        assert hold and not watchdog
        return [point("t1", tools=("search",)), point("t2"), point("t3"), legacy_point("t9")]

    points = {
        # Two running calls of one episode.
        "e1": (episode_point("e1", point("t1", tools=("search",)), point("t2")), None),
        # t3's episode also runs an interaction, so it has no restore point.
        "e3": (None, "user call 0: it is an interaction, which no checkpoint can continue"),
        "e5": (None, "agent call 0: the 'subprocess' runtime takes no memory snapshots"),
        # Nothing ran yet: the episode starts over without a reason to report.
        "e6": (episode_point("e6"), None),
    }
    monkeypatch.setattr(worker, "save_all", save_all)
    monkeypatch.setattr(worker, "episode_restore_point", lambda slot, saved: points[slot.id])
    armed: list[bool] = []
    monkeypatch.setattr(worker, "arm_hold_watchdogs", lambda: armed.append(True))
    monkeypatch.setattr(worker, "PrimeBackend", Backend)
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    env_worker = EnvWorker.__new__(EnvWorker)
    env_worker.taskset_id = "tasks"
    env_worker._warned_skips = set()
    env_worker._slots = {f"r{e[1:]}": RunSlot(task=None, id=e, traces=[SimpleNamespace(id="t")]) for e in points}

    directory = tmp_path / "rollouts"
    response = asyncio.run(env_worker._save(SaveRequest(dir=str(directory))))

    assert set(response.restores) == {"r1"}
    ref = response.restores["r1"]
    assert ref.episode_id == "e1"
    assert ref.snapshots == [{"id": "s-t1"}, {"id": "s-t1-search"}, {"id": "s-t2"}]
    assert ref.path == str(directory / "e1.restore")
    assert [file.name for file in directory.iterdir()] == ["e1.restore"]
    assert read_restore(ref.path) == ("e1", points["e1"][0])
    # The holds end by themselves only once the restore files are written.
    assert armed == [True]
    assert discarded == ["s-t3", "s-t9"]
    # A snapshot the worker could not delete goes to the owner, which retries.
    assert response.orphans == [{"id": "s-t3"}]
    # One reason per running episode without a restore point, without the call it names.
    assert sorted(response.skipped) == [
        "it is an interaction, which no checkpoint can continue",
        "the 'subprocess' runtime takes no memory snapshots",
    ]


def test_a_restore_point_of_an_older_checkpoint(tmp_path, monkeypatch):
    """A file and a reference written when a restore point continued a single trace: the
    reference still reads, the file (pickled then) does not, so its episode starts over."""
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    path = tmp_path / "t1.restore"
    path.write_bytes(pickle.dumps({"episode_id": "e1", "trace": point("t1")}))
    assert read_restore(str(path)) is None

    ref = RestoreRef.__new__(RestoreRef)
    ref.__setstate__(
        {
            "__dict__": {"trace_id": "t1", "path": str(path), "snapshot": {"id": "s-t1"}},
            "__pydantic_extra__": None,
            "__pydantic_fields_set__": {"trace_id", "path", "snapshot"},
            "__pydantic_private__": None,
        }
    )
    assert (ref.episode_id, ref.path, ref.snapshots) == ("t1", str(path), [{"id": "s-t1"}])


def test_an_unreadable_restore_file_starts_the_rollout_over(tmp_path, monkeypatch):
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    assert read_restore(str(tmp_path / "missing.restore")) is None
    (tmp_path / "broken.restore").write_bytes(b"\xc1 not msgpack")
    assert read_restore(str(tmp_path / "broken.restore")) is None


def test_a_restore_file_outside_the_run_directory_is_not_read(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(pathing, "_save_root", str((tmp_path / "run").resolve()))
    worker.write_restores(tmp_path, [("e1", episode_point("e1", point("t1")))])
    assert read_restore(str(tmp_path / "e1.restore")) is None
    assert read_restore(str(tmp_path / "run" / ".." / "e1.restore")) is None


def test_an_unencodable_restore_point_is_dropped_without_failing_other_episodes(tmp_path, monkeypatch):
    discarded: list[str] = []

    class Backend:
        @staticmethod
        async def discard(snapshots) -> list[str]:
            discarded.extend(snapshot.id for snapshot in snapshots)
            return [snapshot.id for snapshot in snapshots]

    async def save_all(*, hold: bool, watchdog: bool, timeout: float | None) -> list[dict]:
        return [point("t1"), point("t2")]

    bad_point = episode_point("e2", point("t2"))
    bad_point["unencodable"] = object()
    points = {
        "e1": (episode_point("e1", point("t1")), None),
        "e2": (bad_point, None),
    }
    monkeypatch.setattr(worker, "save_all", save_all)
    monkeypatch.setattr(worker, "episode_restore_point", lambda slot, saved: points[slot.id])
    monkeypatch.setattr(worker, "arm_hold_watchdogs", lambda: None)
    monkeypatch.setattr(worker, "PrimeBackend", Backend)
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    env_worker = EnvWorker.__new__(EnvWorker)
    env_worker.taskset_id = "tasks"
    env_worker._warned_skips = set()
    env_worker._slots = {f"r{e[1:]}": RunSlot(task=None, id=e, traces=[SimpleNamespace(id="t")]) for e in points}

    directory = tmp_path / "rollouts"
    response = asyncio.run(env_worker._save(SaveRequest(dir=str(directory))))

    assert set(response.restores) == {"r1"}
    assert [file.name for file in directory.iterdir()] == ["e1.restore"]
    assert discarded == ["s-t2"]
    assert response.skipped == ["its restore file could not be written"]


def test_a_restore_reference_from_before_snapshots_holds_its_one_snapshot():
    ref = RestoreRef.model_validate({"trace_id": "t1", "path": "p", "snapshot": {"id": "s1"}})
    assert (ref.episode_id, ref.snapshots) == ("t1", [{"id": "s1"}])
    # A reference from before episodes were saved whole, with every snapshot.
    ref = RestoreRef.model_validate({"trace_id": "t1", "path": "p", "snapshots": [{"id": "s1"}]})
    assert (ref.episode_id, ref.snapshots) == ("t1", [{"id": "s1"}])


def slot(episode_id: str, *trace_ids: str) -> RunSlot:
    data = vf.TaskData(idx=0, prompt="task")
    task = vf.Task(data)
    calls = EpisodeCalls()
    traces = []
    for trace_id in trace_ids:
        trace = vf.Trace(
            id=trace_id,
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=data, key="key", hash="hash"),
        )
        key, _ = calls.start("agent", task, None)
        calls.minted(key, trace)
        traces.append(trace)
    return RunSlot(task, id=episode_id, traces=traces, calls=calls)


class FakeRollout:
    """A running rollout: its save returns a saved trace whose memory checkpoint started at
    ``started``, or nothing for ``skipped``."""

    def __init__(self, trace_id: str, *, skipped: str | None = None, started: float = 0.0) -> None:
        self.trace = SimpleNamespace(id=trace_id)
        self.save_skipped = skipped
        self.started = started
        self.saves: list[bool] = []
        self.released = 0
        self.disowned: list[dict] = []

    async def save(self, *, hold: bool, watchdog: bool) -> dict | None:
        assert not watchdog
        self.saves.append(hold)
        if self.save_skipped is not None:
            return None
        saved = point(self.trace.id)
        saved["checkpoints"][0]["time"] = {"start": self.started or time.time()}
        return saved

    def release(self) -> None:
        self.released += 1

    def disown(self, saved: dict) -> None:
        self.disowned.append(saved)


def listed_worker(tmp_path, monkeypatch, rollouts: list[FakeRollout], slots: dict) -> EnvWorker:
    monkeypatch.setattr(worker, "LIVE", rollouts)
    monkeypatch.setattr(worker, "SAVE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    env_worker = EnvWorker.__new__(EnvWorker)
    env_worker.taskset_id = "tasks"
    env_worker._warned_skips = set()
    env_worker._windows = {}
    env_worker._closed_saves = deque(maxlen=worker.CLOSED_SAVES_KEPT)
    env_worker._slots = slots
    return env_worker


def test_a_listed_save_holds_the_rollouts_until_their_episode_restore_point_is_assembled(tmp_path, monkeypatch):
    """A listed save writes one restore file for both running calls of an episode."""
    saved, unsaveable, unlisted, other_call = (
        FakeRollout("t1"),
        FakeRollout("t2", skipped="its memory snapshot failed"),
        FakeRollout("t3"),
        FakeRollout("t4"),
    )
    env_worker = listed_worker(
        tmp_path,
        monkeypatch,
        [saved, unsaveable, unlisted, other_call],
        {"r1": slot("e1", "t1", "t4"), "r2": slot("e2", "t2"), "r3": slot("e3", "t3")},
    )
    directory = tmp_path / "rollouts"
    # r5 runs on another worker, or finished before the save arrived.
    request = SaveRequest(dir=str(directory), save_id="s", request_ids=["r1", "r2", "r5"], timeout=5)
    response = asyncio.run(env_worker._save(request))

    assert set(response.restores) == {"r1"}
    assert response.restores["r1"].path == str(directory / "e1.restore")
    episode_id, restore = read_restore(response.restores["r1"].path)
    assert episode_id == "e1"
    assert [call["trace"]["id"] for call in restore["calls"]] == ["t1", "t4"]
    assert response.restores["r1"].snapshots == [{"id": "s-t1"}, {"id": "s-t4"}]
    assert saved.saves == other_call.saves == [True]
    assert saved.released == other_call.released == 1
    assert unsaveable.saves == [True] and unsaveable.released == 0
    assert unlisted.saves == []
    assert response.skipped == ["its memory snapshot failed"]
    assert env_worker._windows == {}


def test_a_listed_save_tries_again_until_a_rollout_can_take_its_memory_checkpoint(tmp_path, monkeypatch):
    async def run():
        booting = FakeRollout("t1", skipped=worker.NOT_RUNNING)
        rollouts: list = []
        slots = {"r1": slot("e1", "t1"), "r2": slot("e2", "t2"), "r3": slot("e3", "t3")}
        env_worker = listed_worker(tmp_path, monkeypatch, rollouts, slots)
        still_booting = asyncio.Event()
        try_save = env_worker._try_save

        async def observe_retry(request_id, *args):
            result = await try_save(request_id, *args)
            if request_id == "r2" and result[1] == worker.NOT_BOOTED and booting.released:
                still_booting.set()
            return result

        monkeypatch.setattr(env_worker, "_try_save", observe_retry)
        request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1", "r2", "r3"], timeout=5)
        save = asyncio.create_task(env_worker._save(request))
        # None has booted its box yet; r3 ends, then t1 boots, in setup, and starts its program.
        await asyncio.sleep(0.05)
        del slots["r3"]
        rollouts.append(booting)
        await asyncio.sleep(0.05)
        assert booting.saves and not save.done()
        booting.save_skipped = None
        # t2 never boots: the save closes while it cannot take one yet.
        await asyncio.wait_for(still_booting.wait(), 1)
        env_worker._close_save("s")
        response = await save
        assert set(response.restores) == {"r1"}
        assert sorted(response.skipped) == sorted([f"{SKIP_NOT_READY} ({worker.NOT_BOOTED})", SKIP_FINISHED])

    asyncio.run(run())


def test_a_listed_save_drops_a_point_if_another_trace_started_during_capture(tmp_path, monkeypatch):
    episode = slot("e1", "t1")
    rollout = FakeRollout("t1")
    save = rollout.save

    async def save_with_second_trace(*, hold, watchdog):
        episode.traces.append(SimpleNamespace(id="t2"))
        return await save(hold=hold, watchdog=watchdog)

    monkeypatch.setattr(rollout, "save", save_with_second_trace)
    env_worker = listed_worker(tmp_path, monkeypatch, [rollout], {"r1": episode})
    request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1"], timeout=5)
    response = asyncio.run(env_worker._save(request))

    assert not response.restores
    assert response.skipped == [worker.EPISODE_CHANGED]
    assert rollout.released == 1 and [saved["id"] for saved in rollout.disowned] == ["t1"]


def test_no_memory_checkpoint_that_starts_after_the_close_is_a_restore_point(tmp_path, monkeypatch):
    """A checkpoint the rollout started after the close may hold tokens of the next policy:
    the rollout takes its snapshot back. A run still waiting for its turn at the close
    starts none."""

    async def run():
        late = FakeRollout("t1", started=time.time() + 60)
        waiting = FakeRollout("t2")
        env_worker = listed_worker(
            tmp_path, monkeypatch, [late, waiting], {"r1": slot("e1", "t1"), "r2": slot("e2", "t2")}
        )
        monkeypatch.setattr(worker, "SAVES_IN_FLIGHT", 1)
        gate_holder = asyncio.Event()
        original = late.save

        async def slow_save(*, hold: bool, watchdog: bool) -> dict | None:
            await gate_holder.wait()
            return await original(hold=hold, watchdog=watchdog)

        late.save = slow_save
        request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1", "r2"], timeout=5)
        save = asyncio.create_task(env_worker._save(request))
        await asyncio.sleep(0.01)
        env_worker._close_save("s")
        gate_holder.set()
        response = await save
        assert response.restores == {}
        assert sorted(response.skipped) == [SKIP_CLOSED, SKIP_CLOSED]
        assert late.released == 1 and [saved["id"] for saved in late.disowned] == ["t1"]
        assert waiting.saves == []

    asyncio.run(run())


def test_a_listed_save_drops_an_episode_whose_other_call_finishes_after_the_close(tmp_path, monkeypatch):
    async def run():
        episode = slot("e1", "t1", "t2")
        running = FakeRollout("t1")
        env_worker = listed_worker(tmp_path, monkeypatch, [running], {"r1": episode})
        captured = asyncio.Event()
        return_snapshot = asyncio.Event()
        original = running.save

        async def save(*, hold, watchdog):
            point = await original(hold=hold, watchdog=watchdog)
            captured.set()
            await return_snapshot.wait()
            return point

        monkeypatch.setattr(running, "save", save)
        request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1"], timeout=5)
        saving = asyncio.create_task(env_worker._save(request))
        await asyncio.wait_for(captured.wait(), 1)
        env_worker._close_save("s")
        episode.calls.finished(("agent", 1), episode.traces[1])
        return_snapshot.set()

        response = await asyncio.wait_for(saving, 1)
        assert response.restores == {}
        assert response.skipped == [SKIP_CLOSED]
        assert running.released == 1 and [point["id"] for point in running.disowned] == ["t1"]

    asyncio.run(run())


def test_a_save_whose_close_arrived_first_takes_no_memory_checkpoint(tmp_path, monkeypatch):
    """The client sends each request from its own task, so a close can reach the worker
    before its save: the save then opens closed and starts nothing."""
    running = FakeRollout("t1")
    env_worker = listed_worker(tmp_path, monkeypatch, [running], {"r1": slot("e1", "t1")})
    env_worker._close_save("s")
    request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1"], timeout=5)
    response = asyncio.run(env_worker._save(request))
    assert response.restores == {}
    assert response.skipped == [SKIP_CLOSED]
    assert running.saves == []
    assert env_worker._windows == {}
