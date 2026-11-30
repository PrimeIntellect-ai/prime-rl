"""An env worker saves its running rollouts as restore files, and tells whose run each
restore point continues."""

import asyncio
import time
import weakref
from collections import deque
from types import SimpleNamespace

from verifiers.v1.env import RunSlot

from prime_rl.env import worker
from prime_rl.env.types import SKIP_CLOSED, SKIP_FINISHED, SKIP_NOT_READY, SaveRequest
from prime_rl.env.worker import EnvWorker, read_restore
from prime_rl.utils import pathing


def point(trace_id: str) -> dict:
    """A saved trace: the session data is on the entry of its checkpoint."""
    checkpoint = {"id": f"c-{trace_id}", "snapshot": {"id": f"s-{trace_id}"}, "session": {}}
    return {"id": trace_id, "checkpoints": [checkpoint]}


def slot(episode_id: str, *trace_ids: str) -> RunSlot:
    return RunSlot(task=None, id=episode_id, traces=[SimpleNamespace(id=trace_id) for trace_id in trace_ids])


def test_save_maps_restore_points_to_runs_and_deletes_the_snapshots_of_the_rest(tmp_path, monkeypatch):
    discarded: list[str] = []

    class Backend:
        @staticmethod
        async def discard(snapshots) -> list[str]:
            discarded.extend(snapshot.id for snapshot in snapshots)
            # Prime refuses the newest snapshot of a box that still runs: t2's episode goes on.
            return [snapshot.id for snapshot in snapshots if snapshot.id != "s-t2"]

    async def save_all(skipped: dict[str, int], *, hold: bool, watchdog: bool, timeout: float | None) -> list[dict]:
        # t9's run ended while the checkpoints were taken; t2 is one trace of a multi-agent episode.
        assert hold and not watchdog
        skipped["the 'subprocess' runtime takes no memory snapshots"] = 2
        return [point("t1"), point("t2"), point("t9"), point("../t4")]

    monkeypatch.setattr(worker, "save_all", save_all)
    armed: list[bool] = []
    monkeypatch.setattr(worker, "arm_hold_watchdogs", lambda: armed.append(True))
    monkeypatch.setattr(worker, "PrimeBackend", Backend)
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    env_worker = EnvWorker.__new__(EnvWorker)
    env_worker.taskset_id = "tasks"
    env_worker._warned_skips = set()
    env_worker._slots = {
        "r1": slot("e1", "t1"),
        "r2": slot("e2", "t2", "t3"),
        "r4": slot("e4", "../t4"),
        "r5": slot("e5"),
    }

    directory = tmp_path / "rollouts"
    response = asyncio.run(env_worker._save(SaveRequest(dir=str(directory))))

    assert set(response.restores) == {"r1"}
    # A snapshot the worker could not delete goes to the owner, which retries.
    assert response.orphans == [{"id": "s-t2"}]
    # The holds end by themselves only once the restore files are written.
    assert armed == [True]
    ref = response.restores["r1"]
    assert ref.trace_id == "t1" and ref.snapshot == {"id": "s-t1"}
    assert ref.path == str(directory / "t1.restore")
    assert [file.name for file in directory.iterdir()] == ["t1.restore"]
    episode_id, restored = read_restore(ref.path)
    assert episode_id == "e1" and restored == point("t1")
    assert discarded == ["s-t2", "s-t9", "s-../t4"]
    # One reason per running rollout without a restore point.
    assert sorted(response.skipped) == [
        *["its episode has more than one trace, or it ended during the save"] * 3,
        *["the 'subprocess' runtime takes no memory snapshots"] * 2,
    ]


def test_an_unreadable_restore_file_starts_the_rollout_over(tmp_path, monkeypatch):
    monkeypatch.setattr(pathing, "_save_root", str(tmp_path.resolve()))
    assert read_restore(str(tmp_path / "missing.restore")) is None
    (tmp_path / "broken.restore").write_bytes(b"not a pickle")
    assert read_restore(str(tmp_path / "broken.restore")) is None


def test_a_restore_file_outside_the_run_directory_is_not_read(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(pathing, "_save_root", str((tmp_path / "run").resolve()))
    worker.write_restores(tmp_path, [("e1", point("t1"))])
    assert read_restore(str(tmp_path / "t1.restore")) is None
    assert read_restore(str(tmp_path / "run" / ".." / "t1.restore")) is None


class FakeRollout:
    """A running rollout: its save returns a saved trace whose memory checkpoint started at
    ``started``, or nothing for ``skipped``."""

    def __init__(self, trace_id: str, *, skipped: str | None = None, started: float = 0.0) -> None:
        self.trace = SimpleNamespace(id=trace_id, nodes=[])
        self.save_skipped = skipped
        self.started = started
        self.saves: list[bool] = []
        self.released = 0
        self.disowned: list[dict] = []

    async def save(self, *, hold: bool) -> dict | None:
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
    env_worker._save_gate = asyncio.Semaphore(worker.SAVES_IN_FLIGHT)
    env_worker._save_locks = weakref.WeakValueDictionary()
    env_worker._slots = slots
    return env_worker


def test_a_listed_save_holds_each_rollout_only_for_its_own_save(tmp_path, monkeypatch):
    """A listed save saves only the listed runs this worker holds, each held while its own
    memory checkpoint is taken and released right after. A run that ended before its
    turn finished first."""
    saved, unsaveable, unlisted = (
        FakeRollout("t1"),
        FakeRollout("t2", skipped="its memory snapshot failed"),
        FakeRollout("t3"),
    )
    env_worker = listed_worker(
        tmp_path,
        monkeypatch,
        [saved, unsaveable, unlisted],
        {"r1": slot("e1", "t1"), "r2": slot("e2", "t2"), "r3": slot("e3", "t3"), "r4": slot("e4", "t4", "t5")},
    )
    directory = tmp_path / "rollouts"
    # r5 runs on another worker, or finished before the save arrived.
    request = SaveRequest(dir=str(directory), save_id="s", request_ids=["r1", "r2", "r4", "r5"], timeout=5)
    response = asyncio.run(env_worker._save(request))

    assert set(response.restores) == {"r1"}
    assert response.restores["r1"].path == str(directory / "t1.restore")
    assert read_restore(response.restores["r1"].path)[0] == "e1"
    assert saved.saves == [True] and saved.released == 1
    assert unsaveable.saves == [True] and unsaveable.released == 0
    assert unlisted.saves == []
    assert sorted(response.skipped) == ["its episode has more than one trace", "its memory snapshot failed"]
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
            if request_id == "r2" and result[2] == worker.NOT_BOOTED and booting.released:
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

    async def save_with_second_trace(*, hold):
        episode.traces.append(SimpleNamespace(id="t2"))
        return await save(hold=hold)

    monkeypatch.setattr(rollout, "save", save_with_second_trace)
    env_worker = listed_worker(tmp_path, monkeypatch, [rollout], {"r1": episode})
    request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=["r1"], timeout=5)
    response = asyncio.run(env_worker._save(request))

    assert not response.restores
    assert response.skipped == [worker.MULTI_TRACE]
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
        env_worker._save_gate = asyncio.Semaphore(1)
        gate_holder = asyncio.Event()
        original = late.save

        async def slow_save(*, hold: bool) -> dict | None:
            await gate_holder.wait()
            return await original(hold=hold)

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


def test_only_fully_labeled_prefixes_can_save_after_the_first_cutoff(tmp_path, monkeypatch):
    async def run():
        captured = asyncio.Event()
        attempts = asyncio.Queue()
        rollouts = [FakeRollout(name) for name in ("labeled", "unlabeled", "partial", "too_new")]
        slots = {r.trace.id: slot(r.trace.id, r.trace.id) for r in rollouts}
        env_worker = listed_worker(tmp_path, monkeypatch, rollouts, slots)

        def save_for(rollout):
            async def after_cutoff(*, hold):
                name = rollout.trace.id
                attempts.put_nowait(name)
                await captured.wait()
                saved = point(name)
                saved["checkpoints"][0].update(time={"start": time.time()}, node=0)
                spans = {
                    "labeled": [{"version": "3", "start": 0, "end": 2}],
                    "unlabeled": [],
                    "partial": [{"version": "3", "start": 0, "end": 1}],
                    "too_new": [{"version": "4", "start": 0, "end": 2}],
                }
                saved["nodes"] = [{"sampled": True, "mask": [False, True, True], "weight_versions": spans[name]}]
                return saved

            return after_cutoff

        for rollout in rollouts:
            monkeypatch.setattr(rollout, "save", save_for(rollout))
        request = SaveRequest(dir=str(tmp_path / "rollouts"), save_id="s", request_ids=list(slots), timeout=5)
        saving = asyncio.create_task(env_worker._save(request))
        for _ in rollouts:
            await asyncio.wait_for(attempts.get(), 1)
        env_worker._close_save("s", max_labeled_version=3)
        captured.set()
        response = await saving

        assert set(response.restores) == {"labeled"}
        assert response.skipped == [SKIP_CLOSED] * 3
        assert [len(rollout.disowned) for rollout in rollouts] == [0, 1, 1, 1]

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
