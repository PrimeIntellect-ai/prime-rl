"""An env spreads its runs over its server's replicas, least loaded first."""

import asyncio
from collections import Counter
from types import SimpleNamespace

from prime_rl.env.types import SKIP_CLOSED, RestoreRef, SaveResponse
from prime_rl.orchestrator import envs
from prime_rl.orchestrator.envs import Env


class FakeClient:
    def __init__(self):
        self.runs = 0
        self.release = asyncio.Event()

    async def run(self, **kwargs):
        self.runs += 1
        await self.release.wait()


def test_runs_go_to_the_least_loaded_replica():
    async def run():
        env = Env(SimpleNamespace(resolved_name="env"), None, [])
        env._env_clients = [FakeClient(), FakeClient()]
        env._in_flight = [0, 0]
        client = None
        tasks = [
            asyncio.create_task(env.run(client, "m", env.sampling, None, {}, request_id=f"r{i}")) for i in range(4)
        ]
        await asyncio.sleep(0)
        assert [c.runs for c in env._env_clients] == [2, 2]
        # A save finds each run on its replica.
        assert env._replica_of == {"r0": 0, "r1": 1, "r2": 0, "r3": 1}
        env._env_clients[0].release.set()
        await asyncio.sleep(0)
        assert env._in_flight == [0, 2]
        tasks.append(asyncio.create_task(env.run(client, "m", env.sampling, None, {})))
        await asyncio.sleep(0)
        assert env._env_clients[0].runs == 3
        env._env_clients[1].release.set()
        await asyncio.gather(*tasks)
        assert env._in_flight == [0, 0] and env._replica_of == {}

    asyncio.run(run())


class SaveClient:
    def __init__(self, request_id: str, *, fails: bool = False, waits: bool = False):
        self.restore = RestoreRef(trace_id=f"t-{request_id}", path=f"/ckpt/t-{request_id}.restore", snapshot={})
        self.request_id = request_id
        self.fails = fails
        self.release = asyncio.Event()
        if not waits:
            self.release.set()

    async def save(self, directory: str, timeout: float) -> SaveResponse:
        await self.release.wait()
        if self.fails:
            raise RuntimeError("worker failed")
        return SaveResponse(restores={self.request_id: self.restore}, orphans=[{"id": f"unused-{self.request_id}"}])


def test_save_merges_the_replicas_that_answer_in_time(monkeypatch):
    monkeypatch.setattr(envs, "SAVE_REPLY_SECONDS", 0.0)

    async def run():
        env = Env(SimpleNamespace(resolved_name="test"), None, [])
        fast, failing, slow = SaveClient("r1"), SaveClient("r2", fails=True), SaveClient("r3", waits=True)
        env._env_clients = [fast, failing, slow]
        restores = await env.save("/ckpt", timeout=0.05)
        assert restores == {"r1": fast.restore}
        assert env.orphan_snapshots == [{"id": "unused-r1"}]
        assert env.late_restores == []
        # What a slow replica saved after all is kept apart, for its owner to delete.
        slow.release.set()
        for _ in range(3):
            await asyncio.sleep(0)
        assert env.late_restores == [slow.restore]
        assert env.orphan_snapshots == [{"id": "unused-r1"}, {"id": "unused-r3"}]

    asyncio.run(run())


class ListedClient:
    """A replica that answers a listed save once it is closed, or when the test lets it."""

    def __init__(self, reply: SaveResponse, *, confirms: bool = True):
        self.reply = reply
        self.confirms = confirms
        self.answer = asyncio.Event()
        self.saves: list[list[str]] = []
        self.closes: list[str] = []

    async def save(self, directory: str, timeout: float, save_id: str, request_ids: list[str]) -> SaveResponse:
        self.saves.append(request_ids)
        await self.answer.wait()
        return self.reply

    async def close_save(
        self, save_id: str, timeout: float | None = None, *, max_labeled_version: int | None = None
    ) -> None:
        self.closes.append(save_id)
        if not self.confirms:
            raise TimeoutError
        self.answer.set()


def ref(request_id: str) -> RestoreRef:
    return RestoreRef(trace_id=f"t-{request_id}", path=f"/ckpt/t-{request_id}.restore", snapshot={"id": request_id})


def test_a_listed_save_goes_to_the_replica_of_each_run_and_ends_at_the_close():
    """Each replica saves the listed runs it holds until the save closes. A replica that
    answered before needs no close; one that does not confirm the close gives the save
    no restore points, since it may start memory checkpoints after the barrier."""

    async def run():
        env = Env(SimpleNamespace(resolved_name="test"), None, [])
        answered = ListedClient(SaveResponse(restores={"r1": ref("r1")}))
        closed = ListedClient(SaveResponse(restores={"r2": ref("r2")}, skipped=[SKIP_CLOSED]))
        silent = ListedClient(SaveResponse(restores={"r5": ref("r5")}), confirms=False)
        env._env_clients = [answered, closed, silent]
        # r4 finished between the cut and the save.
        env._replica_of = {"r1": 0, "r2": 1, "r3": 1, "r5": 2}
        listed = env.start_save("/ckpt", "s", ["r1", "r2", "r3", "r4", "r5"], timeout=5)
        await asyncio.sleep(0)
        assert [c.saves for c in env._env_clients] == [[["r1"]], [["r2", "r3"]], [["r5"]]]
        answered.answer.set()
        await asyncio.sleep(0)

        await env.close_save(listed)
        assert answered.closes == [] and closed.closes == ["s"] and silent.closes == ["s"]
        assert await env.finish_save(listed) == {"r1": ref("r1"), "r2": ref("r2")}
        assert listed.missed == Counter(finished=1, deadline=1, no_reply=1)
        # What the silent replica saved after all is kept apart, for its owner to delete.
        silent.answer.set()
        for _ in range(3):
            await asyncio.sleep(0)
        assert env.late_restores == [ref("r5")]

    asyncio.run(run())
