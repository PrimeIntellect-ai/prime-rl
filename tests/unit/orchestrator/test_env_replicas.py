"""An env spreads its runs over its server's replicas, least loaded first."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

from prime_rl.env.types import RestoreRef, SaveResponse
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
        env = Env(cast(Any, SimpleNamespace(resolved_name="env")), [])
        fake_clients = [FakeClient(), FakeClient()]
        env._env_clients = cast(Any, fake_clients)
        env._in_flight = [0, 0]
        client: Any = None
        tasks = [asyncio.create_task(env.run(client, "m", env.sampling, None, {})) for _ in range(4)]
        await asyncio.sleep(0)
        assert [c.runs for c in fake_clients] == [2, 2]
        fake_clients[0].release.set()
        await asyncio.sleep(0)
        assert env._in_flight == [0, 2]
        tasks.append(asyncio.create_task(env.run(client, "m", env.sampling, None, {})))
        await asyncio.sleep(0)
        assert fake_clients[0].runs == 3
        fake_clients[1].release.set()
        await asyncio.gather(*tasks)
        assert env._in_flight == [0, 0]

    asyncio.run(run())


class SaveClient:
    def __init__(self, request_id: str, *, fails: bool = False, waits: bool = False):
        self.restore = RestoreRef(episode_id=f"e-{request_id}", path=f"/ckpt/e-{request_id}.restore", snapshots=[])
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
        env = Env(cast(Any, SimpleNamespace(resolved_name="test")), [])
        fast, failing, slow = SaveClient("r1"), SaveClient("r2", fails=True), SaveClient("r3", waits=True)
        env._env_clients = cast(Any, [fast, failing, slow])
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
