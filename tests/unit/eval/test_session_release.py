import asyncio
from types import SimpleNamespace

import pytest

from prime_rl.env.heads import EpisodeHead
from prime_rl.orchestrator.dispatcher import Dispatcher
from prime_rl.orchestrator.types import Policy


@pytest.mark.parametrize("enabled", [False, True])
def test_router_releases_hold_capacity_or_drain_on_stop(enabled):
    async def run():
        pending = asyncio.Event()
        release = asyncio.Event()
        started = []
        finished = []

        async def finish_sessions(ids):
            started.extend(ids)
            if len(started) == 2:
                pending.set()
            await release.wait()
            finished.extend(ids)

        client = SimpleNamespace(finish_sessions=finish_sessions)
        dispatcher = Dispatcher(
            train_envs=None,
            eval_envs=None,
            train_source=None,
            eval_source=None,
            policy_clients=client,
            policy=Policy(version=0, model_name="m"),
            progress=None,
            initial_max_inflight=1,
            max_inflight_ceiling=1,
            dispatch_per_minute=None,
            run_id="test",
            run_name=None,
            policy_weights_change=False,
            overlap_session_releases=enabled,
        )
        head = EpisodeHead.model_construct()
        first = asyncio.create_task(dispatcher._finish_sessions(client, {"a"}, head))
        second = asyncio.create_task(dispatcher._finish_sessions(client, {"b"}, head))
        await pending.wait()
        # With one permit, only the first rollout can leave cleanup to stop().
        assert first.done() is enabled
        assert not second.done()
        stop = asyncio.create_task(dispatcher.stop())
        await dispatcher.stopped.wait()
        if enabled:
            assert not stop.done()
        release.set()
        await asyncio.gather(first, second, stop)
        assert sorted(finished) == ["a", "b"]

    asyncio.run(asyncio.wait_for(run(), 5))
