import asyncio
from types import SimpleNamespace

from prime_rl.orchestrator.watcher import WeightWatcher


def test_restarted_engines_rejoin_on_the_current_version():
    calls = []

    class Receiver:
        def next_version(self, current):
            return 5 if "rejoin v4" in calls else current

        async def wait_published(self, step, cancelled):
            pass

        async def receive(self, step):
            calls.append(f"receive v{step}")
            watcher.stopped.set()

        async def rejoin(self, step):
            calls.append(f"rejoin v{step}")

    watcher = WeightWatcher(Receiver(), policy=SimpleNamespace(version=4), observers=[], ckpt_step=4, poll_interval=0)

    asyncio.run(asyncio.wait_for(watcher.start(), timeout=5))

    assert calls == ["rejoin v4", "receive v5"]
