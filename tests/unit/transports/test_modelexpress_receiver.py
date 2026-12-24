import asyncio
from types import SimpleNamespace

import pytest

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    INSTALLED_MARKER,
    RECEIVER_READY_MARKER,
    REFUSED,
    SENDER_READY_MARKER,
    SPARSE_KIND,
    VERSION_MARKER,
)

pytest.importorskip("modelexpress_rl")

STEP = 3


class Trainer:
    """The trainer side of the handshake, up to the stage a test stops it at."""

    def __init__(self, step_dir, states):
        self.step_dir, self.states = step_dir, states

    async def wait_for(self, marker):
        while not (self.step_dir / marker).exists():
            await asyncio.sleep(0.01)

    async def announce(self, uid, state, kind=""):
        if self.step_dir.exists():
            for marker in self.step_dir.iterdir():
                marker.unlink()
        self.step_dir.mkdir(parents=True, exist_ok=True)
        (self.step_dir / SENDER_READY_MARKER).touch()
        await self.wait_for(RECEIVER_READY_MARKER)
        self.states[uid] = state
        (self.step_dir / VERSION_MARKER).write_text(uid + kind)

    async def finish(self, uid):
        await self.wait_for(INSTALLED_MARKER)
        assert (self.step_dir / INSTALLED_MARKER).read_text() == uid
        (self.step_dir / FINISHED_MARKER).touch()


@pytest.fixture
def broadcast(tmp_path):
    from prime_rl.transports.weights.receiver.modelexpress import ModelExpressWeightReceiver

    installed, states = [], {}

    async def install(*, version_uid, step):
        installed.append((version_uid, step))

    receiver = ModelExpressWeightReceiver(
        tmp_path,
        ModelExpressWeightBroadcastConfig(),
        SimpleNamespace(update_modelexpress_weights=install),
        "model",
    )
    receiver._control = SimpleNamespace(
        get_weight_version=lambda uid: SimpleNamespace(state=states[uid]), delete_weight_version=lambda uid: None
    )
    return receiver, Trainer(receiver.step_dir(STEP), states), installed


async def run(receiver, trainer_steps):
    await asyncio.wait_for(asyncio.gather(receiver.sync_startup(STEP, 5), trainer_steps), timeout=10)


@pytest.mark.parametrize("dies", ["offered", "announced", "installed"])
def test_receiver_serves_the_offer_of_a_restarted_trainer(broadcast, dies):
    from modelexpress_rl import WeightVersionState

    receiver, trainer, installed = broadcast

    async def trainer_steps():
        if dies == "offered":
            trainer.step_dir.mkdir(parents=True)
            (trainer.step_dir / SENDER_READY_MARKER).touch()
            await trainer.wait_for(RECEIVER_READY_MARKER)
        else:
            state = WeightVersionState.READY if dies == "installed" else WeightVersionState.STAGING
            await trainer.announce("first", state)
        if dies == "installed":
            await trainer.wait_for(INSTALLED_MARKER)
        await asyncio.sleep(0.2)
        await trainer.announce("second", WeightVersionState.READY)
        await trainer.finish("second")

    asyncio.run(run(receiver, trainer_steps()))
    assert installed == [("first", STEP)] * (dies == "installed") + [("second", STEP)]


@pytest.mark.parametrize("applied", [True, False])
def test_receiver_answers_a_sparse_offer_and_serves_the_full_one_after_a_refusal(broadcast, applied):
    from modelexpress_rl import WeightVersionState

    receiver, trainer, installed = broadcast

    async def update_sparse(*, version_uid, step):
        installed.append((f"sparse {version_uid}", step))
        return applied

    receiver.admin_plane.update_sparse_weights = update_sparse

    async def trainer_steps():
        await trainer.announce("changes", WeightVersionState.READY, SPARSE_KIND)
        if applied:
            await trainer.finish("changes")
            return
        await trainer.wait_for(INSTALLED_MARKER)
        assert (trainer.step_dir / INSTALLED_MARKER).read_text() == "changes" + REFUSED
        (trainer.step_dir / INSTALLED_MARKER).unlink()
        trainer.states["all"] = WeightVersionState.READY
        (trainer.step_dir / VERSION_MARKER).write_text("all")
        await trainer.finish("all")

    asyncio.run(run(receiver, trainer_steps()))
    assert installed == [("sparse changes", STEP)] + [("all", STEP)] * (not applied)


def test_receiver_rejects_a_broadcast_that_another_run_finished(broadcast):
    receiver, trainer, installed = broadcast
    trainer.step_dir.mkdir(parents=True)
    for marker in (SENDER_READY_MARKER, RECEIVER_READY_MARKER, FINISHED_MARKER):
        (trainer.step_dir / marker).touch()
    with pytest.raises(RuntimeError, match="from another run"):
        asyncio.run(receiver.receive(STEP))
    assert not installed


def test_a_long_wait_looks_for_markers_less_often(monkeypatch):
    from prime_rl.transports.weights import base

    now, naps = [100.0], []

    async def sleep(seconds):
        naps.append(seconds)

    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(base, "asyncio", SimpleNamespace(sleep=sleep))
    poll = base.MarkerPoll()
    for elapsed in (0.5, 1.5):
        now[0] = 100.0 + elapsed
        asyncio.run(poll.sleep())
    poll.restart()
    asyncio.run(poll.sleep())
    assert naps == pytest.approx([0.01, 0.1, 0.01])
