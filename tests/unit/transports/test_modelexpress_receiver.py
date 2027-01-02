import asyncio
import contextlib
from types import SimpleNamespace

import httpx
import pytest

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    FORMATS_MARKER,
    INSTALLED_MARKER,
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    TENSORS_MARKER,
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

    async def announce(self, uid, state):
        if self.step_dir.exists():
            for marker in self.step_dir.iterdir():
                marker.unlink()
        self.step_dir.mkdir(parents=True, exist_ok=True)
        (self.step_dir / SENDER_READY_MARKER).touch()
        await self.wait_for(RECEIVER_READY_MARKER)
        self.states[uid] = state
        (self.step_dir / VERSION_MARKER).write_text(uid)

    async def finish(self, uid):
        await self.wait_for(INSTALLED_MARKER)
        assert (self.step_dir / INSTALLED_MARKER).read_text() == uid
        (self.step_dir / FINISHED_MARKER).touch()


@pytest.fixture
def broadcast(tmp_path):
    from prime_rl.transports.weights.receiver.modelexpress import ModelExpressWeightReceiver

    installed, states = [], {}

    async def install(*, version_uid, step, engines=None):
        installed.append((version_uid, step))

    receiver = ModelExpressWeightReceiver(
        tmp_path,
        WeightBroadcastConfig(),
        SimpleNamespace(
            update_modelexpress_weights=install,
            update_sparse_weights=lambda *, server_url, version_uid, step, engines: install(
                version_uid=version_uid, step=step
            ),
            load_lora_adapter=lambda name, *, server_url, version_uid, step: install(
                version_uid=version_uid, step=step
            ),
        ),
        "model",
    )
    receiver._control = SimpleNamespace(get_weight_version=lambda uid: SimpleNamespace(state=states[uid]))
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


@pytest.mark.parametrize("kind", ["sparse", "adapter_only"])
def test_receiver_installs_a_readable_version_that_the_trainer_has_already_finished(broadcast, kind):
    from modelexpress_rl import WeightVersionState

    receiver, trainer, installed = broadcast
    setattr(receiver.config, kind, True)
    receiver._server_url = ""
    trainer.step_dir.mkdir(parents=True)
    (trainer.step_dir / SENDER_READY_MARKER).touch()
    (trainer.step_dir / VERSION_MARKER).write_text("first")
    (trainer.step_dir / FINISHED_MARKER).touch()
    trainer.states["first"] = WeightVersionState.READY
    asyncio.run(asyncio.wait_for(receiver.receive(STEP), timeout=10))
    assert installed == [("first", STEP)]
    assert (trainer.step_dir / INSTALLED_MARKER).read_text() == "first"


def test_receiver_tells_a_restarted_trainer_again_in_which_formats_the_engines_keep_the_weights(broadcast):
    from modelexpress_rl import WeightVersionState

    receiver, trainer, installed = broadcast
    receiver.config.sparse, receiver._server_url, asked = True, "", []

    async def weight_formats(tensors):
        asked.append(tensors)
        return {"a": ["", "mxfp8"]}

    receiver.admin_plane.weight_formats = weight_formats

    async def trainer_steps():
        for uid in ("first", "second"):
            for marker in (trainer.step_dir / name for name in (FORMATS_MARKER, TENSORS_MARKER)):
                marker.unlink(missing_ok=True)
            trainer.step_dir.mkdir(parents=True, exist_ok=True)
            (trainer.step_dir / SENDER_READY_MARKER).touch()
            (trainer.step_dir / TENSORS_MARKER).write_text('{"a": ["BF16", [2, 32]]}')
            await trainer.wait_for(FORMATS_MARKER)
            assert (trainer.step_dir / FORMATS_MARKER).read_text() == '{"a": ["", "mxfp8"]}'
        trainer.states[uid] = WeightVersionState.READY
        (trainer.step_dir / VERSION_MARKER).write_text(uid)
        await trainer.finish(uid)

    asyncio.run(run(receiver, trainer_steps()))
    assert asked == [{"a": ["BF16", [2, 32]]}] * 2 and installed == [("second", STEP)]


@pytest.mark.parametrize("sparse", [False, True])
def test_receiver_rejects_a_broadcast_that_another_run_finished(broadcast, sparse):
    receiver, trainer, installed = broadcast
    receiver.config.sparse = sparse
    trainer.step_dir.mkdir(parents=True)
    for marker in (SENDER_READY_MARKER, RECEIVER_READY_MARKER, FINISHED_MARKER):
        (trainer.step_dir / marker).touch()
    with pytest.raises(RuntimeError, match="from another run"):
        asyncio.run(receiver.receive(STEP))
    assert not installed


@pytest.fixture
def restarted(broadcast):
    """A receiver whose engine 1 restarted after it installed ``STEP``, and what it asks of the engines."""
    receiver, _, _ = broadcast
    installs, errors = [], []

    async def engines_behind(step):
        return [1]

    async def install(*, version_uid, step, engines, server_url=None):
        installs.append((version_uid, step, engines))
        if errors:
            raise errors[0]

    receiver.admin_plane = SimpleNamespace(
        engines_behind=engines_behind, update_modelexpress_weights=install, update_sparse_weights=install
    )
    receiver._version_uid, receiver._server_url = "current", ""
    return receiver, installs, errors


@pytest.mark.parametrize("sparse", [False, True])
def test_a_restarted_engine_gets_the_installed_version(restarted, sparse):
    receiver, installs, _ = restarted
    receiver.config = WeightBroadcastConfig(sparse=sparse)

    asyncio.run(receiver.rejoin(STEP))

    assert installs == [("current", STEP, [1])]


def test_an_engine_cannot_rejoin_from_weights_that_the_trainer_trains_on(restarted):
    receiver, installs, _ = restarted
    receiver.config = WeightBroadcastConfig(staging_mode="IN_PLACE")

    with pytest.raises(RuntimeError, match="use COPY_TO_HOST"):
        asyncio.run(receiver.rejoin(STEP))

    assert installs == []


@pytest.mark.parametrize("is_replaced", [False, True])
def test_a_rejoin_may_fail_only_once_the_trainer_replaced_the_version(restarted, is_replaced):
    receiver, _, errors = restarted
    receiver.config = WeightBroadcastConfig(sparse=True)
    errors.append(httpx.HTTPStatusError("failed", request=None, response=None))
    if is_replaced:
        receiver.step_dir(STEP + 1).mkdir(parents=True)
        (receiver.step_dir(STEP + 1) / SENDER_READY_MARKER).touch()

    with contextlib.nullcontext() if is_replaced else pytest.raises(httpx.HTTPStatusError):
        asyncio.run(receiver.rejoin(STEP))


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
