"""Comprehensive tests for [restarts] (scratch, not committed). Run from the prime-rl worktree:
uv run pytest -q tests/unit/test_restarts_scratch.py"""

import asyncio
import socket
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from prime_rl.configs.shared import ClientConfig, FileSystemWeightBroadcastConfig, ZMQTransportConfig
from prime_rl.entrypoints import supervise
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.trainer.rl.data import ReplayLog
from prime_rl.transports.batch.types import MicroBatch
from prime_rl.transports.batch.zmq import ZMQBatchReceiver, ZMQBatchSender
from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    SENDER_READY_MARKER,
    OfferSuperseded,
    last_finished_broadcast,
)
from prime_rl.transports.weights.filesystem import FileSystemWeightReceiver
from prime_rl.utils.pathing import get_broadcast_dir


def _micro_batch(token: int) -> MicroBatch:
    return MicroBatch(
        input_ids=np.array([token], np.int32),
        loss_mask=np.array([True]),
        advantages=np.array([1.0], np.float32),
        inference_logprobs=np.array([0.0], np.float32),
        position_ids=np.array([0], np.int32),
        sequence_lengths=[1],
        temperatures=np.array([1.0], np.float32),
        env_names=["env"],
        seq_lens=[1],
    )


def _tokens(micro_batches) -> list[int]:
    return [np.frombuffer(mb.input_ids, np.int32).tolist()[0] for mb in micro_batches]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _receivers(tmp_path, transport, step):
    return [
        ZMQBatchReceiver(tmp_path, rank, rank, world_size=2, current_step=step, transport=transport) for rank in (0, 1)
    ]


def _fetch(receiver) -> list[int]:
    receiver.request()
    while not receiver.poll(1):
        pass
    return _tokens(receiver.receive())


# ZMQ sender


def test_zmq_restarted_rank_gets_the_last_step_again(tmp_path):
    async def run():
        transport = ZMQTransportConfig(host="127.0.0.1", port=_free_port())
        sender = ZMQBatchSender(tmp_path, data_world_size=2, current_step=0, transport=transport)
        first = _receivers(tmp_path, transport, 0)
        send = asyncio.create_task(sender.send([[_micro_batch(10)], [_micro_batch(11)]]))
        assert await asyncio.gather(*(asyncio.to_thread(_fetch, r) for r in first)) == [[10], [11]]
        await send
        # Rank 1 restarts without having saved step 0 and asks for it again on a new socket
        first[1].close()
        restarted = ZMQBatchReceiver(tmp_path, 1, 1, world_size=2, current_step=0, transport=transport)
        send = asyncio.create_task(sender.send([[_micro_batch(20)], [_micro_batch(21)]]))
        assert await asyncio.to_thread(_fetch, restarted) == [11]
        # Both ranks then ask for step 1; the restarted socket replaces the old rank-1 request
        assert await asyncio.gather(asyncio.to_thread(_fetch, first[0]), asyncio.to_thread(_fetch, restarted)) == [
            [20],
            [21],
        ]
        await send
        for t in (sender, first[0], restarted):
            t.close()

    asyncio.run(run())


def test_zmq_rank_that_died_after_asking_gets_the_step_at_the_next_send(tmp_path):
    async def run():
        transport = ZMQTransportConfig(host="127.0.0.1", port=_free_port())
        sender = ZMQBatchSender(tmp_path, data_world_size=2, current_step=0, transport=transport)
        rank0, dead = _receivers(tmp_path, transport, 0)
        dead.request()  # asks for step 0, then dies before it goes out
        await asyncio.sleep(0.2)
        dead.close()
        send = asyncio.create_task(sender.send([[_micro_batch(1)], [_micro_batch(2)]]))
        assert await asyncio.to_thread(_fetch, rank0) == [1]
        await asyncio.wait_for(send, 5)  # the reply to the dead rank is dropped
        restarted = ZMQBatchReceiver(tmp_path, 1, 1, world_size=2, current_step=0, transport=transport)
        restarted.request()
        rank0.current_step = 0  # the restarted trainer asks for step 0 on every rank
        rank0.request()
        send = asyncio.create_task(sender.send([[_micro_batch(3)], [_micro_batch(4)]]))
        assert await asyncio.gather(
            asyncio.to_thread(_poll_receive, rank0), asyncio.to_thread(_poll_receive, restarted)
        ) == [[1], [2]]
        assert await asyncio.gather(asyncio.to_thread(_fetch, rank0), asyncio.to_thread(_fetch, restarted)) == [
            [3],
            [4],
        ]
        await asyncio.wait_for(send, 5)
        for t in (sender, rank0, restarted):
            t.close()

    asyncio.run(run())


def _poll_receive(receiver) -> list[int]:
    while not receiver.poll(1):
        pass
    return _tokens(receiver.receive())


def test_zmq_request_ahead_of_orchestrator_raises(tmp_path):
    async def run():
        transport = ZMQTransportConfig(host="127.0.0.1", port=_free_port())
        sender = ZMQBatchSender(tmp_path, data_world_size=2, current_step=5, transport=transport)
        receiver = ZMQBatchReceiver(tmp_path, 0, 0, world_size=2, current_step=9, transport=transport)
        receiver.request()
        with pytest.raises(RuntimeError, match="requested step 9"):
            await asyncio.wait_for(sender.send([[_micro_batch(1)], [_micro_batch(2)]]), 5)
        sender.close()
        receiver.close()

    asyncio.run(run())


# Replay log


def test_replay_log_round_trip_and_prune(tmp_path):
    log = ReplayLog(tmp_path, dp_rank=0, dp_world_size=1, writer=True)
    reader = ReplayLog(tmp_path, dp_rank=0, dp_world_size=1, writer=False)
    for step in (3, 4, 5):
        log.save(step, [step % 2], [_micro_batch(step), _micro_batch(step + 100)])
    reader.save(9, [], [_micro_batch(9)])  # a non-writer writes nothing
    log.prune(3)  # waits for the pending writes
    assert reader.load(3) is None and reader.load(9) is None
    failed, micro_batches = reader.load(4)
    assert failed == [0] and _tokens(micro_batches) == [4, 104]
    assert micro_batches[0].payloads is None
    assert sorted(p.name for p in (tmp_path / "replay").iterdir()) == ["step_4", "step_5"]


def test_replay_log_drops_payload_references(tmp_path):
    from prime_rl.transports.batch.types import PayloadSlice

    log = ReplayLog(tmp_path, dp_rank=0, dp_world_size=1, writer=True)
    mb = _micro_batch(1)
    mb.payloads = [PayloadSlice(url="http://x", id="y", num_tokens=1, fields=["sampling_mask"])]
    log.save(1, [], [mb])
    log.prune(0)
    assert log.load(1)[1][0].payloads is None


def test_replay_log_replays_a_step_only_if_every_data_rank_saved_it(tmp_path):
    logs = [ReplayLog(tmp_path, dp_rank=r, dp_world_size=2, writer=True) for r in (0, 1)]
    logs[0].save(5, [], [_micro_batch(50)])
    logs[0].flush()
    assert logs[0].load(5) is None and logs[1].load(5) is None
    logs[1].save(5, [], [_micro_batch(51)])
    logs[1].flush()
    assert _tokens(logs[0].load(5)[1]) == [50] and _tokens(logs[1].load(5)[1]) == [51]


# Weight receiver offers


def _offer(output_dir: Path, step: int, offer: str) -> Path:
    step_dir = get_broadcast_dir(output_dir) / f"step_{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / SENDER_READY_MARKER).write_text(offer)
    return step_dir


def _receiver(tmp_path) -> FileSystemWeightReceiver:
    admin = MagicMock()
    admin.update_weights = AsyncMock()
    return FileSystemWeightReceiver(get_broadcast_dir(tmp_path), FileSystemWeightBroadcastConfig(), admin, "m")


def test_failed_offer_is_not_published_again_until_reoffered(tmp_path):
    receiver = _receiver(tmp_path)
    _offer(tmp_path, 3, "a")
    receiver.admin_plane.update_weights.side_effect = RuntimeError("install failed")
    step_dir = get_broadcast_dir(tmp_path) / "step_3"
    (step_dir / FINISHED_MARKER).touch()
    with pytest.raises(RuntimeError):
        asyncio.run(receiver.apply(3))
    assert not receiver.is_published(3) and receiver.next_version(2) == 2
    _offer(tmp_path, 3, "b")
    assert receiver.is_published(3) and receiver.next_version(2) == 3


def test_reoffer_supersedes_the_offer_being_received(tmp_path):
    receiver = _receiver(tmp_path)
    _offer(tmp_path, 4, "old")

    async def run():
        apply = asyncio.create_task(receiver.apply(4))
        await asyncio.sleep(0.2)
        _offer(tmp_path, 4, "new")  # the restarted trainer re-offers v4
        with pytest.raises(OfferSuperseded):
            await asyncio.wait_for(apply, 5)

    asyncio.run(run())
    assert receiver.is_published(4)  # a superseded offer is not a failed one


def test_last_finished_broadcast(tmp_path):
    assert last_finished_broadcast(tmp_path) == 0
    (_offer(tmp_path, 7, "a") / FINISHED_MARKER).touch()
    _offer(tmp_path, 8, "b")
    assert last_finished_broadcast(tmp_path) == 7


# Admin plane membership


def _admin(tolerate: bool, n: int = 3, router: bool = True):
    plane = AdminPlane(ClientConfig(), tolerate_restarts=tolerate)
    plane.clients = [MagicMock(base_url=f"http://engine{i}:8000") for i in range(n)]
    plane._misses = [0] * n
    plane._router_clients = [MagicMock(post=AsyncMock(return_value=MagicMock()))] if router else []
    return plane


def _engine_post(fail: set[int], calls: list):
    def make(i):
        async def post(path, **kwargs):
            calls.append((i, path))
            if i in fail:
                raise httpx.ConnectError("refused")
            return MagicMock()

        return post

    return make


def test_tolerant_update_skips_a_dead_engine_and_removes_it_from_the_router():
    plane = _admin(tolerate=True)
    calls = []
    make = _engine_post({1}, calls)
    for i, client in enumerate(plane.clients):
        client.post = make(i)
    lost = []
    plane.on_down = lambda before, after: lost.append((before, after))
    start = time.monotonic()
    asyncio.run(plane.update_weights(Path("/w"), transport="filesystem", step=1))
    assert time.monotonic() - start < 5  # a refused connection is not retried
    assert plane.down == {1} and lost == [(3, 2)]
    assert (1, "/resume") not in calls and (2, "/resume") in calls
    plane._router_clients[0].post.assert_awaited_with(
        "/remove_worker", params={"url": "http://engine1:8000"}, timeout=60
    )


def test_intolerant_update_raises_on_a_dead_engine():
    plane = _admin(tolerate=False)
    calls = []
    make = _engine_post({1}, calls)
    for i, client in enumerate(plane.clients):
        client.post = make(i)
    with pytest.raises(httpx.ConnectError):
        asyncio.run(plane.update_weights(Path("/w"), transport="filesystem", step=1))


def test_rejoining_engine_takes_traffic_only_after_an_update_reached_it():
    plane = _admin(tolerate=True)
    calls = []
    make = _engine_post(set(), calls)
    for i, client in enumerate(plane.clients):
        client.post = make(i)
    plane.down = {2}
    rejoined = []

    async def prepare(indices):
        rejoined.extend(indices)

    plane.on_rejoin = prepare
    asyncio.run(plane._rejoin([2]))
    assert rejoined == [2] and plane.rejoining == {2} and plane.down == set()
    plane._router_clients[0].post.assert_not_awaited()
    asyncio.run(plane.update_weights(Path("/w"), transport="filesystem", step=2))
    assert (2, "/update_weights") in calls and plane.rejoining == set()
    plane._router_clients[0].post.assert_awaited_with("/add_worker", params={"url": "http://engine2:8000"}, timeout=60)


def test_failed_rejoin_keeps_the_engine_down():
    plane = _admin(tolerate=True)
    plane.down = {0}

    async def prepare(indices):
        raise httpx.ConnectError("not ready")

    plane.on_rejoin = prepare
    asyncio.run(plane._rejoin([0]))
    assert plane.down == {0} and plane.rejoining == set()


def test_watch_marks_down_after_two_misses_and_fails_without_service(monkeypatch):
    import prime_rl.orchestrator.clients as clients

    plane = _admin(tolerate=True, n=2)
    answers = {0: True, 1: False}

    async def fake_answers(client):
        return answers[plane.clients.index(client)]

    monkeypatch.setattr(clients, "_answers", fake_answers)
    monkeypatch.setattr(clients, "NO_SERVICE_TIMEOUT_S", 0.3)

    async def run():
        task = asyncio.create_task(plane.watch(interval=0.05))
        await asyncio.sleep(0.3)
        assert plane.down == {1}
        answers[0] = False
        with pytest.raises(RuntimeError, match="No inference server"):
            await asyncio.wait_for(task, 5)

    asyncio.run(run())


# Concurrency


def test_concurrency_scales_down_with_lost_engines():
    from prime_rl.configs.orchestrator import ConcurrencyConfig
    from prime_rl.orchestrator.concurrency import ConcurrencyController

    controller = ConcurrencyController(ConcurrencyConfig(initial_inflight=256, max_inflight=256), fallback_cost=1)
    limits = []
    controller.bind(set_limit=limits.append, get_inflight=lambda: 0)
    controller.engines_lost(8, 7, inflight=200)
    controller.engines_lost(7, 6, inflight=200)
    assert limits == [224, 192]


# Supervisor


def _supervise(monkeypatch, args):
    monkeypatch.setattr(supervise, "RESTART_DELAY_S", 0)
    monkeypatch.setattr(sys, "argv", ["supervise", *args])
    with pytest.raises(SystemExit) as exit_info:
        supervise.main()
        raise SystemExit(0)
    return exit_info.value.code


def test_supervisor_restarts_until_success(monkeypatch, tmp_path):
    marker = tmp_path / "count"
    cmd = f'echo $PRL_RESTART_COUNT >> {marker}; [ "$PRL_RESTART_COUNT" -ge 2 ]'
    assert _supervise(monkeypatch, ["--name", "t", "--restarts", "3", cmd]) == 0
    assert marker.read_text().split() == ["0", "1", "2"]


def test_supervisor_gives_up_after_its_budget(monkeypatch, tmp_path):
    marker = tmp_path / "count"
    assert _supervise(monkeypatch, ["--name", "t", "--restarts", "2", f"echo x >> {marker}; exit 7"]) == 7
    assert len(marker.read_text().split()) == 3


def test_supervisor_group_restarts_every_command(monkeypatch, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fail_once = f'echo $PRL_RESTART_COUNT >> {a}; [ "$PRL_RESTART_COUNT" -ge 1 ] || exit 3'
    long_runner = f'echo $PRL_RESTART_COUNT >> {b}; [ "$PRL_RESTART_COUNT" -ge 1 ] || sleep 30'
    start = time.monotonic()
    assert _supervise(monkeypatch, ["--name", "g", "--restarts", "2", "--group", fail_once, long_runner]) == 0
    assert time.monotonic() - start < 20  # the sleeping command was stopped, not waited for
    assert a.read_text().split() == ["0", "1"] and b.read_text().split() == ["0", "1"]


def test_supervisor_independent_restart_leaves_others_running(monkeypatch, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fail_once = f'echo $PRL_RESTART_COUNT >> {a}; [ "$PRL_RESTART_COUNT" -ge 1 ] || exit 3'
    steady = f"echo $PRL_RESTART_COUNT >> {b}; sleep 2"
    assert _supervise(monkeypatch, ["--name", "i", "--restarts", "2", fail_once, steady]) == 0
    assert a.read_text().split() == ["0", "1"] and b.read_text().split() == ["0"]


def test_supervisor_kills_orphans_of_a_dead_command(monkeypatch, tmp_path):
    pid_file = tmp_path / "orphan"
    # The command leaves a background child holding its stdout and exits non-zero once
    cmd = f'if [ "$PRL_RESTART_COUNT" -eq 0 ]; then (sleep 300 & echo $! > {pid_file}); exit 1; fi'
    assert _supervise(monkeypatch, ["--name", "o", "--restarts", "1", cmd]) == 0
    orphan = int(pid_file.read_text())
    time.sleep(0.5)
    assert not Path(f"/proc/{orphan}").exists()


def test_update_stops_waiting_for_an_engine_that_goes_down():
    plane = _admin(tolerate=True)
    calls = []

    def make(i):
        async def post(path, **kwargs):
            calls.append((i, path))
            if i == 1:
                await asyncio.sleep(1000)  # a hung engine never answers
            return MagicMock()

        return post

    for i, client in enumerate(plane.clients):
        client.post = make(i)

    async def run():
        update = asyncio.create_task(plane.update_weights(Path("/w"), transport="filesystem", step=1))
        await asyncio.sleep(0.5)
        await plane.mark_down(1, "missed two health checks")
        await asyncio.wait_for(update, 5)

    asyncio.run(run())
    assert (1, "/resume") not in calls and (0, "/resume") in calls and (2, "/update_weights") in calls


def test_supervisor_restarts_a_command_that_stops_answering(monkeypatch, tmp_path):
    port = _free_port()
    count = tmp_path / "count"
    server = tmp_path / "server.py"
    server.write_text(
        "import http.server, os, sys, time\n"
        "restart = int(os.environ['PRL_RESTART_COUNT'])\n"
        f"open('{count}', 'a').write(f'{{restart}}\\n')\n"
        "if restart: sys.exit(0)\n"
        "start = time.monotonic()\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        if time.monotonic() - start > 1.5: time.sleep(1000)  # hangs after answering\n"
        "        self.send_response(200); self.end_headers()\n"
        f"http.server.ThreadingHTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
    )
    monkeypatch.setattr(supervise, "HEALTH_INTERVAL_S", 0.5)
    monkeypatch.setattr(supervise, "HEALTH_MISSES", 2)
    monkeypatch.setattr(supervise, "STOP_TIMEOUT_S", 5)
    start = time.monotonic()
    code = _supervise(
        monkeypatch,
        ["--name", "h", "--restarts", "1", "--health", f"http://127.0.0.1:{port}/", f"{sys.executable} {server}"],
    )
    assert code == 0 and count.read_text().split() == ["0", "1"]
    assert time.monotonic() - start < 60
