"""The env worker pool ships its env config to workers as plain data: a JSON-mode
`model_dump` and `resolve_env_config` rebuilds the env's own config class, role-typed seats
included."""

import msgpack
import pytest
from verifiers.v1.utils.loaders import resolve_env_config

from prime_rl.configs.components.env_worker_pool import ElasticPoolConfig, StaticPoolConfig
from prime_rl.env.pool import EnvWorkerPool, _idle_worker, merge_replies
from prime_rl.env.worker import LATE_CANCEL_SECONDS


def test_elastic_pool_retires_only_surplus_idle_workers() -> None:
    pool = ElasticPoolConfig(multiplex=10)
    busy = {"active": 1, "ready": True, "last_reply": 0}
    idle = {"active": 0, "ready": True, "last_reply": 20}
    recent = {"active": 0, "ready": True, "last_reply": 30}
    assert _idle_worker(pool, [busy, idle], 1, now=199) is None
    assert _idle_worker(pool, [busy, idle], 1, now=200) is idle
    assert _idle_worker(pool, [recent, idle], 0, now=220) is idle
    assert _idle_worker(pool, [idle], 0, now=220) is None
    assert _idle_worker(pool, [idle, dict(recent, ready=False)], 0, now=220) is None
    # At the growth threshold for one worker, the second must stay warm.
    assert _idle_worker(pool, [dict(busy, active=9), idle], 9, now=220) is None
    assert _idle_worker(StaticPoolConfig(num_workers=2), [busy, idle], 1, now=220) is None
    assert _idle_worker(ElasticPoolConfig(idle_timeout_s=0), [busy, idle], 1, now=220) is None

    short = ElasticPoolConfig(idle_timeout_s=1)
    assert _idle_worker(short, [busy, idle], 1, now=20 + LATE_CANCEL_SECONDS - 0.1) is None
    assert _idle_worker(short, [busy, idle], 1, now=20 + LATE_CANCEL_SECONDS) is idle


@pytest.mark.parametrize(("remaining", "expected_workers"), [(8, 1), (9, 2), (18, 3)])
def test_capped_pool_rechecks_demand_as_retiring_workers_exit(monkeypatch, remaining, expected_workers):
    from unittest.mock import Mock

    pool = EnvWorkerPool.__new__(EnvWorkerPool)
    pool.pool = ElasticPoolConfig(multiplex=10, max_workers=3)
    pool.max_workers = pool.pool.max_workers
    pool.workers = [{}]
    retiring = [Mock(), Mock()]
    pool._retiring = [(0, process) for process in retiring]
    monkeypatch.setattr(pool, "_spawn_worker", lambda: pool.workers.append({}))

    pool._maybe_scale_up(in_flight=18)
    assert len(pool.workers) == 1
    # No further dispatch. Some or all of the burst may still be running.
    for process in retiring:
        process.is_alive.return_value = False
    pool._reap_retired(now=1, in_flight=remaining)
    assert not pool._retiring
    assert len(pool.workers) == expected_workers


@pytest.mark.parametrize(
    "data",
    [
        {"taskset": {"id": "kuhn-poker"}, "player0": {"max_turns": 3}},
        {
            "id": "best-of-n",
            "n": 2,
            "taskset": {"id": "reverse-text"},
            "agent": {"harness": {"id": "null"}, "max_turns": 2},
        },
    ],
    ids=["role-typed-seats", "bundled-env"],
)
def test_env_config_survives_the_wire(data: dict) -> None:
    config = resolve_env_config(data)
    rebuilt = resolve_env_config(config.model_dump(mode="json"))
    assert type(rebuilt) is type(config)
    assert rebuilt == config


def test_broadcast_replies_merge() -> None:
    """A `save` goes to every worker; the client gets one reply with every worker's restore points."""
    replies = [
        msgpack.packb({"success": True, "error": None, "restores": {"r1": {"trace_id": "t1"}}}),
        msgpack.packb({"success": True, "error": None, "restores": {}}),
        msgpack.packb({"success": True, "error": None, "restores": {"r2": {"trace_id": "t2"}}}),
    ]
    assert msgpack.unpackb(merge_replies(replies)) == {
        "success": True,
        "error": None,
        "restores": {"r1": {"trace_id": "t1"}, "r2": {"trace_id": "t2"}},
    }
    failed = msgpack.packb({"success": False, "error": "boom"})
    merged = msgpack.unpackb(merge_replies([replies[0], failed]))
    assert merged["success"] is False and merged["error"] == "boom"
    assert merged["restores"] == {"r1": {"trace_id": "t1"}}


@pytest.mark.asyncio
async def test_broadcast_completes_when_a_worker_exits() -> None:
    """If a worker dies mid-broadcast, the broker completes the broadcast instead of hanging,
    and the live workers' restores still reach the client."""
    import asyncio
    from unittest.mock import MagicMock

    import zmq

    pool = EnvWorkerPool(StaticPoolConfig(num_workers=2), "tcp://127.0.0.1:0", {}, None, None)
    sockets = []
    procs = []

    def fake_spawn() -> None:
        i = len(procs)
        addr = f"ipc://{pool._worker_path(i)}"
        srv = pool.ctx.socket(zmq.ROUTER)
        srv.bind(addr)
        dealer = pool.ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(addr)
        proc = MagicMock()
        proc.is_alive.return_value = True
        sockets.append(srv)
        procs.append(proc)
        pool.workers.append(
            {"process": proc, "dealer": dealer, "pipe": MagicMock(), "active": 0, "index": i, "ready": True}
        )
        if pool._poller is not None:
            pool._poller.register(dealer, zmq.POLLIN)

    pool._spawn_worker = fake_spawn  # type: ignore[method-assign]
    task = asyncio.create_task(pool.run())
    await asyncio.sleep(0.05)
    client = pool.ctx.socket(zmq.DEALER)
    try:
        client.connect(pool.address)
        await client.send_multipart([b"req1", b"save", msgpack.packb({"dir": "/tmp"})])
        ident0, rid0, _, _ = await sockets[0].recv_multipart()
        await sockets[0].send_multipart(
            [
                ident0,
                rid0,
                b"reply",
                msgpack.packb({"success": True, "error": None, "restores": {"r1": {"trace_id": "t1"}}}),
            ]
        )
        await sockets[1].recv_multipart()
        procs[1].is_alive.return_value = False

        rid, kind, data = await asyncio.wait_for(client.recv_multipart(), timeout=3.0)
        reply = msgpack.unpackb(data, raw=False)
        assert rid == b"req1" and kind == b"reply"
        assert reply["success"] is True
        assert reply["skipped"] == ["env worker 1 exited during the save"]
        assert reply["restores"] == {"r1": {"trace_id": "t1"}}
    finally:
        client.close()
        for s in sockets:
            s.close()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_a_client_refuses_the_pool_of_another_run_on_its_port() -> None:
    """Two runs on one host that give their pools the same port: the second run's pool fails to bind, and its
    clients must not run their episodes on the first run's pool."""
    import asyncio

    from prime_rl.env.client import EnvClient

    pool = EnvWorkerPool(StaticPoolConfig(num_workers=1), "tcp://127.0.0.1:0", {}, None, None, owner="runs/first")
    pool._spawn_worker = lambda: None  # type: ignore[method-assign]
    task = asyncio.create_task(pool.run())
    await asyncio.sleep(0.05)
    own, other = EnvClient(address=pool.address), EnvClient(address=pool.address)
    try:
        await own.wait_for_pool_startup(timeout=5, owner="runs/first")
        with pytest.raises(RuntimeError, match="belongs to the run runs/first, not to runs/second"):
            await other.wait_for_pool_startup(timeout=5, owner="runs/second")
    finally:
        await own.close()
        await other.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
