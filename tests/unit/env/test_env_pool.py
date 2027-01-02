"""The env worker pool ships its env config to workers as plain data: a JSON-mode
`model_dump` and `resolve_env_config` rebuilds the env's own config class, role-typed seats
included."""

import msgpack
import pytest
from verifiers.v1.utils.loaders import resolve_env_config

from prime_rl.env.pool import merge_replies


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

    from prime_rl.configs.components.env_worker_pool import StaticPoolConfig
    from prime_rl.env.pool import EnvWorkerPool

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

    from prime_rl.configs.components.env_worker_pool import StaticPoolConfig
    from prime_rl.env.client import EnvClient
    from prime_rl.env.pool import EnvWorkerPool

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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "payload"),
    [
        (b"health", msgpack.packb({}, use_bin_type=True)),
        (b"cancel", msgpack.packb({"request_id": "missing"}, use_bin_type=True)),
        (b"save", msgpack.packb({"dir": "/tmp"}, use_bin_type=True)),
    ],
    ids=["health", "cancel-miss", "broadcast-no-live-workers"],
)
async def test_inline_reply_to_disconnected_client_does_not_crash_pool(method: bytes, payload: bytes) -> None:
    """An inline reply (health, cancel miss, or broadcast with no live workers) to a client that
    already disconnected must not tear down the broker under ROUTER_MANDATORY."""
    import asyncio
    import contextlib

    import zmq

    from prime_rl.configs.components.env_worker_pool import StaticPoolConfig
    from prime_rl.env.client import EnvClient
    from prime_rl.env.pool import EnvWorkerPool

    pool = EnvWorkerPool(StaticPoolConfig(num_workers=1), "tcp://127.0.0.1:0", {}, None, None)
    pool._spawn_worker = lambda: None  # type: ignore[method-assign]

    client_id = b"disconnected-client"
    gone = pool.ctx.socket(zmq.DEALER)
    gone.setsockopt(zmq.ROUTING_ID, client_id)
    gone.setsockopt(zmq.LINGER, 0)
    gone.connect(pool.address)
    await gone.send_multipart([b"req-gone", method, payload])
    assert await pool.frontend.poll(timeout=2000) & zmq.POLLIN
    gone.close(linger=0)

    # Wait until the ROUTER socket observes the peer disconnect before starting the loop.
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        try:
            await pool.frontend.send_multipart([client_id, b""], flags=zmq.NOBLOCK)
        except zmq.ZMQError as exc:
            if exc.errno == zmq.EHOSTUNREACH:
                break
            raise
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail("ROUTER socket did not observe client disconnect")
        await asyncio.sleep(0.01)

    task = asyncio.create_task(pool.run())
    live = EnvClient(address=pool.address)
    try:
        assert await live.health(timeout=2.0) is True
        assert not task.done()
    finally:
        await live.close()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
