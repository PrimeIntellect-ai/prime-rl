import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, cast

import msgspec
import numpy as np
import psutil
import pytest

from prime_rl.components.env_worker_pool import (
    bind_address,
    sample_server_hosts,
    start_sample_server,
    stop_sample_server,
)
from prime_rl.configs.components.env_worker_pool import EnvWorkerPoolConfig, ScoringConfig
from prime_rl.env.sample_server import SampleServer
from prime_rl.env.types import SampleToScore
from prime_rl.transports.batch.types import SampleBody
from prime_rl.transports.payload import PayloadServer, RolloutStore, StoreWriter
from prime_rl.utils.utils import get_free_port


@pytest.mark.parametrize("retained", [False, True], ids=["in-memory", "rollout-store"])
def test_a_sample_freed_while_it_is_scored_stays_freed(tmp_path, retained):
    store = RolloutStore(tmp_path / "store", "127.0.0.1") if retained else PayloadServer("127.0.0.1")
    writer = StoreWriter(store.directory, store.url) if isinstance(store, RolloutStore) else store
    body = SampleBody(
        token_ids=np.array([1, 2], dtype=np.int32).tobytes(),
        mask=np.array([0, 1], dtype=np.bool_).tobytes(),
        sampled=np.array([0, 1], dtype=np.bool_).tobytes(),
        logprobs=np.array([0, -0.5], dtype=np.float32).tobytes(),
        versions=np.array([0, 0], dtype=np.int32).tobytes(),
    )
    writer.put("kept", msgspec.msgpack.encode(body))
    writer.put("cancelled", msgspec.msgpack.encode(body))

    async def score_sample(token_ids, sampled, context):
        if context["cancel"]:
            writer.delete("cancelled")  # the env worker's discard, as its run is cancelled
        return np.array([-1.0, -2.0], dtype=np.float32)

    server = SampleServer(store, "tcp://127.0.0.1:*", ScoringConfig())
    teacher = SimpleNamespace(score_sample=score_sample)
    try:
        asyncio.run(server.score_sample(cast(Any, teacher), SampleToScore(key="kept", context={"cancel": False})))
        asyncio.run(server.score_sample(cast(Any, teacher), SampleToScore(key="cancelled", context={"cancel": True})))
    finally:
        server.socket.close()
        server.ctx.term()

    kept = store.get("kept")
    assert kept is not None
    scored = msgspec.msgpack.decode(kept, type=SampleBody)
    assert np.frombuffer(scored.ref_logprobs, np.float32).tolist() == [-1.0, -2.0]
    assert store.get("cancelled") is None


ENV = {"taskset": {"id": "reverse-text"}, "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}}}


def test_a_sample_server_that_dies_starting_says_so():
    # Not an address of this host: the sample server cannot bind its store there.
    config = EnvWorkerPoolConfig(env=ENV, serve={"address": "tcp://203.0.113.7:5555"})
    with pytest.raises(RuntimeError, match=r"exited \(code 1\) before it started"):
        start_sample_server(config, None)


def test_a_stuck_sample_server_does_not_outlive_its_pool():
    process, death_pipe, _, _ = start_sample_server(EnvWorkerPoolConfig(env=ENV), None)
    try:
        assert process.pid is not None
        os.kill(process.pid, signal.SIGSTOP)  # stuck: it cannot stop when its pool goes
        death_pipe.close()
        stop_sample_server(process, timeout=1)
        assert not process.is_alive()
    finally:
        if process.is_alive():
            process.kill()


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


@pytest.mark.slow
def test_a_pool_whose_sample_server_crashes_exits_with_an_error(tmp_path):
    port = get_free_port()
    args = ["--env.taskset.id", "reverse-text", "--env.agent.harness.id", "null"]
    args += ["--env.agent.runtime.type", "subprocess", "--port", str(port), "--output-dir", str(tmp_path)]
    pool = subprocess.Popen([sys.executable, "-m", "prime_rl.components.env_worker_pool", *args])
    try:
        deadline = time.monotonic() + 120
        while not port_open(port):
            assert pool.poll() is None and time.monotonic() < deadline, "the pool did not start"
            time.sleep(0.5)
        (sample_server,) = [
            child for child in psutil.Process(pool.pid).children() if "SampleServer" in " ".join(child.cmdline())
        ]
        sample_server.send_signal(signal.SIGKILL)
        assert pool.wait(timeout=60) != 0
    finally:
        if pool.poll() is None:
            pool.kill()


# A taskset that ships with verifiers, so these run wherever prime-rl does.
BUILTIN_ENV = {"taskset": {"id": "harbor"}}


def test_the_pool_binds_its_own_address_else_its_port(monkeypatch):
    monkeypatch.delenv("PRL_HOSTS", raising=False)
    assert bind_address(EnvWorkerPoolConfig(env=BUILTIN_ENV, port=7400)) == "tcp://127.0.0.1:7400"
    assert (
        bind_address(EnvWorkerPoolConfig(env=BUILTIN_ENV, serve={"address": "tcp://127.0.0.1:6000"}))
        == "tcp://127.0.0.1:6000"
    )
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"envs/train/harbor": ["node-0", "node-1"]}))
    assert bind_address(EnvWorkerPoolConfig(env=BUILTIN_ENV, port=7400)) == "tcp://0.0.0.0:7400"


def test_a_pool_bound_for_its_peers_serves_samples_where_trainer_ranks_reach_them(monkeypatch):
    # A pool on a multi-node run must not serve its samples on loopback, which trainer ranks on other hosts can't
    # reach.
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"envs/train/harbor": ["node-0"]}))
    config = EnvWorkerPoolConfig(env=BUILTIN_ENV, port=7400)
    process, death_pipe, store_url, _ = start_sample_server(config, None)
    try:
        assert "127.0.0.1" not in store_url
    finally:
        death_pipe.close()
        stop_sample_server(process)


def test_a_pool_of_several_machines_gives_trainer_ranks_its_wired_address(monkeypatch):
    # On a node with several interfaces, the address from the host name may be one that the trainer ranks cannot
    # reach; the launcher's PRL_OWN_IP is the one they reach.
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"envs/train/harbor": ["node-0", "node-1"]}))
    monkeypatch.setenv("PRL_OWN_IP", "10.9.8.7")
    assert sample_server_hosts(EnvWorkerPoolConfig(env=BUILTIN_ENV, port=7400)) == ("0.0.0.0", "10.9.8.7")
    monkeypatch.delenv("PRL_HOSTS")
    assert sample_server_hosts(EnvWorkerPoolConfig(env=BUILTIN_ENV, port=7400)) == ("127.0.0.1", "127.0.0.1")
