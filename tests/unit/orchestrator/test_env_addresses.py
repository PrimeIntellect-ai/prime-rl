"""The orchestrator connects to each pool's port on every host of the pool, unless the source names its own."""

import pytest

from prime_rl.orchestrator.envs import env_worker_pool_addresses
from prime_rl.utils.wiring import Wiring

SOURCES = {("train", "reverse-text"): None, ("train", "remote"): "tcp://pool:5000", ("eval", "reverse-text"): None}
PORTS = {"envs/train/reverse-text": 7400, "envs/eval/reverse-text": 7401}


def test_a_process_started_on_its_own_reaches_its_pools_on_localhost():
    assert env_worker_pool_addresses(SOURCES, PORTS, Wiring()) == {
        ("train", "reverse-text"): ["tcp://localhost:7400"],
        ("train", "remote"): ["tcp://pool:5000"],
        ("eval", "reverse-text"): ["tcp://localhost:7401"],
    }


def test_each_replica_of_a_pool_is_reached_on_its_host():
    hosts = {"envs/train/reverse-text": ["node-0", "node-1"], "envs/eval/reverse-text": ["node-0"]}
    addresses = env_worker_pool_addresses(SOURCES, PORTS, Wiring(hosts))
    assert addresses[("train", "reverse-text")] == ["tcp://node-0:7400", "tcp://node-1:7400"]
    assert addresses[("eval", "reverse-text")] == ["tcp://node-0:7401"]


def test_a_source_without_an_address_or_a_pool_is_refused():
    with pytest.raises(ValueError, match="starts no pool envs/train/reverse-text"):
        env_worker_pool_addresses(SOURCES, {"envs/eval/reverse-text": 7401}, Wiring())
