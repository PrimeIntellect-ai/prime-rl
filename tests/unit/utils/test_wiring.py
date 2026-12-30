import json

import pytest

from prime_rl.utils.wiring import Wiring


def test_a_process_started_on_its_own_runs_every_component_on_localhost(monkeypatch):
    for var in ("PRL_HOSTS", "PRL_COMPONENT", "PRL_NODE_RANK", "PRL_HOST"):
        monkeypatch.delenv(var, raising=False)
    wiring = Wiring.from_env()
    assert (wiring.host("orchestrator"), wiring.nodes("engine"), wiring.own_host) == (
        "localhost",
        ["localhost"],
        "localhost",
    )
    assert (wiring.bind_host, wiring.own_ip) == ("localhost", "127.0.0.1")


def test_a_process_finds_its_peers_and_itself_in_the_hosts(monkeypatch):
    hosts = {"engine": ["node-0", "node-1"], "trainer": ["node-2"], "orchestrator": ["node-2"]}
    monkeypatch.setenv("PRL_HOSTS", json.dumps(hosts))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_NODE_RANK", "1")
    wiring = Wiring.from_env()
    assert (wiring.own_host, wiring.host("orchestrator"), wiring.nodes("engine")) == (
        "node-1",
        "node-2",
        hosts["engine"],
    )
    assert wiring.bind_host == "0.0.0.0"
    with pytest.raises(KeyError, match="no host for router"):
        wiring.host("router")
    assert Wiring.from_env().env("trainer") == {
        "PRL_HOSTS": json.dumps(hosts),
        "PRL_COMPONENT": "trainer",
        "PRL_NODE_RANK": "0",
    }


def test_a_process_finds_itself_by_its_host(monkeypatch):
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"engine": ["engine-0-0", "engine-0-1", "engine-1-0", "engine-1-1"]}))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_HOST", "engine-1-0")
    assert Wiring.from_env().node_rank == 2
    monkeypatch.setenv("PRL_HOST", "engine-2-0")
    with pytest.raises(ValueError, match="is not a node of engine"):
        Wiring.from_env()


@pytest.mark.parametrize(
    ("hosts", "rank", "error"),
    [({"engine": []}, "0", "non-empty list"), ({"engine": ["node-0"]}, "1", "is not a node of engine")],
)
def test_wiring_that_names_no_node_fails_at_start(monkeypatch, hosts, rank, error):
    monkeypatch.setenv("PRL_HOSTS", json.dumps(hosts))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_NODE_RANK", rank)
    with pytest.raises(ValueError, match=error):
        Wiring.from_env()


def test_a_local_launcher_puts_every_node_of_the_placement_on_localhost():
    from prime_rl.configs.base import Placement

    wiring = Wiring.local({"trainer": Placement(), "envs/train/x": Placement(replicas=2)})
    assert wiring.hosts == {"trainer": ["localhost"], "envs/train/x": ["localhost", "localhost"]}
    assert wiring.is_local


def test_a_process_on_several_nodes_takes_its_own_ip_from_its_launcher(monkeypatch):
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"engine": ["engine-0.run"], "router": ["router-0.run"]}))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_NODE_RANK", "0")
    monkeypatch.setenv("PRL_OWN_IP", "10.1.2.3")
    assert Wiring.from_env().own_ip == "10.1.2.3"
