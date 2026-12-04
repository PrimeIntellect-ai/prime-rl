from prime_rl.configs.base import Placement
from prime_rl.entrypoints.slurm import node_map


def test_engines_take_the_first_nodes_replica_by_replica_then_the_trainer():
    placement = {
        "trainer": Placement(nodes=2, gpus_per_node=8),
        "engine-prefill": Placement(replicas=2, nodes=1, gpus_per_node=8),
        "engine-decode": Placement(replicas=2, nodes=2, gpus_per_node=8),
        "router": Placement(),
        "orchestrator": Placement(),
        "envs/train/x": Placement(replicas=6),
    }
    nodes = node_map(placement, engine_replicas=2)
    assert nodes["engine-prefill"] == [0, 3]
    assert nodes["engine-decode"] == [1, 2, 4, 5]
    assert nodes["trainer"] == [6, 7]
    assert (nodes["router"], nodes["orchestrator"], nodes["envs/train/x"]) == ([0], [6], list(range(6)))
    assert node_map(placement, engine_replicas=2, orchestrator_on_inference=True)["orchestrator"] == [5]


def test_a_trainer_only_run_starts_on_the_first_node():
    placement = {"trainer": Placement(nodes=2, gpus_per_node=8), "modelexpress-server": Placement()}
    assert node_map(placement) == {"trainer": [0, 1], "modelexpress-server": [0]}
