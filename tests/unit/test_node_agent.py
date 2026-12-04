"""The node agent starts each process of its node with its env, wiring and GPUs, and decides the run: every task's
first node exiting 0 succeeds it; a failing process, or a service that exits first, fails it."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

from prime_rl.components.torchrun import torchrun_command
from prime_rl.configs.base import Placement
from prime_rl.configs.blocks.process import Process
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.entrypoints import node_agent as node_agent_module
from prime_rl.entrypoints.node_agent import NodeAgent, NodePlan, local_agent
from prime_rl.utils.admin_token import admin_token_digest
from prime_rl.utils.wiring import Wiring

REVERSE_TEXT = {"id": "reverse-text"}


def python(code: str, kind: str = "task", **fields) -> Process:
    return Process(command=[sys.executable, "-c", code], kind=kind, log=fields.pop("log", "p"), **fields)


SLEEP = "import time; time.sleep(60)"
WRITE_ENV = "import json, os, sys; json.dump(dict(os.environ), open(os.environ['OUT'], 'w'))"


def plan(tmp_path: Path, processes: dict[str, Process], placement: dict[str, Placement] | None = None, **fields):
    placement = placement or {key: Placement() for key in processes}
    (tmp_path / "configs").mkdir(exist_ok=True)
    return NodePlan.local(
        placement,
        config_dir=tmp_path / "configs",
        log_dir=tmp_path / "logs",
        done_dir=tmp_path / "done",
        processes=processes,
        **fields,
    )


def test_the_run_succeeds_when_every_task_finishes_and_its_services_stop(tmp_path):
    processes = {
        "trainer": python("pass", log="trainer"),
        "orchestrator": python("import time; time.sleep(1)", log="orchestrator"),
        "engine": python(SLEEP, kind="service", log="inference"),
    }
    with local_agent(plan(tmp_path, processes)) as agent:
        service = agent.running[("engine", 0)]
        assert agent.wait() == 0
    assert service.poll() is not None
    assert sorted(path.name for path in (tmp_path / "done").iterdir()) == ["orchestrator.done", "trainer.done"]
    assert sorted(path.name for path in (tmp_path / "logs").iterdir()) == [
        "inference.log",
        "orchestrator.log",
        "trainer.log",
    ]


@pytest.mark.parametrize(
    ("service_code", "task_code", "exit_code"),
    [
        ("pass", SLEEP, 1),  # a service that exits cleanly before the run ends
        (SLEEP, "raise SystemExit(3)", 3),  # a failing task
        ("raise SystemExit(5)", SLEEP, 5),  # a failing service
        ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", SLEEP, 137),  # a killed service
    ],
)
def test_a_failing_or_finished_service_fails_the_run_and_stops_every_process(
    tmp_path, service_code, task_code, exit_code
):
    processes = {"trainer": python(task_code), "router": python(service_code, kind="service")}
    with local_agent(plan(tmp_path, processes)) as agent:
        assert agent.wait() == exit_code
        assert agent.failed()
        survivors = list(agent.running.values())
    assert all(process.poll() is not None for process in survivors)
    assert not (tmp_path / "done").exists()


def test_a_run_waits_for_the_tasks_of_other_nodes(tmp_path):
    """Node 1 runs only a service. It ends once node 0's task marks itself done in the shared directory."""
    processes = {"trainer": python("pass"), "engine": python(SLEEP, kind="service")}
    shared = plan(tmp_path, processes)
    shared = shared.model_copy(update={"node_map": {"trainer": [0], "engine": [1]}})
    with NodeAgent(shared, 1, ["n0", "n1"]) as engine_node:
        engine_node.start()
        assert engine_node.poll() is None
        with NodeAgent(shared, 0, ["n0", "n1"]) as trainer_node:
            trainer_node.start()
            assert trainer_node.wait() == 0
        assert engine_node.wait() == 0


def test_each_process_gets_its_wiring_gpus_and_only_its_share_of_the_admin_token(tmp_path, monkeypatch):
    monkeypatch.setattr(node_agent_module, "get_physical_gpu_ids", lambda: [4, 5, 6, 7])
    out = tmp_path / "env"
    out.mkdir()
    processes = {
        key: python(WRITE_ENV, kind=kind, env={"OUT": str(out / key), "SHARED": key}, **uses)
        for key, kind, uses in (
            ("engine", "service", {"admin_token_checks": "TOKEN"}),
            ("trainer", "task", {"admin_token_checks": "TOKEN"}),
            ("orchestrator", "task", {"admin_token_sends": "TOKEN"}),
            ("router", "service", {}),
        )
    }
    placement = {
        "engine": Placement(gpus_per_node=1),
        "trainer": Placement(gpus_per_node=2),
        "orchestrator": Placement(),
        "router": Placement(),
    }
    environ = {"PATH": os.environ["PATH"], "PRL_RUN_ID": "run-1", "TOKEN": "secret"}
    with local_agent(plan(tmp_path, processes, placement), environ):
        deadline = time.monotonic() + 30
        while len(list(out.iterdir())) < 4 and time.monotonic() < deadline:
            time.sleep(0.1)
    env = {key: json.loads((out / key).read_text()) for key in processes}

    assert env["engine"]["CUDA_VISIBLE_DEVICES"] == "4"
    assert env["trainer"]["CUDA_VISIBLE_DEVICES"] == "5,6"
    assert "CUDA_VISIBLE_DEVICES" not in env["router"]
    digest = admin_token_digest("secret")
    assert (env["engine"].get("TOKEN"), env["engine"]["TOKEN_SHA256"]) == (None, digest)
    assert env["orchestrator"]["TOKEN"] == "secret"
    assert "TOKEN" not in env["router"] and "TOKEN_SHA256" not in env["router"]
    for key, values in env.items():
        assert values["SHARED"] == key
        assert values["PRL_COMPONENT"] == key
        assert json.loads(values["PRL_HOSTS"])[key] == ["localhost"]
        assert values["PRL_ATTEMPT_LOG_DIR"] == str(tmp_path / "logs")


def test_a_component_on_several_nodes_logs_per_node_and_links_its_first(tmp_path):
    processes = {"trainer": python("pass", log="trainer")}
    multi = plan(tmp_path, processes).model_copy(update={"node_map": {"trainer": [0, 1]}})
    agent = NodeAgent(multi, 0, ["n0", "n1"])
    path = agent.log_path("trainer", 0)
    assert path == tmp_path / "logs" / "trainer" / "node_0.log"
    assert (tmp_path / "logs" / "trainer.log").readlink() == Path("trainer/node_0.log")
    assert agent.wiring.hosts == {"trainer": ["n0", "n1"]}


def test_a_failing_run_waits_for_an_in_flight_checkpoint(tmp_path):
    """The agent waits until the newest trainer checkpoint has its DCP metadata, up to the grace period."""
    ckpt = tmp_path / "ckpt"
    (ckpt / "step_10" / "trainer").mkdir(parents=True)
    (ckpt / "step_10" / "trainer" / ".metadata").touch()
    (ckpt / "step_20" / "trainer").mkdir(parents=True)
    assert node_agent_module.latest_checkpoint_in_flight(ckpt)
    (ckpt / "step_20" / "trainer" / ".metadata").touch()
    assert not node_agent_module.latest_checkpoint_in_flight(ckpt)


def rl_config(**data) -> RLConfig:
    defaults = {
        "trainer": {},
        "orchestrator": {"train": {"source": [{"env": {"taskset": REVERSE_TEXT}}]}},
        "inference": {"vllm": {"tensor_parallel_size": 1}},
    }
    return RLConfig.model_validate({**defaults, **data})


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(lambda: rl_config(), id="rl"),
        pytest.param(
            lambda: rl_config(
                deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
                weight_broadcast={"type": "modelexpress"},
                slurm={},
            ),
            id="rl-multi-node",
        ),
        pytest.param(
            lambda: SFTConfig.model_validate(
                {"eval": {"source": [{"name": "rt", "env": {"taskset": REVERSE_TEXT}}]}, "inference": {}}
            ),
            id="sft-evals",
        ),
        pytest.param(lambda: SFTConfig(), id="sft"),
        pytest.param(lambda: InferenceConfig(), id="inference"),
        pytest.param(lambda: InferenceConfig(deployment={"type": "disaggregated"}, slurm={}), id="inference-pd"),
    ],
)
def test_every_component_has_a_process_and_a_placement(config):
    config = config()
    assert list(config.processes()) == list(config.components())
    assert set(config.placement()) == set(config.components())


def test_rl_processes_take_their_launch_settings_from_the_config():
    config = rl_config(
        env_vars={"RUN": "1"},
        orchestrator={"train": {"source": [{"env": {"taskset": REVERSE_TEXT}}]}, "env_vars": {"ORCH": "1"}},
    )
    processes = config.processes()
    assert processes["trainer"].command == ["python", "-m", "prime_rl.components.torchrun", "prime_rl.trainer.rl.train"]
    assert processes["trainer"].env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert processes["engine"].env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"
    assert {key: process.kind for key, process in processes.items()} == {
        "trainer": "task",
        "orchestrator": "task",
        "engine": "service",
        "router": "service",
        "envs/train/reverse-text": "service",
    }
    # The pools run the environments, which the orchestrator's env vars configure.
    assert processes["envs/train/reverse-text"].env["ORCH"] == "1"
    assert all(process.env["RUN"] == "1" for process in processes.values())
    assert processes["orchestrator"].env["WANDB_SHARED_LABEL"] == "orchestrator"


def test_sft_shares_one_wandb_run_only_with_its_online_evals():
    assert "WANDB_SHARED_MODE" not in SFTConfig().processes()["trainer"].env
    with_evals = SFTConfig.model_validate(
        {"eval": {"source": [{"name": "rt", "env": {"taskset": REVERSE_TEXT}}]}, "inference": {}}
    ).processes()
    assert with_evals["trainer"].env["WANDB_SHARED_FINISHER"] == "online-eval"
    assert with_evals["online-eval"].env["WANDB_SHARED_LABEL"] == "online-eval"


def test_torchrun_meets_on_localhost_alone_and_on_the_first_trainer_node_otherwise(tmp_path, monkeypatch):
    config = tmp_path / "trainer.json"
    config.write_text(json.dumps({"log": {"ranks_filter": [0, 8]}}))
    single = torchrun_command("m", ["@", str(config)], Wiring(), 2, tmp_path)
    assert "--nnodes=1" in single and "--nproc-per-node=2" in single
    assert next(arg for arg in single if arg.startswith("--rdzv-endpoint=")).startswith("--rdzv-endpoint=localhost:")
    assert single[-3:] == ["m", "@", str(config)]

    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    wiring = Wiring({"trainer": ["n2", "n3"]}, "trainer", 1)
    multi = torchrun_command("m", ["@", str(config)], wiring, 8, tmp_path)
    assert {"--nnodes=2", "--node-rank=1", "--rdzv-endpoint=n2:29500", "--rdzv-id=run-1"} <= set(multi)
    assert "--local-ranks-filter=0,8" in multi
