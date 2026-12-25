"""The launch contract: each entrypoint dumps its launch files (``dump_launch``), ``prepare-attempt`` allocates an
attempt from them, each process does its own startup, and the node agent starts each process of its node with only
the contract env and its GPUs, and decides the run: every task's first node exiting 0 succeeds it; a failing
process, or a service that exits first, fails it."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from prime_rl.components.torchrun import torchrun_command
from prime_rl.configs.base import DEFAULT_STOP_GRACE_S, LAUNCH_FILE, AdminTokenUse, Launch, LaunchComponent, dump_launch
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.entrypoints import node_agent as node_agent_module
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.node_agent import STOP_FILE, NodeAgent, local_agent, node_map
from prime_rl.utils.admin_token import admin_token_digest
from prime_rl.utils.config import find_package_resource
from prime_rl.utils.startup import (
    ADMIN_TOKEN_DIGEST_VAR,
    ADMIN_TOKEN_VAR,
    pin_attempt,
    scope_admin_token,
)
from prime_rl.utils.wiring import Wiring

REVERSE_TEXT = {"id": "reverse-text"}
START_COMPONENT = (
    "import signal, subprocess, sys; from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig;"
    " from prime_rl.utils.startup import start_component;"
    " start_component('X', ModelExpressServerConfig(port=1, log_dir='.'));"
)
CHILD = START_COMPONENT + " print('child', flush=True); print('error', file=sys.stderr)"
WRITE_OWN_LOG = (
    START_COMPONENT + f" print('parent', flush=True); subprocess.run([sys.executable, '-c', {CHILD!r}, *sys.argv[1:]])"
)
SLEEP = "import time; time.sleep(60)"
WRITE_ENV = (
    "import json, os, sys, time; json.dump(dict(os.environ), open(sys.argv[-1].replace('.json', '.env'), 'w'));"
    " time.sleep(60)"
)


def python(code: str, kind: str = "task", role: str = "trainer", **fields) -> dict:
    return {"role": role, "command": [sys.executable, "-c", code], "kind": kind, **fields}


def launch(tmp_path: Path, components: dict[str, dict]) -> Path:
    """Write a launch.json in attempt 1 of the run at ``tmp_path``, as prepare-attempt leaves it."""
    config_dir = tmp_path / "configs" / "attempt_1" / "resolved"
    config_dir.mkdir(parents=True)
    (tmp_path / "configs" / "latest").symlink_to("attempt_1")
    launch = {
        "version": 1,
        "init": {"command": ["true"], "config": "x.json"},
        "components": components,
    }
    (config_dir / LAUNCH_FILE).write_text(json.dumps(launch))
    return tmp_path / "configs" / "latest" / "resolved"


def test_the_run_succeeds_when_every_task_finishes_and_its_services_stop(tmp_path):
    components = {
        "trainer": python("pass"),
        "orchestrator": python("import time; time.sleep(1)"),
        "engine": python(SLEEP, kind="service"),
    }
    with local_agent(launch(tmp_path, components)) as agent:
        service = agent.running[("engine", 0)]
        assert agent.wait() == 0
    assert service.poll() is not None
    done = tmp_path / "configs" / "attempt_1" / "done"
    assert sorted(path.name for path in done.iterdir()) == ["orchestrator.done", "trainer.done"]
    assert not (tmp_path / "logs").exists()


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
    components = {"trainer": python(task_code), "router": python(service_code, kind="service")}
    with local_agent(launch(tmp_path, components)) as agent:
        assert agent.wait() == exit_code
        assert agent.failed()
        survivors = list(agent.running.values())
    assert all(process.poll() is not None for process in survivors)
    # No task is done, and the other nodes learn the exit code from the stop marker.
    done = tmp_path / "configs" / "attempt_1" / "done"
    assert [path.name for path in done.iterdir()] == [STOP_FILE]
    assert (done / STOP_FILE).read_text() == str(exit_code)


def test_a_run_waits_for_the_tasks_of_other_nodes(tmp_path):
    """The engine (a service) takes node 0 and the trainer node 1. Node 0 ends once node 1's trainer marks itself
    done in the shared attempt dir, even if its engine exits after that."""
    path = launch(tmp_path, {"trainer": python("pass"), "engine": python(SLEEP, kind="service")}) / LAUNCH_FILE
    with NodeAgent(path, 0, ["n0", "n1"]) as engine_node:
        engine_node.start()
        assert list(engine_node.running) == [("engine", 0)]
        assert engine_node.poll() is None
        with NodeAgent(path, 1, ["n0", "n1"]) as trainer_node:
            trainer_node.start()
            assert trainer_node.wait() == 0
        engine = engine_node.running[("engine", 0)]
        engine.kill()
        engine.wait()
        assert engine_node.wait() == 0


def test_each_process_gets_only_the_contract_env_and_its_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr(node_agent_module, "get_physical_gpu_ids", lambda: [4, 5, 6, 7])
    components = {
        "trainer": python(WRITE_ENV, gpus_per_node=2, admin_token={"sends": "TOKEN"}),
        "engine": python(WRITE_ENV, kind="service", gpus_per_node=1, admin_token={"checks": "TOKEN"}),
        "router": python(WRITE_ENV, kind="service"),
    }
    environ = {
        "PATH": os.environ["PATH"],
        "PRL_RUN_ID": "run-1",
        "TOKEN": "secret",
        "TOKEN_SHA256": "stale",
        "PRL_ADMIN_TOKEN_SHA256": "stale",
    }
    config_dir = launch(tmp_path, components)
    with local_agent(config_dir, environ):
        deadline = time.monotonic() + 30
        while len(list(config_dir.glob("*.env"))) < 3 and time.monotonic() < deadline:
            time.sleep(0.1)
    env = {key: json.loads((config_dir / f"{key}.env").read_text()) for key in components}

    assert env["engine"]["CUDA_VISIBLE_DEVICES"] == "4"
    assert env["trainer"]["CUDA_VISIBLE_DEVICES"] == "5,6"
    assert "CUDA_VISIBLE_DEVICES" not in env["router"]
    for key, values in env.items():
        # The token vars of the launcher's env reach no process; each gets the token only as far as it uses it.
        assert "TOKEN" not in values and "TOKEN_SHA256" not in values
        assert "OMP_NUM_THREADS" not in values
        assert values["PRL_RUN_ID"] == "run-1"
        assert values["PRL_COMPONENT"] == key
        assert json.loads(values["PRL_HOSTS"])[key] == ["localhost"]
    tokens = {key: (values.get(ADMIN_TOKEN_VAR), values.get(ADMIN_TOKEN_DIGEST_VAR)) for key, values in env.items()}
    assert tokens == {
        "trainer": ("secret", None),
        "engine": (None, admin_token_digest("secret")),
        "router": (None, None),
    }


def test_a_run_reaches_the_components_it_does_not_start_at_the_hosts_its_launcher_names(tmp_path):
    path = launch(tmp_path, {"trainer": python("pass")}) / LAUNCH_FILE
    environ = {"PRL_HOSTS": json.dumps({"orchestrator": ["orch"], "trainer": ["stale"]})}
    agent = NodeAgent(path, 0, ["n0"], environ)
    assert agent.wiring.hosts == {"orchestrator": ["orch"], "trainer": ["n0"]}


def test_a_run_whose_processes_check_the_token_gets_a_fresh_one(tmp_path):
    components = {"trainer": python("pass", admin_token={"checks": "TOKEN"}), "router": python("pass")}
    agent = NodeAgent(launch(tmp_path, components) / LAUNCH_FILE, 0, ["n0"], {})
    assert agent.token is not None and len(agent.token) > 20
    assert ADMIN_TOKEN_DIGEST_VAR in agent.env("trainer", 0, None)
    assert NodeAgent(launch(tmp_path / "none", {"router": python("pass")}) / LAUNCH_FILE, 0, ["n0"], {}).token is None


def test_a_run_whose_processes_only_check_the_token_takes_the_launchers_digest(tmp_path):
    # A standalone server that requires the token keeps the clients that know it, and makes none of its own.
    engine = {"engine": python("pass", kind="service", admin_token={"checks": "TOKEN", "optional": True})}
    path = launch(tmp_path, engine) / LAUNCH_FILE
    agent = NodeAgent(path, 0, ["n0"], {"TOKEN_SHA256": "digest"})
    assert (agent.token, agent.env("engine", 0, None)[ADMIN_TOKEN_DIGEST_VAR]) == (None, "digest")
    assert admin_token_digest("secret") == NodeAgent(path, 0, ["n0"], {"TOKEN": "secret"}).digest
    assert NodeAgent(path, 0, ["n0"], {}).digest is None
    # A process that sends the token needs the token itself.
    sender = {**engine, "orchestrator": python("pass", admin_token={"sends": "TOKEN"})}
    agent = NodeAgent(launch(tmp_path / "rl", sender) / LAUNCH_FILE, 0, ["n0"], {"TOKEN_SHA256": "digest"})
    assert agent.token is not None and agent.digest == admin_token_digest(agent.token)


@pytest.mark.parametrize(
    ("sent", "supplied", "token", "digest"),
    [
        (True, {}, "new", ""),
        (True, {"TOKEN": "raw"}, "raw", ""),
        (True, {"TOKEN_SHA256": "digest"}, "new", ""),  # a sender needs the token itself
        (False, {}, "new", ""),
        (False, {"TOKEN": "raw"}, "raw", ""),
        (False, {"TOKEN_SHA256": "digest"}, "", "digest"),
        (False, {"PRL_ADMIN_TOKEN_SHA256": "digest"}, "", "digest"),
    ],
)
def test_a_batch_script_makes_a_token_only_when_the_supplied_one_does_not_do(sent, supplied, token, digest):
    templates = find_package_resource("templates")
    assert templates is not None
    environment = Environment(loader=FileSystemLoader(templates), keep_trailing_newline=True)
    script = environment.get_template("_admin_token.sh.j2").render(admin_token_var="TOKEN", admin_token_sent=sent)
    script += 'echo "$PRL_ADMIN_TOKEN,${PRL_ADMIN_TOKEN_SHA256:-}"'
    env = {"PATH": os.environ["PATH"], **supplied}
    result = subprocess.run(["bash", "-euc", script], env=env, capture_output=True, text=True, check=True)
    got_token, got_digest = result.stdout.strip().split(",")
    assert ("new" if len(got_token) > 20 else got_token, got_digest) == (token, digest)


def test_an_agent_sees_the_markers_that_nfs_still_caches_as_missing(tmp_path, monkeypatch):
    components = {"trainer": python("pass"), "engine": python(SLEEP, kind="service")}
    agent = NodeAgent(launch(tmp_path, components) / LAUNCH_FILE, 1, ["n0", "n1"], {})
    agent.done_dir.mkdir()
    (agent.done_dir / "trainer.done").touch()
    (agent.done_dir / "stop").write_text("3")
    # An NFS client answers "not found" from its cache until the directory is opened again.
    revalidated = []
    exists, open_dir = Path.exists, os.open
    monkeypatch.setattr(Path, "exists", lambda path: path.parent in revalidated and exists(path))
    monkeypatch.setattr(os, "open", lambda path, *args: revalidated.append(path) or open_dir(path, *args))
    assert agent.done()
    revalidated.clear()
    assert agent.stopped_elsewhere() == 3


@pytest.mark.parametrize(("second", "finishes"), [(signal.SIGTERM, True), (signal.SIGINT, False)])
def test_a_second_signal_during_a_stop_leaves_no_process(tmp_path, second, finishes):
    """A second SIGTERM lets a slow process use its grace; a second Ctrl-C kills it at once."""
    slow = (
        "import os, signal, sys, time; from pathlib import Path; out = Path(sys.argv[-1]).parents[3];"
        " signal.signal(signal.SIGTERM, lambda *_: ((out / 'stopping').touch(), time.sleep(3), (out / 'saved').touch(), sys.exit(143)));"
        " (out / 'pid').write_text(str(os.getpid())); time.sleep(60)"
    )
    config_dir = launch(tmp_path, {"trainer": python(slow, stop_grace_s=30)})
    command = [sys.executable, "-m", "prime_rl.entrypoints.node_agent", str(config_dir / LAUNCH_FILE)]
    agent = subprocess.Popen([*command, "--node", "0", "--hosts", "localhost"], start_new_session=True)

    def wait_for(name: str) -> None:
        deadline = time.monotonic() + 60
        while not (tmp_path / name).exists():
            assert time.monotonic() < deadline, f"{name} never appeared"
            time.sleep(0.05)

    wait_for("pid")
    agent.send_signal(signal.SIGTERM)
    wait_for("stopping")
    agent.send_signal(second)
    agent.wait(timeout=30)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    assert (tmp_path / "saved").exists() == finishes


def test_a_ctrl_c_during_the_forced_kill_still_kills_every_process(tmp_path, monkeypatch):
    stubborn = (
        "import signal, sys, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        " Path(sys.argv[-1]).with_suffix('.ready').touch(); time.sleep(60)"
    )
    keys = ["trainer", "orchestrator"]
    config_dir = launch(tmp_path, {key: python(stubborn) for key in keys})

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        with local_agent(config_dir) as agent:
            while not all((config_dir / f"{key}.ready").exists() for key in keys):
                time.sleep(0.05)
            processes = list(agent.started.values())
            with monkeypatch.context() as patch:
                patch.setattr(node_agent_module.time, "sleep", interrupt)
                patch.setattr(subprocess.Popen, "wait", interrupt)
                agent.stop()
    assert [process.wait(timeout=10) for process in processes] == [-signal.SIGKILL] * 2


def test_a_stop_reaches_the_children_of_a_process_that_exited(tmp_path):
    orphan = tmp_path / "orphan.pid"
    leave_child = (
        "import subprocess, sys; child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
        f" open({str(orphan)!r}, 'w').write(str(child.pid)); sys.exit(3)"
    )
    components = {"engine": python(leave_child, kind="service"), "trainer": python(SLEEP)}
    with local_agent(launch(tmp_path, components), {"PATH": os.environ["PATH"]}) as agent:
        assert agent.wait() == 3
    pid = int(orphan.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and Path(f"/proc/{pid}").exists():
        time.sleep(0.1)
    assert not Path(f"/proc/{pid}").exists() or Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z"


def test_a_run_on_several_nodes_gives_each_component_its_nodes(tmp_path):
    path = launch(tmp_path, {"trainer": python("pass", nodes=2)}) / LAUNCH_FILE
    assert NodeAgent(path, 0, ["n0", "n1"]).wiring.hosts == {"trainer": ["n0", "n1"]}


def test_services_take_the_first_nodes_and_colocated_components_share_them():
    components = {
        key: LaunchComponent.model_validate({"role": "trainer", "command": ["x"], **fields})
        for key, fields in {
            "trainer": {"kind": "task", "nodes": 2},
            "orchestrator": {"kind": "task", "colocate": ["engine"], "colocate_node": -1},
            "engine": {"kind": "service", "replicas": 3},
            "router": {"kind": "service", "colocate": ["engine"]},
            "envs/train/x": {"kind": "service", "replicas": 4, "colocate": ["engine"]},
        }.items()
    }
    assert node_map(components, 5) == {
        "engine": [0, 1, 2],
        "trainer": [3, 4],
        "orchestrator": [2],
        "router": [0],
        "envs/train/x": [0, 1, 2, 0],
    }
    assert set(map(tuple, node_map(components, 1).values())) == {(0,), (0, 0), (0, 0, 0), (0, 0, 0, 0)}
    with pytest.raises(ValueError, match="needs 5 nodes, but has 4"):
        node_map(components, 4)


# Exits 0 a second after SIGTERM, and marks that it got to.
TRAP_SIGTERM = (
    "import pathlib, signal, sys, time; out = pathlib.Path(sys.argv[-1]).with_suffix('.stopped');"
    " signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1), out.touch(), sys.exit(0)));"
    " pathlib.Path(sys.argv[-1]).with_suffix('.ready').touch(); time.sleep(60)"
)


@pytest.mark.parametrize(("grace", "stopped"), [(10, True), (0, False)])
def test_the_agent_gives_each_process_its_stop_grace_before_it_kills_it(tmp_path, grace, stopped):
    config_dir = launch(tmp_path, {"engine": python(TRAP_SIGTERM, kind="service", stop_grace_s=grace)})
    with local_agent(config_dir, {"PATH": os.environ["PATH"]}):
        deadline = time.monotonic() + 30
        while not (config_dir / "engine.ready").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
    assert (config_dir / "engine.stopped").exists() == stopped


def test_a_failure_on_one_node_stops_the_agents_of_the_others(tmp_path):
    """Node 0's engine fails; node 1's agent learns it from the shared attempt dir, not from its own processes."""
    components = {"engine": python("import sys; sys.exit(3)", kind="service"), "trainer": python(SLEEP)}
    path = launch(tmp_path, components) / LAUNCH_FILE
    with NodeAgent(path, 1, ["n0", "n1"]) as trainer_node:
        trainer_node.start()
        with NodeAgent(path, 0, ["n0", "n1"]) as engine_node:
            engine_node.start()
            assert engine_node.wait() == 3
        start = time.monotonic()
        assert trainer_node.wait() == 3
        assert time.monotonic() - start < 5


def test_launch_json_gives_the_trainer_its_checkpoint_grace():
    def grace(config) -> dict[str, int]:
        launch = json.loads(dump_launch(config)[LAUNCH_FILE])
        return {key: component["stop_grace_s"] for key, component in launch["components"].items()}

    assert set(grace(rl_config()).values()) == {DEFAULT_STOP_GRACE_S}
    with_ckpt = grace(rl_config(ckpt={}, trainer={"ckpt": {"stop_grace_s": 900}}))
    assert with_ckpt.pop("trainer") == 900
    assert set(with_ckpt.values()) == {DEFAULT_STOP_GRACE_S}
    assert grace(SFTConfig(ckpt={}))["trainer"] == 3600


def test_prepare_attempt_allocates_a_new_attempt_from_the_bundle_on_each_start(tmp_path, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PRL_ATTEMPT_LOG_DIR", raising=False)
    config = InferenceConfig(output_dir=tmp_path)
    bundle = write_bundle(config, tmp_path)
    assert start_attempt(config, bundle) == (tmp_path / "configs/attempt_1/resolved", tmp_path / "logs/attempt_1")
    config_dir, log_dir = start_attempt(config, bundle)
    assert (config_dir, log_dir) == (tmp_path / "configs/attempt_2/resolved", tmp_path / "logs/attempt_2")
    assert sorted(path.name for path in config_dir.iterdir()) == sorted(dump_launch(config))
    assert (tmp_path / "configs/latest/resolved").resolve() == config_dir
    assert (config_dir.parent / "command.txt").is_file()


def test_prepare_attempt_writes_the_attempt_it_allocated_for_the_batch_script(tmp_path, monkeypatch):
    # A batch script must not read configs/latest: another job of the run may advance it.
    from prime_rl.entrypoints import attempt

    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PRL_ATTEMPT_LOG_DIR", raising=False)
    config = InferenceConfig(output_dir=tmp_path)
    bundle = write_bundle(config, tmp_path)
    init = Launch.read(bundle / LAUNCH_FILE).init
    monkeypatch.setenv("PRL_ATTEMPT_FILE", str(tmp_path / "launcher" / "attempt-7"))
    monkeypatch.setattr(sys, "argv", ["prepare-attempt", "inference", "@", str(bundle / init.config)])
    attempt.main()
    start_attempt(config, bundle)
    assert (tmp_path / "launcher" / "attempt-7").read_text() == str(tmp_path.resolve() / "configs/attempt_1/resolved")


def test_the_trainer_reads_the_dataset_snapshot_that_prepare_attempt_downloaded(tmp_path, monkeypatch):
    import prime_rl.utils.hf as hf

    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PRL_ATTEMPT_LOG_DIR", raising=False)
    snapshot = tmp_path / "snapshot"
    monkeypatch.setattr(hf, "pre_download_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf, "snapshot_download", lambda **kwargs: str(snapshot))
    config = SFTConfig.model_validate(
        {"output_dir": tmp_path, "data": {"source": [{"name": "data", "dataset": "org/data"}]}}
    )
    config_dir, _ = start_attempt(config, write_bundle(config, config.run_dir))
    trainer = json.loads((config_dir / "trainer.json").read_text())
    assert [source["dataset"] for source in trainer["data"]["source"]] == [str(snapshot)]


def test_an_eval_has_no_launch_files_since_its_own_process_runs_it():
    # Its launch files would hold only the env worker pools: a launcher that started them would run no eval.
    from prime_rl.configs.entrypoints.eval import EvalConfig

    config = EvalConfig.model_validate({"source": [{"name": "rt", "env": {"taskset": REVERSE_TEXT}}]})
    with pytest.raises(ValueError, match="cannot start eval from launch files"):
        dump_launch(config)


def test_an_agent_that_cannot_announce_the_stop_still_stops_its_processes(tmp_path, monkeypatch):
    # A full or read-only shared run dir must not leave the processes of this node holding their GPUs.
    def unwritable(self, code):
        raise OSError("read-only file system")

    monkeypatch.setattr(NodeAgent, "announce_stop", unwritable)
    path = launch(tmp_path, {"trainer": python(SLEEP)}) / LAUNCH_FILE
    agent = NodeAgent(path, 0, ["localhost"], {"PATH": os.environ["PATH"]})
    with pytest.raises(RuntimeError):
        with agent:
            agent.start()
            raise RuntimeError("the agent failed")
    assert agent.started[("trainer", 0)].poll() is not None


def test_srun_ends_the_other_agents_only_after_the_longest_stop_grace(tmp_path):
    from prime_rl.entrypoints.slurm import AGENT_WAIT_MARGIN_S, agent_wait_s

    path = launch(tmp_path, {"trainer": python("pass", stop_grace_s=600), "router": python("pass", kind="service")})
    assert agent_wait_s(Launch.read(path / LAUNCH_FILE)) == 600 + AGENT_WAIT_MARGIN_S


def rl_config(**data) -> RLConfig:
    defaults = {
        "trainer": {},
        "orchestrator": {"train": {"source": [{"env": {"taskset": REVERSE_TEXT}}]}},
        "inference": {"vllm": {"tensor_parallel_size": 1}},
    }
    return RLConfig.model_validate({**defaults, **data})


@pytest.mark.parametrize(
    ("config", "nodes"),
    [
        pytest.param(lambda: rl_config(), 1, id="rl"),
        pytest.param(
            lambda: rl_config(
                deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
                weight_broadcast={"type": "modelexpress"},
                slurm={},
            ),
            3,
            id="rl-multi-node",
        ),
        pytest.param(
            lambda: rl_config(
                deployment={
                    "type": "multi_node",
                    "num_train_nodes": 1,
                    "num_infer_nodes": 1,
                    "orchestrator_on_inference": True,
                },
                slurm={},
            ),
            2,
            id="rl-orchestrator-on-inference",
        ),
        pytest.param(
            lambda: SFTConfig.model_validate(
                {
                    "eval": {"source": [{"name": "rt", "env": {"taskset": REVERSE_TEXT}}]},
                    "inference": {},
                    "deployment": {"num_infer_gpus": 1},
                }
            ),
            1,
            id="sft-evals",
        ),
        pytest.param(lambda: SFTConfig(), 1, id="sft"),
        pytest.param(lambda: InferenceConfig(), 1, id="inference"),
        pytest.param(lambda: InferenceConfig(deployment={"type": "disaggregated"}, slurm={}), 2, id="inference-pd"),
    ],
)
def test_every_component_launches_from_its_launch_files(config, nodes):
    config = config()
    files = dump_launch(config)
    launch = json.loads(files[LAUNCH_FILE])
    assert list(launch["components"]) == list(config.components())
    assert {f"{key}.json" for key in launch["components"]} | {LAUNCH_FILE, f"{config.entrypoint}.json"} == set(files)
    assert launch["init"] == {"command": ["prepare-attempt", config.entrypoint], "config": f"{config.entrypoint}.json"}
    components = Launch.model_validate(launch).components
    assert all(component.role == type(config.components()[key]).role for key, component in components.items())
    assert len({node for nodes_ in node_map(components, nodes).values() for node in nodes_}) == nodes


def test_rl_puts_the_orchestrator_on_the_last_engine_node_on_request():
    config = rl_config(
        deployment={
            "type": "multi_node",
            "num_train_nodes": 1,
            "num_infer_nodes": 2,
            "orchestrator_on_inference": True,
        },
        slurm={},
    )
    components = {
        key: LaunchComponent.model_validate(value)
        for key, value in json.loads(dump_launch(config)[LAUNCH_FILE])["components"].items()
    }
    nodes = node_map(components, 3)
    assert (nodes["engine"], nodes["trainer"], nodes["orchestrator"], nodes["router"]) == ([0, 1], [2], [1], [0])


def test_rl_runs_an_env_pool_replica_on_every_engine_node_of_each_pd_role():
    config = rl_config(
        inference={"deployment": {"type": "disaggregated"}},
        deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
        slurm={},
    )
    components = {
        key: LaunchComponent.model_validate(value)
        for key, value in json.loads(dump_launch(config)[LAUNCH_FILE])["components"].items()
    }
    nodes = node_map(components, 3)
    assert (nodes["engine-prefill"], nodes["engine-decode"]) == ([0], [1])
    assert nodes["envs/train/reverse-text"] == [0, 1]


def test_a_run_needs_no_colocation_every_process_reaches_its_peers_at_their_own_hosts():
    """``colocate`` only packs nodes: with each node of each component on a host of its own, as a k8s launcher may
    run them, every peer address a process derives names that peer's host."""
    from urllib.parse import urlsplit

    from prime_rl.components.router import wire_router
    from prime_rl.orchestrator.clients import wire_inference_client
    from prime_rl.orchestrator.envs import env_worker_pool_addresses

    config = rl_config(
        inference={"deployment": {"type": "disaggregated"}},
        deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
        slurm={},
    )
    components = config.components()
    hosts = {
        key: [f"{key.replace('/', '-')}-{index}" for index in range(where.replicas * where.nodes)]
        for key, where in config.placement().items()
    }
    engine_hosts = {*hosts["engine-prefill"], *hosts["engine-decode"]}

    def host_of(url: str) -> str:
        hostname = urlsplit(url).hostname
        assert hostname is not None
        return hostname

    router_comp = components["router"]
    assert isinstance(router_comp, RouterConfig)
    router = wire_router(router_comp, Wiring(hosts, "router", 0))
    assert {host_of(url) for url in router.prefill_urls + router.decode_urls} == engine_hosts

    orchestrator = components["orchestrator"]
    assert isinstance(orchestrator, OrchestratorConfig)
    client, _ = wire_inference_client(
        orchestrator.model.client,
        orchestrator.inference_metrics_roles,
        orchestrator.inference,
        Wiring(hosts, "orchestrator", 0),
    )
    assert host_of(client.base_url) == hosts["router"][0]
    assert client.admin_base_url is not None and {host_of(url) for url in client.admin_base_url} == engine_hosts

    addresses = env_worker_pool_addresses(
        orchestrator.env_addresses, orchestrator.env_worker_pool_ports, Wiring(hosts, "orchestrator", 0)
    )
    assert {host_of(address) for address in addresses[("train", "reverse-text")]} == set(
        hosts["envs/train/reverse-text"]
    )


def test_rl_components_carry_their_launch_settings():
    config = rl_config(
        env_vars={"RUN": "1"},
        orchestrator={"train": {"source": [{"env": {"taskset": REVERSE_TEXT}}]}, "env_vars": {"ORCH": "1"}},
        monitors={"wandb": {}},
    )
    components = config.components()
    launch = json.loads(dump_launch(config)[LAUNCH_FILE])
    assert launch["components"]["trainer"]["command"] == [
        "python",
        "-m",
        "prime_rl.components.torchrun",
        "prime_rl.trainer.rl.train",
    ]
    assert {key: (component["role"], component["kind"]) for key, component in launch["components"].items()} == {
        "trainer": ("trainer", "task"),
        "orchestrator": ("orchestrator", "task"),
        "engine": ("engine", "service"),
        "router": ("router", "service"),
        "envs/train/reverse-text": ("env_worker_pool", "service"),
    }
    token = "PRIME_RL_ADMIN_TOKEN"
    assert {key: component["admin_token"] for key, component in launch["components"].items()} == {
        "trainer": {"sends": None, "checks": None, "optional": False},
        "orchestrator": {"sends": token, "checks": None, "optional": False},
        "engine": {"sends": None, "checks": token, "optional": True},
        "router": {"sends": None, "checks": None, "optional": False},
        "envs/train/reverse-text": {"sends": None, "checks": None, "optional": False},
    }
    # The pools run the environments, which the orchestrator's env vars configure.
    assert components["envs/train/reverse-text"].env_vars["ORCH"] == "1"
    assert all(component.env_vars["RUN"] == "1" for component in components.values())
    orch_comp, trainer_comp = components["orchestrator"], components["trainer"]
    assert isinstance(orch_comp, OrchestratorConfig) and isinstance(trainer_comp, TrainerConfig)
    assert orch_comp.monitors.wandb is not None and orch_comp.monitors.wandb.shared is not None
    assert trainer_comp.monitors.wandb is not None and trainer_comp.monitors.wandb.shared is not None
    assert orch_comp.monitors.wandb.shared.label == "orchestrator"
    assert trainer_comp.monitors.wandb.shared.primary == "orchestrator"


def test_sft_shares_one_wandb_run_only_with_its_online_evals():
    alone = SFTConfig.model_validate({"monitors": {"wandb": {}}}).components()
    alone_trainer = alone["trainer"]
    assert isinstance(alone_trainer, SFTTrainerConfig) and alone_trainer.monitors.wandb is not None
    assert alone_trainer.monitors.wandb.shared is None
    with_evals = SFTConfig.model_validate(
        {
            "eval": {"source": [{"name": "rt", "env": {"taskset": REVERSE_TEXT}}]},
            "inference": {},
            "deployment": {"num_infer_gpus": 1},
            "monitors": {"wandb": {}},
        }
    ).components()
    eval_trainer, online_eval = with_evals["trainer"], with_evals["online-eval"]
    assert isinstance(eval_trainer, SFTTrainerConfig) and isinstance(online_eval, SFTOnlineEvalConfig)
    assert eval_trainer.monitors.wandb is not None and eval_trainer.monitors.wandb.shared is not None
    assert online_eval.monitors.wandb is not None and online_eval.monitors.wandb.shared is not None
    assert eval_trainer.monitors.wandb.shared.finisher == "online-eval"
    assert online_eval.monitors.wandb.shared.label == "online-eval"


def test_a_process_keeps_only_what_it_uses_of_the_admin_token():
    for use, expected in (
        (AdminTokenUse(checks="TOKEN"), {"TOKEN_SHA256": admin_token_digest("secret")}),
        (AdminTokenUse(sends="TOKEN"), {"TOKEN": "secret"}),
        (
            AdminTokenUse(sends="CLIENT", checks="CONTROL"),
            {"CLIENT": "secret", "CONTROL_SHA256": admin_token_digest("secret")},
        ),
        (AdminTokenUse(), {}),
    ):
        environ = {"PRL_ADMIN_TOKEN": "secret"}
        scope_admin_token(use, environ)
        assert environ == expected
    # A process that only checks the token may get only its digest, and sends nothing with it.
    for use, expected in (
        (AdminTokenUse(checks="TOKEN"), {"TOKEN_SHA256": admin_token_digest("secret")}),
        (AdminTokenUse(sends="TOKEN"), {}),
    ):
        environ = {"PRL_ADMIN_TOKEN_SHA256": admin_token_digest("secret")}
        scope_admin_token(use, environ)
        assert environ == expected
    # A raw token the process inherits under the name it checks does not survive either.
    environ = {"PRL_ADMIN_TOKEN": "secret", "TOKEN": "secret"}
    scope_admin_token(AdminTokenUse(checks="TOKEN"), environ)
    assert environ == {"TOKEN_SHA256": admin_token_digest("secret")}


def test_a_process_pins_the_attempt_its_config_is_in(tmp_path):
    (tmp_path / "configs" / "attempt_3" / "resolved" / "envs").mkdir(parents=True)
    (tmp_path / "configs" / "latest").symlink_to("attempt_3")
    environ = {}
    pin_attempt(["x", "@", str(tmp_path / "configs/latest/resolved/envs/a.json")], environ)
    assert environ == {
        "PRL_ATTEMPT_CONFIG_DIR": str(tmp_path / "configs/attempt_3/resolved"),
        "PRL_ATTEMPT_LOG_DIR": str(tmp_path / "logs/attempt_3"),
    }
    environ = {}
    pin_attempt(["x", "@", str(tmp_path / "rl.toml")], environ)
    assert environ == {}


def test_a_process_under_the_agent_and_its_children_write_its_log(tmp_path, capfd):
    with local_agent(launch(tmp_path, {"trainer": python(WRITE_OWN_LOG)})) as agent:
        assert agent.wait() == 0
    assert (tmp_path / "logs" / "attempt_1" / "trainer.log").read_text() == "parent\nchild\nerror\n"
    assert "parent" not in capfd.readouterr().out


def test_a_stopped_process_logs_until_it_exits(tmp_path):
    code = START_COMPONENT + (
        " import time; signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.5), print('stopped'), sys.exit(0)));"
        " print('ready'); time.sleep(60)"
    )
    with local_agent(launch(tmp_path, {"trainer": python(code)})) as agent:
        log = tmp_path / "logs" / "attempt_1" / "trainer.log"
        deadline = time.monotonic() + 30
        while not (log.exists() and log.read_text()) and time.monotonic() < deadline:
            time.sleep(0.1)
        os.killpg(agent.running[("trainer", 0)].pid, signal.SIGTERM)
        assert agent.wait() == 0
    deadline = time.monotonic() + 5
    while log.read_text() != "ready\nstopped\n" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert log.read_text() == "ready\nstopped\n"


@pytest.mark.parametrize(
    ("key", "num_nodes", "logs"),
    [
        ("engine", 0, ["engine.log"]),
        ("engine", 1, ["engine.log"]),
        ("engine", 2, ["engine/node_0.log", "engine/node_1.log"]),
        ("envs/train/x", 1, ["envs/train/x.log"]),
    ],
    ids=["no-hosts", "1-node", "2-node", "env-pool"],
)
def test_a_process_copies_its_output_to_its_log_and_its_stdout(tmp_path, key, num_nodes, logs):
    (tmp_path / "configs" / "attempt_1" / "resolved" / "envs").mkdir(parents=True)
    (tmp_path / "configs" / "latest").symlink_to("attempt_1")
    env = {**os.environ, "PRL_COMPONENT": key}
    if num_nodes:
        env["PRL_HOSTS"] = json.dumps({key: [f"n{rank}" for rank in range(num_nodes)]})
    for rank in range(max(num_nodes, 1)):
        env["PRL_NODE_RANK"] = str(rank)
        command = [sys.executable, "-c", WRITE_OWN_LOG, "@", str(tmp_path / f"configs/latest/resolved/{key}.json")]
        out = subprocess.run(command, env=env, capture_output=True)
        assert (out.returncode, out.stdout, out.stderr) == (0, b"parent\nchild\nerror\n", b"")
    log_dir = tmp_path / "logs" / "attempt_1"
    for log in logs:
        assert (log_dir / log).read_text() == "parent\nchild\nerror\n"
    if num_nodes > 1:
        assert (log_dir / f"{key}.log").readlink() == Path(f"{key}/node_0.log")


def test_a_process_outside_a_run_writes_no_log(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("PRL_")}
    out = subprocess.run(
        [sys.executable, "-c", WRITE_OWN_LOG, "@", str(launch(tmp_path, {}) / "engine.json")],
        env=env,
        capture_output=True,
    )
    assert out.stdout == b"parent\nchild\n"
    assert not (tmp_path / "logs").exists()


def test_torchrun_meets_on_localhost_alone_and_on_the_first_trainer_node_otherwise(tmp_path, monkeypatch):
    args = ["@", "trainer.json"]
    monkeypatch.setenv("PRL_ATTEMPT_CONFIG_DIR", str(tmp_path / "configs"))
    monkeypatch.setenv("PRL_ATTEMPT_LOG_DIR", str(tmp_path / "logs"))
    single = torchrun_command("m", args, [0, 8], Wiring(), 2, 900)
    assert "--nnodes=1" in single and "--nproc-per-node=2" in single
    assert next(arg for arg in single if arg.startswith("--rdzv-endpoint=")).startswith("--rdzv-endpoint=localhost:")
    assert single[-3:] == ["m", *args]

    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    wiring = Wiring({"trainer": ["n2", "n3"]}, "trainer", 1)
    multi = torchrun_command("m", args, [0, 8], wiring, 8, 900)
    assert {"--nnodes=2", "--node-rank=1", "--rdzv-endpoint=n2:29500", "--rdzv-id=run-1"} <= set(multi)
    assert "--local-ranks-filter=0,8" in multi
    # torchrun kills the ranks before the launcher's grace for torchrun ends.
    assert "--shutdown-timeout=885" in single and "--shutdown-timeout=885" in multi
    assert f"--log-dir={tmp_path / 'logs' / 'trainer' / 'torchrun'}" in single


def test_torchrun_without_an_attempt_writes_no_log_dir_of_its_own(monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PRL_ATTEMPT_LOG_DIR", raising=False)
    command = torchrun_command("m", ["@", "trainer.json"], [0], Wiring(), 1, 900)
    assert not any(arg.startswith("--log-dir") for arg in command)


def test_an_agent_restores_the_sigterm_handler_of_its_launcher(tmp_path):
    import signal

    before = signal.getsignal(signal.SIGTERM)
    with local_agent(launch(tmp_path, {"trainer": python("pass")}), {"PATH": os.environ["PATH"]}) as agent:
        assert signal.getsignal(signal.SIGTERM) is not before
        assert agent.wait() == 0
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_launch_reader_ignores_fields_it_does_not_know(tmp_path):
    config_dir = launch(tmp_path, {"trainer": python("pass", future_field=1)})
    data = json.loads((config_dir / LAUNCH_FILE).read_text())
    (config_dir / LAUNCH_FILE).write_text(json.dumps({**data, "future": {}}))
    assert list(Launch.read(config_dir / LAUNCH_FILE).components) == ["trainer"]
