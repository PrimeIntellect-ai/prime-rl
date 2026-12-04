"""A run fails as soon as a service (engine, router, env worker pool, ModelExpress) exits, also with code 0; only the
terminal processes (trainer, orchestrator, online eval) may finish it."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.utils.config import cli
from prime_rl.utils.process import ProcessGroup

REPO = Path(__file__).parents[2]


def _bash() -> str | None:
    """A bash with ``wait -n -p`` (5.1+), as on SLURM nodes; macOS ships bash 3.2."""
    for bash in (shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash"):
        if bash and Path(bash).exists():
            version = subprocess.run(
                [bash, "-c", "echo ${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"], capture_output=True, text=True
            )
            major, minor = map(int, version.stdout.split("."))
            if (major, minor) >= (5, 1):
                return bash
    return None


BASH = _bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash 5.1+ for wait -n -p")


def _start(processes: ProcessGroup, tmp_path: Path, name: str, code: str, terminal: bool = False) -> None:
    processes.start(name, [sys.executable, "-c", code], {}, tmp_path / f"{name}.log", terminal=terminal)


@pytest.mark.parametrize(
    ("service", "trainer", "fails"),
    [
        ("import time; time.sleep(60)", "pass", False),
        ("pass", "import time; time.sleep(60)", True),
        ("import sys; sys.exit(3)", "import time; time.sleep(60)", True),
        ("import time; time.sleep(60)", "import sys; sys.exit(3)", True),
    ],
    ids=["terminal-done", "service-exits-0", "service-fails", "terminal-fails"],
)
def test_process_group_fails_when_a_service_exits(tmp_path, service: str, trainer: str, fails: bool):
    start = time.monotonic()
    with ProcessGroup() as processes:
        _start(processes, tmp_path, "router", service)
        _start(processes, tmp_path, "trainer", trainer, terminal=True)
        if fails:
            with pytest.raises(SystemExit) as exc:
                processes.wait()
            assert exc.value.code == 1
        else:
            processes.wait()
    assert time.monotonic() - start < 20


def _run_loop(script: str, start: str, end: str, jobs: str, tmp_path: Path) -> int:
    """Run the teardown loop of a rendered sbatch script, from ``start`` up to ``end``, after ``jobs`` started the
    background jobs it waits on. Return the exit code the loop decides on."""
    loop = script[script.index(start) : script.index(end)]
    result = tmp_path / "exit_code"
    program = f"{jobs}\n{loop}\necho $EXIT_CODE > {result}\nkill $(jobs -p) 2>/dev/null\n"
    subprocess.run([BASH, "-c", program], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    return int(result.read_text())


MULTI_NODE_JOBS = {
    # A service exits 0 while the terminal processes and the completion watcher still run.
    "service-exits-0": "( sleep 0.2 ) & ( sleep 20 ) & TERMINAL_PIDS[$!]=1; ( sleep 20 ) & COMPLETION_PID=$!",
    # A terminal process exits 0 first; the run ends with the completion watcher.
    "terminal-done": "( sleep 20 ) & ( sleep 0.2 ) & TERMINAL_PIDS[$!]=1; ( sleep 1 ) & COMPLETION_PID=$!",
}


def _multi_node_rl_script(tmp_path: Path) -> str:
    from prime_rl.entrypoints.rl import write_slurm_script

    overlay = tmp_path / "overlay.toml"
    overlay.write_text(
        '[deployment]\ntype = "multi_node"\nnum_train_nodes = 1\n\n'
        '[inference.deployment]\ntype = "multi_node"\nnum_nodes = 1\n\n[slurm]\n'
    )
    config = cli(
        RLConfig,
        args=[
            "@",
            (REPO / "dev/examples/reverse-text/rl.toml").as_posix(),
            "@",
            overlay.as_posix(),
            "--output-dir",
            tmp_path.as_posix(),
        ],
    )
    script_path = tmp_path / "rl.sbatch"
    write_slurm_script(config, tmp_path / "configs", tmp_path / "logs", script_path)
    return script_path.read_text()


def _multi_node_sft_script(tmp_path: Path) -> str:
    from prime_rl.entrypoints.launcher import write_slurm_script

    config = SFTConfig.model_validate(
        {
            "eval": {"source": [{"name": "reverse-text", "env": {"taskset": {"id": "reverse-text"}}}]},
            "inference": {},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 1},
            "max_steps": 10,
            "slurm": {},
            "output_dir": tmp_path,
        }
    )
    script_path = tmp_path / "sft.sbatch"
    config_path = tmp_path / "sft.json"
    write_slurm_script(config, config_path, config_path, tmp_path / "logs", script_path, "run-id", False, "sft")
    return script_path.read_text()


@needs_bash
@pytest.mark.parametrize("render", [_multi_node_rl_script, _multi_node_sft_script], ids=["rl", "sft"])
@pytest.mark.parametrize(("jobs", "exit_code"), [("service-exits-0", 1), ("terminal-done", 0)])
def test_multi_node_scripts_fail_when_a_service_exits(tmp_path, render, jobs: str, exit_code: int):
    script = render(tmp_path)
    assert script.count("TERMINAL_PIDS[$!]=1") == 2
    assert (
        _run_loop(script, "while true; do\n    wait -n", "\nREMAINING_PIDS=", MULTI_NODE_JOBS[jobs], tmp_path)
        == exit_code
    )


@needs_bash
@pytest.mark.parametrize("deployment", [{"type": "multi_node", "num_nodes": 2}, {"type": "disaggregated"}])
def test_inference_script_fails_when_a_service_exits_cleanly(tmp_path, deployment: dict):
    from prime_rl.entrypoints.inference import write_slurm_script

    config = InferenceConfig(deployment=deployment, slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "inference.json", tmp_path / "logs", script_path)
    script = script_path.read_text()
    assert _run_loop(script, "\nwait -n\n", "\nfor pid in $(jobs -p)", "( sleep 0.2 ) & ( sleep 20 ) &", tmp_path) == 1
