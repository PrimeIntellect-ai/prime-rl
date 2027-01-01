import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, Generator

import pytest

from prime_rl.utils.logger import reset_logger, setup_logger
from prime_rl.utils.process import cleanup_process


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        metavar="I/N",
        help="Run only shard I of N (1-based) of the selected tests, e.g. to split CI across runners.",
    )

    parser.addoption(
        "--xray",
        action="store_true",
        default=False,
        help="Enable post-reload weight audit and layer-by-layer activation diff in test_vllm_parity.py.",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    shard = config.getoption("--shard")
    if shard is None:
        return
    index, count = (int(part) for part in shard.split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard {shard}: I must be between 1 and N")
    # Deal tests out round-robin: the slow ones are parametrized, so their cases spread
    # across shards instead of piling into the shard that holds their file.
    kept = items[index - 1 :: count]
    kept_ids = {id(item) for item in kept}
    config.hook.pytest_deselected(items=[item for item in items if id(item) not in kept_ids])
    items[:] = kept


@pytest.fixture(autouse=True)
def setup_logging():
    """Auto-fixture to setup logger between tests"""
    setup_logger("debug")
    yield
    reset_logger()


@pytest.fixture(autouse=True)
def setup_env():
    """Auto-fixture to reset environment variables between tests"""
    original_env = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(autouse=True)
def setup_world():
    """Auto-fixture to reset the world if a test loaded it; importing it here would need torch."""
    yield
    world = sys.modules.get("prime_rl.trainer.world")
    if world is not None:
        world.reset_world()


@pytest.fixture(autouse=True, scope="module")
def cleanup_zombies():
    """Auto-fixture to cleanup zombies between module tests. Only runs in CI (USERNAME_CI is set)
    to avoid killing training runs on local machines."""
    if os.environ.get("USERNAME_CI"):
        subprocess.run(["pkill", "-f", "torchrun"])
        subprocess.run(["pkill", "-f", "VLLM"])
    yield


@pytest.fixture(scope="session")
def user() -> str:
    """Fixture for current user from environment for test session."""
    return os.environ.get("USERNAME_CI", os.environ.get("USER", "none"))


@pytest.fixture(scope="session")
def branch_name() -> str:
    """Fixture for current branch name for test session."""
    branch_name_ = os.environ.get("GITHUB_REF_NAME", None)

    if branch_name_ is None:
        branch_name = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"]).decode("utf-8").strip()
    else:
        branch_name = branch_name_.replace("/merge", "")
        branch_name = f"pr-{branch_name}"
    return branch_name


@pytest.fixture(scope="session")
def output_dir(tmp_path_factory: pytest.TempPathFactory) -> Generator[Path, None, None]:
    """Fixture for the tests' output directory. Never deleted — CI uploads run logs
    from it on failure; runs start with ``--clean`` for a fresh workspace."""
    output_dir = Path(os.environ.get("PYTEST_OUTPUT_DIR", tmp_path_factory.mktemp("outputs")))
    output_dir.mkdir(parents=True, exist_ok=True)
    yield output_dir


@pytest.fixture(scope="session")
def get_wandb_project(user: str) -> Callable[[str], str]:
    """Factory fixture to get W&B project name. Used to setup shared W&B projects for integration & nightly tests."""

    def _get_wandb_project(wandb_project: str) -> str:
        if user != "CI_RUNNER":
            wandb_project += "-local"
        return wandb_project

    return _get_wandb_project


Environment = dict[str, str]
Command = list[str]


class ProcessResult:
    """Result object containing process information and captured output."""

    def __init__(self, process: subprocess.Popen):
        self.returncode = process.returncode
        self.pid = process.pid

    def __repr__(self):
        return f"ProcessResult(returncode={self.returncode}, pid={self.pid})"


@pytest.fixture(scope="module")
def run_process() -> Callable[[Command, Environment, int], ProcessResult]:
    """Factory fixture for running a single process."""

    def _run_process(command: Command, env: Environment = {}, timeout: int | None = None) -> ProcessResult:
        """Run a subprocess with given command and environment with a timeout"""
        process = subprocess.Popen(command, env={**os.environ, **env})
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            cleanup_process(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                cleanup_process(process.pid, signal.SIGKILL)
                process.wait()

        return ProcessResult(process)

    return _run_process
