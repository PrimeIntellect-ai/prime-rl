"""``prepare-attempt <entrypoint> @ <bundle>/<entrypoint>.json``: the init step of a run.

A launcher runs it once per start or restart of a run, before any component, with the files of ``dump_launch`` in
``<bundle>``. On the first attempt of a submission it prepares the run dir (``prepare_run``: it refuses a used run dir
unless the run resumes or cleans it); a restarted attempt of a run launched without ``resume`` resumes from the
latest checkpoint. It then allocates the attempt (``configs/attempt_<n>`` and ``logs/attempt_<n>``,
with ``latest`` pointing at them), copies the bundle to ``configs/attempt_<n>/resolved``, and prepares the run dir for
the attempt: it drops state past the resume step and downloads the model and data. Every component then runs
``<command> @ <run dir>/configs/attempt_<n>/resolved/<key>.json``. With ``PRL_ATTEMPT_FILE`` set, it writes that
config dir to the file.
"""

import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prime_rl.configs.base import EntrypointConfig, dump_launch
from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    ensure_run_id,
    get_launcher_dir,
    prepare_attempt_dirs,
    prepare_run,
    write_launch_artifacts,
)
from prime_rl.utils.process import set_proc_title

ATTEMPT_FILE_VAR = "PRL_ATTEMPT_FILE"


@dataclass(frozen=True)
class EntrypointRun:
    """How the init step reads and prepares a run of one entrypoint."""

    config_class: type[EntrypointConfig]
    run_dir: Callable[[Any], Path]
    prepare_run: Callable[[Any], None]
    """Prepare the run dir once per submission (``prime_rl.utils.pathing.prepare_run``)."""
    prepare_attempt: Callable[[Any], None]
    """Prepare the run dir for each attempt."""


def _prepare_trained_run(config: Any) -> None:
    restarted = prepare_run(config, config.ckpt.output_dir if config.ckpt else None)
    if restarted and config.resume is None:
        # Go on from the last checkpoint of the attempts before (a requeued SLURM job), or from scratch without one.
        config.resume = ResumeConfig()


def entrypoint_run(name: str) -> EntrypointRun:
    """How the init step reads and prepares a run of the entrypoint ``name``."""
    if name == "rl":
        from prime_rl.configs.entrypoints.rl import RLConfig
        from prime_rl.entrypoints.rl import prepare_attempt

        return EntrypointRun(RLConfig, lambda config: config.run_dir, _prepare_trained_run, prepare_attempt)
    if name in ("sft", "pretrain"):
        from prime_rl.configs.entrypoints.pretrain import PretrainConfig
        from prime_rl.configs.entrypoints.sft import SFTConfig
        from prime_rl.entrypoints.launcher import prepare_attempt

        config_class = {"sft": SFTConfig, "pretrain": PretrainConfig}[name]
        return EntrypointRun(config_class, lambda config: config.run_dir, _prepare_trained_run, prepare_attempt)
    if name == "inference":
        from prime_rl.configs.entrypoints.inference import InferenceConfig

        return EntrypointRun(
            InferenceConfig, lambda config: config.output_dir, lambda config: None, lambda config: None
        )
    raise ValueError(f"No entrypoint {name}")


def write_bundle(config: EntrypointConfig, run_dir: Path) -> Path:
    """Write the launch files of ``config`` (``dump_launch``) to ``<run_dir>/launcher/bundles/<run id>/resolved``,
    with the launch command and TOML next to them, and return that dir. Each submission has a bundle of its own, so
    a later submission or dry run does not change the files of a queued job."""
    bundles = get_launcher_dir(run_dir) / "bundles"
    bundle = bundles / ensure_run_id() / "resolved"
    # Never delete outside the bundles dir, whatever the run ID.
    if bundle.parent.resolve().parent != bundles.resolve():
        raise ValueError(f"{bundle.parent} is not a bundle of {bundles}")
    shutil.rmtree(bundle.parent, ignore_errors=True)
    for name, content in dump_launch(config).items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    write_launch_artifacts(bundle, config.entrypoint)
    return bundle


def start_attempt(config: EntrypointConfig, bundle: Path, prepare_run_dir: bool = True) -> tuple[Path, Path]:
    """Allocate the next attempt of ``config``'s run with the launch files in ``bundle``, and, with
    ``prepare_run_dir``, prepare the run dir for the run and the attempt. Return the attempt's config and log dirs."""
    run = entrypoint_run(config.entrypoint)
    run_dir = run.run_dir(config)
    if prepare_run_dir:
        run.prepare_run(config)
    config_dir, log_dir = prepare_attempt_dirs(run_dir)
    if bundle.resolve() != config_dir.resolve():
        shutil.copytree(bundle, config_dir, dirs_exist_ok=True)
        # A bundle written as ``<dir>/resolved`` keeps the launch command and TOML in ``<dir>``.
        if bundle.name == "resolved":
            for path in bundle.parent.iterdir():
                if path.is_file():
                    shutil.copy2(path, config_dir.parent / path.name)
    if prepare_run_dir:
        run.prepare_attempt(config)
        # Preparing may pin the config to what it downloaded (a dataset snapshot), which the components must read.
        for name, content in dump_launch(config).items():
            (config_dir / name).write_text(content)
    get_logger().info(f"Prepared attempt {config_dir.parent.name} of {run_dir}")
    return config_dir, log_dir


def main() -> None:
    set_proc_title("PrepareAttempt")
    name, args = sys.argv[1], sys.argv[2:]
    config = cli(entrypoint_run(name).config_class, args=args)
    setup_logger(config.log.level or "info")
    config_dir, _ = start_attempt(config, Path(args[args.index("@") + 1]).parent)
    # A batch script reads the attempt from this file, not from ``configs/latest``, which another job of the run
    # may advance.
    if attempt_file := os.environ.get(ATTEMPT_FILE_VAR):
        Path(attempt_file).parent.mkdir(parents=True, exist_ok=True)
        Path(attempt_file).write_text(str(config_dir.resolve()))


if __name__ == "__main__":
    main()
