"""``prepare-attempt <entrypoint> @ <bundle>/<entrypoint>.json``: the init step of a run.

A launcher runs it once per start or restart of a run, before any component, with the files of ``dump_launch`` in
``<bundle>``. It allocates the attempt (``configs/attempt_<n>`` and ``logs/attempt_<n>``, with ``latest`` pointing at
them), copies the bundle to ``configs/attempt_<n>/resolved``, then prepares the run dir for the attempt: it drops
state past the resume step and downloads the model and data. Every component then runs
``<command> @ <run dir>/configs/attempt_<n>/resolved/<key>.json``. With ``PRL_ATTEMPT_FILE`` set, it writes that
config dir to the file.
"""

import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prime_rl.configs.base import EntrypointConfig, dump_launch
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import get_launcher_dir, prepare_attempt_dirs, write_launch_artifacts
from prime_rl.utils.process import set_proc_title

ATTEMPT_FILE_VAR = "PRL_ATTEMPT_FILE"


def entrypoint_attempt(name: str) -> tuple[type[EntrypointConfig], Callable[[Any], Path], Callable[[Any], None]]:
    """The config class of the entrypoint ``name``, its run dir, and what an attempt of it prepares."""
    if name == "rl":
        from prime_rl.configs.entrypoints.rl import RLConfig
        from prime_rl.entrypoints.rl import prepare_attempt

        return RLConfig, lambda config: config.run_dir, prepare_attempt
    if name in ("sft", "pretrain"):
        from prime_rl.configs.entrypoints.pretrain import PretrainConfig
        from prime_rl.configs.entrypoints.sft import SFTConfig
        from prime_rl.entrypoints.launcher import prepare_attempt

        return {"sft": SFTConfig, "pretrain": PretrainConfig}[name], lambda config: config.run_dir, prepare_attempt
    if name == "inference":
        from prime_rl.configs.entrypoints.inference import InferenceConfig

        return InferenceConfig, lambda config: config.output_dir, lambda config: None
    raise ValueError(f"No entrypoint {name}")


def write_bundle(config: EntrypointConfig, run_dir: Path) -> Path:
    """Write the launch files of ``config`` (``dump_launch``) to ``<run_dir>/launcher/bundle/resolved``, with the
    launch command and TOML next to them, and return that dir."""
    bundle = get_launcher_dir(run_dir) / "bundle" / "resolved"
    shutil.rmtree(bundle.parent, ignore_errors=True)
    for name, content in dump_launch(config).items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    write_launch_artifacts(bundle, config.entrypoint)
    return bundle


def start_attempt(config: EntrypointConfig, bundle: Path, prepare_run_dir: bool = True) -> tuple[Path, Path]:
    """Allocate the next attempt of ``config``'s run with the launch files in ``bundle``, and, with
    ``prepare_run_dir``, prepare the run dir for it. Return the attempt's config and log dirs."""
    _, run_dir, prepare = entrypoint_attempt(config.entrypoint)
    config_dir, log_dir = prepare_attempt_dirs(run_dir(config))
    if bundle.resolve() != config_dir.resolve():
        shutil.copytree(bundle, config_dir, dirs_exist_ok=True)
        # A bundle written as ``<dir>/resolved`` keeps the launch command and TOML in ``<dir>``.
        if bundle.name == "resolved":
            for path in bundle.parent.iterdir():
                if path.is_file():
                    shutil.copy2(path, config_dir.parent / path.name)
    if prepare_run_dir:
        prepare(config)
        # Preparing may pin the config to what it downloaded (a dataset snapshot), which the components must read.
        for name, content in dump_launch(config).items():
            (config_dir / name).write_text(content)
    get_logger().info(f"Prepared attempt {config_dir.parent.name} of {run_dir(config)}")
    return config_dir, log_dir


def main() -> None:
    set_proc_title("PrepareAttempt")
    name, args = sys.argv[1], sys.argv[2:]
    config_class, _, _ = entrypoint_attempt(name)
    config = cli(config_class, args=args)
    setup_logger(config.log.level or "info")
    config_dir, _ = start_attempt(config, Path(args[args.index("@") + 1]).parent)
    # A batch script reads the attempt from this file, not from ``configs/latest``, which another job of the run
    # may advance.
    if attempt_file := os.environ.get(ATTEMPT_FILE_VAR):
        Path(attempt_file).parent.mkdir(parents=True, exist_ok=True)
        Path(attempt_file).write_text(str(config_dir.resolve()))


if __name__ == "__main__":
    main()
