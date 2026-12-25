import asyncio
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from prime_rl.configs.base import BaseConfig, dump_resolved_config
from prime_rl.configs.blocks.ckpt import is_remote_url
from prime_rl.utils.logger import get_logger


def get_log_dir(output_dir: Path) -> Path:
    return output_dir / "logs"


def _attempt_numbers(parent: Path) -> set[int]:
    return {
        int(path.name.removeprefix("attempt_"))
        for path in parent.glob("attempt_*")
        if path.name.removeprefix("attempt_").isdigit()
    }


def _point_latest(parent: Path, attempt_dir: Path) -> None:
    """Atomically point ``parent/latest`` at a relative attempt directory."""
    tmp_link = parent / f".{attempt_dir.name}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(attempt_dir.name, tmp_link)
    os.replace(tmp_link, parent / "latest")


def create_attempt_dirs(run_dir: Path) -> tuple[Path, Path]:
    """Create matching config and log directories for one launch attempt.

    Returns the concrete resolved-config and log directories. The ``latest``
    symlink under each artifact root points to the new attempt.
    """
    configs_dir = run_dir / "configs"
    logs_dir = get_log_dir(run_dir)
    configs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    attempts = _attempt_numbers(configs_dir) | _attempt_numbers(logs_dir)
    attempt_name = f"attempt_{1 + max(attempts, default=0)}"
    config_attempt_dir = configs_dir / attempt_name
    log_dir = logs_dir / attempt_name
    config_dir = config_attempt_dir / "resolved"
    config_dir.mkdir(parents=True)
    log_dir.mkdir()
    _point_latest(configs_dir, config_attempt_dir)
    _point_latest(logs_dir, log_dir)
    return config_dir, log_dir


def prepare_attempt_dirs(run_dir: Path) -> tuple[Path, Path]:
    """Reuse a launcher-pinned attempt or allocate a new one."""
    return pinned_attempt_dirs() or create_attempt_dirs(run_dir)


def pinned_attempt_dirs() -> tuple[Path, Path] | None:
    """The config and log dir of the attempt this process is pinned to, if it is pinned."""
    config_dir = os.environ.get("PRL_ATTEMPT_CONFIG_DIR")
    log_dir = os.environ.get("PRL_ATTEMPT_LOG_DIR")
    if config_dir is None and log_dir is None:
        return None
    if config_dir is None or log_dir is None:
        raise RuntimeError("PRL_ATTEMPT_CONFIG_DIR and PRL_ATTEMPT_LOG_DIR must be set together")
    resolved_config_dir = Path(config_dir)
    attempt_log_dir = Path(log_dir)
    resolved_config_dir.mkdir(parents=True, exist_ok=True)
    attempt_log_dir.mkdir(parents=True, exist_ok=True)
    return resolved_config_dir, attempt_log_dir


def attempt_run_dir() -> Path | None:
    """The run dir of the attempt this process is pinned to (see ``prepare_attempt_dirs``), if it is pinned."""
    config_dir = os.environ.get("PRL_ATTEMPT_CONFIG_DIR")
    return Path(config_dir).parents[2] if config_dir else None


def config_attempt(path: Path) -> tuple[Path, Path] | None:
    """The config and log dir of the attempt that holds the config at ``path``, when it is in a run's
    ``configs/<attempt>/resolved``. A ``latest`` attempt resolves to the one it points at now."""
    for resolved in path.absolute().parents:
        if resolved.name == "resolved" and resolved.parent.parent.name == "configs":
            attempt = resolved.parent.resolve()
            return attempt / "resolved", get_log_dir(attempt.parent.parent) / attempt.name
    return None


def launcher_attempt_env(config_dir: Path, log_dir: Path) -> dict[str, str]:
    """Env that pins a launcher's child processes to its attempt (see ``prepare_attempt_dirs``)."""
    return {"PRL_ATTEMPT_CONFIG_DIR": str(config_dir), "PRL_ATTEMPT_LOG_DIR": str(log_dir)}


def shorten(name: str, max_len: int) -> str:
    """A name cut to fit a label column, the same way in every launcher block."""
    return name if len(name) <= max_len else name[: max_len - 3] + "..."


def component_log_path(log_dir: Path, key: str, node_rank: int, num_nodes: int) -> Path:
    """The log of node ``node_rank`` of the component ``key`` in an attempt's ``log_dir``: ``<key>.log``, or
    ``<key>/node_<rank>.log`` for a component on several nodes (``<key>.log`` then links to node 0)."""
    if num_nodes == 1:
        return log_dir / f"{key}.log"
    return log_dir / key / f"node_{node_rank}.log"


def format_log_message(
    log_dir: Path,
    trainer: bool = False,
    orchestrator: bool = False,
    eval: bool = False,
    online_eval: bool = False,
    inference: bool = False,
    job_log: bool = False,
    env_names: dict[str, list[str]] | None = None,
    num_train_nodes: int = 1,
    num_infer_nodes: int = 0,
) -> str:
    """Format a log message showing where to find all log files."""
    col = 18
    i1 = " " * 2
    i2 = " " * 3
    i3 = " " * 4
    max_name = col - 4

    log_lines: list[str] = []
    if job_log:
        log_lines.append(f"{i1}{'Job:':<{col}}tail -F {get_launcher_log_dir(log_dir.parent.parent)}/*job_*.log")
    if trainer:
        log_lines.append(f"{i1}{'Trainer:':<{col}}tail -F {log_dir}/trainer.log")
        if num_train_nodes > 1:
            log_lines.append(f"{i2}{'All nodes:':<{col - 1}}tail -F {log_dir}/trainer/node_*.log")
        log_lines.append(f"{i2}{'All ranks:':<{col - 1}}tail -F {log_dir}/trainer/torchrun/*/*/*/*.log")
    if orchestrator:
        log_lines.append(f"{i1}{'Orchestrator:':<{col}}tail -F {log_dir}/orchestrator.log")
    if eval:
        log_lines.append(f"{i1}{'Eval:':<{col}}tail -F {log_dir}/eval.log")
    if online_eval:
        log_lines.append(f"{i1}{'Online eval:':<{col}}tail -F {log_dir}/online-eval.log")
    if inference:
        log_lines.append(f"{i1}{'Engine:':<{col}}tail -F {log_dir}/engine*.log")
        if num_infer_nodes > 1:
            log_lines.append(f"{i2}{'All nodes:':<{col - 1}}tail -F {log_dir}/engine*/node_*.log")
    # Env worker pools, by split (``envs/<split>/<name>.log``); one split lists its envs
    # directly, several list them under the split.
    splits = {split: names for split, names in (env_names or {}).items() if names}
    if splits:
        env_log_dir = log_dir / "envs"
        log_lines.append(f"{i1}{'Envs:':<{col}}tail -F {env_log_dir}/*/*.log")
        for split, names in splits.items():
            indent, width = (i2, col - 1) if len(splits) == 1 else (i3, col - 2)
            if len(splits) > 1:
                log_lines.append(f"{i2}{f'{split.capitalize()}:':<{col - 1}}tail -F {env_log_dir}/{split}/*.log")
            for name in names:
                log_lines.append(
                    f"{indent}{f'{shorten(name, max_name)}:':<{width}}tail -F {env_log_dir}/{split}/{name}.log"
                )
    return "Logs:\n" + "\n".join(log_lines)


def home_dir() -> Path:
    """Best-effort home directory; fall back to the temp dir so import never fails."""
    try:
        return Path.home()
    except RuntimeError:
        return Path(tempfile.gettempdir())


CACHE_DIR = home_dir() / ".cache" / "prime-rl"
"""User-scoped cache root."""


def get_config_dir(output_dir: Path) -> Path:
    """Return the current attempt's resolved config directory.

    The environment override pins child processes to their launch attempt. The
    legacy path keeps tools compatible with runs created before config attempts.
    """
    if config_dir := os.environ.get("PRL_ATTEMPT_CONFIG_DIR"):
        return Path(config_dir)
    configs_dir = output_dir / "configs"
    latest = configs_dir / "latest" / "resolved"
    legacy = configs_dir / "resolved"
    return legacy if legacy.is_dir() and not latest.exists() else latest


def write_resolved_config(output_dir: Path, config: BaseModel, name: str) -> None:
    """Save a component's resolved config and dashboard launch artifacts.

    Independently launched components share the unnumbered config directory;
    allocating an attempt in each process would split one run across attempts.
    Launcher-managed components write into their pinned attempt directory.
    """
    config_dir = get_config_dir(output_dir)
    if not config_dir.exists():
        config_dir = output_dir / "configs" / "resolved"
    config_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=config_dir, delete=False) as f:
        json.dump(dump_resolved_config(config), f, indent=2)
    os.replace(f.name, config_dir / f"{name}.json")
    write_launch_artifacts(config_dir, name)


def write_launch_command(config_dir: Path, name: str) -> None:
    """Write the user-facing launch command once for a config attempt."""
    attempt_dir = config_dir.parent
    attempt_dir.mkdir(parents=True, exist_ok=True)
    command_path = attempt_dir / "command.txt"
    if not command_path.exists():
        command = shlex.join(["uv", "run", name, *sys.argv[1:]])
        command_path.write_text(f"{command}\n")


def write_launch_toml(config_dir: Path, name: str) -> None:
    """Copy the root `@` TOML file(s) to the config attempt."""
    argv = sys.argv[1:]
    paths = []
    for i, arg in enumerate(argv):
        # root config references only: `@ file`; a `--flag @ file` / `--flag @file`
        # is a nested reference and belongs under its flag, not in the launch copy
        if arg == "@" and i + 1 < len(argv) and (i == 0 or not argv[i - 1].startswith("--")):
            paths.append(Path(argv[i + 1]))
    tomls = [(p, p.read_text()) for p in paths if p.suffix == ".toml" and p.is_file()]
    if not tomls:
        return
    texts = [text for _, text in tomls] if len(tomls) == 1 else [f"# @ {p}\n{text}" for p, text in tomls]
    (config_dir.parent / f"{name}.toml").write_text("\n".join(texts))


def format_config_message(config_dir: Path, name: str, components: list[tuple[str, Path | str]]) -> str:
    """Where a launch's configs are: the command as typed, the launch TOML when one was
    given, and each component's resolved config. Mirrors ``format_log_message``."""
    col = 18
    attempt_dir = config_dir.parent
    lines = [f"  {'Command:':<{col}}{attempt_dir / 'command.txt'}"]
    launch_toml = attempt_dir / f"{name}.toml"
    if launch_toml.is_file():
        lines.append(f"  {'Launch TOML:':<{col}}{launch_toml}")
    # A label starting with a space is a sub-entry (an env worker pool under its split), cut
    # to the column like the Logs block cuts env names.
    for label, path in components:
        if label.startswith(" "):
            label = " " + shorten(label[1:], col - 4)
        lines.append(f"  {f'{label}:':<{col}}{path}")
    return "\n".join(lines)


def write_launch_artifacts(config_dir: Path, name: str) -> None:
    """Write the user command and launch TOML for a config attempt."""
    write_launch_command(config_dir, name)
    write_launch_toml(config_dir, name)


def write_config(path: Path, config: BaseModel) -> Path:
    """Write a resolved config as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dump_resolved_config(config), indent=2))
    return path


def component_config_path(config_dir: Path, key: str) -> Path:
    """Where ``write_component_configs`` writes the config of the component ``key``."""
    return config_dir / f"{key}.json"


def write_component_configs(config_dir: Path, components: dict[str, BaseModel]) -> None:
    """Write each component config to ``<key>.json``."""
    for key, component in components.items():
        write_config(component_config_path(config_dir, key), component)


def env_worker_pool_names(keys: Iterable[str], split: str) -> list[str]:
    """The env worker pools of ``split`` among the ``components()`` keys, which name them ``envs/<split>/<name>``."""
    prefix = f"envs/{split}/"
    return [key.removeprefix(prefix) for key in keys if key.startswith(prefix)]


def component_config_entries(config_dir: Path, keys: Iterable[str]) -> list[tuple[str, Path | str]]:
    """The ``format_config_message`` entries for the configs of the ``components()`` keys. The env worker pools
    are sub-entries under one ``envs`` entry."""
    keys = list(keys)
    entries: list[tuple[str, Path | str]] = [
        (key, component_config_path(config_dir, key)) for key in keys if not key.startswith("envs/")
    ]
    env_keys = [key for key in keys if key.startswith("envs/")]
    if env_keys:
        entries.append(("envs", f"{config_dir}/envs/*/*.json"))
        entries += [(f" {key.rsplit('/', 1)[-1]}", component_config_path(config_dir, key)) for key in env_keys]
    return entries


def env_worker_pool_command(config_dir: Path, split: str, name: str) -> list[str]:
    """The command that starts the env worker pool of ``envs/<split>/<name>.json`` in ``config_dir``."""
    from prime_rl.configs.components.env_worker_pool import env_worker_pool_key

    return ["env-worker-pool", "@", component_config_path(config_dir, env_worker_pool_key(split, name)).as_posix()]


def get_launcher_dir(output_dir: Path) -> Path:
    return output_dir / "launcher"


def get_launcher_log_dir(output_dir: Path) -> Path:
    return get_launcher_dir(output_dir) / "logs"


def get_ckpt_dir(output_dir: Path) -> Path:
    return output_dir / "checkpoints"


def get_batch_dir(output_dir: Path) -> Path:
    return output_dir / "batches"


def get_eval_plan_path(output_dir: Path) -> Path:
    """``{env: {step: expected episodes}}`` for every eval epoch the run has started."""
    return get_file_monitor_dir(output_dir) / "plan.json"


def get_platform_run_path(output_dir: Path) -> Path:
    """What the prime monitor knows about the run on the platform: ``{"kind": "train",
    "id", "url"}`` for a training run, ``{"kind": "eval", "run_id", "evaluations":
    {env: {"step", "id", "url"}}}`` for an eval run, one entry per uploaded epoch."""
    return output_dir / "monitors" / "prime" / "run.json"


def get_file_monitor_dir(output_dir: Path) -> Path:
    """Everything the file monitor dumps locally: the metrics, and the traces with
    the annotations about them."""
    return output_dir / "monitors" / "file"


def get_broadcast_dir(output_dir: Path) -> Path:
    return output_dir / "broadcasts"


def get_step_path(path: Path, step: int) -> Path:
    return path / f"step_{step}"


def get_all_ckpt_steps(ckpt_dir: Path) -> list[int]:
    """Gets all checkpoint steps from the checkpoint directory, sorted in ascending order."""
    step_dirs = list(ckpt_dir.glob("step_*"))
    return sorted([int(step_dir.name.split("_")[-1]) for step_dir in step_dirs])


def kept_ckpt_steps(steps: list[int], keep_last: int | None, keep_interval: int | None) -> set[int]:
    """The checkpoint steps of ``steps`` that the retention policy keeps: the newest
    ``keep_last`` and every multiple of ``keep_interval``. Without a policy, all."""
    if keep_last is None and keep_interval is None:
        return set(steps)
    kept = set(sorted(steps)[-keep_last:]) if keep_last is not None else set()
    if keep_interval is not None:
        kept.update(step for step in steps if step % keep_interval == 0)
    return kept


def is_file_name(name: str) -> bool:
    """Whether ``name`` names a file inside whatever directory it is joined to."""
    return bool(name) and name not in (".", "..") and name == os.path.basename(name) and "\0" not in name


_save_root: str | None = None


def set_save_root(root: Path | None) -> None:
    """Name the run directory of this process: the one directory its env worker reads
    and writes checkpoint files in (``confined``)."""
    global _save_root
    _save_root = None if root is None else os.path.realpath(root)


def save_root() -> Path | None:
    """The run directory named by :func:`set_save_root`, or ``None`` if unset."""
    return None if _save_root is None else Path(_save_root)


def confined(path: str | Path, *, root: str | Path | None = None) -> Path:
    """``path`` with its links resolved, when it lies in ``root`` (or the process's
    ``set_save_root`` directory when ``root`` is ``None``); a ``ValueError`` otherwise.
    The paths an env worker gets come over the network, so they name no file outside its run."""
    base = _save_root if root is None else os.path.realpath(root)
    if base is None:
        raise ValueError("this process has no run directory to keep checkpoint files in")
    resolved = os.path.realpath(path)
    if not resolved.startswith(base + os.sep):
        raise ValueError(f"{str(path)!r} is outside the run directory {base!r}")
    return Path(resolved)


def is_checkpoint_step_dir(path: str | Path) -> bool:
    """Whether ``path`` is a trainer checkpoint step directory, whose ``trainer/`` holds the weights: a local one, or
    an object store URL named like one (``s3://bucket/.../step_<N>``), which is not listed to check."""
    if is_remote_url(path):
        return re.fullmatch(r"step_\d+", str(path).rstrip("/").rpartition("/")[2]) is not None
    return (Path(path) / "trainer").is_dir()


def get_step_trainer_dir(step_dir: str | Path) -> str | Path:
    """The ``trainer/`` checkpoint of a step directory. An object store URL stays a string, since ``Path`` would
    collapse its ``://``."""
    if is_remote_url(step_dir):
        return f"{str(step_dir).rstrip('/')}/trainer"
    return Path(step_dir) / "trainer"


def has_step_dir_name(path: str | Path) -> bool:
    """Whether ``path`` is named like a checkpoint step directory (``.../step_<N>``), which it may no longer be."""
    return re.fullmatch(r"step_\d+", Path(path).name) is not None


def is_ckpt_step_complete(step_dir: Path) -> bool:
    """Whether a step's trainer checkpoint finished writing. DCP writes ``.metadata`` after every rank's shards, so a
    trainer checkpoint without it was interrupted mid-write. A step without a trainer checkpoint counts as complete."""
    trainer_dir = step_dir / "trainer"
    return not trainer_dir.exists() or (trainer_dir / ".metadata").exists()


def is_complete_rl_ckpt(ckpt_dir: Path, orchestrator_ckpt_dir: Path, step: int) -> bool:
    """Whether both halves of an RL run's checkpoint of ``step`` are written: the trainer's
    (its sharded state ends with ``.metadata``) and the orchestrator's."""
    trainer = get_step_path(ckpt_dir, step) / "trainer" / ".metadata"
    orchestrator = get_step_path(orchestrator_ckpt_dir, step) / "orchestrator" / "progress.pt"
    return trainer.exists() and orchestrator.exists()


def resolve_latest_ckpt_step(ckpt_dir: Path, orchestrator_ckpt_dir: Path | None = None) -> int | None:
    """Gets the latest complete checkpoint step from the checkpoint directory. Returns None if no checkpoints are found.

    For an RL run, pass ``orchestrator_ckpt_dir``, where the orchestrator writes its half (``ckpt_dir`` holds
    the trainer's). The two halves are written at different times, so a crash can leave a step with only one;
    such a step does not count."""
    steps = []
    for step in get_all_ckpt_steps(ckpt_dir):
        if not is_ckpt_step_complete(get_step_path(ckpt_dir, step)):
            get_logger().warning(f"Skipping checkpoint step {step} in {ckpt_dir}: its trainer checkpoint is incomplete")
        elif orchestrator_ckpt_dir is None or is_complete_rl_ckpt(ckpt_dir, orchestrator_ckpt_dir, step):
            steps.append(step)
    if len(steps) == 0:
        logger = get_logger()
        logger.warning(f"No checkpoints found in {ckpt_dir}. Starting from scratch.")
        return None
    latest_step = steps[-1]
    logger = get_logger()
    logger.info(f"Found latest checkpoint in {ckpt_dir}: {latest_step}")
    return latest_step


def resolve_latest_trainer_ckpt_step(ckpt_dir: Path) -> int | None:
    """The newest step whose trainer checkpoint is complete (DCP writes ``.metadata`` last). A
    newer step directory may hold only the orchestrator's checkpoint, or an interrupted save."""
    steps = [
        step for step in get_all_ckpt_steps(ckpt_dir) if (get_step_path(ckpt_dir, step) / "trainer/.metadata").exists()
    ]
    return max(steps, default=None)


def has_checkpoints(output_dir: Path) -> bool:
    """Check if the output directory contains any checkpoints."""
    ckpt_dir = get_ckpt_dir(output_dir)
    return ckpt_dir.exists() and any(ckpt_dir.iterdir())


# Launcher artifacts may exist before training starts. Everything else is treated as
# artifacts of a previous run.
LAUNCHER_ARTIFACTS = ("configs", "launcher")


def has_run_artifacts(run_dir: Path) -> bool:
    """Check if the run directory contains artifacts beyond what the launcher pre-writes."""
    if not run_dir.exists():
        return False
    launcher_entries = {entry for pattern in LAUNCHER_ARTIFACTS for entry in run_dir.glob(pattern)}
    for entry in run_dir.iterdir():
        if entry in launcher_entries:
            continue
        if entry.name == "logs" and entry.is_dir() and not any(path.is_file() for path in entry.rglob("*")):
            continue
        return True
    return False


def validate_run_dir(
    run_dir: Path, *, output_dir: Path, resuming: bool, clean: bool, ckpt_output_dir: Path | None = None
) -> None:
    """Validate the run directory before training starts.

    Raises if the run directory was already used by a previous run, unless explicitly
    resuming or opting into cleaning — a second run writing into the same run directory
    would overwrite or interleave with the first run's artifacts.

    When ckpt_output_dir is set, checkpoints live there instead of under
    run_dir, so the guard and clean logic check both locations.
    """
    if resuming:
        return
    if clean:
        if not run_dir.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError(f"clean requires the run directory ({run_dir}) to remain under output_dir ({output_dir})")
        logger = get_logger()
        # The launcher dir holds the files of the launch that is cleaning: its launch files, script and job logs.
        if run_dir.exists():
            logger.warning(f"Cleaning existing directory: {run_dir}")
            for entry in run_dir.iterdir():
                if entry.name != get_launcher_dir(run_dir).name:
                    shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
        if ckpt_output_dir is not None and ckpt_output_dir != run_dir and ckpt_output_dir.exists():
            logger.warning(f"Cleaning existing directory: {ckpt_output_dir}")
            shutil.rmtree(ckpt_output_dir)
        return
    blocked = None
    if has_run_artifacts(run_dir):
        blocked = f"Run directory '{run_dir}' already contains artifacts from a previous run."
    elif ckpt_output_dir is not None and ckpt_output_dir != run_dir and has_checkpoints(ckpt_output_dir):
        blocked = f"Checkpoint directory '{ckpt_output_dir}' already contains checkpoints from a previous run."
    if blocked:
        raise FileExistsError(
            f"{blocked} "
            f"To resume the latest step of the previous run, pass --resume (or --resume.step N). "
            f"To delete the existing directory and start fresh, set clean=true or --clean via CLI. "
            f"Otherwise use a unique run name (run.name or --run.name via CLI) or output_dir for this run."
        )


RUN_ID_FILE = "run_id"
"""The file in the launcher dir with the ``$PRL_RUN_ID`` of the submission that last prepared the run dir."""


RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""A run ID names a directory (``launcher/bundles/<run id>``), so it is one path component."""


def ensure_run_id() -> str:
    """The run's ID, ``$PRL_RUN_ID``: the one this process inherited (from the platform or the launcher that
    submitted the run), else a new one that every process this one spawns inherits."""
    run_id = os.environ.setdefault("PRL_RUN_ID", uuid.uuid4().hex)
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"PRL_RUN_ID={run_id!r} is not a run ID: use letters, digits, '.', '_' and '-'")
    return run_id


def _clean_requested(config: BaseConfig) -> bool:
    return bool(config.clean) and not os.environ.get("NEVER_CLEAN")


def check_run_dir(config: BaseConfig, ckpt_output_dir: Path | None = None) -> None:
    """Fail at submit if ``prepare_run`` would refuse the run dir of ``config``, so a queued job does not wait to
    fail. Changes nothing."""
    if _clean_requested(config):
        return
    validate_run_dir(
        config.run_dir,
        output_dir=config.output_dir,
        resuming=config.resume is not None,
        clean=False,
        ckpt_output_dir=ckpt_output_dir,
    )


def prepare_run(config: BaseConfig, ckpt_output_dir: Path | None = None) -> None:
    """Prepare the run dir of ``config`` (``run_dir``, ``output_dir``, ``clean``, ``resume``) for a submission of
    the run: validate it (with ``clean``, unless ``$NEVER_CLEAN`` is set, empty it first) and create it and
    ``ckpt_output_dir``.

    The init step calls it for every attempt, and it acts on the first attempt of each submission only: a restarted
    attempt finds its own ``$PRL_RUN_ID`` in the run dir's ``launcher/run_id``."""
    marker = get_launcher_dir(config.run_dir) / RUN_ID_FILE
    run_id = os.environ.get("PRL_RUN_ID")
    if run_id is not None and marker.is_file() and marker.read_text() == run_id:
        return
    validate_run_dir(
        config.run_dir,
        output_dir=config.output_dir,
        resuming=config.resume is not None,
        clean=_clean_requested(config),
        ckpt_output_dir=ckpt_output_dir,
    )
    config.run_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_output_dir is not None:
        ckpt_output_dir.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(run_id)


def clean_future_steps(output_dir: Path, resume_step: int) -> None:
    """Remove stale step artifacts past ``resume_step`` and broadcasts from it onward.

    Pass ``resume_step=-1`` to wipe every step directory (fresh runs).
    """
    cleanup_rules = [
        (get_batch_dir(output_dir), lambda step: step > resume_step),
        (get_broadcast_dir(output_dir), lambda step: step >= resume_step),
    ]

    for directory, should_delete in cleanup_rules:
        steps_to_delete = [step for step in get_all_ckpt_steps(directory) if should_delete(step)]
        if not steps_to_delete:
            continue
        get_logger().info(
            f"Deleting {len(steps_to_delete)} step directories in {directory} ({','.join(map(str, steps_to_delete))})"
        )
        for step in steps_to_delete:
            shutil.rmtree(get_step_path(directory, step))


def try_rmtree(path: Path) -> None:
    """Remove a directory tree, logging and skipping on failure."""
    try:
        shutil.rmtree(path)
    except OSError as error:
        get_logger().warning(f"Failed to remove {path}: {error}, skipping cleanup")


def marker_exists(marker: Path) -> bool:
    """``marker.exists()`` that sees a marker the other host just created on a
    shared NFS mount. NFS clients cache "not found" answers for the attribute
    timeout (30 s by default); opening a directory forces the client to
    revalidate it (close-to-open). The marker's directory may not exist yet,
    so the one above it is opened too."""
    for directory in (marker.parent.parent, marker.parent):
        try:
            os.close(os.open(directory, os.O_RDONLY | os.O_DIRECTORY))
        except FileNotFoundError:
            pass
    return marker.exists()


async def wait_for_path(path: Path, interval: int = 1, log_interval: int = 10) -> None:
    logger = get_logger()
    wait_time = 0
    logger.debug(f"Waiting for path `{path}`")
    while True:
        if path.exists():
            logger.debug(f"Found path `{path}`")
            break
        if wait_time % log_interval == 0 and wait_time > 0:  # Every log_interval seconds
            logger.debug(f"Waiting for path `{path}` for {wait_time} seconds")
        await asyncio.sleep(interval)
        wait_time += interval


def get_links_path(output_dir: Path) -> Path:
    """Each monitor's run-page links for the launcher's banner: ``{monitor: {"attempt",
    "expected", "links": {label: url}}}``."""
    return output_dir / "monitors" / "links.json"
