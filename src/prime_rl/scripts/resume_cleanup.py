import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.utils.pathing import (
    clean_future_steps,
    get_all_ckpt_steps,
    get_ckpt_dir,
    get_step_path,
    resolve_latest_ckpt_step,
)

ResumeTarget = int | Literal["latest"] | None


def resolve_resume_step(
    resume: ResumeConfig | None,
    ckpt_dir: Path,
    *,
    orchestrator_ckpt_dir: Path | None = None,
) -> int | None:
    if resume is None:
        return None
    if resume.dir is not None:
        return resume.dir_step
    if resume.step is not None:
        return resume.step
    return resolve_latest_ckpt_step(ckpt_dir, orchestrator_ckpt_dir)


def resolve_online_eval_resume_step(config: SFTOnlineEvalConfig) -> int | None:
    """The trainer step the process resumes at: ``resume_step``, else the step the trainer resumes from. The
    trainer blocks in its startup broadcast until this process receives it, so it cannot add a checkpoint first."""
    if config.resume_step is not None:
        return config.resume_step
    return resolve_resume_step(config.resume, get_ckpt_dir(config.ckpt_output_dir or config.output_dir))


def prune_incomplete_checkpoints(ckpt_dir: Path, *, remote_steps: set[int] | frozenset[int] = frozenset()) -> None:
    if not ckpt_dir.exists():
        return
    for step_dir in ckpt_dir.glob("step_*"):
        trainer_dir = step_dir / "trainer"
        if (trainer_dir / ".metadata").exists():
            continue
        step = _step_number(step_dir)
        if step is not None and step in remote_steps:
            if trainer_dir.exists():
                print(f"Removing partial trainer checkpoint {trainer_dir}", flush=True)
                shutil.rmtree(trainer_dir)
            continue
        print(f"Removing incomplete checkpoint {step_dir}", flush=True)
        shutil.rmtree(step_dir)


def clean_resume_state(
    run_dir: Path,
    step: int | None,
    *,
    eval_resume_file: Path | None = None,
) -> int | None:
    """Drop stale step artifacts past ``step`` (or all of them when ``step`` is None)."""
    clean_future_steps(run_dir, step if step is not None else -1)
    if eval_resume_file is not None:
        eval_resume_file.parent.mkdir(parents=True, exist_ok=True)
        eval_resume_file.write_text(json.dumps({"resume_step": step}))
    return step


def run_resume_cleanup(
    run_dir: Path,
    *,
    ckpt_dir: Path | None = None,
    resume_step: ResumeTarget = None,
    rl: bool = False,
    eval_resume_file: Path | None = None,
    remote_dir: str | None = None,
) -> int | None:
    checkpoints = ckpt_dir if ckpt_dir is not None else get_ckpt_dir(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_steps = _load_remote_steps(remote_dir)
    prune_incomplete_checkpoints(checkpoints, remote_steps=remote_steps)
    step = (
        _resolve_latest_step(checkpoints, rl=rl, remote_steps=remote_steps) if resume_step == "latest" else resume_step
    )
    return clean_resume_state(run_dir, step, eval_resume_file=eval_resume_file)


def _load_remote_steps(remote_dir: str | None) -> frozenset[int]:
    if remote_dir is None:
        return frozenset()
    from obstore.store import from_url

    from prime_rl.trainer.ckpt_sync import get_remote_steps

    _, committed = get_remote_steps(from_url(remote_dir))
    return frozenset(committed)


def _resolve_latest_step(checkpoints: Path, *, rl: bool, remote_steps: frozenset[int]) -> int | None:
    if not remote_steps:
        return resolve_latest_ckpt_step(checkpoints, orchestrator_ckpt_dir=checkpoints if rl else None)
    local_steps = {
        step
        for step in get_all_ckpt_steps(checkpoints)
        if (get_step_path(checkpoints, step) / "trainer" / ".metadata").exists()
    }
    steps = local_steps | remote_steps
    if rl:
        steps = {step for step in steps if (get_step_path(checkpoints, step) / "orchestrator" / "progress.pt").exists()}
    return max(steps, default=None)


def _step_number(step_dir: Path) -> int | None:
    suffix = step_dir.name.removeprefix("step_")
    return int(suffix) if suffix.isdigit() else None


def _parse_resume_step(value: str) -> int | Literal["latest"]:
    if value == "latest":
        return "latest"
    try:
        step = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"expected integer or 'latest', got {value!r}") from err
    if step < 1:
        raise argparse.ArgumentTypeError(f"resume step must be >= 1, got {step}")
    return step


def main(args: Sequence[str] | None = None) -> int | None:
    parser = argparse.ArgumentParser(description="Clean stale run steps and incomplete checkpoints before resume.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--resume-step", type=_parse_resume_step, default=None)
    parser.add_argument("--rl", action="store_true", help="Require complete orchestrator + trainer checkpoints.")
    parser.add_argument("--eval-resume-file", type=Path, default=None)
    parser.add_argument("--remote-dir", type=str, default=None, help="Remote checkpoint store URL (ckpt.remote.dir).")
    parsed = parser.parse_args(args)
    return run_resume_cleanup(
        parsed.run_dir,
        ckpt_dir=parsed.ckpt_dir,
        resume_step=parsed.resume_step,
        rl=parsed.rl,
        eval_resume_file=parsed.eval_resume_file,
        remote_dir=parsed.remote_dir,
    )


if __name__ == "__main__":
    main()
