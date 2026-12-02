import json
import shutil
from collections.abc import Callable
from pathlib import Path

from prime_rl.configs.resume_cleanup import ResumeCleanupConfig
from prime_rl.configs.shared import ResumeConfig
from prime_rl.utils.config import cli
from prime_rl.utils.pathing import clean_future_steps, get_ckpt_dir, resolve_latest_ckpt_step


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


def clean_resume_state(
    run_dir: Path,
    checkpoint_root: Path,
    resume: ResumeConfig | None,
    *,
    orchestrator_ckpt_dir: Path | None = None,
    prune_incomplete: bool = False,
    on_resolved: Callable[[int | None], None] | None = None,
    eval_resume_file: Path | None = None,
) -> int | None:
    """Resolve the resume step and drop stale step artifacts past it."""
    checkpoints = get_ckpt_dir(checkpoint_root)
    if prune_incomplete and checkpoints.exists():
        for step_dir in checkpoints.glob("step_*"):
            if not (step_dir / "trainer" / ".metadata").exists():
                print(f"Removing incomplete checkpoint {step_dir}", flush=True)
                shutil.rmtree(step_dir)

    step = resolve_resume_step(resume, checkpoints, orchestrator_ckpt_dir=orchestrator_ckpt_dir)
    if on_resolved is not None:
        on_resolved(step)
    clean_future_steps(run_dir, step if step is not None else -1)
    if eval_resume_file is not None:
        eval_resume_file.parent.mkdir(parents=True, exist_ok=True)
        eval_resume_file.write_text(json.dumps({"resume_step": step}))
    return step


def run_resume_cleanup(config: ResumeCleanupConfig) -> int | None:
    config.run_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_root.mkdir(parents=True, exist_ok=True)
    return clean_resume_state(
        config.run_dir,
        config.checkpoint_root,
        config.resume,
        prune_incomplete=True,
        eval_resume_file=config.eval_resume_file,
    )


def main() -> None:
    run_resume_cleanup(cli(ResumeCleanupConfig))


if __name__ == "__main__":
    main()
