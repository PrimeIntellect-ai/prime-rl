import json
from pathlib import Path

from prime_rl.configs.resume_cleanup import ResumeCleanupConfig
from prime_rl.scripts.resume_cleanup import run_resume_cleanup
from prime_rl.utils.config import cli
from prime_rl.utils.pathing import get_batch_dir, get_broadcast_dir, get_ckpt_dir


def _touch_ckpt(root: Path, step: int, *, complete: bool) -> Path:
    step_dir = get_ckpt_dir(root) / f"step_{step}"
    (step_dir / "trainer").mkdir(parents=True, exist_ok=True)
    if complete:
        (step_dir / "trainer" / ".metadata").write_text("ok")
    return step_dir


def test_resume_cleanup_fresh_run_wipes_stale_steps_and_incomplete_ckpts(tmp_path: Path):
    output = tmp_path / "run"
    incomplete = _touch_ckpt(output, 10, complete=False)
    (get_batch_dir(output) / "step_5").mkdir(parents=True)
    (get_broadcast_dir(output) / "step_5").mkdir(parents=True)
    eval_resume = tmp_path / "data" / "eval-resume.json"

    step = run_resume_cleanup(ResumeCleanupConfig(output_dir=output, eval_resume_file=eval_resume))

    assert step is None
    assert not incomplete.exists()
    assert not (get_batch_dir(output) / "step_5").exists()
    assert not (get_broadcast_dir(output) / "step_5").exists()
    assert json.loads(eval_resume.read_text()) == {"resume_step": None}


def test_resume_cleanup_resolves_latest_complete_checkpoint_via_cli(tmp_path: Path):
    output = tmp_path / "outputs"
    run_dir = output / "exp1"
    ckpt_root = tmp_path / "ckpts"
    _touch_ckpt(ckpt_root, 10, complete=True)
    incomplete = _touch_ckpt(ckpt_root, 20, complete=False)
    for step in (5, 10, 15):
        (get_batch_dir(run_dir) / f"step_{step}").mkdir(parents=True)
        (get_broadcast_dir(run_dir) / f"step_{step}").mkdir(parents=True)

    trainer_json = tmp_path / "trainer.json"
    trainer_json.write_text(
        json.dumps(
            {
                "output_dir": output.as_posix(),
                "run": {"dir": "exp1"},
                "ckpt": {"output_dir": ckpt_root.as_posix()},
                "resume": {},
                "model": {"name": "Qwen/Qwen3-0.6B"},
            }
        )
    )
    eval_resume = tmp_path / "eval-resume.json"

    config = cli(
        ResumeCleanupConfig,
        args=["@", trainer_json.as_posix(), "--eval-resume-file", eval_resume.as_posix()],
    )
    step = run_resume_cleanup(config)

    assert step == 10
    assert not incomplete.exists()
    assert (get_batch_dir(run_dir) / "step_10").exists()
    assert not (get_batch_dir(run_dir) / "step_15").exists()
    assert (get_broadcast_dir(run_dir) / "step_5").exists()
    assert not (get_broadcast_dir(run_dir) / "step_10").exists()
    assert json.loads(eval_resume.read_text()) == {"resume_step": 10}


def test_resume_cleanup_honors_explicit_step_and_external_dir(tmp_path: Path):
    output = tmp_path / "run"
    assert run_resume_cleanup(ResumeCleanupConfig(output_dir=output, resume={"step": 42})) == 42

    external = tmp_path / "other" / "checkpoints" / "step_75"
    external.mkdir(parents=True)
    assert run_resume_cleanup(ResumeCleanupConfig(output_dir=output, resume={"dir": external})) == 75
