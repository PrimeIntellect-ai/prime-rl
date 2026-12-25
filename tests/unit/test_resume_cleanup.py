import json
from pathlib import Path

from prime_rl.scripts.resume_cleanup import main, resolve_online_eval_resume_step, run_resume_cleanup
from prime_rl.utils.pathing import get_batch_dir, get_broadcast_dir, get_ckpt_dir


def _touch_ckpt(root: Path, step: int, *, complete: bool, orchestrator: bool = False) -> Path:
    step_dir = get_ckpt_dir(root) / f"step_{step}"
    (step_dir / "trainer").mkdir(parents=True, exist_ok=True)
    if complete:
        (step_dir / "trainer" / ".metadata").write_text("ok")
    if orchestrator:
        orch_dir = step_dir / "orchestrator"
        orch_dir.mkdir(parents=True, exist_ok=True)
        (orch_dir / "progress.pt").write_text("ok")
    return step_dir


def test_resume_cleanup_fresh_run_wipes_stale_steps_and_incomplete_ckpts(tmp_path: Path):
    output = tmp_path / "run"
    incomplete = _touch_ckpt(output, 10, complete=False)
    (get_batch_dir(output) / "step_5").mkdir(parents=True)
    (get_broadcast_dir(output) / "step_5").mkdir(parents=True)
    eval_resume = tmp_path / "data" / "eval-resume.json"

    step = run_resume_cleanup(output, eval_resume_file=eval_resume)

    assert step is None
    assert not incomplete.exists()
    assert not (get_batch_dir(output) / "step_5").exists()
    assert not (get_broadcast_dir(output) / "step_5").exists()
    assert json.loads(eval_resume.read_text()) == {"resume_step": None}


def test_resume_cleanup_resolves_latest_complete_checkpoint_via_cli(tmp_path: Path):
    run_dir = tmp_path / "outputs" / "exp1"
    ckpt_root = tmp_path / "ckpts"
    _touch_ckpt(ckpt_root, 10, complete=True)
    incomplete = _touch_ckpt(ckpt_root, 20, complete=False)
    for step in (5, 10, 15):
        (get_batch_dir(run_dir) / f"step_{step}").mkdir(parents=True)
        (get_broadcast_dir(run_dir) / f"step_{step}").mkdir(parents=True)
    eval_resume = tmp_path / "eval-resume.json"

    step = main(
        [
            "--run-dir",
            run_dir.as_posix(),
            "--ckpt-dir",
            get_ckpt_dir(ckpt_root).as_posix(),
            "--resume-step",
            "latest",
            "--eval-resume-file",
            eval_resume.as_posix(),
        ]
    )

    assert step == 10
    assert not incomplete.exists()
    assert (get_batch_dir(run_dir) / "step_10").exists()
    assert not (get_batch_dir(run_dir) / "step_15").exists()
    assert (get_broadcast_dir(run_dir) / "step_5").exists()
    assert not (get_broadcast_dir(run_dir) / "step_10").exists()
    assert json.loads(eval_resume.read_text()) == {"resume_step": 10}


def test_resume_cleanup_rl_flag_skips_step_missing_orchestrator_half(tmp_path: Path):
    run_dir = tmp_path / "run"
    _touch_ckpt(run_dir, 10, complete=True, orchestrator=True)
    _touch_ckpt(run_dir, 20, complete=True, orchestrator=False)

    step = main(["--run-dir", run_dir.as_posix(), "--resume-step", "latest", "--rl"])

    assert step == 10


def test_resume_cleanup_honors_explicit_step_via_cli(tmp_path: Path):
    run_dir = tmp_path / "run"
    assert main(["--run-dir", run_dir.as_posix(), "--resume-step", "42"]) == 42


def test_resume_cleanup_remote_preserves_orchestrator_and_resolves_step(tmp_path: Path):
    import obstore
    import pytest
    from obstore.store import LocalStore

    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    remote = LocalStore(remote_dir)
    obstore.put(remote, "step_10/trainer/.metadata", b"ok")

    # Hybrid RL: step 10 has orchestrator half + partial trainer dir (committed in remote); step 20 is uncommitted.
    rl_run = tmp_path / "rl_run"
    step_10 = _touch_ckpt(rl_run, 10, complete=False, orchestrator=True)
    step_20 = _touch_ckpt(rl_run, 20, complete=False, orchestrator=True)
    rl_eval_resume = tmp_path / "rl-eval-resume.json"

    rl_step = main(
        [
            "--run-dir",
            rl_run.as_posix(),
            "--resume-step",
            "latest",
            "--rl",
            "--remote-dir",
            f"file://{remote_dir}",
            "--eval-resume-file",
            rl_eval_resume.as_posix(),
        ]
    )

    assert rl_step == 10
    assert (step_10 / "orchestrator" / "progress.pt").exists()
    assert not (step_10 / "trainer").exists()
    assert not step_20.exists()
    assert json.loads(rl_eval_resume.read_text()) == {"resume_step": 10}

    # If the remote has a newer trainer-only step 30 without an orchestrator half, RL --resume-step latest fails fast.
    obstore.put(remote, "step_30/trainer/.metadata", b"ok")
    with pytest.raises(ValueError, match="committed trainer step 30"):
        run_resume_cleanup(rl_run, resume_step="latest", rl=True, remote_dir=f"file://{remote_dir}")

    # Non-RL (SFT/pretrain): empty local disk resolves latest committed step from remote.
    sft_run = tmp_path / "sft_run"
    sft_eval_resume = tmp_path / "sft-eval-resume.json"
    sft_step = run_resume_cleanup(
        sft_run,
        resume_step="latest",
        remote_dir=f"file://{remote_dir}",
        eval_resume_file=sft_eval_resume,
    )
    assert sft_step == 30
    assert json.loads(sft_eval_resume.read_text()) == {"resume_step": 30}

    # Volume-less RL: empty local disk resolves step 30 once orchestrator/progress.pt is also committed remotely.
    obstore.put(remote, "step_30/orchestrator/progress.pt", b"ok")
    rl_remote_only = tmp_path / "rl_remote_only"
    assert run_resume_cleanup(rl_remote_only, resume_step="latest", rl=True, remote_dir=f"file://{remote_dir}") == 30


def test_online_eval_resumes_where_the_trainer_does(tmp_path: Path):
    from prime_rl.configs.entrypoints.sft import SFTConfig

    def online_eval(resume: dict | None, **overlay):
        sft = SFTConfig.model_validate(
            {
                "eval": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
                "inference": {},
                "deployment": {"num_infer_gpus": 1},
                "resume": resume,
                "ckpt": {"output_dir": str(tmp_path / "ckpts")},
                "output_dir": str(tmp_path),
            }
        )
        cfg = sft.online_eval_config()
        assert cfg is not None
        return cfg.model_copy(update=overlay)

    _touch_ckpt(tmp_path / "ckpts", 4, complete=True)
    _touch_ckpt(tmp_path / "ckpts", 6, complete=False)
    assert resolve_online_eval_resume_step(online_eval(None)) is None
    assert resolve_online_eval_resume_step(online_eval({})) == 4
    assert resolve_online_eval_resume_step(online_eval({"step": 2})) == 2
    # An external launcher's resume_step (eval-resume.json) takes precedence.
    assert resolve_online_eval_resume_step(online_eval({}, resume_step=3)) == 3
