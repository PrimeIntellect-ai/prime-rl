import errno
import os
from pathlib import Path

import pytest

from prime_rl.transports.weights.base import FINISHED_MARKER, SENDER_READY_MARKER, latest_finished_broadcast
from prime_rl.utils.pathing import (
    clean_future_steps,
    create_attempt_dirs,
    get_batch_dir,
    get_broadcast_dir,
    get_step_path,
    marker_exists,
    resolve_latest_ckpt_step,
    resolve_latest_trainer_ckpt_step,
    validate_run_dir,
)


def test_nonexistent_dir_passes(tmp_path):
    run_dir = tmp_path / "does_not_exist"
    validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False)


def test_empty_dir_passes(tmp_path):
    run_dir = tmp_path / "empty"
    run_dir.mkdir()
    validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False)


def test_dir_with_launcher_artifacts_passes(tmp_path):
    run_dir = tmp_path / "submitted"
    run_dir.mkdir()
    config_dir, log_dir = create_attempt_dirs(run_dir)
    (config_dir / "trainer.json").touch()
    next_config_dir, next_log_dir = create_attempt_dirs(run_dir)
    assert next_config_dir.parent.name == "attempt_2"
    assert next_log_dir.name == "attempt_2"
    assert (run_dir / "configs" / "latest").resolve() == next_config_dir.parent
    assert (run_dir / "logs" / "latest").resolve() == next_log_dir
    (run_dir / "launcher").mkdir()
    (run_dir / "launcher" / "rl.sbatch").touch()
    (run_dir / "launcher" / ".trainer.done").touch()
    (run_dir / "launcher" / ".orchestrator.done").touch()
    (run_dir / "launcher" / "logs").mkdir()
    (run_dir / "launcher" / "logs" / "job_1234.log").touch()
    validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False)


def test_dir_with_logs_raises(tmp_path):
    run_dir = tmp_path / "has_logs"
    run_dir.mkdir()
    (run_dir / "logs").mkdir()
    (run_dir / "logs" / "trainer.log").touch()
    with pytest.raises(FileExistsError, match="already contains artifacts"):
        validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False)


def test_dir_with_checkpoints_raises(tmp_path):
    run_dir = tmp_path / "has_ckpt"
    run_dir.mkdir()
    (run_dir / "checkpoints").mkdir()
    (run_dir / "checkpoints" / "step_0").mkdir()
    with pytest.raises(FileExistsError, match="already contains artifacts"):
        validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False)


def test_dir_with_checkpoints_passes_when_resuming(tmp_path):
    run_dir = tmp_path / "has_ckpt"
    run_dir.mkdir()
    (run_dir / "checkpoints").mkdir()
    (run_dir / "checkpoints" / "step_0").mkdir()
    validate_run_dir(run_dir, output_dir=tmp_path, resuming=True, clean=False)


def test_dir_with_checkpoints_cleaned_when_flag_set(tmp_path):
    run_dir = tmp_path / "has_ckpt"
    run_dir.mkdir()
    (run_dir / "checkpoints").mkdir()
    (run_dir / "checkpoints" / "step_0").mkdir()
    (run_dir / "logs").mkdir()
    (run_dir / "launcher").mkdir()

    validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=True)

    # The launch that cleans keeps its own files in launcher/.
    assert [entry.name for entry in run_dir.iterdir()] == ["launcher"]


def test_clean_on_nonexistent_dir_is_noop(tmp_path):
    run_dir = tmp_path / "does_not_exist"
    validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=True)
    assert not run_dir.exists()


def test_ckpt_output_dir_with_checkpoints_raises(tmp_path):
    run_dir = tmp_path / "fresh"
    ckpt_output_dir = tmp_path / "ckpts"
    ckpt_output_dir.mkdir()
    (ckpt_output_dir / "checkpoints").mkdir()
    (ckpt_output_dir / "checkpoints" / "step_0").mkdir()
    with pytest.raises(FileExistsError, match="already contains checkpoints"):
        validate_run_dir(run_dir, output_dir=tmp_path, resuming=False, clean=False, ckpt_output_dir=ckpt_output_dir)


def test_clean_outside_output_dir_raises(tmp_path):
    escaped = tmp_path / "elsewhere"
    escaped.mkdir()
    with pytest.raises(ValueError, match="remain under output_dir"):
        validate_run_dir(escaped, output_dir=tmp_path / "outputs", resuming=False, clean=True)
    assert escaped.exists()


def test_clean_future_steps_rebuilds_resume_broadcast(tmp_path):
    batch_dir = get_batch_dir(tmp_path)
    broadcast_dir = get_broadcast_dir(tmp_path)
    for parent in (batch_dir, broadcast_dir):
        for step in (1, 2, 3):
            get_step_path(parent, step).mkdir(parents=True)

    clean_future_steps(tmp_path, resume_step=2)

    assert get_step_path(batch_dir, 1).exists()
    assert get_step_path(batch_dir, 2).exists()
    assert not get_step_path(batch_dir, 3).exists()
    assert get_step_path(broadcast_dir, 1).exists()
    assert not get_step_path(broadcast_dir, 2).exists()
    assert not get_step_path(broadcast_dir, 3).exists()


def test_an_rl_run_resumes_from_the_latest_step_both_halves_wrote(tmp_path):
    trainer_dir, orchestrator_dir = tmp_path / "trainer_ckpts", tmp_path / "checkpoints"

    def write(step: int, *, trainer: bool, orchestrator: bool) -> None:
        if trainer:
            (trainer_dir / f"step_{step}" / "trainer").mkdir(parents=True)
            (trainer_dir / f"step_{step}" / "trainer" / ".metadata").touch()
        if orchestrator:
            (orchestrator_dir / f"step_{step}" / "orchestrator").mkdir(parents=True)
            (orchestrator_dir / f"step_{step}" / "orchestrator" / "progress.pt").touch()

    write(5, trainer=True, orchestrator=True)
    # The orchestrator wrote its half, then the run crashed before the trainer wrote its own.
    write(10, trainer=False, orchestrator=True)
    (trainer_dir / "step_10" / "trainer").mkdir(parents=True)
    write(15, trainer=True, orchestrator=False)
    assert resolve_latest_ckpt_step(trainer_dir, orchestrator_dir) == 5
    assert resolve_latest_ckpt_step(trainer_dir) == 15
    assert resolve_latest_ckpt_step(tmp_path / "none", orchestrator_dir) is None


def test_latest_trainer_checkpoint_skips_steps_without_a_complete_trainer_save(tmp_path):
    assert resolve_latest_trainer_ckpt_step(tmp_path) is None
    (tmp_path / "step_4/trainer").mkdir(parents=True)
    (tmp_path / "step_4/trainer/.metadata").touch()
    (tmp_path / "step_8/orchestrator").mkdir(parents=True)
    (tmp_path / "step_12/trainer").mkdir(parents=True)
    assert resolve_latest_trainer_ckpt_step(tmp_path) == 4


def test_latest_finished_broadcast_skips_an_offer_that_never_finished(tmp_path):
    assert latest_finished_broadcast(tmp_path) == -1
    for step, markers in {10: [SENDER_READY_MARKER, FINISHED_MARKER], 11: [SENDER_READY_MARKER]}.items():
        step_dir = get_step_path(get_broadcast_dir(tmp_path), step)
        step_dir.mkdir(parents=True)
        for marker in markers:
            (step_dir / marker).touch()
    assert latest_finished_broadcast(tmp_path) == 10


def test_resolve_latest_ckpt_step_skips_incomplete_trainer_checkpoint(tmp_path):
    for step in (1, 2, 3):
        get_step_path(tmp_path, step).mkdir()
    # Step 1 has only an orchestrator checkpoint, step 2 a finished trainer checkpoint, step 3 one cut off mid-write
    (get_step_path(tmp_path, 1) / "orchestrator").mkdir()
    (get_step_path(tmp_path, 2) / "trainer").mkdir()
    (get_step_path(tmp_path, 2) / "trainer" / ".metadata").touch()
    (get_step_path(tmp_path, 3) / "trainer").mkdir()

    assert resolve_latest_ckpt_step(tmp_path) == 2
    (get_step_path(tmp_path, 3) / "trainer" / ".metadata").touch()
    assert resolve_latest_ckpt_step(tmp_path) == 3


@pytest.mark.parametrize("run_id", ["..", "../keep", "a/../../keep", ""])
def test_a_run_id_that_is_not_one_path_component_deletes_nothing(tmp_path, monkeypatch, run_id):
    # The bundle of a submission is replaced by run ID; these IDs would name launcher/keep, outside the bundles.
    from prime_rl.configs.entrypoints.inference import InferenceConfig
    from prime_rl.entrypoints.attempt import write_bundle

    run_dir = tmp_path / "run"
    keep = run_dir / "launcher" / "keep"
    keep.mkdir(parents=True)
    monkeypatch.setenv("PRL_RUN_ID", run_id)
    with pytest.raises(ValueError, match="is not a run ID"):
        write_bundle(InferenceConfig(output_dir=run_dir), run_dir)
    assert keep.exists()


@pytest.mark.parametrize(("owner", "name"), [(os, "open"), (Path, "stat")])
def test_a_marker_in_a_directory_that_another_host_deleted_is_gone(tmp_path, monkeypatch, owner, name):
    marker = tmp_path / "step_8" / SENDER_READY_MARKER
    marker.parent.mkdir()
    marker.touch()

    def raise_stale(path, *args, **kwargs):
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(path))

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, raise_stale)
        exists = marker_exists(marker)

    assert not exists


def test_a_marker_that_cannot_be_read_raises(tmp_path, monkeypatch):
    def raise_io_error(path, *args, **kwargs):
        raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", raise_io_error)
        with pytest.raises(OSError, match=os.strerror(errno.EIO)):
            marker_exists(tmp_path / "step_8" / SENDER_READY_MARKER)
