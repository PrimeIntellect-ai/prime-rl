import io
import os
import pickle
import socket
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from obstore.store import LocalStore
from torch import nn
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, MetadataIndex

from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.components.trainer.ckpt import RemoteCheckpointConfig, TrainerCheckpointConfig
from prime_rl.entrypoints.rl import validate_remote_resume
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress
from prime_rl.trainer.ckpt_sync import get_remote_steps
from prime_rl.trainer.utils import get_dcp_group


@pytest.fixture(autouse=True)
def single_rank_group():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield
    get_dcp_group.cache_clear()
    dist.destroy_process_group()


@pytest.fixture
def remote_dir(tmp_path: Path) -> Path:
    (tmp_path / "remote").mkdir()
    return tmp_path / "remote"


@pytest.fixture
def config(remote_dir: Path) -> TrainerCheckpointConfig:
    return TrainerCheckpointConfig(remote=RemoteCheckpointConfig(dir=f"file://{remote_dir}"))


def make_manager(
    output_dir: Path, config: TrainerCheckpointConfig, resume: ResumeConfig | None = None
) -> CheckpointManager:
    return CheckpointManager(output_dir, config, Mock(spec=ModelFiles, config=None), resume)


def make_trained(seed: int) -> tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    model = nn.Linear(8, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.randn(4, 8)).sum().backward()
    optimizer.step()
    return model, optimizer


def save(manager: CheckpointManager, *steps: int, clean: bool = False) -> None:
    model, optimizer = make_trained(seed=0)
    for step in steps:
        manager.save(step, model, [optimizer], Progress(step=step))
        manager.wait()
        if clean:
            manager.maybe_clean()
    manager.close()


def test_resumes_from_remote_when_disk_is_empty(tmp_path: Path, config: TrainerCheckpointConfig) -> None:
    model, optimizer = make_trained(seed=0)
    save(make_manager(tmp_path / "run", config), 3)
    manager = make_manager(tmp_path / "fresh", config, ResumeConfig())
    resumed_model, resumed_optimizer = make_trained(seed=1)

    step = manager.resolve_latest_step(None)
    manager.prefetch(step)
    manager.load(step, resumed_model, [resumed_optimizer], Progress())
    manager.close()

    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), resumed_model.state_dict().values()))


def test_flush_commits_remote_before_returning(
    tmp_path: Path, config: TrainerCheckpointConfig, remote_dir: Path
) -> None:
    model, optimizer = make_trained(seed=0)
    manager = make_manager(tmp_path / "run", config)
    manager.save(3, model, [optimizer], Progress(step=3))

    manager.flush()

    assert get_remote_steps(LocalStore(remote_dir))[1] == {3}
    assert manager.sync is not None and manager.sync.poll() is None
    manager.close()


def test_save_raises_once_the_sync_process_died(tmp_path: Path, config: TrainerCheckpointConfig) -> None:
    manager = make_manager(tmp_path / "run", config)
    manager.sync.kill()
    manager.sync.wait()

    with pytest.raises(RuntimeError, match="sync process exited"):
        save(manager, 3)


def test_fresh_run_refuses_a_remote_with_steps(tmp_path: Path, config: TrainerCheckpointConfig) -> None:
    save(make_manager(tmp_path / "run", config), 3)

    with pytest.raises(FileExistsError, match="--resume"):
        make_manager(tmp_path / "other", config)


def test_disk_and_remote_keep_their_own_last_steps(
    tmp_path: Path, config: TrainerCheckpointConfig, remote_dir: Path
) -> None:
    # Step 10 was saved before the remote was turned on, so it is only on disk
    save(make_manager(tmp_path / "run", TrainerCheckpointConfig()), 10)
    config.keep_last, config.remote.keep_last = 1, 2

    save(make_manager(tmp_path / "run", config, ResumeConfig()), 20, 30, 40, clean=True)

    disk_steps = sorted(path.name for path in (tmp_path / "run/checkpoints").iterdir())
    assert (disk_steps, get_remote_steps(LocalStore(remote_dir))[1]) == (["step_40"], {30, 40})


def test_remote_steps_past_the_resume_step_take_no_keep_last_slot(
    tmp_path: Path, config: TrainerCheckpointConfig, remote_dir: Path
) -> None:
    save(make_manager(tmp_path / "run", config), 3, 5)
    config.remote.keep_last = 1

    save(make_manager(tmp_path / "run", config, ResumeConfig(step=3)), 4, clean=True)

    assert get_remote_steps(LocalStore(remote_dir))[1] == {4, 5}


def test_resume_takes_the_later_of_the_disk_step_and_the_remote(
    tmp_path: Path, config: TrainerCheckpointConfig
) -> None:
    save(make_manager(tmp_path / "run", config), 3)
    manager = make_manager(tmp_path / "run", config, ResumeConfig())

    steps = (manager.resolve_latest_step(None), manager.resolve_latest_step(2), manager.resolve_latest_step(8))
    manager.close()

    assert steps == (3, 3, 8)


@pytest.mark.parametrize(
    ("disk_step", "expectation"),
    [(None, pytest.raises(ValueError)), (2, pytest.raises(ValueError)), (3, nullcontext())],
)
def test_rl_resume_fails_fast_when_remote_is_ahead_of_disk(
    tmp_path: Path, config: TrainerCheckpointConfig, disk_step: int | None, expectation
) -> None:
    save(make_manager(tmp_path / "run", config), 3)

    with expectation:
        validate_remote_resume(config, disk_step)


class MkdirOnUnpickle:
    def __init__(self, path: Path):
        self.path = path

    def __reduce__(self):
        return (os.mkdir, (str(self.path),))


@pytest.fixture
def saved_step(tmp_path: Path) -> Path:
    save(make_manager(tmp_path / "run", TrainerCheckpointConfig()), 3)
    return tmp_path / "run" / "checkpoints" / "step_3"


def store_as_bytes(trainer_dir: Path, fqn: str, value: object) -> None:
    """Rewrite the checkpoint in ``trainer_dir`` so that it stores ``value`` at ``fqn`` as bytes."""
    buffer = io.BytesIO()
    torch.save(value, buffer)
    (trainer_dir / "forged.distcp").write_bytes(buffer.getvalue())
    metadata = pickle.loads((trainer_dir / ".metadata").read_bytes())
    metadata.state_dict_metadata[fqn] = BytesStorageMetadata()
    metadata.storage_data[MetadataIndex(fqn)] = _StorageInfo("forged.distcp", 0, len(buffer.getvalue()))
    (trainer_dir / ".metadata").write_bytes(pickle.dumps(metadata))


LOADS = ["local resume", "local weights"]


def load(how: str, step_dir: Path, manager: CheckpointManager) -> None:
    model, optimizer = make_trained(seed=1)
    if how == "local resume":
        manager.load(3, model, [optimizer], Progress())
    else:
        manager.load_weights(step_dir / "trainer", model, [optimizer])


@pytest.mark.parametrize("how", LOADS)
def test_load_refuses_metadata_that_runs_code(tmp_path: Path, saved_step: Path, how: str) -> None:
    marker = tmp_path / "payload_ran"
    (saved_step / "trainer" / ".metadata").write_bytes(pickle.dumps(MkdirOnUnpickle(marker)))

    with pytest.raises(BaseException, match="which is not a DCP metadata type"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()


def test_resume_refuses_a_bytes_item_that_runs_code(tmp_path: Path, saved_step: Path) -> None:
    marker = tmp_path / "payload_ran"
    store_as_bytes(saved_step / "trainer", "app.progress.step", MkdirOnUnpickle(marker))

    with pytest.raises(BaseException, match="Weights only load failed"):
        load("local resume", saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()


@pytest.mark.parametrize("how", LOADS)
def test_load_refuses_a_tensor_stored_as_bytes(tmp_path: Path, saved_step: Path, how: str) -> None:
    marker = tmp_path / "payload_ran"
    store_as_bytes(saved_step / "trainer", "app.model.weight", MkdirOnUnpickle(marker))

    with pytest.raises(BaseException, match="stores app.model.weight as bytes, but it is a tensor"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()
