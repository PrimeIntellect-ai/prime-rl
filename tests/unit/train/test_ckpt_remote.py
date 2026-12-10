import io
import os
import pickle
import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from obstore.store import LocalStore
from torch import nn
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, MetadataIndex

from prime_rl.configs.blocks.ckpt import RemoteCheckpointConfig, ResumeConfig
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.entrypoints.rl import resolve_remote_rl_resume
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress, prepare_init_checkpoint
from prime_rl.trainer.ckpt_reader import StreamingObjectStoreReader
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
    assert not list((tmp_path / "fresh").glob("**/*.distcp"))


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


def test_rl_resume_rejects_trainer_only_remote_ahead_and_resolves_complete_pair(
    tmp_path: Path, config: TrainerCheckpointConfig
) -> None:
    import obstore
    from obstore.store import from_url

    manager = make_manager(tmp_path / "run", config)
    save(manager, 2, 3)
    remote = from_url(config.remote.dir)
    # Only step 2 has an orchestrator half in the remote; step 3 is trainer-only.
    obstore.put(remote, "step_2/orchestrator/progress.pt", b"ok")
    fresh_ckpt_dir = tmp_path / "fresh" / "checkpoints"

    with pytest.raises(ValueError, match="committed trainer step 3"):
        resolve_remote_rl_resume(config, fresh_ckpt_dir)

    assert resolve_remote_rl_resume(config, fresh_ckpt_dir, require_orchestrator=False) == 3

    obstore.put(remote, "step_3/orchestrator/progress.pt", b"ok")
    assert resolve_remote_rl_resume(config, fresh_ckpt_dir) == 3


def test_resumes_from_external_remote_dir_streams_without_local_staging(
    tmp_path: Path, config: TrainerCheckpointConfig, remote_dir: Path
) -> None:
    import io

    import obstore
    from obstore.store import from_url

    parent_model, parent_optimizer = make_trained(seed=0)
    parent_manager = make_manager(tmp_path / "parent", config)
    parent_manager.save(3, parent_model, [parent_optimizer], Progress(step=3))
    parent_manager.close()

    # Upload a synthetic dataloader rank_0.pt to verify in-memory sidecar reads.
    dl_buf = io.BytesIO()
    torch.save({"_snapshot": {"_worker_snapshots": {"0": {"dataset_state": {"dataset": {"step": 3}}}}}}, dl_buf)
    obstore.put(from_url(config.remote.dir), "step_3/trainer/dataloader/rank_0.pt", dl_buf.getvalue())

    # Even if the forked run already has a different local step_3 on disk, external resume.dir must win.
    child_remote = tmp_path / "child_remote"
    child_remote.mkdir()
    child_cfg = TrainerCheckpointConfig(remote=RemoteCheckpointConfig(dir=f"file://{child_remote}"))
    stale_model, stale_opt = make_trained(seed=99)
    stale_mgr = make_manager(tmp_path / "child", TrainerCheckpointConfig())
    stale_mgr.save(3, stale_model, [stale_opt], Progress(step=3))
    stale_mgr.close()

    resume_url = f"file://{remote_dir}/step_3"
    child_manager = make_manager(tmp_path / "child", child_cfg, ResumeConfig(dir=resume_url))
    child_manager.prefetch_remote_dir(resume_url)

    assert child_manager.load_saved_data_state(3) == {"step": 3}
    reader_fn = child_manager.dataloader_state_reader(3)
    assert reader_fn(0)["_snapshot"]["_worker_snapshots"]["0"]["dataset_state"]["dataset"] == {"step": 3}
    assert reader_fn(1) is None

    resumed_model, resumed_opt = make_trained(seed=1)
    progress = Progress()
    child_manager.load(3, resumed_model, [resumed_opt], progress)
    child_manager.close()

    assert progress.step == 3
    assert all(
        torch.equal(a, b) for a, b in zip(parent_model.state_dict().values(), resumed_model.state_dict().values())
    )
    assert not (tmp_path / "child" / "checkpoints" / "resumed_from").exists()


@pytest.mark.parametrize("url", ["s3://bucket/run/step_3/trainer", "s3://bucket/run/step_3"])
def test_init_weights_from_remote_step_streams_only_model_shards(
    tmp_path: Path,
    config: TrainerCheckpointConfig,
    remote_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    import prime_rl.trainer.ckpt as ckpt

    parent_model, parent_optimizer = make_trained(seed=0)
    save(make_manager(tmp_path / "parent", config), 3)
    monkeypatch.setattr(ckpt, "from_url", {"s3://bucket/run": LocalStore(remote_dir)}.__getitem__)
    read_fqns: list[str] = []
    read_data = StreamingObjectStoreReader.read_data

    def spy_read_data(self, plan, planner):
        read_fqns.extend(item.dest_index.fqn for item in plan.items)
        return read_data(self, plan, planner)

    monkeypatch.setattr(StreamingObjectStoreReader, "read_data", spy_read_data)
    model, optimizer = make_trained(seed=1)
    manager = make_manager(tmp_path / "fresh", TrainerCheckpointConfig())

    manager.load_weights(url, model, [optimizer])

    assert all(torch.equal(a, b) for a, b in zip(parent_model.state_dict().values(), model.state_dict().values()))
    assert read_fqns and all(fqn.startswith("app.model.") for fqn in read_fqns)
    assert not [path for path in tmp_path.joinpath("fresh").rglob("*") if path.is_file()]


@pytest.mark.parametrize("tokenizer_name", [None, "s3://bucket/run/step_5", "Qwen/Qwen3-0.6B"])
@pytest.mark.parametrize("init_type", ["pretrained", "scratch"])
def test_prepare_init_checkpoint_remote_step_fetches_model_files(
    tmp_path: Path,
    remote_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tokenizer_name: str | None,
    init_type: str,
) -> None:
    from transformers import Qwen3Config

    import prime_rl.utils.ckpt_store as ckpt_store

    (remote_dir / "step_5" / "trainer").mkdir(parents=True)
    (remote_dir / "step_5" / "trainer" / "__0_0.distcp").write_bytes(b"weights")
    Qwen3Config().save_pretrained(remote_dir / "step_5")
    monkeypatch.setattr(ckpt_store, "from_url", {"s3://bucket/run": LocalStore(remote_dir)}.__getitem__)
    monkeypatch.setattr(ckpt_store, "CACHE_DIR", tmp_path / "cache")

    step_url = "s3://bucket/run/step_5"
    model_cfg = TrainerModelConfig(name=step_url, init={"type": init_type})
    tok_cfg = TokenizerConfig(name=tokenizer_name)

    init_ckpt = prepare_init_checkpoint(model_cfg, tok_cfg)

    local_dir = ckpt_store.remote_model_files_dir(step_url)
    assert model_cfg.name == str(local_dir)
    assert tok_cfg.name == ("Qwen/Qwen3-0.6B" if tokenizer_name == "Qwen/Qwen3-0.6B" else str(local_dir))
    assert (local_dir / "config.json").is_file()
    assert init_ckpt == (f"{step_url}/trainer" if init_type == "pretrained" else None)


def test_prepare_init_checkpoint_local_step_and_regular_model(tmp_path: Path) -> None:
    step_dir = tmp_path / "checkpoints" / "step_4"
    (step_dir / "trainer").mkdir(parents=True)

    local_model = TrainerModelConfig(name=str(step_dir))
    local_tok = TokenizerConfig(name=str(step_dir))
    assert prepare_init_checkpoint(local_model, local_tok) == step_dir / "trainer"
    assert local_model.name == str(step_dir)
    assert local_tok.name == str(step_dir)

    hf_model = TrainerModelConfig(name="Qwen/Qwen3-0.6B")
    hf_tok = TokenizerConfig(name="Qwen/Qwen3-0.6B")
    assert prepare_init_checkpoint(hf_model, hf_tok) is None
    assert hf_model.name == "Qwen/Qwen3-0.6B"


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
    (trainer_dir / "__0_99.distcp").write_bytes(buffer.getvalue())
    metadata = pickle.loads((trainer_dir / ".metadata").read_bytes())
    metadata.state_dict_metadata[fqn] = BytesStorageMetadata()
    metadata.storage_data[MetadataIndex(fqn)] = _StorageInfo("__0_99.distcp", 0, len(buffer.getvalue()))
    (trainer_dir / ".metadata").write_bytes(pickle.dumps(metadata))


RESUMES = ["local resume", "remote resume"]
LOADS = [*RESUMES, "local weights", "remote weights"]


def load(how: str, step_dir: Path, manager: CheckpointManager) -> None:
    model, optimizer = make_trained(seed=1)
    if how == "local resume":
        manager.load(3, model, [optimizer], Progress())
    elif how == "remote resume":
        manager.prefetch_remote_dir(f"file://{step_dir}")
        manager.load(3, model, [optimizer], Progress())
    elif how == "local weights":
        manager.load_weights(step_dir / "trainer", model, [optimizer])
    else:
        manager.load_weights(f"file://{step_dir}", model, [optimizer])


@pytest.mark.parametrize("how", LOADS)
def test_load_refuses_metadata_that_runs_code(tmp_path: Path, saved_step: Path, how: str) -> None:
    marker = tmp_path / "payload_ran"
    (saved_step / "trainer" / ".metadata").write_bytes(pickle.dumps(MkdirOnUnpickle(marker)))

    with pytest.raises(BaseException, match="which is not a DCP metadata type"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()


@pytest.mark.parametrize("how", RESUMES)
def test_resume_refuses_a_bytes_item_that_runs_code(tmp_path: Path, saved_step: Path, how: str) -> None:
    marker = tmp_path / "payload_ran"
    store_as_bytes(saved_step / "trainer", "app.progress.step", MkdirOnUnpickle(marker))

    with pytest.raises(BaseException, match="Weights only load failed"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()


@pytest.mark.parametrize("how", LOADS)
def test_load_refuses_a_tensor_stored_as_bytes(tmp_path: Path, saved_step: Path, how: str) -> None:
    marker = tmp_path / "payload_ran"
    store_as_bytes(saved_step / "trainer", "app.model.weight", MkdirOnUnpickle(marker))

    with pytest.raises(BaseException, match="stores app.model.weight as bytes, but it is a tensor"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))

    assert not marker.exists()


@pytest.mark.parametrize("how", LOADS)
def test_load_refuses_a_storage_file_outside_the_checkpoint(tmp_path: Path, saved_step: Path, how: str) -> None:
    trainer_dir = saved_step / "trainer"
    metadata = pickle.loads((trainer_dir / ".metadata").read_bytes())
    index, info = next(
        (index, info) for index, info in metadata.storage_data.items() if index.fqn == "app.model.weight"
    )
    outside = f"../../step_2/trainer/{info.relative_path}"
    (trainer_dir / outside).parent.mkdir(parents=True)
    (trainer_dir / outside).write_bytes((trainer_dir / info.relative_path).read_bytes())
    metadata.storage_data[index] = _StorageInfo(outside, info.offset, info.length)
    (trainer_dir / ".metadata").write_bytes(pickle.dumps(metadata))

    with pytest.raises(BaseException, match="as a storage file, which is not a shard file name"):
        load(how, saved_step, make_manager(tmp_path / "run", TrainerCheckpointConfig()))
