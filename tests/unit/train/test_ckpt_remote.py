import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from obstore.store import LocalStore
from torch import nn

from prime_rl.configs.blocks.ckpt import RemoteCheckpointConfig, ResumeConfig
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.entrypoints.rl import resolve_remote_rl_resume
from prime_rl.trainer.ckpt import (
    CheckpointManager,
    ModelFiles,
    Progress,
    prepare_init_checkpoint,
    prepare_resumed_model_files,
)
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


def test_resuming_skips_fetching_pruned_remote_init_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import Qwen3Config

    import prime_rl.trainer.ckpt as ckpt
    import prime_rl.utils.ckpt_store as ckpt_store

    # Original remote init step was deleted after the run saved its own step_2 locally.
    deleted_remote = tmp_path / "deleted_remote"
    deleted_remote.mkdir()
    source_url = "s3://bucket/pruned/step_5"
    ckpt_dir = tmp_path / "run" / "checkpoints"
    step_dir = ckpt_dir / "step_2"
    (step_dir / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(step_dir)

    monkeypatch.setattr(ckpt_store, "from_url", {"s3://bucket/pruned": LocalStore(deleted_remote)}.__getitem__)
    monkeypatch.setattr(ckpt_store, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ckpt, "from_url", {"s3://bucket/pruned": LocalStore(deleted_remote)}.__getitem__)

    model = TrainerModelConfig(name=source_url)
    tokenizer = TokenizerConfig(name=source_url)

    checkpoint_step, resolved_step_dir, _ = prepare_resumed_model_files(
        model, tokenizer, ckpt_dir, ResumeConfig(), TrainerCheckpointConfig(), checkpoint_step=2
    )
    init_ckpt = prepare_init_checkpoint(model, tokenizer, resuming=checkpoint_step is not None)

    assert checkpoint_step == 2
    assert resolved_step_dir == step_dir
    assert model.name == tokenizer.name == str(step_dir)
    assert init_ckpt is None


def test_resume_with_no_existing_checkpoints_still_fetches_remote_init_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import Qwen3Config

    import prime_rl.utils.ckpt_store as ckpt_store

    source_remote = tmp_path / "source_remote"
    (source_remote / "step_5" / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(source_remote / "step_5")
    source_url = "s3://bucket/init/step_5"
    ckpt_dir = tmp_path / "run" / "checkpoints"

    monkeypatch.setattr(ckpt_store, "from_url", {"s3://bucket/init": LocalStore(source_remote)}.__getitem__)
    monkeypatch.setattr(ckpt_store, "CACHE_DIR", tmp_path / "cache")

    model = TrainerModelConfig(name=source_url)
    tokenizer = TokenizerConfig(name=source_url)

    checkpoint_step, resolved_step_dir, _ = prepare_resumed_model_files(
        model, tokenizer, ckpt_dir, ResumeConfig(), TrainerCheckpointConfig(), checkpoint_step=None
    )
    init_ckpt = prepare_init_checkpoint(model, tokenizer, resuming=checkpoint_step is not None)

    expected_cache = ckpt_store.remote_model_files_dir(source_url)
    assert checkpoint_step is None
    assert resolved_step_dir is None
    assert model.name == tokenizer.name == str(expected_cache)
    assert init_ckpt == f"{source_url}/trainer"


def test_resuming_from_legacy_checkpoint_without_model_files_falls_back_to_remote_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import Qwen3Config

    import prime_rl.utils.ckpt_store as ckpt_store

    source_remote = tmp_path / "source_remote"
    (source_remote / "step_5" / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(source_remote / "step_5")
    source_url = "s3://bucket/init/step_5"
    ckpt_dir = tmp_path / "run" / "checkpoints"
    # Resumed step has no config.json (legacy checkpoint).
    (ckpt_dir / "step_2" / "trainer").mkdir(parents=True)

    monkeypatch.setattr(ckpt_store, "from_url", {"s3://bucket/init": LocalStore(source_remote)}.__getitem__)
    monkeypatch.setattr(ckpt_store, "CACHE_DIR", tmp_path / "cache")

    model = TrainerModelConfig(name=source_url)
    tokenizer = TokenizerConfig(name=source_url)

    checkpoint_step, _, _ = prepare_resumed_model_files(
        model, tokenizer, ckpt_dir, ResumeConfig(), TrainerCheckpointConfig(), checkpoint_step=2
    )
    init_ckpt = prepare_init_checkpoint(model, tokenizer, resuming=checkpoint_step is not None)

    expected_cache = ckpt_store.remote_model_files_dir(source_url)
    assert checkpoint_step == 2
    assert model.name == tokenizer.name == str(expected_cache)
    assert init_ckpt is None
