import errno
import json
import os
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer, Qwen3Config

from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer import ckpt
from prime_rl.trainer.ckpt import prepare_init_checkpoint, prepare_resumed_model_files
from prime_rl.trainer.model import check_ckpt_dir, setup_tokenizer, use_resumed_model_files
from prime_rl.trainer.utils import get_dcp_group
from prime_rl.utils.pathing import get_step_path, get_step_trainer_dir, is_checkpoint_step_dir


def test_a_checkpoint_step_dir_is_recognized_and_needs_a_config_json(tmp_path):
    step_dir = tmp_path / "step_5"
    (step_dir / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(tmp_path / "hf")
    assert is_checkpoint_step_dir(step_dir)
    assert not is_checkpoint_step_dir(tmp_path / "hf") and not is_checkpoint_step_dir("Qwen/Qwen3-0.6B")
    with pytest.raises(FileNotFoundError, match="has no config.json"):
        check_ckpt_dir(TrainerModelConfig(name=str(step_dir)))
    Qwen3Config().save_pretrained(step_dir)
    check_ckpt_dir(TrainerModelConfig(name=str(step_dir)))


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("s3://bucket/run/checkpoints/step_100", True),
        ("s3://bucket/run/checkpoints/step_100/", True),
        ("file:///data/checkpoints/step_3", True),
        ("s3://bucket/run/checkpoints", False),
        ("s3://bucket/run/checkpoints/step_100/trainer", False),
        ("s3://bucket/run/step_latest", False),
        ("Qwen/Qwen3-0.6B", False),
        ("org/step_5", False),
    ],
)
def test_a_remote_checkpoint_step_dir_is_recognized_by_its_name(path: str, expected: bool):
    assert is_checkpoint_step_dir(path) is expected


@pytest.mark.parametrize(
    ("step_dir", "expected"),
    [
        ("s3://bucket/run/step_100", "s3://bucket/run/step_100/trainer"),
        ("s3://bucket/run/step_100/", "s3://bucket/run/step_100/trainer"),
        ("/data/run/step_100", Path("/data/run/step_100/trainer")),
    ],
)
def test_the_trainer_dir_of_a_remote_step_keeps_its_url(step_dir: str, expected: str | Path):
    assert get_step_trainer_dir(step_dir) == expected


def test_a_model_name_without_a_tokenizer_asks_for_tokenizer_name(tmp_path):
    Qwen3Config().save_pretrained(tmp_path)
    with pytest.raises(FileNotFoundError, match="set tokenizer.name"):
        setup_tokenizer(TokenizerConfig(name=str(tmp_path)), model_name=str(tmp_path))
    AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").backend_tokenizer.save(str(tmp_path / "tokenizer.json"))
    assert len(setup_tokenizer(TokenizerConfig(name=str(tmp_path)), model_name=str(tmp_path))) > 1


def test_a_run_from_a_checkpoint_resumes_with_the_files_of_its_own_checkpoint(tmp_path):
    source, step_dir = tmp_path / "source" / "step_5", tmp_path / "run" / "step_2"
    model = TrainerModelConfig(name=str(source))
    tokenizer = TokenizerConfig(name=str(source))
    use_resumed_model_files(model, tokenizer, step_dir)
    assert model.name == tokenizer.name == str(step_dir)


def _run_on_two_nodes(worker: Callable[..., dict], tmp_path: Path, *args) -> list[dict]:
    context = mp.spawn(_start_rank, args=(worker, str(tmp_path), args), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    while not context.join(timeout=1):
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            pytest.fail("The ranks hung in mismatched collectives")
    return [json.loads((tmp_path / f"rank_{rank}.json").read_text()) for rank in range(2)]


def _start_rank(rank: int, worker: Callable[..., dict], tmp_dir: str, args: tuple) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    ckpt.NFS_WAIT_TIMEOUT_SECONDS = 0.1
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/rendezvous", rank=rank, world_size=2)
    try:
        result = worker(rank, Path(tmp_dir), *args)
    except Exception as err:
        result = {"error": f"{type(err).__name__}: {err}"}
    finally:
        get_dcp_group.cache_clear()
        dist.destroy_process_group()
    (Path(tmp_dir) / f"rank_{rank}.json").write_text(json.dumps(result))


def _make_stale(path: Path, *, revalidates: bool) -> None:
    """This process sees ``path`` as missing, as an NFS client that cached a lookup of it does, until it opens the
    directory holding ``path`` a second time if ``revalidates``."""
    stale = True
    directory_opens = 0
    exists, is_dir, open_ = Path.exists, Path.is_dir, os.open

    def stale_exists(self: Path, *args, **kwargs) -> bool:
        return not (stale and self == path) and exists(self, *args, **kwargs)

    def stale_is_dir(self: Path, *args, **kwargs) -> bool:
        return not (stale and self == path) and is_dir(self, *args, **kwargs)

    def revalidating_open(file, flags: int, *args, **kwargs) -> int:
        nonlocal stale, directory_opens
        if revalidates and Path(file) == path.parent:
            directory_opens += 1
            stale = directory_opens < 2
        return open_(file, flags, *args, **kwargs)

    Path.exists, Path.is_dir, os.open = stale_exists, stale_is_dir, revalidating_open


def _make_unreadable(path: Path) -> None:
    """This process gets an I/O error when it checks whether ``path`` exists, as on a failing NFS mount."""
    exists = Path.exists

    def failing_exists(self: Path, *args, **kwargs) -> bool:
        if self == path:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return exists(self, *args, **kwargs)

    Path.exists = failing_exists


def _resume_with_rank_1_blind(rank: int, tmp_path: Path, blind: Callable[[Path], None]) -> dict:
    source, ckpt_dir = tmp_path / "source" / "step_7", tmp_path / "run" / "checkpoints"
    if rank == 1:
        blind(get_step_path(ckpt_dir, 5) / "config.json")
    model, tokenizer = TrainerModelConfig(name=str(source)), TokenizerConfig(name=str(source))
    prepare_resumed_model_files(model, tokenizer, ckpt_dir, ResumeConfig(step=5), None, 5)
    return {"model": model.name, "tokenizer": tokenizer.name}


def test_a_rank_with_a_stale_view_waits_for_the_resumed_model_files(tmp_path):
    step_dir = get_step_path(tmp_path / "run" / "checkpoints", 5)
    Qwen3Config().save_pretrained(step_dir)
    results = _run_on_two_nodes(_resume_with_rank_1_blind, tmp_path, partial(_make_stale, revalidates=True))
    assert results == [{"model": str(step_dir), "tokenizer": str(step_dir)}] * 2


def test_every_rank_fails_when_a_rank_never_sees_the_resumed_model_files(tmp_path):
    step_dir = get_step_path(tmp_path / "run" / "checkpoints", 5)
    Qwen3Config().save_pretrained(step_dir)
    results = _run_on_two_nodes(_resume_with_rank_1_blind, tmp_path, partial(_make_stale, revalidates=False))
    assert results[0] == results[1]
    assert results[0]["error"].startswith(f"FileNotFoundError: Rank 0 sees {step_dir / 'config.json'}, but rank 1 ")


def test_every_rank_fails_when_a_rank_cannot_check_for_the_resumed_model_files(tmp_path):
    config_json = get_step_path(tmp_path / "run" / "checkpoints", 5) / "config.json"
    Qwen3Config().save_pretrained(config_json.parent)
    results = _run_on_two_nodes(_resume_with_rank_1_blind, tmp_path, _make_unreadable)
    assert results[0]["error"].startswith(f"FileNotFoundError: Rank 0 sees {config_json}, but rank 1 ")
    assert results[1]["error"] == f"OSError: {OSError(errno.EIO, os.strerror(errno.EIO), str(config_json))}"


def _start_with_split_views(rank: int, tmp_path: Path) -> dict:
    source, ckpt_dir = tmp_path / "source" / "step_7", tmp_path / "run" / "checkpoints"
    if rank == 1:
        _make_stale(source / "trainer", revalidates=False)
    model, tokenizer = TrainerModelConfig(name=str(source)), TokenizerConfig(name=str(source))
    init_ckpt = prepare_init_checkpoint(model, tokenizer)
    latest_step_this_rank_sees = 5 if rank == 0 else 3
    step, _, _ = prepare_resumed_model_files(
        model, tokenizer, ckpt_dir, ResumeConfig(), None, latest_step_this_rank_sees
    )
    return {"init_ckpt": str(init_ckpt), "step": step, "model": model.name, "tokenizer": tokenizer.name}


def test_every_rank_starts_from_what_rank_0_sees(tmp_path):
    source, ckpt_dir = tmp_path / "source" / "step_7", tmp_path / "run" / "checkpoints"
    (source / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(get_step_path(ckpt_dir, 3))
    (get_step_path(ckpt_dir, 5) / "trainer").mkdir(parents=True)
    results = _run_on_two_nodes(_start_with_split_views, tmp_path)
    expected = {"init_ckpt": str(source / "trainer"), "step": 5, "model": str(source), "tokenizer": str(source)}
    assert results == [expected] * 2
