import json
import os
import time
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer, Qwen3Config

from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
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
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    assert tokenizer is not None
    tokenizer.backend_tokenizer.save(str(tmp_path / "tokenizer.json"))
    assert len(setup_tokenizer(TokenizerConfig(name=str(tmp_path)), model_name=str(tmp_path))) > 1


def test_a_run_from_a_checkpoint_resumes_with_the_files_of_its_own_checkpoint(tmp_path):
    source, step_dir = tmp_path / "source" / "step_5", tmp_path / "run" / "step_2"
    model = TrainerModelConfig(name=str(source))
    tokenizer = TokenizerConfig(name=str(source))
    use_resumed_model_files(model, tokenizer, step_dir)
    assert model.name == tokenizer.name == str(step_dir)


def _hide(target: Path, *, until_parent_opened: bool = False) -> None:
    hidden = True
    exists, is_dir, open_ = Path.exists, Path.is_dir, os.open

    def reopen(path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        nonlocal hidden
        if until_parent_opened and Path(os.fsdecode(path)) == target.parent:
            hidden = False
        return open_(path, flags, mode, dir_fd=dir_fd)

    Path.exists = lambda self, *args, **kwargs: not (hidden and self == target) and exists(self, *args, **kwargs)
    Path.is_dir = lambda self, *args, **kwargs: not (hidden and self == target) and is_dir(self, *args, **kwargs)
    setattr(os, "open", reopen)


def _start_rank(rank: int, tmp_dir: str, unseen_by_node_1: str | None, stale_for_node_1: str | None) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/rendezvous", rank=rank, world_size=2)
    source, ckpt_dir = Path(tmp_dir) / "source" / "step_7", Path(tmp_dir) / "run" / "checkpoints"
    if rank == 1:
        _hide(source / "trainer")
        if unseen_by_node_1 is not None:
            _hide(Path(tmp_dir) / unseen_by_node_1)
        if stale_for_node_1 is not None:
            _hide(Path(tmp_dir) / stale_for_node_1, until_parent_opened=True)
    model, tokenizer = TrainerModelConfig(name=str(source)), TokenizerConfig(name=str(source))
    try:
        init_ckpt = prepare_init_checkpoint(model, tokenizer)
        step, _, _ = prepare_resumed_model_files(
            model, tokenizer, ckpt_dir, ResumeConfig(), None, 5 if rank == 0 else 3
        )
        result = {"init_ckpt": str(init_ckpt), "step": step, "model": model.name, "tokenizer": tokenizer.name}
    except Exception as err:
        result = {"error": f"{type(err).__name__}: {err}"}
    finally:
        get_dcp_group.cache_clear()
        dist.destroy_process_group()
    (Path(tmp_dir) / f"rank_{rank}.json").write_text(json.dumps(result))


def _run_on_two_nodes(
    tmp_path: Path, unseen_by_node_1: str | None = None, stale_for_node_1: str | None = None
) -> list[dict]:
    context = mp.spawn(_start_rank, args=(str(tmp_path), unseen_by_node_1, stale_for_node_1), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    while not context.join(timeout=1):
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            pytest.fail("The ranks hung in mismatched collectives")
    return [json.loads((tmp_path / f"rank_{rank}.json").read_text()) for rank in range(2)]


@pytest.fixture
def run_from_checkpoint(tmp_path: Path) -> tuple[Path, Path]:
    source, step_dir = tmp_path / "source" / "step_7", get_step_path(tmp_path / "run" / "checkpoints", 5)
    (source / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(source)
    Qwen3Config().save_pretrained(step_dir)
    return source, step_dir


@pytest.mark.parametrize("stale", [None, "source/step_7/config.json", "run/checkpoints/step_5/config.json"])
def test_every_rank_starts_from_what_rank_0_sees(tmp_path, run_from_checkpoint, stale):
    source, step_dir = run_from_checkpoint
    expected = {"init_ckpt": str(source / "trainer"), "step": 5, "model": str(step_dir), "tokenizer": str(step_dir)}
    assert _run_on_two_nodes(tmp_path, stale_for_node_1=stale) == [expected] * 2


@pytest.mark.parametrize("unseen", ["source/step_7/config.json", "run/checkpoints/step_5/config.json"])
def test_every_rank_fails_when_a_node_cannot_see_a_config_json(tmp_path, run_from_checkpoint, unseen):
    config_json = tmp_path / unseen
    rank_0, rank_1 = _run_on_two_nodes(tmp_path, unseen_by_node_1=unseen)
    assert rank_0 == {"error": f"RuntimeError: A local rank 0 failed while checking for {config_json}; see its logs"}
    assert rank_1["error"].startswith(f"FileNotFoundError: Rank 0 sees {config_json}, but this node does not")
