"""Clef-Flash in the trainer's plumbing: step directories, loading the release and the RL refusal, on a tiny release
(clef_flash_release.py)."""

import json

import pytest
import torch
import torch.distributed as dist
from torch import nn
from transformers import AutoConfig, AutoProcessor

from prime_rl.configs.trainer import ModelConfig, TrainerConfig
from prime_rl.trainer import model as trainer_model
from prime_rl.trainer.ckpt import check_model_config, setup_model_files
from prime_rl.trainer.model import load_dcp_from_hf
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import ClefFlashForJointSchema, read_joint_head_config
from prime_rl.trainer.rl import train as rl_train
from tests.unit.train.models.qwen3_5.clef_flash_release import (
    JOINT_HEAD_CONFIG,
    meta_model,
    tokenizer,
    write_release,
)

STOCK_ARCHITECTURES = ["Qwen3_5ForConditionalGeneration"]


def model_config(directory) -> ModelConfig:
    return ModelConfig(name=str(directory), attn="flash_attention_2")


def save_step_dir(release, step_dir) -> None:
    """Save the files of a run on ``release`` as the checkpoint manager saves them in a step directory."""
    files = setup_model_files(model_config(release), tokenizer(), AutoProcessor.from_pretrained(release))
    files.save(step_dir)


def load_on_cpu(model: nn.Module, directory, monkeypatch) -> None:
    """Load ``directory`` into the meta ``model`` with the trainer's loader, on the CPU in one process."""
    monkeypatch.setattr(model, "to_empty", lambda device: nn.Module.to_empty(model, device="cpu"))
    monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_model, "wait_for_master", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_model, "get_dcp_group", lambda: None)
    load_dcp_from_hf(model, model_config(directory))


def test_a_step_directory_holds_the_stock_config_and_the_joint_head_config(tmp_path):
    write_release(tmp_path / "release")
    files = setup_model_files(model_config(tmp_path / "release"), tokenizer(), None)
    assert files.joint_head_config == JOINT_HEAD_CONFIG
    assert files.config.architectures == STOCK_ARCHITECTURES and not hasattr(files.config, "joint_head_config")

    save_step_dir(tmp_path / "release", tmp_path / "step_1")
    saved = json.loads((tmp_path / "step_1" / "config.json").read_text())
    assert saved["architectures"] == STOCK_ARCHITECTURES and "joint_head_config" not in saved
    assert json.loads((tmp_path / "step_1" / "joint_head_config.json").read_text()) == JOINT_HEAD_CONFIG
    assert (tmp_path / "step_1" / "processor_config.json").exists()
    check_model_config(files.config, tmp_path / "step_1")

    # A plain Qwen3.5 run writes no joint_head_config.json
    (tmp_path / "release" / "joint_head_config.json").unlink()
    files = setup_model_files(model_config(tmp_path / "release"), tokenizer(), None)
    assert files.joint_head_config is None
    files.save(tmp_path / "step_2")
    assert not (tmp_path / "step_2" / "joint_head_config.json").exists()


def test_a_step_directory_as_the_model_name_selects_clef_flash_again(tmp_path):
    write_release(tmp_path / "release")
    save_step_dir(tmp_path / "release", tmp_path / "step_1")
    step_dir = tmp_path / "step_1"

    assert read_joint_head_config(str(step_dir), AutoConfig.from_pretrained(step_dir)) == JOINT_HEAD_CONFIG
    assert setup_model_files(model_config(step_dir), tokenizer(), None).joint_head_config == JOINT_HEAD_CONFIG
    model = meta_model(step_dir)
    assert type(model) is ClefFlashForJointSchema
    assert model.config.architectures == ["ClefFlashForJointSchema"]
    assert model.config.joint_head_config == JOINT_HEAD_CONFIG


def test_the_release_loads_with_its_head_from_its_own_file(tmp_path, monkeypatch):
    weights = write_release(tmp_path / "release")
    model = meta_model(tmp_path / "release")
    assert type(model) is ClefFlashForJointSchema
    load_on_cpu(model, tmp_path / "release", monkeypatch)

    head = {name for name in weights if not name.startswith(("model.", "lm_head."))}
    # The scalars are 0-dimensional in the file and one-element parameters in the class
    expected = {
        name: f"pooler.head.parametrizations.{name}.original" if weights[name].dim() == 0 else f"pooler.head.{name}"
        for name in head
    } | {name: name for name in weights.keys() - head}
    state = model.state_dict()
    assert set(state) == set(expected.values())
    for name, tensor in weights.items():
        loaded = state[expected[name]]
        assert loaded.dtype == torch.bfloat16, name
        assert torch.equal(loaded, tensor.reshape(loaded.shape)), name
    for scalar in (name for name in head if weights[name].dim() == 0):
        assert state[expected[scalar]].shape == (1,)
    # The release is in the trainer's format, so loading writes no conversion cache
    assert not (tmp_path / "release" / "prime").exists()


@pytest.fixture
def cpu_process_group():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_rl_refuses_a_clef_flash_model(tmp_path, monkeypatch, cpu_process_group):
    write_release(tmp_path / "release")

    async def no_monitors(*args, **kwargs) -> None:
        return None

    # The trainer's setup before the model files, without a GPU
    monkeypatch.setattr(rl_train, "setup_torch_distributed", lambda *args, **kwargs: None)
    monkeypatch.setattr(rl_train, "setup_cpu_offload", lambda config: None)
    monkeypatch.setattr(rl_train.monitors, "setup", no_monitors)
    config = TrainerConfig(model=model_config(tmp_path / "release"), output_dir=tmp_path / "run")
    with pytest.raises(ValueError, match="is Clef-Flash, a pooling model, which trains with SFT only"):
        # Unwrapped, so the error is raised rather than logged and turned into an exit
        rl_train.train.__wrapped__(config)
