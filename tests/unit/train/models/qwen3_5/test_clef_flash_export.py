"""Clef-Flash's BF16 export and the FP8 tools' refusals, on a tiny release (clef_flash_release.py)."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer import model as trainer_model
from prime_rl.trainer.model import load_dcp_from_hf
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import SCALARS, ClefFlashForJointSchema
from tests.unit.train.models.qwen3_5.clef_flash_release import JOINT_HEAD_CONFIG, meta_model, write_release

STOCK_ARCHITECTURES = ["Qwen3_5ForConditionalGeneration"]


@pytest.fixture
def tools(monkeypatch) -> SimpleNamespace:
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "tools"))
    return SimpleNamespace(
        bf16=importlib.import_module("convert_dcp_to_bf16"),
        dcp_fp8=importlib.import_module("convert_dcp_to_fp8"),
        bf16_fp8=importlib.import_module("convert_bf16_to_fp8"),
    )


@pytest.fixture
def run(tmp_path) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    """An SFT run on the release with one step directory: the release, the step directory and its weights."""
    release = tmp_path / "release"
    write_release(release)
    config_dir = tmp_path / "run" / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    (config_dir / "sft.json").write_text(json.dumps({"model": {"name": str(release)}, "tokenizer": {}}))
    model = meta_model(release)
    assert type(model) is ClefFlashForJointSchema
    torch.manual_seed(0)
    state = {name: torch.randn(tensor.shape) for name, tensor in model.state_dict().items()}
    step_dir = tmp_path / "run" / "checkpoints" / "step_1"
    dcp.save({"app": {"model": state}}, checkpoint_id=step_dir / "trainer", no_dist=True)
    return release, step_dir, state


def class_name(name: str) -> str:
    """A tensor of joint_head.safetensors under its name in the class."""
    return f"pooler.head.parametrizations.{name}.original" if name in SCALARS else f"pooler.head.{name}"


def load_on_cpu(model: nn.Module, directory: Path, monkeypatch) -> None:
    """Load ``directory`` into the meta ``model`` with the trainer's loader, on the CPU in one process."""
    monkeypatch.setattr(model, "to_empty", lambda device: nn.Module.to_empty(model, device="cpu"))
    monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_model, "wait_for_master", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_model, "get_dcp_group", lambda: None)
    load_dcp_from_hf(model, ModelConfig(name=str(directory), attn="flash_attention_2"))


def test_the_bf16_export_writes_the_release_layout_and_loads_back(run, tools, monkeypatch):
    release, step_dir, state = run
    output = tools.bf16.convert(step_dir)

    head = load_file(output / "joint_head.safetensors")
    with safe_open(output / "joint_head.safetensors", framework="pt") as file:
        assert file.metadata() == {"format": "pt"}
    assert {class_name(name) for name in head} == {name for name in state if name.startswith("pooler.head.")}
    for name, tensor in head.items():
        stored = state[class_name(name)]
        assert tensor.dtype == torch.bfloat16, name
        assert tensor.shape == (() if name in SCALARS else stored.shape), name
        assert torch.equal(tensor, stored.bfloat16().reshape(tensor.shape)), name

    # The backbone has the release's names and shards; the head file is outside the index
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    release_index = json.loads((release / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == set(release_index)
    assert "joint_head.safetensors" not in index.values()

    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == STOCK_ARCHITECTURES and "joint_head_config" not in config
    assert json.loads((output / "joint_head_config.json").read_text()) == JOINT_HEAD_CONFIG
    assert (output / "processor_config.json").exists() and (output / "tokenizer.json").exists()

    model = meta_model(output)
    assert type(model) is ClefFlashForJointSchema
    load_on_cpu(model, output, monkeypatch)
    loaded = model.state_dict()
    assert loaded.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(loaded[name], tensor.to(torch.bfloat16).to(loaded[name].dtype)), name


def test_both_fp8_tools_refuse_clef_flash(run, tools, tmp_path):
    _, step_dir, _ = run
    with pytest.raises(ValueError, match="Clef-Flash exports to BF16 only"):
        tools.dcp_fp8.convert(step_dir, block_size=2)
    assert not (step_dir / "weights-FP8").exists()

    output = tools.bf16.convert(step_dir)
    with pytest.raises(ValueError, match="holds Clef-Flash, which FP8 conversion does not support"):
        tools.bf16_fp8.convert(output, tmp_path / "fp8")
    assert not (tmp_path / "fp8").exists()


def test_the_export_refuses_a_head_checkpoint_whose_model_name_lacks_joint_head_config(run, tools):
    release, step_dir, _ = run
    (release / "joint_head_config.json").unlink()
    with pytest.raises(ValueError, match=r"holds a Clef-Flash joint schema head .* builds Qwen3_5ForCausalLM"):
        tools.bf16.open_checkpoint(step_dir)
