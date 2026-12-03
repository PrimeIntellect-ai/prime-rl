import importlib
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor

from prime_rl.configs.sft import SFTConfig
from prime_rl.configs.trainer import ModelConfig, TrainerConfig
from prime_rl.trainer import train as sft_train
from prime_rl.trainer.ckpt import check_model_config, setup_model_files
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import SCALARS, ClefFlashForJointSchema
from prime_rl.trainer.rl import train as rl_train
from prime_rl.trainer.sft.clef_flash.strategy import ClefFlashStrategy
from prime_rl.trainer.sft.system_one.data import get_strategy_cls
from tests.unit.train.models.qwen3_5 import clef_flash_release as tiny


def test_a_step_directory_holds_the_stock_config_and_the_joint_head_config_and_selects_clef_flash(tmp_path):
    release, step_dir, head_config = tmp_path / "release", tmp_path / "step_1", tiny.JOINT_HEAD_CONFIG
    tiny.write_release(release)
    files = setup_model_files(ModelConfig(name=str(release)), tiny.tokenizer(), AutoProcessor.from_pretrained(release))
    assert files.config.architectures == ["ClefFlashForJointSchema"] and files.config.joint_head_config == head_config
    assert get_strategy_cls(files.config) is ClefFlashStrategy
    files.save(step_dir)
    saved = json.loads((step_dir / "config.json").read_text())
    assert saved["architectures"] == tiny.STOCK and "joint_head_config" not in saved
    assert json.loads((step_dir / "joint_head_config.json").read_text()) == head_config
    assert (step_dir / "processor_config.json").exists()
    # Saving leaves the run's config as it was
    assert files.config.architectures == ["ClefFlashForJointSchema"] and files.config.joint_head_config == head_config
    check_model_config(files.config, step_dir)

    # The step directory as the model name selects Clef-Flash again
    files = setup_model_files(ModelConfig(name=str(step_dir)), tiny.tokenizer(), None)
    assert files.config.architectures == ["ClefFlashForJointSchema"] and files.config.joint_head_config == head_config
    model = tiny.meta_model(step_dir)
    assert type(model) is ClefFlashForJointSchema and model.config.joint_head_config == head_config

    # A plain Qwen3.5 run writes no joint_head_config.json
    (release / "joint_head_config.json").unlink()
    files = setup_model_files(ModelConfig(name=str(release)), tiny.tokenizer(), None)
    files.save(tmp_path / "step_2")
    assert files.config.architectures == tiny.STOCK and not hasattr(files.config, "joint_head_config")
    with pytest.raises(ValueError, match="System One has no strategy"):
        get_strategy_cls(files.config)
    assert not (tmp_path / "step_2" / "joint_head_config.json").exists()


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"data": {"fake": {}}}, "a run without \\[data.system_one\\]"),
        ({"model": {"quantization": {"type": "fp8"}}}, "\\[model.quantization\\]"),
        ({"model": {"lora": {}}}, "\\[model.lora\\]"),
        ({"model": {"init": {"type": "scratch"}}}, "model.init.type = 'scratch'"),
        ({"tokenizer": {"name": "other"}}, "a tokenizer.name other than model.name"),
        ({"eval": {"source": [{"name": "rev", "env": {"taskset": {"id": "harbor"}}}]}, "inference": {}}, "\\[eval\\]"),
    ],
)
def test_sft_refuses_clef_flash_without_what_it_needs(tmp_path, monkeypatch, config, match):
    tiny.write_release(tmp_path / "release")
    # The trainer's setup before the model, without a GPU
    monkeypatch.setattr(sft_train, "setup_torch_distributed", lambda *args, **kwargs: None)
    monkeypatch.setattr(sft_train, "setup_cpu_offload", lambda config: None)
    monkeypatch.setattr(sft_train.monitors, "setup", AsyncMock())
    monkeypatch.setattr(sft_train, "setup_tokenizer", lambda *args: tiny.tokenizer())
    model = {"name": str(tmp_path / "release")} | config.get("model", {})
    config = SFTConfig(**{"data": {"system_one": {}}, **config, "model": model}, output_dir=tmp_path / "run")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        with pytest.raises(ValueError, match=f"Clef-Flash \\(.*\\) does not support {match}$"):
            sft_train.train.__wrapped__(config)
    finally:
        dist.destroy_process_group()


def test_rl_refuses_a_clef_flash_model(tmp_path, monkeypatch):
    tiny.write_release(tmp_path / "release")
    # The trainer's setup before the model files, without a GPU
    monkeypatch.setattr(rl_train, "setup_torch_distributed", lambda *args, **kwargs: None)
    monkeypatch.setattr(rl_train, "setup_cpu_offload", lambda config: None)
    monkeypatch.setattr(rl_train.monitors, "setup", AsyncMock())
    config = TrainerConfig(model=ModelConfig(name=str(tmp_path / "release")), output_dir=tmp_path / "run")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        with pytest.raises(ValueError, match="is Clef-Flash, a pooling model, which trains with SFT only"):
            # Unwrapped, so the error is raised rather than logged and turned into an exit
            rl_train.train.__wrapped__(config)
    finally:
        dist.destroy_process_group()


def test_the_bf16_export_writes_the_release_layout_and_loads_back_and_the_fp8_tools_refuse_it(tmp_path, monkeypatch):
    # An SFT run on the release with one step directory
    release, step_dir = tmp_path / "release", tmp_path / "run" / "checkpoints" / "step_1"
    tiny.write_release(release)
    config_dir = tmp_path / "run" / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    (config_dir / "sft.json").write_text(json.dumps({"model": {"name": str(release)}, "tokenizer": {}}))
    torch.manual_seed(0)
    state = {name: torch.randn(tensor.shape) for name, tensor in tiny.meta_model(release).state_dict().items()}
    dcp.save({"app": {"model": state}}, checkpoint_id=step_dir / "trainer", no_dist=True)
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    tools = ["convert_dcp_to_bf16", "convert_dcp_to_fp8", "convert_bf16_to_fp8"]
    bf16, dcp_fp8, bf16_fp8 = map(importlib.import_module, tools)

    with pytest.raises(ValueError, match="Clef-Flash exports to BF16 only"):
        dcp_fp8.convert(step_dir, block_size=2)
    assert not (step_dir / "weights-FP8").exists()
    output = bf16.convert(step_dir)
    head = load_file(output / "joint_head.safetensors")
    with safe_open(output / "joint_head.safetensors", framework="pt") as file:
        assert file.metadata() == {"format": "pt"}
    assert {tiny.class_name(name) for name in head} == {name for name in state if name.startswith("pooler.head.")}
    for name, tensor in head.items():
        stored = state[tiny.class_name(name)]
        assert tensor.dtype == torch.bfloat16 and tensor.shape == (() if name in SCALARS else stored.shape), name
        assert torch.equal(tensor, stored.bfloat16().reshape(tensor.shape)), name

    # The backbone has the release's names and shards; the head file is outside the index
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == set(json.loads((release / "model.safetensors.index.json").read_text())["weight_map"])
    assert "joint_head.safetensors" not in index.values()
    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == tiny.STOCK and "joint_head_config" not in config
    assert json.loads((output / "joint_head_config.json").read_text()) == tiny.JOINT_HEAD_CONFIG
    assert (output / "processor_config.json").exists() and (output / "tokenizer.json").exists()

    model = tiny.meta_model(output)
    assert type(model) is ClefFlashForJointSchema
    tiny.load_on_cpu(model, output, monkeypatch)
    loaded = model.state_dict()
    assert loaded.keys() == state.keys()
    for name, tensor in state.items():
        assert loaded[name].dtype == torch.bfloat16 and torch.equal(loaded[name], tensor.bfloat16()), name
    assert all(getattr(model.pooler.head, s).shape == () for s in SCALARS) and not (output / "prime").exists()
    assert {name for name, p in model.named_parameters() if not p.requires_grad} == {"lm_head.weight"}

    with pytest.raises(ValueError, match="holds Clef-Flash, which FP8 conversion does not support"):
        bf16_fp8.convert(output, tmp_path / "fp8")
    assert not (tmp_path / "fp8").exists()
    # A head checkpoint whose model name lacks joint_head_config.json
    (release / "joint_head_config.json").unlink()
    with pytest.raises(ValueError, match=r"holds a Clef-Flash joint schema head .* builds Qwen3_5ForCausalLM"):
        bf16.open_checkpoint(step_dir)
