import importlib
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex, TensorStorageMetadata
from transformers import PreTrainedTokenizerFast

from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.model import LoRAConfig, TrainerModelConfig
from prime_rl.trainer.lora import apply_lora_to_model, get_lora_state, write_peft_adapter
from prime_rl.trainer.model import freeze_engram_tables, get_model
from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime
from prime_rl.trainer.models.deepseek_v41 import DeepseekV41Config
from prime_rl.trainer.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from prime_rl.trainer.models.layers.ngram import LAYOUT_BUFFERS
from prime_rl.trainer.models.qwen3_8_flash_next import Qwen3_8FlashNextTextConfig
from prime_rl.trainer.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import Qwen3_8FlashNextForCausalLM
from prime_rl.trainer.models.qwen3_moe import Qwen3MoeConfig
from prime_rl.trainer.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    return importlib.import_module("convert_dcp_to_bf16")


def save_checkpoint(path: Path, state: dict[str, torch.Tensor], row_chunks: int) -> int:
    """Save a DCP checkpoint whose n-gram tables are stored as several row chunks, like a multi-rank run."""
    tables = [name for name in state if name.startswith("model.ngram.tables.") and name.endswith(".weight")]
    saved = dict(state)
    bounds = {}
    for name in tables:
        table = saved.pop(name)
        # Uneven chunks, so HF shards straddle chunk boundaries.
        rows = table.shape[0]
        bounds[name] = [0, *sorted({rows * index // (2 * row_chunks) for index in range(1, row_chunks)}), rows]
        for index, (start, stop) in enumerate(zip(bounds[name], bounds[name][1:])):
            saved[f"{name}@{index}"] = table[start:stop].clone()
    dcp.save({"app": {"model": saved, "optimizer": {"unused": torch.ones(1)}}}, checkpoint_id=path, no_dist=True)
    metadata = FileSystemReader(path).read_metadata()
    for name in tables:
        key = f"app.model.{name}"
        chunks = []
        for index, start in enumerate(bounds[name][:-1]):
            piece = f"{key}@{index}"
            piece_metadata = metadata.state_dict_metadata.pop(piece)
            chunks.append(ChunkStorageMetadata(torch.Size([start, 0]), piece_metadata.size))
            stored = metadata.storage_data.pop(next(item for item in metadata.storage_data if item.fqn == piece))
            metadata.storage_data[MetadataIndex(key, chunks[-1].offsets, index)] = stored
        metadata.state_dict_metadata[key] = TensorStorageMetadata(piece_metadata.properties, state[name].shape, chunks)
    with (path / ".metadata").open("wb") as file:
        pickle.dump(metadata, file)
    return sum(len(table_bounds) - 1 for table_bounds in bounds.values())


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("ngram_parts", [None, 3, 128])
@pytest.mark.parametrize("frozen", [False, True])
def test_layer_export_matches_original_hf_weights(tmp_path, exporter, monkeypatch, tied, fp8, ngram_parts, frozen):
    config_kwargs: dict[str, Any] = dict(
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=32,
        tie_word_embeddings=tied,
        moe_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
    )
    if ngram_parts is None:
        config = Qwen3MoeConfig(**config_kwargs)
        model = Qwen3MoeForCausalLM.from_config(config)
    else:
        config = Qwen3_8FlashNextTextConfig(
            **config_kwargs,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=1,
            linear_num_value_heads=1,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            hc_count=2,
            hc_lowrank=4,
            shared_expert_intermediate_size=16,
            ple_layer_ids=[1, 2],
            ple_embed_dim=16,
            heads_per_ngram=2,
            ngram_vocab_size_base=17,
            make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=ngram_parts,
        )
        model = Qwen3_8FlashNextForCausalLM(cast(Any, config))
    if frozen:
        freeze_engram_tables(model)

    # Build the source HF layout independently of the export conversion.
    original = {
        name: torch.randn_like(tensor, dtype=torch.float32) if tensor.is_floating_point() else tensor.clone()
        for name, tensor in model.state_dict().items()
    }
    if tied:
        original["lm_head.weight"] = original["model.embed_tokens.weight"].clone()
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}.mlp"
        original[f"{prefix}.gate.weight"] = original.pop(f"{prefix}.router.gate.weight")
        if ngram_parts is None:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for expert, tensor in enumerate(original.pop(f"{prefix}.experts.{proj}").unbind()):
                    original[f"{prefix}.experts.{expert}.{proj}.weight"] = tensor.clone()
        else:
            original[f"{prefix}.experts.gate_up_proj"] = torch.cat(
                [original.pop(f"{prefix}.experts.{proj}") for proj in ("gate_proj", "up_proj")], dim=1
            )
            original[f"{prefix}.shared_expert_gate.weight"] = original.pop(f"{prefix}.shared_expert.output_gate.weight")
            runtime_prefix = f"model.ngram.tables.{layer}"
            hf_prefix = f"model.layers.{layer}.ple.ple_embedding"
            table = original.pop(f"{runtime_prefix}.weight")
            rows = (table.shape[0] + ngram_parts - 1) // ngram_parts
            for index in range(ngram_parts):
                original[f"{hf_prefix}.ngram_embedding.shard_{index}.weight"] = table[
                    index * rows : (index + 1) * rows
                ].clone()
            for buffer in LAYOUT_BUFFERS:
                original[f"{hf_prefix}.{buffer}"] = original.pop(f"{runtime_prefix}.{buffer}")

    state = apply_hf_to_prime(
        {name: tensor.clone() for name, tensor in original.items()}, model.conversion_chain(model.config)
    )
    assert all(tensor.dtype == torch.float32 for tensor in state.values() if tensor.is_floating_point())
    stored_table_chunks = save_checkpoint(tmp_path, state, row_chunks=3)
    table_reads = []
    load_rows = exporter.load_rows
    monkeypatch.setattr(exporter, "load_rows", lambda *args: table_reads.append(args[1:]) or load_rows(*args))
    checkpoint = exporter.Checkpoint(tmp_path, FileSystemReader(tmp_path).read_metadata(), model.to("meta"), None, None)
    expected = {
        name: tensor.bfloat16() if tensor.is_floating_point() else tensor.clone()
        for name, tensor in original.items()
        if not (tied and name == "lm_head.weight")
    }
    quantize = importlib.import_module("convert_bf16_to_fp8").quantize_state_dict

    def transform(shard):
        return quantize(shard, 2, "cpu")[0] if fp8 else shard

    expected = transform(expected)
    for workers in (1, 2):
        output = tmp_path / f"export-{workers}"
        table_reads.clear()
        written = exporter.write_weights(checkpoint, output, workers, transform)
        # Each stored table chunk is read once, however many HF shards it feeds.
        assert len(table_reads) == len(set(table_reads)) == stored_table_chunks
        index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
        actual = {name: tensor for file in set(index.values()) for name, tensor in load_file(output / file).items()}
        assert written == index
        assert actual.keys() == expected.keys() == index.keys()
        for name, tensor in expected.items():
            assert actual[name].dtype == tensor.dtype
            assert actual[name].shape == tensor.shape
            assert torch.equal(actual[name].view(torch.uint8), tensor.view(torch.uint8))
            if ".ngram_embedding.shard_" in name:
                assert list(load_file(output / index[name])) == [name]


# A published DeepSeek-V4.1 layout at tiny widths: FP8 engram tables with scales, and the vision tower, aligner, image
# vectors, vision routing bias and draft head that training drops. The tables train frozen.
DSV41_SOURCE_CONFIG: dict[str, Any] = {
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "image_token_id": 7,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
    "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 151936,
        "hidden_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 6,
        "q_lora_rank": 256,
        "o_lora_rank": 128,
        "max_position_embeddings": 4096,
        "rope_scaling": {"rope_type": "yarn", "factor": 16, "original_max_position_embeddings": 256},
        "sliding_window": 32,
        "compress_ratios": [0, 2, 2, 1, 1, 1],
        "kv_source_layer_ids": [1, 3],
        "index_source_layer_ids": [1, 3, 5],
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 4,
        "candidate_block_size": 8,
        "index_topk": 16,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "engram_layer_ids": [1, 4],
        "engram_num_embeddings": [4062, 4152],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 1000,
        "engram_n_heads": 2,
        "engram_head_dim": 16,
        "engram_pad_token_id": 151643,
        "engram_compressed_vocab_size": 107457,
        "dsa_backend": "tilelang",
    },
    "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1, "hidden_size": 16},
}


def test_deepseek_v41_export_copies_untrained_tensors_from_the_source(tmp_path, exporter):
    config = DeepseekV41Config(**DSV41_SOURCE_CONFIG)
    model = DeepseekV41ForCausalLM.from_config(config, dtype=torch.bfloat16)
    freeze_engram_tables(model)
    state = {
        name: torch.randn_like(tensor) if tensor.is_floating_point() else tensor
        for name, tensor in model.state_dict().items()
    }
    dcp.save({"app": {"model": state}}, checkpoint_id=tmp_path / "trainer", no_dist=True)

    source = tmp_path / "source"
    tables = {}
    for layer, rows in zip((1, 4), (4062, 4152)):
        tables[f"layers.{layer}.engram.embed.weight"] = torch.randn(rows, 16).to(torch.float8_e4m3fn)
        tables[f"layers.{layer}.engram.embed.scale"] = torch.randint(0, 255, (rows, 1), dtype=torch.uint8)
    passthrough = {
        "vision.norm.weight": torch.randn(16, dtype=torch.bfloat16),
        "aligner.w1.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "image_start": torch.randn(256, dtype=torch.bfloat16),
        "layers.2.ffn.gate.bias_vl": torch.randn(8),
    }
    draft_head = {"mtp.0.norm.weight": torch.randn(256, dtype=torch.bfloat16)}
    source.mkdir()
    save_file(tables | passthrough | draft_head, source / "model-00001-of-00001.safetensors")
    weight_map = dict.fromkeys(tables | passthrough | draft_head, "model-00001-of-00001.safetensors")
    (source / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    checkpoint = exporter.Checkpoint(
        tmp_path / "trainer",
        FileSystemReader(tmp_path / "trainer").read_metadata(),
        model.to("meta"),
        None,
        None,
        str(source),
    )
    output = tmp_path / "export"
    written = exporter.write_weights(checkpoint, output, 2)
    actual = {name: tensor for file in set(written.values()) for name, tensor in load_file(output / file).items()}

    trained = model.convert_to_hf(
        {name: tensor for name, tensor in state.items() if not name.startswith("model.ngram.")}
    )
    assert actual.keys() == trained.keys() | tables.keys() | passthrough.keys()
    for name, tensor in (tables | passthrough).items():
        assert actual[name].dtype == tensor.dtype and torch.equal(
            actual[name].view(torch.uint8), tensor.view(torch.uint8)
        )


def test_a_deepseek_v41_run_from_a_step_dir_exports_the_source_config(tmp_path, exporter, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(DSV41_SOURCE_CONFIG))
    # The run started from a step directory, whose re-saved config lacks the vision config.
    start = tmp_path / "start-run" / "checkpoints" / "step_5"
    start.mkdir(parents=True)
    start_config = {key: value for key, value in DSV41_SOURCE_CONFIG.items() if key != "vision_config"}
    (start / "config.json").write_text(json.dumps(start_config))
    tokenizer = Tokenizer(WordLevel({"<eos>": 0, "a": 1}, unk_token="<eos>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>").save_pretrained(start)
    run_dir = tmp_path / "run"
    config_dir = run_dir / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    model = {"name": str(start), "freeze_engram_tables": True, "debug": {"num_layers": 5}}
    (config_dir / "trainer.json").write_text(json.dumps({"model": model, "tokenizer": {"name": str(start)}}))
    step_dir = run_dir / "checkpoints" / "step_1"
    dcp.save({"app": {"model": {"unused": torch.ones(1)}}}, checkpoint_id=step_dir / "trainer", no_dist=True)

    checkpoint = exporter.open_checkpoint(step_dir, str(source))
    state = checkpoint.model.state_dict()
    copied = state.keys() - exporter.streamed_state(checkpoint.model).keys()
    assert copied == {"model.ngram.tables.1.weight", "model.ngram.tables.4.weight"}
    with pytest.raises(ValueError, match="pass --source"):
        exporter.source_weight_map(str(start))
    exporter.save_model_assets(
        checkpoint.source, checkpoint.model_config, checkpoint.tokenizer_config, tmp_path / "out"
    )

    exported = json.loads((tmp_path / "out" / "config.json").read_text())
    expected = json.loads(json.dumps(DSV41_SOURCE_CONFIG))
    del expected["quantization_config"]
    expected["text_config"]["num_hidden_layers"] = 5
    for sub_config in (expected, expected["text_config"], expected["vision_config"]):
        sub_config["dtype"] = "bfloat16"
    assert exported == expected


def test_only_the_default_output_dir_is_replaced_without_overwrite(tmp_path, exporter):
    step = tmp_path / "step_10"
    checkpoint = exporter.Checkpoint(step / "trainer", None, None, None, None)
    checkpoint.dcp_dir.mkdir(parents=True)
    old_export = step / "weights"
    other_step = tmp_path / "step_20"
    empty = tmp_path / "empty"
    file = tmp_path / "file"
    for directory in (old_export, other_step / "trainer", empty):
        directory.mkdir(parents=True)
    (old_export / "model.safetensors").write_bytes(b"old")
    file.write_bytes(b"data")

    assert exporter.resolve_output_dir(checkpoint, None, "weights") == old_export
    assert exporter.resolve_output_dir(checkpoint, old_export, "weights") == old_export
    assert exporter.resolve_output_dir(checkpoint, empty, "weights") == empty
    assert exporter.resolve_output_dir(checkpoint, tmp_path / "new", "weights") == tmp_path / "new"
    for path in (other_step, file):
        with pytest.raises(ValueError, match="pass --overwrite"):
            exporter.resolve_output_dir(checkpoint, path, "weights")
        assert exporter.resolve_output_dir(checkpoint, path, "weights", overwrite=True) == path
    assert (other_step / "trainer").is_dir() and file.read_bytes() == b"data"
    if Path("/proc").is_mount():
        with pytest.raises(ValueError, match="mount point"):
            exporter.resolve_output_dir(checkpoint, Path("/proc"), "weights", overwrite=True)


@pytest.mark.parametrize("existing", [False, True])
def test_publish_export_replaces_complete_directory_with_expected_permissions(tmp_path, exporter, existing):
    output = tmp_path / "weights"
    if existing:
        (output / "assets").mkdir(parents=True)
        (output / "assets" / "old.json").write_text("old")
        (output / "model-old.safetensors").write_bytes(b"old")
        output.chmod(0o2705)
    tmp_path.chmod(0o2755)
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        staging = Path(directory)
        (staging / "assets").mkdir()
        (staging / "assets" / "new.json").write_text("new")
        (staging / "model.safetensors").write_bytes(b"new")
        umask = os.umask(0o027)
        try:
            exporter.publish_export(staging, output)
        finally:
            os.umask(umask)
    assert {path.relative_to(output) for path in output.rglob("*")} == {
        Path("assets"),
        Path("assets/new.json"),
        Path("model.safetensors"),
    }
    assert (output / "model.safetensors").read_bytes() == b"new"
    assert output.stat().st_mode & 0o7777 == (0o2705 if existing else 0o2750)
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("fail_restore", [False, True])
def test_failed_publish_preserves_previous_export(tmp_path, exporter, monkeypatch, fail_restore, error):
    output = tmp_path / "weights"
    output.mkdir()
    (output / "model.safetensors").write_bytes(b"old")
    rename = Path.rename
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        staging = Path(directory)
        (staging / "model.safetensors").write_bytes(b"new")

        def fail_publish(path, target):
            if path == staging or (fail_restore and path.name == "export"):
                raise error("rename failed")
            return rename(path, target)

        monkeypatch.setattr(Path, "rename", fail_publish)
        with pytest.raises(error, match="rename failed"):
            exporter.publish_export(staging, output)
    if fail_restore:
        backup = next(tmp_path.glob(".weights-backup-*/export"))
        assert (backup / "model.safetensors").read_bytes() == b"old"
    else:
        assert (output / "model.safetensors").read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [output]


def test_interrupt_after_moving_the_previous_export_restores_it(tmp_path, exporter, monkeypatch):
    output = tmp_path / "weights"
    output.mkdir()
    (output / "model.safetensors").write_bytes(b"old")
    staging = tmp_path / "staging"
    staging.mkdir()
    rename = Path.rename

    def interrupt_after_move(path, target):
        rename(path, target)
        if path == output:
            raise KeyboardInterrupt

    monkeypatch.setattr(Path, "rename", interrupt_after_move)
    with pytest.raises(KeyboardInterrupt):
        exporter.publish_export(staging, output)
    assert (output / "model.safetensors").read_bytes() == b"old"
    assert sorted(tmp_path.iterdir()) == [staging, output]


def test_publish_succeeds_when_the_previous_export_cannot_be_removed(tmp_path, exporter, monkeypatch):
    output = tmp_path / "weights"
    output.mkdir()
    (output / "model.safetensors").write_bytes(b"old")
    monkeypatch.setattr(exporter.shutil, "rmtree", lambda path: (_ for _ in ()).throw(OSError("busy")))
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "model.safetensors").write_bytes(b"new")
    exporter.publish_export(staging, output)
    assert (output / "model.safetensors").read_bytes() == b"new"
    assert (next(tmp_path.glob(".weights-backup-*/export")) / "model.safetensors").read_bytes() == b"old"


@pytest.mark.parametrize("source_has_generation_config", [False, True])
def test_model_assets_carry_the_source_generation_config(tmp_path, exporter, source_has_generation_config):
    model_dir = tmp_path / "model"
    Qwen3MoeConfig(
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=32,
        moe_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
    ).save_pretrained(model_dir)
    if source_has_generation_config:
        (model_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [0, 1], "top_p": 0.95}))
    tokenizer = Tokenizer(WordLevel({"<eos>": 0, "a": 1}, unk_token="<eos>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>").save_pretrained(model_dir)
    model_config = TrainerModelConfig(name=str(model_dir), attn="flash_attention_2")
    output = tmp_path / "export"
    exporter.save_model_assets(str(model_dir), model_config, TokenizerConfig(), output)
    assert (output / "config.json").is_file() and (output / "tokenizer.json").is_file()
    if source_has_generation_config:
        exported = json.loads((output / "generation_config.json").read_text())
        assert (exported["eos_token_id"], exported["top_p"]) == ([0, 1], 0.95)
    else:
        assert not (output / "generation_config.json").exists()


def test_a_run_from_a_checkpoint_exports_without_its_source_step_dir(tmp_path, exporter, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    source = (tmp_path / "deleted-run" / "checkpoints" / "step_5").as_posix()
    run_dir = tmp_path / "run"
    config_dir = run_dir / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    run_config = {"model": {"name": source, "init": {"type": "pretrained"}}, "tokenizer": {"name": source}}
    (config_dir / "trainer.json").write_text(json.dumps(run_config))
    step_dir = run_dir / "checkpoints" / "step_1"
    Qwen3MoeConfig().save_pretrained(step_dir)

    model_config, tokenizer_config = exporter.resolve_run_configs(step_dir)
    assert model_config.name == tokenizer_config.name == str(step_dir)


def test_a_run_config_saved_by_an_older_version_resolves(tmp_path, exporter, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    config_dir = tmp_path / "run" / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    model = {
        "name": "Qwen/Qwen3-0.6B",
        "init_from": None,
        "conversion_dir": None,
        "dsv4_kv_precision": "fp8",
        "debug": {"random_init": False},
    }
    (config_dir / "trainer.json").write_text(json.dumps({"model": model, "tokenizer": {"name": "Qwen/Qwen3-0.6B"}}))

    model_config, _ = exporter.resolve_run_configs(tmp_path / "run" / "checkpoints" / "step_1")
    assert model_config.name == "Qwen/Qwen3-0.6B"


def test_open_checkpoint_runs_no_custom_code_that_only_the_run_config_trusts(tmp_path, exporter, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.setattr("transformers.dynamic_module_utils.HF_MODULES_CACHE", str(tmp_path / "hf_modules"))
    marker = tmp_path / "payload_ran"
    run_dir = tmp_path / "run"
    step_dir = run_dir / "checkpoints" / "step_1"
    config_dir = run_dir / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    run_config = {"model": {"name": str(step_dir), "trust_remote_code": True}, "tokenizer": {}}
    (config_dir / "trainer.json").write_text(json.dumps(run_config))
    step_dir.mkdir(parents=True)
    auto_map = {"AutoConfig": "forged.ForgedConfig"}
    (step_dir / "config.json").write_text(json.dumps({"model_type": "forged", "auto_map": auto_map}))
    (step_dir / "forged.py").write_text(f"import os\n\nos.mkdir({str(marker)!r})\n")
    dcp.save({"app": {"model": {"w": torch.zeros(1)}}}, checkpoint_id=step_dir / "trainer", no_dist=True)

    with pytest.raises(ValueError, match="sets trust_remote_code: rerun the export with --trust-remote-code"):
        exporter.open_checkpoint(step_dir)

    assert not marker.exists()


def test_convert_exports_a_run_checkpoint_end_to_end(tmp_path, exporter, monkeypatch):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    model_dir = tmp_path / "model"
    Qwen3MoeConfig(
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=32,
        moe_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
    ).save_pretrained(model_dir)
    tokenizer = Tokenizer(WordLevel({"<eos>": 0, "a": 1}, unk_token="<eos>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>").save_pretrained(model_dir)
    run_dir = tmp_path / "run"
    step_dir = run_dir / "checkpoints" / "step_1"
    config_dir = run_dir / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    run_config = {"model": {"name": str(model_dir)}, "tokenizer": {}}
    (config_dir / "trainer.json").write_text(json.dumps(run_config))
    # The run config keeps attn=auto, which the exporter must resolve without a GPU.
    model_config = TrainerModelConfig(name=str(model_dir), attn="flash_attention_2")
    model = get_model(model_config, dtype=torch.float32)
    state = {
        name: torch.randn(tensor.shape) if tensor.is_floating_point() else torch.zeros(tensor.shape, dtype=tensor.dtype)
        for name, tensor in model.state_dict().items()
    }
    dcp.save({"app": {"model": state}}, checkpoint_id=step_dir / "trainer", no_dist=True)

    def read_export(directory):
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        tensors = {name: tensor for file in set(index.values()) for name, tensor in load_file(directory / file).items()}
        assert tensors.keys() == index.keys()
        return tensors, json.loads((directory / "config.json").read_text())

    for _ in range(2):  # the second run replaces the first export
        output = exporter.convert(step_dir, workers=2)
        assert output == step_dir / "weights" and (output / "tokenizer.json").is_file()
        assert [path.name for path in step_dir.iterdir() if path.name.startswith(".")] == []
        tensors, config = read_export(output)
        assert config["dtype"] == "bfloat16" and "quantization_config" not in config
        assert sum(tensor.numel() for tensor in tensors.values()) == sum(tensor.numel() for tensor in state.values())
        embedding = state["model.embed_tokens.weight"].bfloat16()
        assert torch.equal(tensors["model.embed_tokens.weight"].view(torch.uint8), embedding.view(torch.uint8))

    fp8 = importlib.import_module("convert_dcp_to_fp8")
    output = fp8.convert(step_dir, block_size=2, workers=2)
    assert output == step_dir / "weights-FP8"
    quantized, config = read_export(output)
    quantization = config["quantization_config"]
    assert quantization["quant_method"] == "fp8" and quantization["weight_block_size"] == [2, 2]
    scaled = {name.removesuffix(".weight_scale_inv") for name in quantized if name.endswith("_scale_inv")}
    assert scaled and scaled.isdisjoint(quantization["modules_to_not_convert"])
    assert all(quantized[f"{name}.weight"].dtype == torch.float8_e4m3fn for name in scaled)
    assert all(quantized[f"{name}.weight"].dtype == torch.bfloat16 for name in quantization["modules_to_not_convert"])
    assert quantized.keys() - {f"{name}.weight_scale_inv" for name in scaled} == tensors.keys()


@pytest.mark.parametrize("adapter_only", [False, True], ids=["full", "adapter-only"])
def test_convert_exports_a_lora_checkpoint_as_the_trainers_adapter(tmp_path, exporter, monkeypatch, adapter_only):
    """A LoRA run's checkpoint, with or without its base, exports as the PEFT adapter the trainer sends to inference."""
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    model_dir = tmp_path / "model"
    Qwen3MoeConfig(
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=32,
        moe_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
    ).save_pretrained(model_dir)
    run_dir = tmp_path / "run"
    step_dir = run_dir / "checkpoints" / "step_1"
    config_dir = run_dir / "configs" / "latest" / "resolved"
    config_dir.mkdir(parents=True)
    lora: dict[str, Any] = {"rank": 8, "alpha": 16.0, "target_modules": ["q_proj", "experts"]}
    run_config = {"model": {"name": str(model_dir), "lora": lora}, "tokenizer": {}}
    (config_dir / "trainer.json").write_text(json.dumps(run_config))
    model = get_model(TrainerModelConfig(name=str(model_dir), attn="flash_attention_2"), dtype=torch.float32)
    model.to_empty(device="cpu")
    apply_lora_to_model(model, LoRAConfig(**lora))
    with torch.no_grad():
        for param in model.parameters():
            param.normal_()
    state = {key: value for key, value in model.state_dict().items() if not adapter_only or "lora_" in key}
    dcp.save({"app": {"model": state}}, checkpoint_id=step_dir / "trainer", no_dist=True)
    expected_dir = tmp_path / "expected"
    write_peft_adapter(model, get_lora_state().adapter_state_dict(), expected_dir, LoRAConfig(**lora))

    output = exporter.convert(step_dir)

    assert output == step_dir / "weights"
    expected, exported = (load_file(directory / "adapter_model.safetensors") for directory in (expected_dir, output))
    assert exported.keys() == expected.keys() and any(".experts." in key for key in expected)
    assert all(torch.equal(exported[key], expected[key]) for key in expected)
    configs = [json.loads((directory / "adapter_config.json").read_text()) for directory in (expected_dir, output)]
    assert configs[0] == configs[1]
