"""Export DCP checkpoints as layer-parallel BF16 HF weights on CPU, or a LoRA run's checkpoint as its PEFT adapter."""

import argparse
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.checkpoint import FileSystemReader, Metadata
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex
from torch.distributed.checkpoint.planner import LoadPlan
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from transformers.utils import CONFIG_NAME, SAFE_WEIGHTS_INDEX_NAME, cached_file

from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.ckpt import load_generation_config
from prime_rl.trainer.dcp_safety import SafeFileSystemReader, SafeLoadPlanner
from prime_rl.trainer.lora import apply_lora_to_model, get_lora_state, write_peft_adapter
from prime_rl.trainer.model import freeze_engram_tables, get_model, setup_tokenizer
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.conversion_ops import ChunkedConvOp, Passthrough
from prime_rl.trainer.vlm import setup_processor
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import get_config_dir, has_step_dir_name
from prime_rl.utils.weights import (
    convert_state_dict_to_hf,
    drop_frozen_ngram_tables,
    get_chunked_conversion_ops,
    group_by_layer,
    resolve_wire_dtype,
)

RUN_CONFIG_NAMES = ("trainer.json", "sft.json", "pretrain.json")


def resolve_dcp_dir(ckpt_dir: Path) -> Path:
    for directory in (ckpt_dir / "trainer", ckpt_dir):
        if (directory / ".metadata").exists():
            return directory
    raise FileNotFoundError(f"No DCP checkpoint found at {ckpt_dir}")


def resolve_run_configs(
    step_dir: Path, *, trust_remote_code: bool = False
) -> tuple[TrainerModelConfig, TokenizerConfig]:
    logger = get_logger()
    config_dir = get_config_dir(step_dir.parent.parent)
    for name in RUN_CONFIG_NAMES:
        path = config_dir / name
        if path.exists():
            logger.info(f"Reading model config from {path}")
            config = json.loads(path.read_text())
            model, tokenizer = config["model"], config["tokenizer"]
            # A run started from a checkpoint step directory, which may be gone; this step directory holds copies of
            # its config.json and tokenizer.
            if has_step_dir_name(model["name"]) and (step_dir / "config.json").exists():
                if tokenizer.get("name") == model["name"]:
                    tokenizer["name"] = str(step_dir)
                model["name"] = str(step_dir)
            # Where the weights started does not change the model, and older versions name it otherwise (init_from,
            # debug.random_init, init types hf and ckpt).
            # TODO(0.14.0): pop "init" only. It exports runs saved before [model.init].
            for key in ("init", "init_from"):
                model.pop(key, None)
            model.get("debug", {}).pop("random_init", None)
            # TODO(0.17.0): remove. It exports runs whose saved config still holds model.conversion_dir or
            # model.dsv4_kv_precision.
            model.pop("conversion_dir", None)
            model.pop("dsv4_kv_precision", None)
            if not trust_remote_code and (model.get("trust_remote_code") or tokenizer.get("trust_remote_code")):
                raise ValueError(
                    f"The run config {path} sets trust_remote_code: rerun the export with --trust-remote-code to run "
                    "the model's custom code"
                )
            model["trust_remote_code"] = tokenizer["trust_remote_code"] = trust_remote_code
            return TrainerModelConfig(**model), TokenizerConfig(**tokenizer)
    raise FileNotFoundError(f"No resolved run config ({' or '.join(RUN_CONFIG_NAMES)}) found under {config_dir}")


def check_not_lora(model_config: TrainerModelConfig, metadata: Metadata) -> None:
    if model_config.lora is not None:
        raise ValueError(
            "LoRA checkpoints have no full weights to export: export the adapter with tools/convert_dcp_to_bf16.py"
        )
    lora_keys = [
        key for key in metadata.state_dict_metadata if "lora_A" in key or "lora_B" in key or ".base_layer." in key
    ]
    if lora_keys:
        raise ValueError(f"LoRA weights found in the checkpoint: {lora_keys[:3]}")


@dataclass
class Checkpoint:
    dcp_dir: Path
    metadata: Metadata
    model: nn.Module
    model_config: TrainerModelConfig
    tokenizer_config: TokenizerConfig
    source: str | None = None


class MetadataReader(FileSystemReader):
    """Reuse the checkpoint metadata for every layer."""

    def __init__(self, path: Path, metadata: Metadata):
        super().__init__(path)
        self.metadata = metadata

    def read_metadata(self, *args, **kwargs) -> Metadata:
        return self.metadata


class RowSlicePlanner(SafeLoadPlanner):
    """Read a row interval directly into a shard-sized CPU tensor."""

    def __init__(self, start: int):
        super().__init__(flatten_state_dict=False)
        self.start = start

    def create_local_plan(self) -> LoadPlan:
        assert self.metadata is not None
        items = []
        for key, tensor in self.state_dict.items():
            chunk = ChunkStorageMetadata(torch.Size([self.start, *([0] * (tensor.ndim - 1))]), tensor.size())
            items.extend(create_read_items_for_chunk_list(key, self.metadata.state_dict_metadata[key], [chunk]))
        return LoadPlan(items)

    def lookup_tensor(self, index: MetadataIndex) -> Tensor:
        return self.state_dict[index.fqn]


def open_checkpoint(
    ckpt_dir: Path, source: str | None = None, *, trust_remote_code: bool = False, lora: bool = False
) -> Checkpoint:
    """Read a checkpoint's metadata and build its model on the meta device. ``lora`` accepts a LoRA run's checkpoint
    and applies its adapters to the model."""
    logger = get_logger()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("CPU export requires one process; use --workers instead of torchrun")
    dcp_dir = resolve_dcp_dir(ckpt_dir)
    metadata = SafeFileSystemReader(dcp_dir).read_metadata()
    model_config, tokenizer_config = resolve_run_configs(dcp_dir.parent, trust_remote_code=trust_remote_code)
    if not lora or model_config.lora is None:
        check_not_lora(model_config, metadata)
    if model_config.attn == "auto":
        # attn=auto resolves on the training GPU; any flash backend builds the same meta model.
        model_config.attn = "flash_attention_2"
    # cudnn_flashmla and fp8 KV check the local GPU at model init; the meta model does not run them.
    model_config.dsa_backend = "tilelang"
    model_config.kv_precision = "bf16"
    logger.info(f"Building {model_config.name} on the meta device for its conversion rules")
    model = get_model(model_config, dtype=torch.bfloat16)
    if model_config.freeze_engram_tables:
        freeze_engram_tables(model)
    if model_config.lora is not None:
        apply_lora_to_model(model, model_config.lora)
    return Checkpoint(dcp_dir, metadata, model, model_config, tokenizer_config, source or model_config.name)


def streamed_state(model: nn.Module) -> dict[str, Tensor]:
    """The weights the export reads from the checkpoint: all but the frozen n-gram tables no chunked conversion
    streams, which inference loads in the source's format (DeepSeek-V4.1's fp8 tables)."""
    state = model.state_dict()
    chain = model.conversion_chain(model.config) if isinstance(model, PreTrainedModelPrimeRL) else []
    chunked = {op.runtime_weight for op in chain if isinstance(op, ChunkedConvOp)}
    trained = drop_frozen_ngram_tables(model, state)
    return {key: value for key, value in state.items() if key in trained or key in chunked}


def get_layers(model: nn.Module) -> list[list[str]]:
    """Group ordinary weights by decoder layer, excluding tied heads, chunked tables and tables copied from the source."""
    state = streamed_state(model)
    chunked = get_chunked_conversion_ops(model, state)
    keys = [key for key in state if key not in chunked]
    # The trainer ties the head on the top-level config flag, so the export must drop it on the same one.
    if getattr(model.config, "tie_word_embeddings", False):
        keys = [key for key in keys if key != "lm_head.weight"]
    return list(group_by_layer(keys).values())


def source_weight_map(source: str) -> dict[str, str]:
    index = cached_file(source, SAFE_WEIGHTS_INDEX_NAME, _raise_exceptions_for_missing_entries=False)
    if index is None:
        raise ValueError(
            f"{source} has no {SAFE_WEIGHTS_INDEX_NAME}; pass --source with the HF checkpoint the run started from"
        )
    return json.loads(Path(index).read_text())["weight_map"]


def source_groups(checkpoint: Checkpoint) -> list[list[str]]:
    """Source tensors the export copies unchanged: one group per frozen n-gram table the checkpoint does not stream
    (with any scales stored beside it), then every key a Passthrough conversion names."""
    model = checkpoint.model
    state = model.state_dict()
    frozen = sorted(state.keys() - streamed_state(model).keys())
    chain = model.conversion_chain(model.config) if isinstance(model, PreTrainedModelPrimeRL) else []
    passthrough = [op for op in chain if isinstance(op, Passthrough)]
    if not frozen and not passthrough:
        return []
    assert checkpoint.source is not None
    weight_map = source_weight_map(checkpoint.source)
    groups = []
    for key in frozen:
        hf_keys = convert_state_dict_to_hf(model, {key: state[key]})
        prefixes = tuple(name.rsplit(".", 1)[0] + "." for name in hf_keys)
        group = sorted(name for name in weight_map if name.startswith(prefixes))
        if not group:
            raise ValueError(
                f"{checkpoint.source} holds no {', '.join(hf_keys)} for the frozen n-gram table {key}; "
                "pass --source with the HF checkpoint the run started from"
            )
        groups.append(group)
    copied = sorted(name for name in weight_map if any(op.matches(name) for op in passthrough))
    return groups + [copied] if copied else groups


def export_dtype(checkpoint: Checkpoint, key: str) -> torch.dtype:
    stored_dtype = checkpoint.metadata.state_dict_metadata[f"app.model.{key}"].properties.dtype
    if not stored_dtype.is_floating_point or key.endswith("mlp.router.selection_bias"):
        return stored_dtype
    model = checkpoint.model
    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer if isinstance(model, PreTrainedModelPrimeRL) else None
    return resolve_wire_dtype(keep_in_fp32, key, torch.bfloat16)


def load_layer(checkpoint: Checkpoint, keys: list[str]) -> dict[str, Tensor]:
    """Load one decoder layer from the checkpoint on CPU and convert it to HF format."""
    model = checkpoint.model
    skeleton = model.state_dict()
    state_dict = {key: torch.empty(skeleton[key].shape, dtype=export_dtype(checkpoint, key)) for key in keys}
    dcp_load(
        {"app": {"model": state_dict}},
        storage_reader=MetadataReader(checkpoint.dcp_dir, checkpoint.metadata),
        planner=SafeLoadPlanner(),
        no_dist=True,
    )
    return convert_state_dict_to_hf(model, state_dict)


def load_adapter(checkpoint: Checkpoint) -> dict[str, Tensor]:
    """A LoRA checkpoint's adapter in its stored dtype, keyed and laid out as the trainer sends it to inference."""
    model = checkpoint.model
    stored = checkpoint.metadata.state_dict_metadata
    state_dict = {
        name: torch.empty(param.shape, dtype=stored[f"app.model.{name}"].properties.dtype)
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
    dcp_load(
        {"app": {"model": state_dict}},
        storage_reader=MetadataReader(checkpoint.dcp_dir, checkpoint.metadata),
        planner=SafeLoadPlanner(),
        no_dist=True,
    )
    for name, tensor in state_dict.items():
        module_name, _, param_name = name.rpartition(".")
        setattr(model.get_submodule(module_name), param_name, nn.Parameter(tensor, requires_grad=False))
    return get_lora_state().adapter_state_dict()


def stored_row_ranges(checkpoint: Checkpoint, key: str) -> list[tuple[int, int]]:
    """Split a tensor's rows at every stored chunk boundary, so each range reads whole chunks."""
    chunks = checkpoint.metadata.state_dict_metadata[f"app.model.{key}"].chunks
    bounds = sorted({bound for chunk in chunks for bound in (chunk.offsets[0], chunk.offsets[0] + chunk.sizes[0])})
    return list(zip(bounds, bounds[1:]))


def load_rows(checkpoint: Checkpoint, key: str, start: int, stop: int) -> Tensor:
    metadata = checkpoint.metadata.state_dict_metadata[f"app.model.{key}"]
    tensor = torch.empty((stop - start, *metadata.size[1:]), dtype=export_dtype(checkpoint, key))
    dcp_load(
        {f"app.model.{key}": tensor},
        storage_reader=MetadataReader(checkpoint.dcp_dir, checkpoint.metadata),
        planner=RowSlicePlanner(start),
        no_dist=True,
    )
    return tensor


def write_weights(
    checkpoint: Checkpoint,
    output_dir: Path,
    workers: int,
    transform: Callable[[dict[str, Tensor]], dict[str, Tensor]] = lambda shard: shard,
) -> dict[str, str]:
    """Write decoder layers, streamed table shards and copied source tensors, then return their completed index."""
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = get_layers(checkpoint.model)
    skeleton = checkpoint.model.state_dict()
    chunked = get_chunked_conversion_ops(checkpoint.model, streamed_state(checkpoint.model))
    groups = source_groups(checkpoint)
    num_shards = len(layers) + sum(op.shard_count for op in chunked.values()) + len(groups)

    def write_shard(index: int, shard: dict[str, Tensor]) -> tuple[str, dict[str, int]]:
        name = f"model-{index:05d}-of-{num_shards:05d}.safetensors"
        shard = transform(shard)
        save_file(
            {key: tensor.contiguous() for key, tensor in shard.items()}, output_dir / name, metadata={"format": "pt"}
        )
        return name, {key: tensor.nbytes for key, tensor in shard.items()}

    def write_layer(index: int, keys: list[str]) -> tuple[str, dict[str, int]]:
        return write_shard(index, load_layer(checkpoint, keys))

    def write_source(index: int, keys: list[str]) -> tuple[str, dict[str, int]]:
        assert checkpoint.source is not None
        weight_map = source_weight_map(checkpoint.source)
        shard = {}
        for file in sorted({weight_map[key] for key in keys}):
            path = cached_file(checkpoint.source, file)
            assert path is not None
            with safe_open(path, framework="pt") as source:
                shard.update({key: source.get_tensor(key) for key in keys if weight_map[key] == file})
        return write_shard(index, shard)

    def write_table(key: str, op: ChunkedConvOp, index: int) -> list[tuple[str, dict[str, int]]]:
        # DCP reads a stored chunk in full to serve any of its rows, so read each
        # chunk once and slice the HF shards, which arrive in row order, from it.
        row_ranges = stored_row_ranges(checkpoint, key)
        loaded: dict[tuple[int, int], Tensor] = {}

        def resolve_rows(weight: Tensor, start: int, stop: int) -> Tensor:
            parts = []
            for row_range in row_ranges:
                first, last = row_range
                if last <= start:
                    loaded.pop(row_range, None)
                elif first < stop:
                    if row_range not in loaded:
                        loaded[row_range] = load_rows(checkpoint, key, first, last)
                    parts.append(loaded[row_range][max(start, first) - first : min(stop, last) - first])
            if not parts:
                return torch.empty((0, *weight.shape[1:]), dtype=export_dtype(checkpoint, key))
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        shards = []
        for offset, packet in enumerate(op.iter_prime_to_hf(skeleton[key], resolve_rows)):
            assert packet is not None
            shards.append(write_shard(index + offset, packet))
            del packet  # a view of its chunk, which must be free before the next chunk loads
        return shards

    with ThreadPoolExecutor(max_workers=workers) as pool:
        shards = list(pool.map(write_layer, range(1, len(layers) + 1), layers))
        table_indices = []
        next_index = len(layers) + 1
        for op in chunked.values():
            table_indices.append(next_index)
            next_index += op.shard_count
        for table_shards in pool.map(write_table, chunked, chunked.values(), table_indices):
            shards.extend(table_shards)
        shards.extend(pool.map(write_source, range(next_index, next_index + len(groups)), groups))

    weight_map = {key: name for name, sizes in shards for key in sizes}
    total_size = sum(sum(sizes.values()) for _, sizes in shards)
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (output_dir / SAFE_WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return weight_map


def _export_config(config: dict) -> None:
    config.pop("torch_dtype", None)
    config["dtype"] = "bfloat16"
    config.pop("quantization_config", None)
    for value in config.values():
        if isinstance(value, dict) and "model_type" in value:
            _export_config(value)


def save_model_assets(
    source: str, model_config: TrainerModelConfig, tokenizer_config: TokenizerConfig, output_dir: Path
) -> None:
    """Save model config, generation config, processor and tokenizer next to the weights."""
    # The source's own config: the trainer's config class drops what it does not model (DeepSeek-V4.1's
    # vision_config) and rewrites what it does (rope_scaling).
    config_path = cached_file(source, CONFIG_NAME)
    assert config_path is not None
    config = json.loads(Path(config_path).read_text())
    _export_config(config)
    if model_config.debug.num_layers is not None:
        text_config = config.get("text_config", config)
        text_config["num_hidden_layers"] = min(model_config.debug.num_layers, text_config["num_hidden_layers"])
        if text_config.get("layer_types") is not None:
            text_config["layer_types"] = text_config["layer_types"][: text_config["num_hidden_layers"]]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    generation_config = load_generation_config(model_config.name)
    if generation_config is not None:
        generation_config.to_json_file(output_dir / "generation_config.json")
    # Processor first: it saves its own (unmodified) tokenizer, which the configured
    # tokenizer (pad token, custom chat template) must override.
    processor = setup_processor(model_config)
    if processor is not None:
        processor.save_pretrained(output_dir)
    if tokenizer_config.name is None:
        tokenizer_config = tokenizer_config.model_copy(update={"name": model_config.name})
    setup_tokenizer(tokenizer_config, model_config.name).save_pretrained(output_dir)
    if Path(model_config.name).is_dir():
        for path in Path(model_config.name).glob("*.py"):
            shutil.copyfile(path, output_dir / path.name)


def publish_export(staging_dir: Path, output_dir: Path) -> None:
    """Replace a complete export, restoring the old directory if publication fails or is interrupted."""
    logger = get_logger()
    umask = os.umask(0)
    os.umask(umask)
    # Keep the old export's mode, or the umask default plus any setgid bit inherited from the parent.
    if output_dir.is_dir():
        mode = output_dir.stat().st_mode & 0o7777
    else:
        mode = (0o777 & ~umask) | (staging_dir.stat().st_mode & stat.S_ISGID)
    staging_dir.chmod(mode)
    if not output_dir.exists():
        staging_dir.rename(output_dir)
        return
    backup_parent = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-backup-", dir=output_dir.parent))
    backup_dir = backup_parent / "export"
    try:
        output_dir.rename(backup_dir)
        staging_dir.rename(output_dir)
    except BaseException:
        # An interrupt can land after either rename: put the previous export
        # back unless the new one is already in place.
        if backup_dir.exists() and not output_dir.exists():
            backup_dir.rename(output_dir)
        if not backup_dir.exists():
            backup_parent.rmdir()
        raise
    try:
        shutil.rmtree(backup_parent)
    except OSError as error:
        logger.warning(f"Published {output_dir}, but could not remove the previous export at {backup_parent}: {error}")


def resolve_output_dir(checkpoint: Checkpoint, output_dir: Path | None, name: str, overwrite: bool = False) -> Path:
    """Pick the export directory; only the default one may replace existing content without ``overwrite``."""
    default_dir = checkpoint.dcp_dir.parent / name
    output_dir = Path(output_dir) if output_dir is not None else default_dir
    source = checkpoint.dcp_dir.resolve()
    if output_dir.resolve() == source or output_dir.resolve() in source.parents:
        raise ValueError("The export directory must not contain the source checkpoint")
    is_empty_dir = output_dir.is_dir() and not any(output_dir.iterdir())
    if output_dir.exists() and not is_empty_dir and output_dir.resolve() != default_dir.resolve() and not overwrite:
        raise ValueError(f"{output_dir} exists and is not the default export dir; pass --overwrite to replace it")
    if output_dir.is_mount():
        raise ValueError(f"{output_dir} is a mount point and cannot be replaced; export to a directory inside it")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(output_dir.parent, os.W_OK | os.X_OK):
        raise PermissionError(f"The export is staged in {output_dir.parent}, which is not writable")
    return output_dir


def convert(
    ckpt_dir: Path,
    output_dir: Path | None = None,
    *,
    workers: int = 1,
    overwrite: bool = False,
    source: str | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Export a full trainer checkpoint with CPU streaming only, or a LoRA run's checkpoint as its PEFT adapter."""
    logger = get_logger()
    checkpoint = open_checkpoint(ckpt_dir, source, trust_remote_code=trust_remote_code, lora=True)
    output_dir = resolve_output_dir(checkpoint, output_dir, "weights", overwrite)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as directory:
        staging_dir = Path(directory)
        if (lora := checkpoint.model_config.lora) is not None:
            logger.info(f"Reading the LoRA adapter from {checkpoint.dcp_dir} on CPU")
            write_peft_adapter(checkpoint.model, load_adapter(checkpoint), staging_dir, lora)
        else:
            logger.info(f"Saving model assets to {staging_dir}")
            assert checkpoint.source is not None
            save_model_assets(checkpoint.source, checkpoint.model_config, checkpoint.tokenizer_config, staging_dir)
            logger.info(f"Reading model tensors from {checkpoint.dcp_dir} on CPU")
            write_weights(checkpoint, staging_dir, workers)
        publish_export(staging_dir, output_dir)
    logger.info(f"Done: {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "ckpt_dir", type=Path, help="the DCP checkpoint (<run>/checkpoints/step_{n} or .../step_{n}/trainer)"
    )
    parser.add_argument("output_dir", type=Path, nargs="?", default=None, help="default: <step_dir>/weights")
    parser.add_argument(
        "--workers", type=int, default=1, help="decoder layers or n-gram tables loaded and written at once (default: 1)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing non-default output_dir and everything in it"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="HF checkpoint (dir or repo) to copy untrained tensors from, e.g. frozen n-gram tables (default: the run's model)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="run custom code that the model or tokenizer names (default: off, whatever the run config sets)",
    )
    args = parser.parse_args()
    setup_logger("info")
    convert(
        args.ckpt_dir,
        args.output_dir,
        workers=args.workers,
        overwrite=args.overwrite,
        source=args.source,
        trust_remote_code=args.trust_remote_code,
    )


if __name__ == "__main__":
    main()
