import json
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Callable, cast

import torch
import torch.distributed as dist
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import _get_fqns as get_fqns
from torch.distributed.tensor import DTensor
from transformers.utils import (
    ADAPTER_SAFE_WEIGHTS_NAME,
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
)

from prime_rl.trainer.world import get_world
from prime_rl.utils.distributed import all_gather_bytes
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.trainer.models.conversion_ops import ChunkedConvOp


def load_state_dict_keys(save_dir: Path) -> list[str]:
    """Load only the key names from safetensor files without reading tensor data."""
    keys: list[str] = []
    for safetensor_path in save_dir.glob("*.safetensors"):
        with safe_open(safetensor_path, framework="pt", device="cpu") as f:
            keys.extend(f.keys())
    return keys


def load_state_dict(save_dir: Path) -> dict[str, Tensor]:
    """Load a state dict from a local directory with safetensor files."""
    safetensors_paths = list(save_dir.glob("*.safetensors"))
    state_dict = {}
    for safetensor_path in safetensors_paths:
        with safe_open(safetensor_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    return state_dict


def save_state_dict(
    state_dict: dict[str, Tensor],
    save_dir: Path,
    save_sharded: bool = True,
    adapter: bool = False,
):
    """Save a state dict to a local directory as safetensors."""
    logger = get_logger()
    weights_name = ADAPTER_SAFE_WEIGHTS_NAME if adapter else SAFE_WEIGHTS_NAME
    save_dir.mkdir(parents=True, exist_ok=True)
    if save_sharded:
        filename_pattern = weights_name.replace(".safetensors", "{suffix}.safetensors")
        state_dict_split = split_torch_state_dict_into_shards(
            state_dict,
            filename_pattern=filename_pattern,
        )
        if state_dict_split.is_sharded:
            filenames = state_dict_split.filename_to_tensors.keys()
            logger.debug(f"Saving sharded weights to {len(filenames)} files: ({', '.join(filenames)})")
        else:
            logger.debug(f"Saving unsharded weights to {weights_name}")

        # Save weights (https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/modeling_utils.py#L4252)
        filename_to_tensors = state_dict_split.filename_to_tensors.items()
        for shard_file, tensors in filename_to_tensors:
            shard = {}
            for tensor in tensors:
                assert isinstance(state_dict[tensor], Tensor)
                shard[tensor] = state_dict[tensor].contiguous()
                # delete reference, see https://github.com/huggingface/transformers/pull/34890
                del state_dict[tensor]
            save_file(shard, save_dir / shard_file, metadata={"format": "pt"})
        del state_dict

        # Save index (https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/modeling_utils.py#L4301)
        if state_dict_split.is_sharded:
            index = {
                "metadata": {**state_dict_split.metadata},
                "weight_map": state_dict_split.tensor_to_filename,
            }
            save_index_file = save_dir / SAFE_WEIGHTS_INDEX_NAME
            # Save the index as well
            with open(save_index_file, "w", encoding="utf-8") as f:
                content = json.dumps(index, indent=2, sort_keys=True) + "\n"
                f.write(content)
    else:
        save_file(state_dict, save_dir / weights_name, metadata={"format": "pt"})


LAYER_KEY_PREFIX = re.compile(r"(?:^|\.)layers\.\d+\.")


def convert_checkpoint_by_layer(
    source_dir: Path, target_dir: Path, convert: Callable[[dict[str, Tensor]], dict[str, Tensor]]
) -> None:
    """Convert a safetensors checkpoint one layer at a time and save it to `target_dir`.

    Keys group by their `layers.<i>.` prefix, and the keys outside every layer form one more group. Each group is
    loaded, converted and saved to its own file on its own, so host memory holds about one layer, and `convert` must
    not combine keys of different groups.
    """
    files_by_key: dict[str, Path] = {}
    for path in sorted(source_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            files_by_key.update(dict.fromkeys(f.keys(), path))
    groups: dict[str, list[str]] = defaultdict(list)
    for key in files_by_key:
        match = LAYER_KEY_PREFIX.search(key)
        groups[key[: match.end()] if match else ""].append(key)

    target_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    total_size = 0
    for index, keys in enumerate(groups.values(), start=1):
        keys_by_file: dict[Path, list[str]] = defaultdict(list)
        for key in keys:
            keys_by_file[files_by_key[key]].append(key)
        state_dict = {}
        for path, file_keys in keys_by_file.items():
            with safe_open(path, framework="pt", device="cpu") as f:
                state_dict.update({key: f.get_tensor(key) for key in file_keys})
        state_dict = convert(state_dict)
        if not state_dict:
            continue
        filename = SAFE_WEIGHTS_NAME.replace(".safetensors", f"-{index:05d}-of-{len(groups):05d}.safetensors")
        save_file(
            {key: tensor.contiguous() for key, tensor in state_dict.items()},
            target_dir / filename,
            metadata={"format": "pt"},
        )
        weight_map.update(dict.fromkeys(state_dict, filename))
        total_size += sum(tensor.nbytes for tensor in state_dict.values())
    index_json = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (target_dir / SAFE_WEIGHTS_INDEX_NAME).write_text(json.dumps(index_json, indent=2, sort_keys=True) + "\n")


def convert_state_dict_to_hf(model: nn.Module, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Convert a (possibly rank-partial) training-format state dict to HF hub format.

    Format detection uses the model's full key set, so a partial dict (one rank's
    slice) converts the same way as the full state dict would.
    """
    from prime_rl.trainer.models.base import PreTrainedModelPrimeRL

    full_keys = dict.fromkeys(resolve_fqn(model, key) for key in model.state_dict().keys())
    if isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(full_keys):
        # PrimeRL custom model holding weights in prime format: apply the model's
        # declarative prime->HF conversion chain (renames, expert stack/unstack).
        return model.convert_to_hf(state_dict)
    return state_dict


def resolve_fqn(model: nn.Module, key: str) -> str:
    """Resolve a state-dict key to the parameter's canonical fully-qualified name.

    Strips wrapper prefixes that training composes onto module paths, e.g. with
    ``torch.compile`` the key ``model._orig_mod.layers.0.self_attn.q_proj.weight``
    resolves to ``model.layers.0.self_attn.q_proj.weight`` — the name the tensor
    has in the HF checkpoint.
    """
    fqns = get_fqns(model, key)
    assert len(fqns) == 1
    return next(iter(fqns))


_LAYER_RE = re.compile(r"^(.*?\blayers\.\d+)\.")


def group_by_layer(keys: Iterable[str]) -> dict[str, list[str]]:
    """Group complete decoder layers for conversion, with non-layer keys together."""
    layer_to_keys: dict[str, list[str]] = {}
    for key in keys:
        match = _LAYER_RE.match(key)
        layer_to_keys.setdefault(match.group(1) if match else "", []).append(key)
    return layer_to_keys


def partition_weights(state_dict: dict[str, Tensor], world_size: int, dtype: torch.dtype) -> dict[str, int]:
    """Assign each state-dict key an owner rank, balanced by byte size.

    All keys of one decoder layer share an owner, so per-rank prime->HF conversion
    (which stacks/unstacks tensors within a layer) always sees complete layers.
    """
    key_to_unit: dict[str, str] = {}
    unit_bytes: dict[str, int] = {}
    for key, value in state_dict.items():
        match = _LAYER_RE.match(key)
        unit = match.group(1) if match else ""
        key_to_unit[key] = unit
        itemsize = dtype.itemsize if isinstance(value, DTensor) else value.element_size()
        unit_bytes[unit] = unit_bytes.get(unit, 0) + value.numel() * itemsize
    loads = [0] * world_size
    unit_owner: dict[str, int] = {}
    for unit in sorted(unit_bytes, key=lambda unit: (-unit_bytes[unit], unit)):
        owner = min(range(world_size), key=lambda rank: loads[rank])
        unit_owner[unit] = owner
        loads[owner] += unit_bytes[unit]
    return {key: unit_owner[unit] for key, unit in key_to_unit.items()}


def resolve_wire_dtype(keep_in_fp32: Callable[[str], bool] | None, key: str, default: torch.dtype) -> torch.dtype:
    """The dtype a tensor must travel to the inference engine in."""
    return torch.float32 if keep_in_fp32 is not None and keep_in_fp32(key) else default


def get_chunked_conversion_ops(model: nn.Module, state_dict: dict[str, Tensor]) -> dict[str, "ChunkedConvOp"]:
    """Match chunked conversions to the weights present, including wrapper prefixes, and raise for an unmatched n-gram table."""
    from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
    from prime_rl.trainer.models.conversion_ops import ChunkedConvOp
    from prime_rl.trainer.models.layers.ngram import NGramTable

    if not isinstance(model, PreTrainedModelPrimeRL):
        return {}
    operations = {op.runtime_weight: op for op in model.conversion_chain(model.config) if isinstance(op, ChunkedConvOp)}
    table_weights = {
        resolve_fqn(model, f"{name}.weight") for name, module in model.named_modules() if isinstance(module, NGramTable)
    }
    if not operations and not table_weights:
        return {}
    fqns = {key: resolve_fqn(model, key) for key in state_dict}
    unchunked_table_weights = [key for key, fqn in fqns.items() if fqn in table_weights and fqn not in operations]
    if unchunked_table_weights:
        raise ValueError(
            f"NGramTable weights {unchunked_table_weights} match no ChunkedConvOp in the conversion chain. "
            "Without one, a weight transfer would send each table as a single tensor."
        )
    return {key: operations[fqn] for key, fqn in fqns.items() if fqn in operations}


def gather_weights_parallel(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> dict[str, Tensor]:
    """Gather distributed weights cooperatively, each rank keeping a slice on CPU.

    Every rank participates in the per-tensor all-gathers (a ``full_tensor`` call is
    collective and materializes the full tensor on all ranks anyway), but instead of
    only the master keeping everything, each rank copies its owned slice to CPU —
    so the D2H traffic and the shard writes are split across ranks. The copies are
    plain blocking transfers; no stream-ordering assumptions.

    Parameters the model reports via ``keep_in_fp32_for_weight_transfer`` skip the
    downcast. Those lists exist because the inference engine's kernels require fp32
    for them: vLLM's DeepSeek V4 hyper-connection kernels, for instance, assert
    ``fn``/``base``/``scale`` are fp32, and its loader silently casts a bf16 tensor
    back up rather than failing, so a downcast here shows up as lost mantissa in a
    Sinkhorn normalization rather than as an error.
    """
    keep_in_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", None)
    world = get_world()
    owners = partition_weights(model.state_dict(), world.world_size, dtype)
    partial: dict[str, Tensor] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch.distributed")
        warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed.*")

        for key, value in model.state_dict().items():
            if isinstance(value, DTensor):
                # only gather after the downcast to dtype as it will be faster
                target_dtype = resolve_wire_dtype(keep_in_fp32, key, dtype)
                value = cast(DTensor, value.to(target_dtype)).full_tensor()
            if owners[key] != world.rank:
                continue
            partial[resolve_fqn(model, key)] = value.to("cpu")
        dist.barrier()

    if any(".base_layer." in key or "lora_A" in key or "lora_B" in key for key in partial.keys()):
        raise ValueError("gather_weights_parallel does not support LoRA state dicts")

    return partial


def save_state_dict_parallel(state_dict: dict[str, Tensor], save_dir: Path) -> None:
    """Cooperatively save a rank-partitioned state dict as sharded safetensors.

    Each rank splits its slice into <=5GB shards and writes them under temporary
    names, shard maps are exchanged, and every rank renames its own files into the
    global numbering (non-POSIX shared filesystems cannot reliably rename another
    rank's unpublished writes). Master writes the index last, after the barrier, so
    a complete index implies complete shards.
    """
    logger = get_logger()
    world = get_world()

    # Master-only mkdir + barrier: concurrent mkdir from every rank can re-raise
    # FileExistsError on a parallel FS (EEXIST + stale is_dir()).
    if world.is_master:
        save_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    tmp_pattern = f"tmp-rank{world.rank}{{suffix}}.safetensors"
    split = split_torch_state_dict_into_shards(state_dict, filename_pattern=tmp_pattern)
    local_shards: list[tuple[str, dict[str, int]]] = []
    for tmp_name, tensor_names in split.filename_to_tensors.items():
        if not tensor_names:
            continue
        shard = {name: state_dict[name].contiguous() for name in tensor_names}
        save_file(shard, save_dir / tmp_name, metadata={"format": "pt"})
        local_shards.append((tmp_name, {name: shard[name].nbytes for name in tensor_names}))

    encoded_shards = json.dumps(local_shards, separators=(",", ":")).encode()
    all_shards = [json.loads(payload) for payload in all_gather_bytes(encoded_shards)]
    flat = [(rank, tmp_name, sizes) for rank, shards in enumerate(all_shards) for tmp_name, sizes in shards]

    num_shards = len(flat)
    weight_map: dict[str, str] = {}
    for index, (rank, tmp_name, sizes) in enumerate(flat, start=1):
        if num_shards == 1:
            final_name = SAFE_WEIGHTS_NAME
        else:
            final_name = SAFE_WEIGHTS_NAME.replace(".safetensors", f"-{index:05d}-of-{num_shards:05d}.safetensors")
        for name in sizes:
            weight_map[name] = final_name
        if rank == world.rank:
            (save_dir / tmp_name).rename(save_dir / final_name)
    logger.debug(f"Saved {num_shards} weight shards across {world.world_size} ranks")

    dist.barrier()
    if world.is_master and num_shards > 1:
        total_size = sum(size for _, _, sizes in flat for size in sizes.values())
        index_json = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        with open(save_dir / SAFE_WEIGHTS_INDEX_NAME, "w", encoding="utf-8") as f:
            f.write(json.dumps(index_json, indent=2, sort_keys=True) + "\n")
