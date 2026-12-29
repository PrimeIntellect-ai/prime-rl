import atexit
import bisect
import copy
import gc
import io
import json
import math
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import obstore
import torch
from obstore.exceptions import NotFoundError
from obstore.store import ObjectStore, from_url
from torch import nn
from torch.distributed.checkpoint import DefaultSavePlanner, FileSystemWriter, StorageReader
from torch.distributed.checkpoint.filesystem import DEFAULT_SUFFIX, FileSystem, _StoragePrefix
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta
from torch.distributed.checkpoint.planner import SavePlan, SavePlanner, WriteItem
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _get_fqns,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.storage import StorageWriter, WriteResult
from torch.distributed.tensor import DTensor, Shard
from torch.nn import Module
from torch.optim.optimizer import Optimizer
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoConfig, GenerationConfig, PretrainedConfig, PreTrainedTokenizerBase, ProcessorMixin

from prime_rl.configs.blocks.ckpt import ResumeConfig, ckpt_output_dir, is_remote_url, split_remote_step_url
from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.control.progress import Progress as LiveProgress
from prime_rl.trainer.ckpt_reader import StreamingObjectStoreReader
from prime_rl.trainer.ckpt_sync import pull_model_files
from prime_rl.trainer.data import load_dataloader_state, with_workers
from prime_rl.trainer.dcp_safety import SafeFileSystemReader, SafeLoadPlanner, load_dcp_metadata
from prime_rl.trainer.lora import (
    ADAPTER_MANIFEST,
    CheckpointAdapter,
    check_adapter_base,
    check_adapter_init,
    has_lora_layers,
    write_adapter_manifest,
)
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.conversion_ops import view_mapping
from prime_rl.trainer.models.fusions import (
    get_model_packed_parameters,
    join_loaded_optimizer_state_for_runtime,
    split_packed_optimizer_state_for_checkpoint,
    write_back_loaded_packed_optimizer_state,
)
from prime_rl.trainer.models.layers.lora import LoRAGroupedExperts, LoRALinear, LoRAModule
from prime_rl.trainer.optim import OffloadOptimizer, OptimizerLike
from prime_rl.trainer.pretrain.data import saved_data_state_from_loader_state
from prime_rl.trainer.sync_replies import SyncReplies
from prime_rl.trainer.utils import DCP_TIMEOUT, empty_pinned, get_dcp_group, master_value, run_on_local_master
from prime_rl.trainer.world import get_world
from prime_rl.utils.ckpt_store import (
    ADAPTER_DIR,
    RemoteSteps,
    fetch_remote_model_files,
    list_remote_steps,
    local_trainer_steps,
    remote_model_files_dir,
    remote_resume_cache_dir,
    remove_remote_trainer_step,
    remove_stale_remote_orchestrator_step,
    resolve_latest_step,
    trainer_metadata_key,
)
from prime_rl.utils.ckpt_store import (
    TRAINER_METADATA_FILE as METADATA_FILE,
)
from prime_rl.utils.distributed import broadcast_bytes
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import (
    get_ckpt_dir,
    get_step_path,
    get_step_trainer_dir,
    has_step_dir_name,
    is_checkpoint_step_dir,
    kept_ckpt_steps,
    marker_exists,
    try_rmtree,
)
from prime_rl.utils.utils import exit_now, register_exit_callback
from prime_rl.utils.weights import resolve_fqn

EXIT_WAIT_TIMEOUT_SECONDS = 600
"""How long an exiting trainer waits for a pending async checkpoint write."""

TRASH_DIR = ".trash"
"""Prefix of a past checkpoint's step directory, renamed so while the master removes it."""


@dataclass
class Progress:
    step: int = 1
    total_tokens: int = 0
    total_samples: int = 0


@dataclass
class ModelFiles:
    """What a checkpoint step directory holds besides the weights, so that it loads as a model name: the model's
    config.json, the tokenizer, a VLM's processor and the generation config."""

    config: PretrainedConfig
    tokenizer: PreTrainedTokenizerBase
    processor: ProcessorMixin | None
    generation_config: GenerationConfig | None

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(self.config.to_json_string(use_diff=False))
        if self.generation_config is not None:
            self.generation_config.to_json_file(directory / "generation_config.json")
        # The processor saves its own tokenizer, which the configured one (pad token, chat template) overrides.
        if self.processor is not None:
            self.processor.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


class PacedFile(io.BufferedWriter):
    """A file opened for writing that is flushed and fsynced after every ``sync_bytes`` written (with None, only when
    closed), so at most that much of it waits in the page cache for writeback at any time. Each synced range is then
    dropped from the page cache (only clean pages drop, hence the fsync first): otherwise every save leaves the node's
    share of the checkpoint cached, charged to the trainer's memory cgroup, and an NFS client keeps the pages of files
    another node deleted (``keep_last``)."""

    def __init__(self, raw: io.RawIOBase, sync_bytes: int | None):
        super().__init__(raw)
        self.sync_bytes = sync_bytes
        self.unsynced = 0
        self.synced = 0

    def write(self, data) -> int:
        if self.sync_bytes is None:
            return super().write(data)
        view = memoryview(data).cast("B")
        written = 0
        while written < len(view):
            chunk = view[written : written + self.sync_bytes - self.unsynced]
            super().write(chunk)
            written += len(chunk)
            self.unsynced += len(chunk)
            if self.unsynced == self.sync_bytes:
                self._sync()
                self.unsynced = 0
        return written

    def close(self) -> None:
        try:
            if not self.closed:
                self._sync()
        finally:
            super().close()

    def _sync(self) -> None:
        self.flush()
        os.fsync(self.fileno())
        end = self.tell()
        os.posix_fadvise(self.fileno(), self.synced, end - self.synced, os.POSIX_FADV_DONTNEED)
        self.synced = end


class PacedFileSystem(FileSystem):
    """DCP's local file system, with files written as ``PacedFile``."""

    def __init__(self, sync_bytes: int | None):
        self.sync_bytes = sync_bytes

    @contextmanager
    def create_stream(self, path: str | os.PathLike, mode: str) -> Iterator[io.IOBase]:
        assert mode == "wb"
        with PacedFile(io.FileIO(path, "wb"), self.sync_bytes) as stream:
            yield stream


MAX_CHECKPOINT_FILE_BYTES = 2 * 1024**3
MODEL_STATE_PREFIX = "app.model."
_LAYER_INDEX = re.compile(r"\.(?:layers|blocks)\.(\d+)\.")


def _lora_adapters(model: nn.Module, shapes: dict[str, torch.Size]) -> dict[str, tuple[str, str, float]] | None:
    """Map each adapted base weight key to ``(lora_a_key, lora_b_key, scale)``, or ``None`` if unsupported."""
    adapters: dict[str, tuple[str, str, float]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoRAModule):
            continue
        if isinstance(module, LoRALinear):
            pairs = [("weight", "lora_A", "lora_B")]
        elif isinstance(module, LoRAGroupedExperts):
            pairs = [(proj, f"{proj}_lora_A", f"{proj}_lora_B") for proj in module.projections]
        else:
            return None
        for base_attr, a_attr, b_attr in pairs:
            lora_a = resolve_fqn(model, f"{name}.{a_attr}" if name else a_attr)
            lora_b = resolve_fqn(model, f"{name}.{b_attr}" if name else b_attr)
            if not lora_a.endswith(a_attr):
                return None
            base = f"{lora_a[: -len(a_attr)]}{base_attr}"
            if base not in shapes or lora_a not in shapes or lora_b not in shapes:
                return None
            adapters[base] = (lora_a, lora_b, float(module.scaling))
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and "lm_head.weight" in adapters:
        return None
    return adapters


def _model_item_sort_key(item: WriteItem) -> tuple[int, int, str]:
    """Order model weights as embed -> decoder layers 0..N -> tail (norm/lm_head), matching ferry's layerwise load."""
    fqn = item.index.fqn
    if match := _LAYER_INDEX.search(fqn):
        return (1, int(match.group(1)), fqn)
    if "embed" in fqn:
        return (0, 0, fqn)
    return (2, 0, fqn)


def _chunk_write_items(items: list[WriteItem], max_file_bytes: int) -> list[list[WriteItem]]:
    files: list[list[WriteItem]] = []
    file_bytes = 0
    for item in items:
        item_bytes = _write_item_bytes(item)
        if not files or (files[-1] and file_bytes + item_bytes > max_file_bytes):
            files.append([])
            file_bytes = 0
        files[-1].append(item)
        file_bytes += item_bytes
    return files


class CheckpointSavePlanner(DefaultSavePlanner):
    """DCP's save planner with plan caching: after a process's first save, a rank sends its local plan to rank 0 only
    when it changed, and rank 0 reuses the cached global plan and metadata otherwise.

    DCP alone counts a plan as unchanged when its write items keep their names, offsets and sizes, so a change to a
    tensor's dtype or to the state dict's nesting would leave a stale ``.metadata``. This planner resends on any
    difference. Rank 0 merges cached plans by position in the group, so each save path, which always runs on the same
    process group, caches under its own ``cache_key``."""

    def __init__(self, cache_key: str):
        super().__init__(enable_plan_caching=True)
        self._cached_plans_key = f"{type(self).__name__}/{cache_key}"
        self.plan_seconds = 0.0
        self._plan_start = 0.0

    def set_up_planner(
        self,
        state_dict: dict[str, Any],
        storage_meta: StorageMeta | None = None,
        is_coordinator: bool = False,
    ) -> None:
        self._plan_start = time.perf_counter()
        super().set_up_planner(state_dict, storage_meta=storage_meta, is_coordinator=is_coordinator)

    def create_local_plan(self) -> SavePlan:
        plan = super().create_local_plan()
        if not plan.usable and self.plan != SavePlanner._cached_save_plan[self._cached_plans_key]:
            self._pending_local_plan = self.plan
            return self.plan
        return plan

    def finish_plan(self, new_plan: SavePlan) -> SavePlan:
        plan = super().finish_plan(new_plan)
        self.plan_seconds = time.perf_counter() - self._plan_start
        return plan


class CheckpointWriter(FileSystemWriter):
    """DCP's file writer, with each rank's shard split into files of at most ``max_file_bytes``, written as
    ``PacedFile``s that are fsynced every ``sync_bytes``.

    The stock writer puts a rank's whole shard in one file and keeps every tensor it wrote to a file until the file
    is done. A CPU tensor that is a view into a larger storage is copied before it is written: full offload's masters
    are views into one slab per rank, and fused parameters (``gate_up_proj``) split into strided views. One file per
    rank therefore holds a second copy of the rank's shard in host memory until the save ends, about 400 GiB more on a
    node training GLM-4.5-Air with full offload. With bounded files that copy is at most about two files per writer thread.

    Model weights (``app.model.*``) are placed in their own layer-ordered files ahead of optimizer/progress tensors so
    ``ckpt_sync`` can upload and commit inference weights first without uploading optimizer state.

    With ``CheckpointSavePlanner``, a save after the first sees empty plans in ``prepare_local_plan`` and
    ``prepare_global_plan``, and ``write_data`` gets the final plan cached from an earlier save. Keep per-save state
    out of the ``prepare_*`` hooks: it would not reach ``write_data``."""

    def __init__(
        self,
        path: Path,
        sync_bytes: int | None = None,
        max_file_bytes: int = MAX_CHECKPOINT_FILE_BYTES,
        **kwargs: Any,
    ):
        super().__init__(path, **kwargs)
        self.fs = PacedFileSystem(sync_bytes)
        self.max_file_bytes = max_file_bytes

    def write_data(self, plan: SavePlan, planner: SavePlanner) -> Future:
        model_items = sorted(
            (item for item in plan.items if item.index.fqn.startswith(MODEL_STATE_PREFIX)),
            key=_model_item_sort_key,
        )
        other_items = [item for item in plan.items if not item.index.fqn.startswith(MODEL_STATE_PREFIX)]
        files = _chunk_write_items(model_items, self.max_file_bytes) + _chunk_write_items(
            other_items, self.max_file_bytes
        )
        file_queue: queue.Queue = queue.Queue()
        for index, items in enumerate(files):
            file_name = f"{plan.storage_data.prefix}{index}{DEFAULT_SUFFIX}"
            file_queue.put((self.fs.concat_path(self.path, file_name), file_name, items))
        return self._write_data(planner, file_queue)


class PlanningWriter(StorageWriter):
    """DCP storage writer that mirrors ``CheckpointWriter``'s planning without writing anything."""

    def reset(self, checkpoint_id: str | os.PathLike | None = None) -> None:
        pass

    def set_up_storage_writer(self, is_coordinator: bool, *args: Any, **kwargs: Any) -> None:
        pass

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:
        return plan

    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:
        return [
            replace(plan, storage_data=_StoragePrefix(f"__{i}_")) if plan.storage_data is None else plan
            for i, plan in enumerate(plans)
        ]

    def write_data(self, plan: SavePlan, planner: SavePlanner) -> torch.futures.Future[list[WriteResult]]:
        fut: torch.futures.Future[list[WriteResult]] = torch.futures.Future()
        fut.set_result([])
        return fut

    def finish(self, metadata: Metadata, results: list[list[WriteResult]]) -> None:
        pass

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | os.PathLike) -> bool:
        return True

    def storage_meta(self) -> StorageMeta | None:
        return None


def _write_item_bytes(item: WriteItem) -> int:
    """The bytes this rank writes for `item`: its shard (`chunk`), not the global tensor (`size`)."""
    if item.tensor_data is None:
        return 0
    return math.prod(item.tensor_data.chunk.sizes) * item.tensor_data.properties.dtype.itemsize


def load_generation_config(model_name: str) -> GenerationConfig | None:
    try:
        return GenerationConfig.from_pretrained(model_name)
    except OSError:  # Not every model has a generation_config.json
        return None


def setup_model_files(
    config: TrainerModelConfig, tokenizer: PreTrainedTokenizerBase, processor: ProcessorMixin | None
) -> ModelFiles:
    generation_config = load_generation_config(config.name)
    model_config = AutoConfig.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    return ModelFiles(model_config, tokenizer, processor, generation_config)


# Fields of a saved config.json that are metadata, not architecture.
NOT_ARCHITECTURE = {"transformers_version", "_name_or_path", "architectures", "dtype", "use_cache"}
MISSING = "(missing)"


def describe_change(key: str, old: Any, new: Any) -> str:
    """One field of an architecture mismatch: scalars as ``old -> new``, lists by their first differing index or
    their lengths, dicts by name."""
    if isinstance(old, dict) or isinstance(new, dict):
        return key
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return f"{key} ({len(old)} -> {len(new)} entries)"
        index = next(index for index, (a, b) in enumerate(zip(old, new)) if a != b)
        return f"{key} (differs from index {index})"
    old, new = (f"{len(value)} entries" if isinstance(value, list) else value for value in (old, new))
    return f"{key} {old} -> {new}"


def architecture_changes(saved: dict, current: dict, config: PretrainedConfig, prefix: str = "") -> list[str]:
    """The fields in which two dumps of ``config`` differ, recursing into sub-configs (e.g. a VLM's ``text_config``)."""
    # A field only the current dump has (e.g. added by a newer transformers version) takes the value this version
    # derives from the saved fields, as layer_types follows num_hidden_layers.
    filled = {**json.loads(type(config).from_dict(saved).to_json_string(use_diff=False)), **saved}
    changes = []
    for key in sorted((filled.keys() | current.keys()) - NOT_ARCHITECTURE):
        old, new = filled.get(key), current.get(key)
        sub_config = getattr(config, key, None)
        if isinstance(sub_config, PretrainedConfig) and isinstance(old, dict) and isinstance(new, dict):
            changes += architecture_changes(old, new, sub_config, f"{prefix}{key}.")
        elif old != new:
            changes.append(describe_change(prefix + key, saved.get(key, MISSING), current.get(key, MISSING)))
    return changes


def check_model_config_dict(model_config: PretrainedConfig, saved: dict | None, source: Path | str) -> None:
    """Fail when ``saved`` was produced by another model architecture than ``model_config``."""
    # TODO(0.14.0): require ``saved``, here and in its callers. It lets steps saved without a config.json resume.
    if saved is None:
        if get_world().is_master:
            get_logger().warning(
                f"Checkpoint {source} has no config.json; skipping the architecture check, so a resume with another "
                "architecture would load silently"
            )
        return
    current = json.loads(model_config.to_json_string(use_diff=False))
    changes = architecture_changes(saved, current, model_config)
    if changes:
        more = f", +{len(changes) - 5} more" if len(changes) > 5 else ""
        raise ValueError(f"Checkpoint at {source} has another architecture: {', '.join(changes[:5])}{more}")


def check_model_config(model_config: PretrainedConfig, directory: Path) -> None:
    """Fail when the checkpoint in ``directory`` was saved with another model architecture than ``model_config``. A
    checkpoint without a config.json loads after a warning."""
    path = directory / "config.json"
    saved = json.loads(path.read_text()) if path.exists() else None
    check_model_config_dict(model_config, saved, directory)


@dataclass
class Staging:
    """A copy to pinned host memory in flight: the copied state dict, the event recorded after the copies, and the
    source state dict, kept alive (with its GPU temporaries) until the copies are done."""

    state_dict: dict[str, Any]
    copied: torch.cuda.Event
    sources: dict[str, Any] | None

    def wait(self) -> dict[str, Any]:
        self.copied.synchronize()
        self.sources = None
        return self.state_dict


@dataclass
class PendingSave:
    """An async save whose write to storage may still be running."""

    step: int
    staging: Staging | None
    """The copy to host memory; None once it is known to be done."""
    write: Future
    start_time: float
    end_time: float = 0.0

    def record_end_time(self, _: Future) -> None:
        self.end_time = time.perf_counter()


class PinnedStager:
    """Copies a state dict into pinned host buffers that are kept and reused across saves (one per tensor path).
    GPU tensors are copied on a side stream, so the copy can run alongside the next step. CPU tensors are copied
    synchronously. Non-tensor values are deep-copied, so later updates do not reach the checkpoint. DCP's
    ``DefaultStager`` cannot stage this trainer's DTensors ("invalid python storage"), so DTensors are staged through
    their local shard and rewrapped with their spec."""

    def __init__(self):
        self.buffers: dict[tuple, torch.Tensor] = {}
        self.stream = torch.cuda.Stream()

    def stage(self, state_dict: dict[str, Any]) -> Staging:
        # The side stream must see everything the training stream wrote, including the optimizer step
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            staged = self._copy(state_dict, ())
        copied = torch.cuda.Event()
        copied.record(self.stream)
        return Staging(staged, copied, state_dict)

    def _copy(self, value: Any, path: tuple) -> Any:
        if isinstance(value, DTensor):
            return DTensor(self._copy_tensor(value._local_tensor, path), value._spec, requires_grad=False)
        if isinstance(value, torch.Tensor):
            return self._copy_tensor(value, path)
        if isinstance(value, dict):
            return {key: self._copy(item, (*path, key)) for key, item in value.items()}
        if isinstance(value, list):
            return [self._copy(item, (*path, index)) for index, item in enumerate(value)]
        return copy.deepcopy(value)

    def _copy_tensor(self, tensor: torch.Tensor, path: tuple) -> torch.Tensor:
        buffer = self.buffers.get(path)
        if buffer is None or buffer.shape != tensor.shape or buffer.dtype != tensor.dtype:
            buffer = empty_pinned(tensor.shape, tensor.dtype)
            self.buffers[path] = buffer
        buffer.copy_(tensor, non_blocking=True)
        return buffer


def _copy_cpu_state_split_on_sharded_dim_to_gpu(
    model: nn.Module, optimizer_state_dict: dict[str, Any]
) -> dict[str, Any]:
    """Splitting a packed parameter's state along its sharded dim all-gathers it, so CPU-resident state is moved
    to GPU for that gather to run over NCCL (from #4331)."""
    state = dict(optimizer_state_dict["state"])
    for packed_info in get_model_packed_parameters(model):
        if packed_info.fqn not in state:
            continue
        sharded_on_packing_dim = Shard(packed_info.spec.dim)
        state[packed_info.fqn] = {
            key: DTensor(value._local_tensor.cuda(), value._spec, requires_grad=False)
            if isinstance(value, DTensor) and value._local_tensor.is_cpu and sharded_on_packing_dim in value.placements
            else value
            for key, value in state[packed_info.fqn].items()
        }
    return {**optimizer_state_dict, "state": state}


# Param group entries that are training state: Muon keeps its step count there. A load takes these from the
# checkpoint and every other entry (the hyperparameters, the scheduled lr) from this run's optimizer.
STATE_PARAM_GROUP_KEYS = ("step",)
# Param group entries that follow this run's offloading and layout, which the warning skips: AdamW's kernel choice
# (optimizer offload keeps the step counters on the CPU, which the fused kernel rejects) and the mesh that Muon's
# expert group names.
RUN_PARAM_GROUP_KEYS = ("fused", "foreach", "capturable", "differentiable", "distributed_mesh_name")


def _same_param_group_value(old: Any, new: Any) -> bool:
    if isinstance(old, (tuple, list)) and isinstance(new, (tuple, list)):
        return len(old) == len(new) and all(map(_same_param_group_value, old, new))
    if isinstance(old, float) or isinstance(new, float):
        numbers = isinstance(old, (int, float)) and isinstance(new, (int, float))
        return numbers and math.isclose(old, new, rel_tol=1e-6)
    return old == new


def _warn_changed_param_groups(loaded_groups: list[dict], live_groups: list[dict]) -> None:
    """Warn once of every param group entry of this run that differs from the checkpoint's, other than the parameters,
    the state and the run's entries, as ``group {index}: {key} {old} -> {new}``."""
    ignored = ("params", *STATE_PARAM_GROUP_KEYS, *RUN_PARAM_GROUP_KEYS)
    changes = [
        f"group {index}: {key} {loaded.get(key)} -> {live.get(key)}"
        for index, (loaded, live) in enumerate(zip(loaded_groups, live_groups, strict=True))
        for key in sorted(loaded.keys() | live.keys())
        if key not in ignored and not _same_param_group_value(loaded.get(key), live.get(key))
    ]
    if changes and get_world().is_master:
        get_logger().warning(
            "The optimizer's param groups differ from the checkpoint's; training goes on with this run's:\n"
            + "\n".join(changes)
        )


def _loaded_state_entries(loaded_group: dict) -> dict:
    return {key: loaded_group[key] for key in STATE_PARAM_GROUP_KEYS if key in loaded_group}


# The prefix of the checkpoint keys of the optimizer's param group entries: `<prefix>.<index>.<key>`
SAVED_PARAM_GROUPS = "app.optimizers.param_groups"


def _saved_param_group_count(saved_keys: set[str]) -> int:
    return sum(key.startswith(f"{SAVED_PARAM_GROUPS}.") and key.endswith(".params") for key in saved_keys)


def _has_split_no_decay_group(live_groups: list[dict]) -> bool:
    """Whether the trailing live param group is a zero-decay AdamW group split off from an earlier AdamW group."""
    return (
        len(live_groups) >= 2
        and live_groups[-1].get("algorithm") == "adamw"
        and any(group.get("algorithm") == "adamw" for group in live_groups[:-1])
    )


def _saved_param_group_entries(optimizer_state_dict: dict[str, Any], saved_keys: set[str]) -> dict[str, Any]:
    """``optimizer_state_dict`` with only the param group entries that the checkpoint holds (``saved_keys``): DCP fails
    on an entry the checkpoint lacks, and this run's value fills it after the load."""
    saved = _saved_param_group_count(saved_keys)
    groups = [
        {key: value for key, value in group.items() if f"{SAVED_PARAM_GROUPS}.{index}.{key}" in saved_keys}
        for index, group in enumerate(optimizer_state_dict["param_groups"][:saved])
    ]
    if (
        saved == len(optimizer_state_dict["param_groups"]) + 1
        and f"{SAVED_PARAM_GROUPS}.{len(groups)}.algorithm" in saved_keys
    ):
        # Load the trailing saved group's algorithm so load_state_dict can verify it was an AdamW no_decay split.
        groups.append({"algorithm": ""})
    return {**optimizer_state_dict, "param_groups": groups}


def _check_param_group_count(saved_keys: set[str], optimizers: list[OptimizerLike]) -> None:
    """Raise unless the checkpoint holds as many param groups as this run's optimizers, allowing a trailing
    ``no_decay`` AdamW group to be split out of or merged back into the AdamW group."""
    saved = _saved_param_group_count(saved_keys)
    live_groups = [group for optimizer in optimizers for group in optimizer.param_groups]
    live = len(live_groups)
    if saved == live:
        return
    if saved == live - 1 and _has_split_no_decay_group(live_groups):
        return
    if (
        saved == live + 1
        and any(group.get("algorithm") == "adamw" for group in live_groups)
        and f"{SAVED_PARAM_GROUPS}.{live}.algorithm" in saved_keys
        and f"{SAVED_PARAM_GROUPS}.{live}.tau" not in saved_keys
    ):
        return
    raise ValueError(
        f"The optimizer has {live} param groups and the checkpoint {saved}, so its optimizer state does not apply: "
        "resume with ckpt.skip_optimizer"
    )


def _align_loaded_param_groups(loaded_groups: list[dict], live_groups: list[dict]) -> list[dict]:
    """Align ``loaded_groups`` with ``live_groups`` when a trailing AdamW ``no_decay`` group was split out of or
    merged back into the AdamW group."""
    if len(loaded_groups) == len(live_groups) - 1 and _has_split_no_decay_group(live_groups):
        adamw = next((group for group in loaded_groups if group.get("algorithm") == "adamw"), None)
        if adamw is not None:
            return [*loaded_groups, dict(adamw)]
    if len(loaded_groups) == len(live_groups) + 1:
        if loaded_groups[-1].get("algorithm") == "adamw":
            return loaded_groups[:-1]
        raise ValueError(
            f"The optimizer has {len(live_groups)} param groups and the checkpoint {len(loaded_groups)}, "
            "so its optimizer state does not apply: resume with ckpt.skip_optimizer"
        )
    return loaded_groups


def _check_param_group_algorithms(loaded_groups: list[dict], live_groups: list[dict]) -> None:
    """Raise unless each loaded param group ran its live group's algorithm (Muon names one per group), whose
    optimizer state it holds."""
    for index, (loaded, live) in enumerate(zip(loaded_groups, live_groups, strict=True)):
        if loaded.get("algorithm") != live.get("algorithm"):
            raise ValueError(
                f"Param group {index}'s algorithm changed since the checkpoint ({loaded.get('algorithm')} -> "
                f"{live.get('algorithm')}), so its optimizer state does not apply: resume with ckpt.skip_optimizer"
            )


def _store_weights_in_model_state(
    model_state_dict: dict[str, Any], optimizer_state_dict: dict[str, Any], key: str
) -> list[str]:
    """Move the weights an optimizer keeps in its state under `key` (full offload's FP32 masters) into the model
    entries of their parameters, including a tied parameter's other names, so that every offloading saves and loads
    the same model weights. Returns the names whose state held them."""
    storage_keys = {name: _storage_key(value) for name, value in model_state_dict.items()}
    names = defaultdict(list)
    for name, storage_key in storage_keys.items():
        names[storage_key].append(name)
    moved = []
    for fqn, state in optimizer_state_dict.get("state", {}).items():
        if key in state:
            weights = state.pop(key)
            for name in names[storage_keys[fqn]]:
                model_state_dict[name] = weights
            moved.append(fqn)
    return moved


def _keeps_weights(optimizer: OptimizerLike) -> bool:
    return isinstance(optimizer, OffloadOptimizer) and optimizer.checkpoint_weights_key is not None


def _storage_key(tensor: torch.Tensor) -> tuple:
    """What two model entries share exactly when they are names of one tied parameter."""
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    return local.untyped_storage()._cdata, local.storage_offset(), tuple(local.shape)


def _filter_saved_state(state: dict[str, Any], saved_keys: set[str], prefix: str) -> dict[str, Any]:
    """Filter a nested state dict down to leaves present in ``saved_keys`` so DCP load skips missing optional keys."""
    filtered: dict[str, Any] = {}
    for key, value in state.items():
        full_key = f"{prefix}.{key}"
        if isinstance(value, dict):
            sub = _filter_saved_state(value, saved_keys, full_key)
            if sub:
                filtered[key] = sub
        elif full_key in saved_keys:
            filtered[key] = value
    return filtered


class AppState(Stateful):
    """
    A wrapper for checkpointing the trainer with sharded weights and optimizer
    to allow resuming in any world size using torch.distributed.checkpoint
    utilities.

    https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
    """

    def __init__(
        self,
        model: Module,
        optimizers: list[OptimizerLike],
        progress: Progress | None,
        optimizer_state: bool = True,
        masters_in_optimizer_state: bool = False,
        saved_keys: set[str] | None = None,
        frozen_params: bool = True,
        moe_balancer: Stateful | None = None,
    ):
        self.model = model
        self.progress = progress
        self.moe_balancer = moe_balancer
        self.optimizer_state = optimizer_state
        """False leaves the optimizer state out (``ckpt.skip_optimizer``, ``model.init`` from a step directory). The
        model weights that full offload keeps in its optimizer, its FP32 masters, still load."""
        self.masters_in_optimizer_state = masters_in_optimizer_state
        """Keep full offload's masters in the optimizer state, the layout of `_saved_masters_in_optimizer_state`."""
        self.saved_keys = saved_keys
        """The keys of the checkpoint a load reads: its template leaves out the param group entries the checkpoint
        lacks."""
        self.frozen_params = frozen_params
        """False leaves the frozen parameters out: a LoRA run's base, in an adapter-only checkpoint."""
        self.optimizers = optimizers if optimizer_state else [o for o in optimizers if _keeps_weights(o)]
        self.weights_in_model_state: dict[str, str] = {}
        """The optimizer state entries that the last state dict holds as model weights, by parameter name."""

    def _get_checkpoint_optimizers(self) -> list[Optimizer]:
        """Expose optimizers keyed by their model parameters for DCP."""
        return [
            optimizer.checkpoint_optimizer() if isinstance(optimizer, OffloadOptimizer) else optimizer
            for optimizer in self.optimizers
        ]

    def _has_cpu_offload(self) -> bool:
        return any(isinstance(optimizer, OffloadOptimizer) for optimizer in self.optimizers)

    def _build_state_dict(self, cpu_optimizer_state: bool = False) -> dict[str, Any]:
        # Automatically manages FSDP FQN's, as well as sets the default state dict type to FSDP.SHARDED_STATE_DICT
        checkpoint_optimizers = self._get_checkpoint_optimizers()
        model_state_dict, optimizer_state_dict = get_state_dict(
            self.model, checkpoint_optimizers, options=self._state_dict_options()
        )
        if not self.frozen_params:
            for key in _frozen_state_dict_keys(self.model):
                del model_state_dict[key]
        if cpu_optimizer_state:
            optimizer_state_dict = _copy_cpu_state_split_on_sharded_dim_to_gpu(self.model, optimizer_state_dict)
        # Runtime fusions own one physical state tensor per fused parameter; the checkpoint
        # sees it under the canonical names. This dict is also the template dcp_load writes
        # into, and load_state_dict packs the loaded entries back into the runtime state.
        optimizer_state_dict = split_packed_optimizer_state_for_checkpoint(self.model, optimizer_state_dict)
        for optimizer in self.optimizers:
            if _keeps_weights(optimizer) and not self.masters_in_optimizer_state:
                key = optimizer.checkpoint_weights_key
                for fqn in _store_weights_in_model_state(model_state_dict, optimizer_state_dict, key):
                    self.weights_in_model_state[fqn] = key
        if self.saved_keys is not None and optimizer_state_dict:
            optimizer_state_dict = _saved_param_group_entries(optimizer_state_dict, self.saved_keys)
        state_dict = {"model": model_state_dict}
        if self.optimizer_state:
            state_dict["optimizers"] = optimizer_state_dict
        if self.progress is not None:
            progress_state_dict = asdict(self.progress)
            state_dict["progress"] = progress_state_dict
        if (
            self.optimizer_state
            and self.moe_balancer is not None
            and (balancer_state := self.moe_balancer.state_dict())
        ):
            if self.saved_keys is None:
                state_dict["moe_balancer"] = balancer_state
            elif filtered := _filter_saved_state(balancer_state, self.saved_keys, "app.moe_balancer"):
                state_dict["moe_balancer"] = filtered
        return state_dict

    def _state_dict_options(self) -> StateDictOptions:
        # An adapter-only state dict lacks the frozen parameters, so its load must not require them
        return StateDictOptions(strict=self.frozen_params)

    def async_state_dict(self) -> dict[str, Any]:
        """The state dict for an async save. It reads CPU-offloaded optimizer state where it lives, without the GPU
        round trip of ``prepare_checkpoint_save``; the async save copies it to pinned memory before returning."""
        return self._build_state_dict(cpu_optimizer_state=True)

    def state_dict(self) -> dict[str, Any]:
        for optimizer in self.optimizers:
            if isinstance(optimizer, OffloadOptimizer):
                optimizer.prepare_checkpoint_save()

        state_dict = self._build_state_dict()

        for optimizer in self.optimizers:
            if isinstance(optimizer, OffloadOptimizer):
                optimizer.finish_checkpoint_save()

        if self._has_cpu_offload():
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()

        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]):
        checkpoint_optimizers = self._get_checkpoint_optimizers()
        has_cpu_offload = self._has_cpu_offload()
        # Full offload's masters load as model weights. A packed parameter's master is aliased only where the packing
        # dimension is unsharded, so they rejoin the optimizer state that the write-back below packs.
        optimizer_state_dict = state_dict.get("optimizers", {"state": {}})
        for fqn, key in self.weights_in_model_state.items():
            optimizer_state_dict["state"].setdefault(fqn, {})[key] = state_dict["model"][fqn]

        if not self.optimizer_state:
            set_model_state_dict(self.model, model_state_dict=state_dict["model"], options=self._state_dict_options())
            write_back_loaded_packed_optimizer_state(self.model, checkpoint_optimizers, optimizer_state_dict)
        elif has_cpu_offload:
            # When CPU offload is on, the optimizer is already loaded by the time we
            # get here: state_dict() handed dcp_load a template whose tensors share
            # storage with optim.state[p][k], and dcp_load wrote the checkpoint bytes
            # directly into those tensors via target_tensor.copy_(...). Running
            # set_state_dict on the optimizer would route the loaded CPU values
            # through Optimizer.load_state_dict, whose _cast hook does
            # value.to(param.dtype, param.device) and would allocate a fresh GPU
            # copy of every state tensor — undoing the in-place CPU load and
            # detaching optim.state from the tensors we just populated. So we only
            # apply the model side here and flip the wrappers to initialized so
            # subsequent steps take the steady-state path.
            set_model_state_dict(self.model, model_state_dict=state_dict["model"], options=self._state_dict_options())
            # The template only aliases a packed parameter's state where the packing
            # dimension is unsharded, so the loaded logical entries are packed back in.
            write_back_loaded_packed_optimizer_state(self.model, checkpoint_optimizers, optimizer_state_dict)
            # The in-place load reaches tensors only: restore the param groups' state too (Muon keeps its step
            # count there), in the live groups, since full offload's checkpoint optimizer holds copies.
            live_groups = [group for optimizer in self.optimizers for group in optimizer.param_groups]
            loaded_groups = _align_loaded_param_groups(optimizer_state_dict["param_groups"], live_groups)
            _check_param_group_algorithms(loaded_groups, live_groups)
            _warn_changed_param_groups(loaded_groups, live_groups)
            for group, loaded in zip(live_groups, loaded_groups, strict=True):
                group.update(_loaded_state_entries(loaded))
            for optimizer in self.optimizers:
                if isinstance(optimizer, OffloadOptimizer):
                    optimizer.finish_checkpoint_load()
        else:
            # The runtime state dict read back here keys the fused parameters' state by their
            # physical names; the loaded logical entries are packed into it.
            _, runtime_optimizer_state_dict = get_state_dict(self.model, checkpoint_optimizers)
            live_groups = runtime_optimizer_state_dict.get("param_groups", [])
            loaded_groups = _align_loaded_param_groups(optimizer_state_dict.get("param_groups", []), live_groups)
            _check_param_group_algorithms(loaded_groups, live_groups)
            _warn_changed_param_groups(loaded_groups, live_groups)
            if optimizer_state_dict:
                optimizer_state_dict = {**optimizer_state_dict, "param_groups": loaded_groups}
            optimizer_state_dict = join_loaded_optimizer_state_for_runtime(
                self.model, optimizer_state_dict, runtime_optimizer_state_dict
            )
            if optimizer_state_dict:
                # Optimizer.load_state_dict replaces each live group with the loaded one: hand it the live groups
                optimizer_state_dict["param_groups"] = [
                    {**live, **_loaded_state_entries(loaded)}
                    for live, loaded in zip(live_groups, loaded_groups, strict=True)
                ]
            set_state_dict(
                self.model,
                checkpoint_optimizers,
                model_state_dict=state_dict["model"],
                optim_state_dict=optimizer_state_dict,
                options=self._state_dict_options(),
            )

        if self.progress is not None:
            for key, value in state_dict["progress"].items():
                setattr(self.progress, key, value)
        if self.optimizer_state and self.moe_balancer is not None and "moe_balancer" in state_dict:
            self.moe_balancer.load_state_dict(state_dict["moe_balancer"])


@dataclass(frozen=True)
class _RemoteCheckpointSource:
    """Object-store checkpoint target streamed directly into trainer memory without disk staging."""

    remote: ObjectStore
    step: int
    label: str
    is_external: bool = False


def _read_remote_bytes(remote: ObjectStore, key: str) -> bytes | None:
    try:
        return bytes(obstore.get(remote, key).bytes())
    except (FileNotFoundError, NotFoundError):
        return None


def _read_local_bytes(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


def _read_step_file(step_dir: str | Path, name: str) -> bytes | None:
    """The file ``name`` of a checkpoint step directory, local or an object store URL, or None if it has none."""
    if is_remote_url(step_dir):
        parent_url, step = split_remote_step_url(str(step_dir))
        return _read_remote_bytes(from_url(parent_url), f"step_{step}/{name}")
    return _read_local_bytes(Path(step_dir) / name)


MAX_BROADCAST_FILE_BYTES = 2 * 1024**3


def _broadcast_from_master(fn: Callable[[], bytes | None], *, error_context: str) -> bytes | None:
    """Run ``fn`` on rank 0, broadcast the bytes or None it returns over ``get_dcp_group()``, and fail every rank if
    rank 0 raised."""
    group = get_dcp_group()
    data: bytes | None = None
    master_error: BaseException | None = None
    status: dict[str, Any] = {"error": None, "size": None}
    if get_world().is_master:
        try:
            data = fn()
            status["size"] = None if data is None else len(data)
        except BaseException as err:
            master_error = err
            status["error"] = f"{type(err).__name__}: {err}"
    status = json.loads(broadcast_bytes(json.dumps(status).encode(), group=group))
    if master_error is not None:
        raise master_error
    if status["error"] is not None:
        raise RuntimeError(f"Rank 0 failed while {error_context}: {status['error']}")
    if status["size"] is None:
        return None
    if status["size"] > MAX_BROADCAST_FILE_BYTES:
        raise ValueError(
            f"Rank 0 read {status['size']} bytes while {error_context}, more than the {MAX_BROADCAST_FILE_BYTES} "
            "bytes a broadcast takes"
        )
    return broadcast_bytes(data, group=group, max_bytes=MAX_BROADCAST_FILE_BYTES)


class CheckpointManager:
    """Saves and loads trainer checkpoints. Every step directory also holds the ``ModelFiles``."""

    def __init__(
        self,
        output_dir: Path,
        config: TrainerCheckpointConfig,
        model_files: ModelFiles,
        resume: ResumeConfig | None = None,
        *,
        remote_steps: RemoteSteps | None = None,
        adapter: CheckpointAdapter | None = None,
    ):
        self.config = config
        self.model_files = model_files
        self.adapter = adapter
        self.skip_optimizer = config.skip_optimizer
        self.ckpt_dir = get_ckpt_dir(output_dir)
        self.logger = get_logger()
        self.world = get_world()

        self.stager: PinnedStager | None = None
        # Background writes run in their own thread, with their DCP collectives on their own gloo group
        self.writer: ThreadPoolExecutor | None = None
        self.write_group: torch.distributed.ProcessGroup | None = None
        self.pending: PendingSave | None = None
        self._work = threading.RLock()
        """Held by a save, wait, or close. A stop takes it to finish the checkpoint, and keeps it."""
        self._stopping = False
        self._stop_deferred = False
        self._closed = False
        # The master deletes past checkpoints in its own thread
        self.deleter: ThreadPoolExecutor | None = None
        # The deleter runs in order, so the last deletion's future covers all earlier ones
        self.deleting: Future | None = None
        # The prime -> HF mapping of the saved weights depends only on the model's structure, so it is built once
        self.mapping: dict[str, Any] | None = None
        self.mapping_built = False

        # Only steps with a complete trainer/.metadata count toward keep_last and trainer resume:
        # an orchestrator-only step_<N>/ directory (no trainer/ subdir) is NOT a trainer checkpoint.
        all_steps = sorted(local_trainer_steps(self.ckpt_dir))
        if resume is not None and resume.step is not None:
            self.ckpt_steps = [s for s in all_steps if s <= resume.step]
        else:
            self.ckpt_steps = all_steps
        # Past checkpoints an earlier process was still removing when it exited
        if self.world.is_master:
            for trash_path in (self.ckpt_dir / TRASH_DIR).glob("*"):
                self.deleting = self._deleter().submit(try_rmtree, trash_path)

        # With a remote, a sync process per node moves the checkpoints (see ckpt_sync). The remote's committed steps
        # are cut at the resume step like the disk's; the ones past it are another timeline's, removed if this run
        # saves them again.
        self.remote = None
        self.remote_steps: list[int] = []
        self.stale_remote_steps: set[int] = set()
        self.stale_orchestrator_versions: dict[int, str] = {}
        self.live_progress = LiveProgress()
        self.sync: subprocess.Popen | None = None
        self.replies: SyncReplies | None = None
        self._reply_thread: threading.Thread | None = None
        self._remote_source: _RemoteCheckpointSource | None = None
        self._local_step_ready: dict[int, bool] = {}
        if config.remote is not None:
            if resume is not None and (resume_url := resume.remote_url) is not None:
                parent_url, _ = split_remote_step_url(resume_url)
                if parent_url.rstrip("/") == config.remote.dir.rstrip("/"):
                    raise ValueError(
                        f"Forking from resume.dir ({resume_url}) into the same ckpt.remote.dir ({config.remote.dir}) "
                        "would overwrite or delete the parent run's checkpoints; use a distinct ckpt.remote.dir or --resume.step."
                    )
            self.remote = from_url(config.remote.dir)
            rs = remote_steps if remote_steps is not None else list_remote_steps(self.remote)
            if resume is None and rs.trainer_all:
                raise FileExistsError(
                    f"The checkpoint remote {config.remote.dir} already has steps from a previous run "
                    f"({max(rs.trainer_all)} is the latest). Pass --resume (or --resume.step N) to resume from it, "
                    "or use another 'ckpt.remote.dir'."
                )
            max_step = resume.step if resume is not None and resume.step is not None else None
            self.remote_steps = sorted(step for step in rs.trainer_committed if max_step is None or step <= max_step)
            self.stale_remote_steps = {step for step in rs.trainer_all if max_step is not None and step > max_step}
            self.stale_orchestrator_versions = {
                step: version
                for step, version in rs.orchestrator_versions.items()
                if max_step is not None and step > max_step
            }
            if self.world.local_rank == 0:
                self.sync = self._start_sync()

    def flush(self) -> None:
        """Wait for any pending local write and for queued remote sync commands to finish."""
        self.wait()
        if self.remote is None:
            return
        self._send("flush")
        self._receive("flushed")
        torch.distributed.barrier(group=get_dcp_group())

    def close(self) -> None:
        """Wait for the pending save and the deletions, then for the sync process to run its queued commands and
        exit."""
        if self._closed:
            return
        with self._finishing():
            self._close()

    def _close(self) -> None:
        self.wait()
        if self.deleter is not None:
            self.deleter.shutdown(wait=True)
            self.deleter = None
            self.deleting = None
        if self.sync is not None:
            self._stop_sync()
        if self.remote is not None:
            # Keep non-local-rank-0 ranks synchronized with rank 0's final upload before post-close collectives.
            torch.distributed.barrier(group=get_dcp_group())
        self._closed = True

    def _stop_sync(self) -> None:
        if self.sync is None:
            return
        self._send("exit")
        self.sync.stdin.close()
        exit_code = self.sync.wait()
        if self._reply_thread is not None:
            self._reply_thread.join()
        self.sync = None
        if exit_code != 0:
            raise RuntimeError(f"The checkpoint sync process exited with code {exit_code}, see its error above")

    def get_ckpt_path(self, step: int) -> Path:
        """Get the path to write the trainer checkpoint for a given step."""
        return get_step_path(self.ckpt_dir, step) / "trainer"

    def _all_ranks_have_local_step(self, step: int) -> bool:
        """True only when every rank sees ``step_<step>/trainer/.metadata`` on disk, preventing split local/remote loads."""
        if (cached := self._local_step_ready.get(step)) is not None:
            return cached
        has_local = (self.get_ckpt_path(step) / METADATA_FILE).exists()
        if self.world.world_size > 1:
            flag = torch.tensor([1 if has_local else 0], dtype=torch.int32)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=get_dcp_group())
            has_local = bool(flag.item())
        self._local_step_ready[step] = has_local
        return has_local

    def prefetch(self, step: int) -> None:
        """Register a remote-only step to be streamed directly from object storage during ``load``."""
        if self.remote is None or step not in self.remote_steps or self._all_ranks_have_local_step(step):
            return
        self._remote_source = _RemoteCheckpointSource(
            remote=self.remote,
            step=step,
            label=f"{self.config.remote.dir.rstrip('/')}/step_{step}",
        )

    def prefetch_remote_dir(self, resume_url: str) -> Path:
        """Validate an external ``resume.dir`` object-store URL on rank 0 and register it for streaming ``load``."""
        parent_url, step = split_remote_step_url(resume_url)
        parent_remote = from_url(parent_url)

        def check_exists() -> None:
            try:
                obstore.head(parent_remote, trainer_metadata_key(step))
            except (FileNotFoundError, NotFoundError) as err:
                raise FileNotFoundError(f"Committed trainer checkpoint not found at {resume_url}") from err

        _broadcast_from_master(check_exists, error_context=f"checking remote resume.dir {resume_url}")
        self._remote_source = _RemoteCheckpointSource(
            remote=parent_remote,
            step=step,
            label=resume_url.rstrip("/"),
            is_external=True,
        )
        return get_step_path(remote_resume_cache_dir(self.ckpt_dir, resume_url), step)

    def _resolve_remote_source(self, step: int, path: Path | None) -> _RemoteCheckpointSource | None:
        """Return the remote store to stream ``step`` from, or None when reading from local disk."""
        if path is not None:
            return None
        if self._remote_source is not None and self._remote_source.step == step:
            if self._remote_source.is_external:
                return self._remote_source
            if self._all_ranks_have_local_step(step):
                return None
            return self._remote_source
        if self.remote is not None and step in self.remote_steps and not self._all_ranks_have_local_step(step):
            return _RemoteCheckpointSource(
                remote=self.remote,
                step=step,
                label=f"{self.config.remote.dir.rstrip('/')}/step_{step}",
            )
        return None

    def load_saved_data_state(self, step: int, path: Path | None = None) -> dict | None:
        """Read ``dataloader/rank_0.pt``'s dataset cursor from disk or object storage (broadcast from rank 0)."""
        if (remote_source := self._resolve_remote_source(step, path)) is not None:
            key = f"step_{step}/trainer/dataloader/rank_0.pt"
            raw = _broadcast_from_master(
                lambda: _read_remote_bytes(remote_source.remote, key),
                error_context=f"reading remote dataloader state {remote_source.label}",
            )
            if raw is None:
                return None
            return saved_data_state_from_loader_state(load_dataloader_state(io.BytesIO(raw)))
        ckpt_path = path if path is not None else self.get_ckpt_path(step)
        rank_0 = ckpt_path / "dataloader" / "rank_0.pt"
        if not rank_0.exists():
            return None
        return saved_data_state_from_loader_state(load_dataloader_state(rank_0))

    def dataloader_state_reader(self, step: int, path: Path | None = None) -> Callable[[int], dict | None]:
        """Return a per-rank dataloader checkpoint reader for disk or remote streaming."""
        if (remote_source := self._resolve_remote_source(step, path)) is not None:
            prefix = f"step_{step}/trainer/dataloader"

            def read_remote(saved_rank: int) -> dict | None:
                raw = _read_remote_bytes(remote_source.remote, f"{prefix}/rank_{saved_rank}.pt")
                return load_dataloader_state(io.BytesIO(raw)) if raw is not None else None

            return read_remote

        dl_dir = (path if path is not None else self.get_ckpt_path(step)) / "dataloader"

        def read_local(saved_rank: int) -> dict | None:
            rank_path = dl_dir / f"rank_{saved_rank}.pt"
            return load_dataloader_state(rank_path) if rank_path.exists() else None

        return read_local

    def resolve_latest_step(self, disk_step: int | None) -> int | None:
        """The later of ``disk_step``, the step the caller resolved on disk, and the latest step in the remote. None
        starts from scratch."""
        return max((step for step in (disk_step, *self.remote_steps) if step is not None), default=None)

    def save_to_path(
        self,
        path: Path,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress,
        dataloader: StatefulDataLoader | None = None,
        stale_remote: tuple[int, str | None] | None = None,
        moe_balancer: Stateful | None = None,
    ) -> tuple[Staging | None, Future] | None:
        """Save the trainer checkpoint to a given path. With ``async_save``, returns what ``_async_save`` does.
        ``stale_remote`` is another timeline's step this save replaces in the remote, and the version of its
        orchestrator checkpoint, if any (see ``_write_files``)."""
        self.logger.debug(f"Saving training checkpoint to {path}")
        start_time = time.perf_counter()

        app_state = AppState(
            model, optimizers, progress, frozen_params=not self._adapter_only, moe_balancer=moe_balancer
        )
        # A copy, so a background write holds this step's position of the local dataloader
        dataloader_state = copy.deepcopy(dataloader.state_dict()) if dataloader is not None else None
        self._build_mapping(model)
        write_adapter = self._adapter_writer(path, model, progress.step)

        if not self.config.async_save:
            self._write_files(path, dataloader_state, get_dcp_group(), stale_remote, write_adapter)
            dcp_save(
                {"app": app_state},
                storage_writer=self._storage_writer(path),
                planner=CheckpointSavePlanner("sync"),
                process_group=get_dcp_group(),
            )
            self.logger.debug(f"Saved training checkpoint in {format_time(time.perf_counter() - start_time)}")
            return None
        return self._async_save(app_state, path, dataloader_state, stale_remote, start_time, write_adapter)

    def _adapter_writer(self, path: Path, model: nn.Module, step: int) -> Callable[[], None] | None:
        """The master's write of a LoRA run's ``adapter/manifest.json`` into the step directory."""
        if self.adapter is None or not self.world.is_master:
            return None
        return partial(write_adapter_manifest, path.parent / ADAPTER_DIR, model, self.adapter, step)

    @property
    def _adapter_only(self) -> bool:
        return self.adapter is not None and self.adapter.adapter_only

    @property
    def _base_loaded(self) -> bool:
        """Whether the trainer loaded a LoRA run's base from ``model.name`` before loading a checkpoint."""
        return self.adapter is not None and self.adapter.base_from_model_name

    def _write_files(
        self,
        path: Path,
        dataloader_state: dict[str, Any] | None,
        group: torch.distributed.ProcessGroup,
        stale_remote: tuple[int, str | None] | None,
        write_adapter: Callable[[], None] | None,
    ) -> None:
        """Create the checkpoint directory and write the files next to the sharded state: the ``ModelFiles`` and a
        LoRA run's ``adapter/`` in the step directory, ``mapping.json`` and this rank's dataloader state. They come
        before the sharded state, so they are in place once ``.metadata`` appears. First the master removes
        ``stale_remote``'s step from the remote."""
        # Only the master works here; the rest wait at the barrier below, on `group`, so a slow remote delete holds
        # them there and not in a training collective. On a parallel FS (beegfs), concurrent mkdir from every rank
        # can re-raise FileExistsError (EEXIST + stale is_dir() metadata). DCP's own mkdir of `path` on every rank
        # then finds it in place.
        if self.world.is_master:
            if stale_remote is not None:
                # Another timeline's trainer files of the step would pass for this save's in the remote; delete
                # non-orchestrator keys plus any untouched old-timeline orchestrator checkpoint so a rewind never
                # leaves a committed step mixing a new trainer with an old orchestrator.
                step, orchestrator_version = stale_remote
                remove_remote_trainer_step(self.remote, step)
                if orchestrator_version:
                    remove_stale_remote_orchestrator_step(self.remote, step, orchestrator_version)
            # `trainer/` first: a step directory without it counts as complete (`is_ckpt_step_complete`)
            (path / "dataloader" if dataloader_state is not None else path).mkdir(parents=True, exist_ok=True)
            self.model_files.save(path.parent)
            if write_adapter is not None:
                write_adapter()
            if self.mapping is not None:
                (path / "mapping.json").write_text(json.dumps(self.mapping))
        torch.distributed.barrier(group=group)
        if dataloader_state is not None:
            torch.save(dataloader_state, path / "dataloader" / f"rank_{self.world.rank}.pt")

    def _async_save(
        self,
        app_state: AppState,
        path: Path,
        dataloader_state: dict[str, Any] | None,
        stale_remote: tuple[int, str | None] | None,
        start_time: float,
        write_adapter: Callable[[], None] | None,
    ) -> tuple[Staging | None, Future]:
        """Copy the state into pinned host buffers and write them from a background thread. Returns the copy (None
        once it is done) and the write future.

        The copy of GPU-resident state overlaps the next step, until ``wait_for_staging`` before its optimizer step.
        Offloaded optimizer state is updated outside the optimizer step (``full`` offload updates it during backward),
        so with an offload optimizer the copy finishes before this returns."""
        self._setup_async_save()
        staging = self.stager.stage({"app": app_state.async_state_dict()})
        write = self.writer.submit(self._write, staging, path, dataloader_state, stale_remote, write_adapter)
        if any(isinstance(optimizer, OffloadOptimizer) for optimizer in app_state.optimizers):
            staging.wait()
            staging = None
        self.logger.info(
            f"{'Staged' if staging is None else 'Started staging'} training checkpoint in "
            f"{format_time(time.perf_counter() - start_time)}, writing it in the background"
        )
        return staging, write

    def _setup_async_save(self) -> None:
        if self.stager is not None:
            return
        self.stager = PinnedStager()
        # A thread rather than DCP's writer process: sending DTensors to that process crashes on torch 2.13/2.14,
        # and it needs shared memory the size of the shard. A new thread's current device is 0, so without the
        # initializer its first CUDA call would create a context on GPU 0 for every rank.
        self.writer = ThreadPoolExecutor(
            max_workers=1, initializer=torch.cuda.set_device, initargs=(torch.cuda.current_device(),)
        )
        self.write_group = torch.distributed.new_group(backend="gloo", timeout=DCP_TIMEOUT)
        register_exit_callback(self.wait_before_exit)

    def prepare_async_save(self, model: nn.Module, optimizers: list[OptimizerLike], progress: Progress) -> None:
        """With ``async_save``, allocate the pinned staging buffers and populate DCP's plan caches on the first call,
        so no save allocates them or runs global planning while training. Allocated later, at a first save that comes
        when the container is near its memory limit, buffers the size of the rank's checkpoint shard wait for page
        cache reclaim and stall that rank. The full collection runs before planning, so it skips the plan caches and a
        later ``gc.freeze`` needs no collection of its own. Collective over ``self.write_group``: call it on every rank
        after every optimizer step, once the optimizer state exists."""
        if not self.config.async_save or self.stager is not None:
            return
        start_time = time.perf_counter()
        self._setup_async_save()
        staged = self.stager.stage({"app": AppState(model, optimizers, progress).async_state_dict()}).wait()
        gc.collect()
        torch.distributed.barrier(group=self.write_group)
        self.logger.info(
            f"Allocated checkpoint staging buffers in {format_time(time.perf_counter() - start_time)} (slowest rank)"
        )
        planner = CheckpointSavePlanner("async")
        dcp_save(staged, storage_writer=PlanningWriter(), planner=planner, process_group=self.write_group)
        self.logger.info(f"Planned checkpoint saves in {format_time(planner.plan_seconds)}")

    def _write(
        self,
        staging: Staging,
        path: Path,
        dataloader_state: dict[str, Any] | None,
        stale_remote: tuple[int, str | None] | None,
        write_adapter: Callable[[], None] | None,
    ) -> None:
        self._write_files(path, dataloader_state, self.write_group, stale_remote, write_adapter)
        # The default writer's copy-ahead loader syncs the thread's current stream, which is the default
        # stream training runs on, about once per tensor. The staged tensors are already in pinned host memory.
        writer = self._storage_writer(path, per_thread_copy_ahead=0)
        dcp_save(
            staging.wait(),
            storage_writer=writer,
            planner=CheckpointSavePlanner("async"),
            process_group=self.write_group,
        )

    def _storage_writer(self, path: Path, **kwargs: Any) -> CheckpointWriter:
        sync_mib = self.config.write_sync_mib
        return CheckpointWriter(path, sync_bytes=None if sync_mib is None else sync_mib * 1024**2, **kwargs)

    def _build_mapping(self, model: nn.Module) -> None:
        """Build the prime -> HF conversion of the saved model weights (``mapping.json``), so a reader can
        serve the checkpoint in HF names without converting it. Only the first call builds it."""
        if self.mapping_built:
            return
        self.mapping_built = True
        if self._adapter_only:
            self.logger.info("Not writing mapping.json: adapter-only checkpoints hold no base weights to map")
            return
        if not isinstance(model, PreTrainedModelPrimeRL):
            self.logger.info("Not writing mapping.json: only PrimeRL models declare their HF conversion")
            return
        shapes = {key: value.shape for key, value in get_model_state_dict(model).items()}
        loras = _lora_adapters(model, shapes)
        if loras is None:
            self.logger.info("Not writing mapping.json: model uses an unsupported LoRA layout")
            return
        tensors = view_mapping(model.conversion_chain(model.config), shapes, loras=loras or None)
        if tensors is None:
            self.logger.info(
                "Not writing mapping.json: the conversion to HF is more than views, concats, and LoRA merges"
            )
            return
        self.mapping = {"prefix": "app.model.", "tensors": tensors}

    def load_from_path(
        self,
        path: Path,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress | None,
        dataloader: StatefulDataLoader | None = None,
        moe_balancer: Stateful | None = None,
        *,
        base_loaded: bool = False,
    ):
        """Load the trainer checkpoint from a given path (in-place). ``base_loaded`` as in ``_load_app_state``."""
        self.logger.debug(f"Loading training checkpoint from {path}")
        start_time = time.perf_counter()

        _load_app_state(
            path,
            model,
            optimizers,
            progress,
            model_only=self.skip_optimizer,
            base_loaded=base_loaded,
            moe_balancer=moe_balancer,
        )

        # Load the dataloader
        if dataloader is not None:
            dataloader_path = path / "dataloader" / f"rank_{self.world.rank}.pt"
            if not dataloader_path.exists():
                self.logger.warning(
                    f"No dataloader state at {dataloader_path} (the saved run had fewer ranks): this rank loads rank "
                    "0's, from which the data reads on"
                )
                dataloader_path = path / "dataloader" / "rank_0.pt"
                if not dataloader_path.exists():
                    raise RuntimeError(
                        f"Couldn't fallback to using the master rank's dataloader checkpoint, because dataloder checkpoint was not found at path {dataloader_path}. Cannot resume training."
                    )
            state = load_dataloader_state(dataloader_path)
            dataloader.load_state_dict(with_workers(state, dataloader.num_workers))

        self.logger.debug(f"Loaded training checkpoint in {format_time(time.perf_counter() - start_time)}")

    def _load_remote_dataloader(self, remote_source: _RemoteCheckpointSource, dataloader: StatefulDataLoader) -> None:
        prefix = f"step_{remote_source.step}/trainer/dataloader"
        rank_key = f"{prefix}/rank_{self.world.rank}.pt"
        raw = _read_remote_bytes(remote_source.remote, rank_key)
        if raw is None:
            self.logger.warning(
                f"No dataloader state at {remote_source.label}/trainer/dataloader/rank_{self.world.rank}.pt "
                "(the saved run had fewer ranks): this rank loads rank 0's, from which the data reads on"
            )
            raw = _read_remote_bytes(remote_source.remote, f"{prefix}/rank_0.pt")
            if raw is None:
                raise RuntimeError(
                    "Couldn't fallback to using the master rank's dataloader checkpoint, because dataloader "
                    f"checkpoint was not found at {remote_source.label}/trainer/dataloader/rank_0.pt. Cannot resume training."
                )
        state = load_dataloader_state(io.BytesIO(raw))
        dataloader.load_state_dict(with_workers(state, dataloader.num_workers))

    def load_from_remote(
        self,
        remote_source: _RemoteCheckpointSource,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress | None,
        dataloader: StatefulDataLoader | None = None,
        moe_balancer: Stateful | None = None,
        *,
        base_loaded: bool = False,
    ) -> None:
        """Stream the trainer checkpoint directly from object storage into memory/GPUs (0 bytes written to disk).
        ``base_loaded`` as in ``_load_app_state``."""
        self.logger.info(f"Streaming training checkpoint from {remote_source.label}")
        start_time = time.perf_counter()

        config_bytes = _broadcast_from_master(
            lambda: _read_remote_bytes(remote_source.remote, f"step_{remote_source.step}/config.json"),
            error_context=f"reading remote checkpoint config from {remote_source.label}",
        )
        metadata_bytes = _broadcast_from_master(
            lambda: _read_remote_bytes(remote_source.remote, trainer_metadata_key(remote_source.step)),
            error_context=f"reading remote checkpoint metadata from {remote_source.label}",
        )
        if metadata_bytes is None:
            raise FileNotFoundError(f"Committed trainer checkpoint not found at {remote_source.label}")
        saved_config = json.loads(config_bytes.decode()) if config_bytes is not None else None
        check_model_config_dict(self.model_files.config, saved_config, remote_source.label)

        metadata = load_dcp_metadata(metadata_bytes)
        reader = self._streaming_reader(remote_source, metadata)
        _load_app_state(
            None,
            model,
            optimizers,
            progress,
            model_only=self.skip_optimizer,
            base_loaded=base_loaded,
            storage_reader=reader,
            metadata=metadata,
            moe_balancer=moe_balancer,
        )
        if dataloader is not None:
            self._load_remote_dataloader(remote_source, dataloader)
        self.logger.info(
            f"Streamed training checkpoint from {remote_source.label} in {format_time(time.perf_counter() - start_time)}"
        )

    def _streaming_reader(
        self, remote_source: _RemoteCheckpointSource, metadata: Metadata
    ) -> StreamingObjectStoreReader:
        return StreamingObjectStoreReader(
            remote=remote_source.remote,
            prefix=f"step_{remote_source.step}/trainer",
            metadata=metadata,
            step=remote_source.step,
            on_progress=self.live_progress.report_transfer,
            world_size=self.world.world_size,
            local_world_size=self.world.local_world_size,
            is_master=self.world.is_master,
        )

    def load_weights(
        self, path: Path | str, model: nn.Module, optimizers: list[OptimizerLike], *, base_loaded: bool = False
    ) -> None:
        """Load only the model weights of the trainer checkpoint at ``path`` (in-place). An object store URL
        (``s3://.../step_<N>/trainer`` or ``s3://.../step_<N>``) streams each rank's model shards into memory, the
        way a resume with ``skip_optimizer`` does, without writing to disk or reading the optimizer state.
        ``base_loaded`` as in ``_load_app_state``."""
        start_time = time.perf_counter()
        if is_remote_url(path):
            step_url = str(path).rstrip("/").removesuffix("/trainer")
            parent_url, step = split_remote_step_url(step_url)
            remote_source = _RemoteCheckpointSource(remote=from_url(parent_url), step=step, label=step_url)
            self.logger.info(f"Initializing weights by streaming {step_url}")
            metadata_bytes = _broadcast_from_master(
                lambda: _read_remote_bytes(remote_source.remote, trainer_metadata_key(step)),
                error_context=f"reading remote checkpoint metadata from {step_url}",
            )
            if metadata_bytes is None:
                raise FileNotFoundError(f"No committed trainer checkpoint at {step_url}")
            metadata = load_dcp_metadata(metadata_bytes)
            reader = self._streaming_reader(remote_source, metadata)
            _load_app_state(
                None,
                model,
                optimizers,
                progress=None,
                model_only=True,
                base_loaded=base_loaded,
                storage_reader=reader,
                metadata=metadata,
            )
        else:
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"No trainer checkpoint at {path}")
            self.logger.info(f"Initializing weights from {path}")
            _load_app_state(path, model, optimizers, progress=None, model_only=True, base_loaded=base_loaded)
        self.logger.debug(f"Loaded weights in {format_time(time.perf_counter() - start_time)}")

    def load(
        self,
        step: int,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress | None,
        dataloader: StatefulDataLoader | None = None,
        path: Path | None = None,
        moe_balancer: Stateful | None = None,
    ) -> None:
        """Load the trainer checkpoint for a given step (in-place). ``path`` overrides
        where the checkpoint is read from (an external run's local ``step_<N>/trainer``)."""
        if (remote_source := self._resolve_remote_source(step, path)) is not None:
            manifest_key = f"step_{remote_source.step}/{ADAPTER_DIR}/{ADAPTER_MANIFEST}"
            base_loaded = self._check_resumed_base(
                partial(_read_remote_bytes, remote_source.remote, manifest_key), remote_source.label
            )
            self.load_from_remote(
                remote_source,
                model,
                optimizers,
                progress,
                dataloader,
                base_loaded=base_loaded,
                moe_balancer=moe_balancer,
            )
            source_label: Path | str = remote_source.label
        else:
            ckpt_path = path if path is not None else self.get_ckpt_path(step)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
            check_model_config(self.model_files.config, ckpt_path.parent)
            manifest_path = ckpt_path.parent / ADAPTER_DIR / ADAPTER_MANIFEST
            base_loaded = self._check_resumed_base(partial(_read_local_bytes, manifest_path), str(ckpt_path.parent))
            self.load_from_path(
                ckpt_path, model, optimizers, progress, dataloader, base_loaded=base_loaded, moe_balancer=moe_balancer
            )
            source_label = ckpt_path
        if progress is not None and progress.step != step:
            raise RuntimeError(
                f"The checkpoint at {source_label} finished step {progress.step}, not the resume step {step} (with "
                "resume.dir, the step comes from the directory name): the learning rate schedule would be out of step"
            )

    def finish_on_sigterm(self) -> None:
        """On SIGTERM, finish the checkpoint in flight (a save in progress or a background write) and its uploads to
        ``ckpt.remote``, then exit with 143. A launcher gives the trainer ``ckpt.stop_grace_s`` for it.

        A thread does it: Python runs signal handlers only between the main thread's bytecodes, and the main thread can
        be inside a collective, or waiting for the inference engines to join, that never returns. If the main thread does
        run the handler, it leaves the training loop and waits for the thread at its exit."""
        wakeup, on_signal = socket.socketpair()
        on_signal.setblocking(False)
        stop = threading.Thread(target=self._stop_on_sigterm, args=(wakeup, on_signal), daemon=True, name="stop")
        stop.start()

        def wait_for_stop() -> bool:
            if self._stopping:
                stop.join()
            return False

        register_exit_callback(wait_for_stop)
        signal.signal(signal.SIGTERM, self._on_stop_signal)
        signal.set_wakeup_fd(on_signal.fileno(), warn_on_full_buffer=False)

    def _stop_on_sigterm(self, wakeup: socket.socket, on_signal: socket.socket) -> None:
        # Holds ``on_signal`` too: the wakeup fd is only its number, so it must not be collected.
        while signal.SIGTERM not in wakeup.recv(64):
            pass
        try:
            with self._finishing():
                self._stop()
        finally:
            exit_now(128 + signal.SIGTERM)

    def _on_stop_signal(self, signum: int, frame: Any) -> None:
        if self._stopping:
            return
        self._stopping = True
        if self._work._is_owned():
            self._stop_deferred = True
            return
        raise SystemExit(128 + signum)

    def _stop(self) -> None:
        if self.pending is not None:
            self.logger.warning(f"Stopping: finishing the checkpoint of step {self.pending.step} first")
        if self.sync is not None:
            self.logger.warning("Stopping: finishing the checkpoint uploads first")
        try:
            self.close()
        except Exception as error:
            self.logger.error(f"Stopping without a finished checkpoint: {error}")
        self.logger.warning("Stopping on SIGTERM")
        # The monitors deliver what they have queued in their exit hooks
        atexit._run_exitfuncs()

    @contextmanager
    def _finishing(self):
        """Run a save, wait, or close to its end, even when a stop signal arrives during it."""
        with self._work:
            yield
        if self._stop_deferred and not self._work._is_owned():
            self._stop_deferred = False
            raise SystemExit(128 + signal.SIGTERM)

    def _check_resumed_base(self, read_manifest: Callable[[], bytes | None], label: str) -> bool:
        """Whether a LoRA step resumes on the base loaded from ``model.name``, so the step's own copy of the base, if
        it has one, is not read again. That needs the step's manifest, checked on the master against the loaded base.
        A step without a manifest predates it and loads the base it holds."""
        if not self._base_loaded:
            return False

        def check() -> bool:
            raw = read_manifest()
            if raw is None:
                return False
            check_adapter_base(json.loads(raw), self.adapter.base_model, label)
            return True

        return bool(master_value(check, error_context=f"checking the base model of {label}"))

    def init_adapter(self, step_dir: str, model: nn.Module, optimizers: list[OptimizerLike]) -> None:
        """Start the adapter from another LoRA run's checkpoint step (``model.lora.init_from``), local or remote,
        after checking on the master that the step's manifest matches this run's base and LoRA settings."""

        def check() -> None:
            raw = _read_step_file(step_dir, f"{ADAPTER_DIR}/{ADAPTER_MANIFEST}")
            if raw is None:
                raise FileNotFoundError(
                    f"{step_dir} has no {ADAPTER_DIR}/{ADAPTER_MANIFEST}, so its base and LoRA settings are unknown: "
                    "only a step saved with the adapter manifest can start an adapter"
                )
            check_adapter_init(json.loads(raw), model, self.adapter, step_dir)

        master_value(check, error_context=f"checking the adapter of {step_dir}")
        self.logger.info(f"Initializing the adapter from {step_dir}")
        self.load_weights(get_step_trainer_dir(step_dir), model, optimizers, base_loaded=True)

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress,
        dataloader: StatefulDataLoader | None = None,
        moe_balancer: Stateful | None = None,
    ) -> None:
        """Save the full checkpoint state for a specified step. With ``async_save``, this returns once the state is
        staged (without optimizer offload, once staging started) and the write finishes in the background: call
        ``wait_for_staging`` before the next optimizer step and ``wait`` before relying on the checkpoint."""
        with self._finishing():
            self._save(step, model, optimizers, progress, dataloader, moe_balancer)

    def _save(
        self,
        step: int,
        model: nn.Module,
        optimizers: list[OptimizerLike],
        progress: Progress,
        dataloader: StatefulDataLoader | None,
        moe_balancer: Stateful | None = None,
    ) -> None:
        # One save in flight: the previous write must finish before its host buffers are reused
        self.wait()
        start_time = time.perf_counter()
        ckpt_path = self.get_ckpt_path(step)
        stale_remote = (step, self.stale_orchestrator_versions.get(step)) if step in self.stale_remote_steps else None
        self.stale_remote_steps.discard(step)
        self.stale_orchestrator_versions.pop(step, None)
        futures = self.save_to_path(
            ckpt_path,
            model,
            optimizers,
            progress,
            dataloader,
            stale_remote=stale_remote,
            moe_balancer=moe_balancer,
        )
        if futures is None:
            self._register(step)
        else:
            staging, write = futures
            self.pending = PendingSave(step=step, staging=staging, write=write, start_time=start_time)
            write.add_done_callback(self.pending.record_end_time)

    def _register(self, step: int) -> None:
        """Count a fully written checkpoint, making it visible to ``maybe_clean``, and queue its upload."""
        self._local_step_ready.pop(step, None)
        if self._remote_source is not None and not self._remote_source.is_external and self._remote_source.step == step:
            self._remote_source = None
        if step not in self.ckpt_steps:
            bisect.insort(self.ckpt_steps, step)
        if self.config.remote is not None and step not in self.remote_steps:
            bisect.insort(self.remote_steps, step)
        self._send(f"upload {step}")

    def wait_for_staging(self) -> None:
        """The mutation fence of an async save: call before anything mutates the checkpointed state (the
        optimizer step). Blocks until a pending save has copied the state to host memory; its write may still run.
        Also registers a write that has finished, and raises if it failed."""
        if self.pending is None:
            return
        if self.pending.staging is not None:
            start_time = time.perf_counter()
            self.pending.staging.wait()
            self.pending.staging = None
            self.logger.info(f"Waited {format_time(time.perf_counter() - start_time)} for checkpoint staging")
        if self.pending.write.done():
            self.wait()

    def wait(self, timeout: float | None = None) -> None:
        """Block until the pending save is written to storage, or raise ``TimeoutError`` after ``timeout`` seconds.
        Raises if the write failed."""
        if self.pending is None:
            return
        with self._finishing():
            self._wait(timeout)

    def _wait(self, timeout: float | None) -> None:
        pending = self.pending
        wait_start_time = time.perf_counter()
        try:
            try:
                # Raises the background writer's exception, so a failed write stops training instead of being lost
                pending.write.result(timeout=timeout)
            except TimeoutError:
                if not pending.write.done():
                    raise
                # The write finished after the timeout fired: take its result (or error) after all
                pending.write.result()
        finally:
            # Kept while the write runs, so a wait that times out or is interrupted (Ctrl-C) leaves it pending
            if pending.write.done():
                self.pending = None
        # The done callback may still be running
        end_time = pending.end_time or time.perf_counter()
        self.logger.info(
            f"Wrote checkpoint for step {pending.step} in {format_time(end_time - pending.start_time)} "
            f"(waited {format_time(time.perf_counter() - wait_start_time)} for it now)"
        )
        self._register(pending.step)

    def wait_before_exit(self) -> bool:
        """Let a pending async write finish before the process exits on a failure, so its step is kept on local disk.
        Ctrl-C and SIGKILL end every rank without reaching this wait; SIGTERM goes to ``finish_on_sigterm``. The wait is bounded: a lost peer would otherwise hold the write's collectives for the gloo timeout. A
        failed or unfinished write is logged, not raised, so it does not replace the error the process exits with.
        Returns whether the write is still running, inside the write group's collectives."""
        if self.pending is None:
            return False
        step = self.pending.step
        self.logger.info(
            f"Waiting up to {format_time(EXIT_WAIT_TIMEOUT_SECONDS)} for the checkpoint write of step {step} "
            "before exiting"
        )
        try:
            self.wait(timeout=EXIT_WAIT_TIMEOUT_SECONDS)
        except Exception:
            # Decided by the write's state, so a write that itself failed with a TimeoutError is reported as failed
            if self.pending is not None and not self.pending.write.done():
                self.logger.error(f"The checkpoint of step {step} was not written in time; a resume skips it")
                return True
            self.logger.opt(exception=True).error("The checkpoint write failed")
        return False

    def _delete_in_background(self, step_path: Path) -> None:
        """Rename a step directory out of the step names, then remove it in the deleter thread. The rename is atomic,
        so a process killed mid-removal leaves an entry of the trash directory that no step listing reads (removed at
        the next start), never a partial step that a resume could pick."""
        trash_path = self.ckpt_dir / TRASH_DIR / f"{step_path.name}-{time.time_ns()}"
        try:
            trash_path.parent.mkdir(exist_ok=True)
            step_path.rename(trash_path)
        except OSError as error:
            self.logger.warning(f"Failed to move {step_path} out of the checkpoints: {error}, skipping cleanup")
            return
        self.deleting = self._deleter().submit(try_rmtree, trash_path)

    def _deleter(self) -> ThreadPoolExecutor:
        if self.deleter is None:
            self.deleter = ThreadPoolExecutor(max_workers=1)
        return self.deleter

    def maybe_clean(self) -> None:
        """Delete past checkpoints by the disk's and the remote's keep_last and keep_interval policies. With a remote,
        the deletions are queued on node 0's sync process after the uploads, so a step never leaves the disk before it
        is in the remote."""
        remote = self.config.remote
        steps_to_keep = kept_ckpt_steps(self.ckpt_steps, self.config.keep_last, self.config.keep_interval)
        remote_steps_to_keep = kept_ckpt_steps(
            self.remote_steps, remote and remote.keep_last, remote and remote.keep_interval
        )
        # Only the master deletes, so ranks never race on a shared disk. Without a remote, removing a large checkpoint
        # can take minutes on a parallel FS, so it runs in the background; with one, node 0's sync process (the
        # master's) deletes it after its upload.
        if self.world.is_master:
            if self.deleting is not None and not self.deleting.done():
                self.logger.warning(
                    "Past checkpoints are deleted slower than new ones are saved; waiting for the deletions"
                )
                self.deleting.result()
            for step in self.ckpt_steps:
                if step in steps_to_keep:
                    continue
                if remote is None:
                    self._delete_in_background(get_step_path(self.ckpt_dir, step))
                else:
                    self._send(f"delete-local {step}")
            for step in self.remote_steps:
                if step not in remote_steps_to_keep:
                    self._send(f"delete-remote {step}")
        for step in self.ckpt_steps:
            if step not in steps_to_keep:
                self._local_step_ready.pop(step, None)
        self.ckpt_steps = [step for step in self.ckpt_steps if step in steps_to_keep]
        self.remote_steps = [step for step in self.remote_steps if step in remote_steps_to_keep]

    def released_uploads(self) -> set[int]:
        return self.replies.released() if self.replies is not None else set()

    def _check_sync(self) -> None:
        if (exit_code := self.sync.poll()) is not None:
            raise RuntimeError(f"The checkpoint sync process exited with code {exit_code}, see its error above")

    def _receive(self, expected: str) -> None:
        """Block on the local sync process's answer. Only the local rank 0 owns one."""
        if self.sync is None:
            return
        assert self.replies is not None
        answer = self.replies.answers.get()
        if answer != expected:
            self._check_sync()
            raise RuntimeError(f"The checkpoint sync process answered {answer!r} instead of {expected!r}")

    def _send(self, command: str) -> None:
        """Queue a command on the local sync process. Only the local rank 0 owns one."""
        if self.sync is None:
            return
        self._check_sync()
        self.sync.stdin.write(f"{command}\n")
        self.sync.stdin.flush()

    def _start_sync(self) -> subprocess.Popen:
        args = [
            sys.executable,
            "-m",
            "prime_rl.trainer.ckpt_sync",
            self.config.remote.dir,
            str(self.ckpt_dir),
            f"--node-rank={self.world.rank // self.world.local_world_size}",
            f"--num-nodes={self.world.num_nodes}",
            f"--ranks-per-node={self.world.local_world_size}",
            "--report-progress",
        ]
        store = torch.distributed.distributed_c10d._get_default_store() if self.world.num_nodes > 1 else None
        self.replies = SyncReplies(self.world.rank // self.world.local_world_size, self.world.num_nodes, store)
        sync = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert sync.stdout is not None
        self._reply_thread = threading.Thread(
            target=self.replies.consume,
            args=(sync.stdout, self.live_progress.report_transfer),
            daemon=True,
            name="ckpt-replies",
        )
        self._reply_thread.start()
        return sync


def prepare_resumed_model_files(
    model: TrainerModelConfig,
    tokenizer: TokenizerConfig,
    ckpt_dir: Path,
    resume: ResumeConfig | None,
    ckpt_config: TrainerCheckpointConfig | None,
    checkpoint_step: int | None,
    *,
    require_orchestrator: bool = False,
) -> tuple[int | None, Path | None, RemoteSteps | None]:
    """List the remote store once on rank 0, broadcast the resolved resume step and remote summary to all ranks,
    and fetch remote ``ModelFiles`` (``config.json``, tokenizer) on every node before ``use_resumed_model_files``."""
    from prime_rl.trainer.model import use_resumed_model_files

    world = get_world()
    remote_dir = ckpt_config.remote.dir if ckpt_config is not None and ckpt_config.remote is not None else None
    remote_steps: RemoteSteps | None = None
    if remote_dir is not None:
        # List the remote bucket once on rank 0 and broadcast so 512-rank runs never burst-list S3/R2
        # and every rank agrees on the exact step and stale sets.
        payload: list[object] = [None, checkpoint_step, False]
        master_error: BaseException | None = None
        if world.is_master:
            try:
                rs = list_remote_steps(from_url(remote_dir))
                resolved_step = checkpoint_step
                if resume is not None and resume.dir is None and resume.step is None:
                    resolved_step = resolve_latest_step(
                        ckpt_dir, rs, require_orchestrator=require_orchestrator, remote_dir=remote_dir
                    )
                payload[0] = rs
                payload[1] = resolved_step
            except BaseException as err:
                master_error = err
                payload[2] = True
        torch.distributed.broadcast_object_list(payload, src=0, group=get_dcp_group())
        if payload[2]:
            if master_error is not None:
                raise master_error
            raise RuntimeError("Rank 0 failed while listing remote checkpoints; see rank 0 logs")
        remote_steps = payload[0]  # type: ignore[assignment]
        checkpoint_step = payload[1]  # type: ignore[assignment]
    else:
        checkpoint_step = master_value(lambda: checkpoint_step, error_context="resolving the resume step")

    if resume is None:
        return None, None, remote_steps

    remote_parent_url: str | None = None
    if (resume_url := resume.remote_url) is not None:
        remote_parent_url, checkpoint_step = split_remote_step_url(resume_url)
        step_dir = get_step_path(remote_resume_cache_dir(ckpt_dir, resume_url), checkpoint_step)
    elif resume.local_dir is not None:
        checkpoint_step = resume.dir_step
        step_dir = resume.local_dir
    else:
        remote_parent_url = remote_dir
        if checkpoint_step is None:
            return None, None, remote_steps
        step_dir = get_step_path(ckpt_dir, checkpoint_step)

    if has_step_dir_name(model.name):
        if remote_parent_url is not None and master_value(
            pull_model_files,
            remote_parent_url,
            checkpoint_step,
            step_dir,
            error_context=f"pulling the model files of {step_dir} on rank 0",
        ):
            run_on_local_master(
                pull_model_files,
                remote_parent_url,
                checkpoint_step,
                step_dir,
                error_context=f"pulling the model files of {step_dir}",
            )
        if _exists_on_every_node(step_dir / "config.json"):
            use_resumed_model_files(model, tokenizer, step_dir)
        else:
            get_logger().warning(f"{step_dir} has no config.json; resuming with model.name={model.name}")
    return checkpoint_step, step_dir, remote_steps


def prepare_init_checkpoint(
    model: TrainerModelConfig,
    tokenizer: TokenizerConfig,
    *,
    resuming: bool = False,
) -> Path | str | None:
    """The trainer checkpoint a fresh run initializes its weights from: ``model.name``'s ``trainer/`` when it is a
    checkpoint step directory and ``model.init`` is ``pretrained``. A remote step directory's ``ModelFiles`` are
    fetched to a local cache first (by each node's local rank 0), which ``model.name`` and an unset ``tokenizer.name``
    then point at for local config/tokenizer loading; callers needing the configured model identifier (e.g. weight
    broadcast) should retain ``model.name`` beforehand. Its weights stream from the remote in
    ``CheckpointManager.load_weights``.

    On resume, weights come from the resumed checkpoint. A legacy step without its own ``ModelFiles`` still
    needs the config and tokenizer from the original ``model.name``."""
    step_dir = model.name
    if not master_value(is_checkpoint_step_dir, step_dir, error_context=f"checking model.name {step_dir}"):
        return None
    if is_remote_url(step_dir):
        run_on_local_master(
            fetch_remote_model_files, step_dir, error_context=f"fetching the remote model files of {step_dir}"
        )
        local_dir = remote_model_files_dir(step_dir)
        if tokenizer.name in (None, model.name):
            tokenizer.name = str(local_dir)
        model.name = str(local_dir)
    else:
        _exists_on_every_node(Path(step_dir) / "config.json")
    if resuming:
        return None
    return get_step_trainer_dir(step_dir) if model.init.type == "pretrained" else None


def _exists_on_every_node(path: Path) -> bool:
    """False if rank 0 does not see ``path``; else True, unless some node does not see it, which fails every rank."""
    if not master_value(marker_exists, path, error_context=f"checking for {path}"):
        return False
    run_on_local_master(_require_visible, path, error_context=f"checking for {path}")
    return True


def _require_visible(path: Path) -> None:
    """Fail unless this node sees ``path``, with ``marker_exists``, which makes NFS revalidate a cached "not found"."""
    if not marker_exists(path):
        raise FileNotFoundError(
            f"Rank 0 sees {path}, but this node does not: its mount of the checkpoint directory is broken, or the "
            "directory is not shared across nodes (then set ckpt.remote.dir to resume through an object store)"
        )


def setup_ckpt_manager(
    output_dir: Path,
    ckpt_config: TrainerCheckpointConfig | None,
    model_files: ModelFiles,
    resume: ResumeConfig | None = None,
    *,
    remote_steps: RemoteSteps | None = None,
    adapter: CheckpointAdapter | None = None,
) -> CheckpointManager:
    """The checkpoint manager always exists: ``resume`` decides whether it loads,
    ``ckpt`` whether it saves (a resume without ``ckpt`` loads but saves nothing)."""
    return CheckpointManager(
        ckpt_output_dir(output_dir, ckpt_config),
        ckpt_config or TrainerCheckpointConfig(),
        model_files,
        resume,
        remote_steps=remote_steps,
        adapter=adapter,
    )


# Compat, remove once no run resumes from such a checkpoint. Full offload used to save the BF16 GPU weights as the model
# weights and its FP32 masters in the optimizer state. A resume with full offload reads such a checkpoint in that
# layout, so that the masters load exactly; other loads read its BF16 model weights, as they did.
def _saved_masters_in_optimizer_state(saved_keys: set[str], optimizers: list[OptimizerLike]) -> bool:
    keys = {optimizer.checkpoint_weights_key for optimizer in optimizers if _keeps_weights(optimizer)}
    return any(name.rsplit(".", 1)[-1] in keys for name in saved_keys)


def _frozen_state_dict_keys(model: nn.Module) -> set[str]:
    """The model state dict keys of the frozen parameters. A LoRA module's state dict hook drops the ``base_layer.``
    of its base weights' names, which torch's ``ignore_frozen_params`` does not know: it looks the names up unchanged
    and fails with a KeyError."""
    return {
        re.sub(r"(^|\.)base_layer\.", r"\1", fqn)
        for name, param in model.named_parameters()
        if not param.requires_grad
        for fqn in _get_fqns(model, name)
    }


def _load_app_state(
    path: Path | None,
    model: nn.Module,
    optimizers: list[OptimizerLike],
    progress: Progress | None,
    *,
    model_only: bool,
    base_loaded: bool,
    storage_reader: StorageReader | None = None,
    metadata: Metadata | None = None,
    moe_balancer: Stateful | None = None,
) -> None:
    """Load a trainer checkpoint into ``model``, ``optimizers`` and ``progress``. ``base_loaded`` says that a LoRA
    model holds the checkpoint's frozen base already, checked against its manifest: then only the rest is read, even
    from a checkpoint that holds the base. Otherwise the base must come from the checkpoint."""
    if storage_reader is None:
        storage_reader = SafeFileSystemReader(path)
    if metadata is None:
        metadata = storage_reader.read_metadata()
    checkpoint_keys = set(metadata.state_dict_metadata)
    frozen_keys = {f"{MODEL_STATE_PREFIX}{key}" for key in _frozen_state_dict_keys(model)}
    lora = has_lora_layers(model)
    if lora and not base_loaded and frozen_keys.isdisjoint(checkpoint_keys):
        raise ValueError(
            "The checkpoint holds only a LoRA adapter and no base: resuming from it needs model.name to be an HF "
            "model, not a checkpoint step"
        )
    frozen_params = not (lora and base_loaded)
    saved_keys = None if model_only else checkpoint_keys
    if saved_keys is not None:
        _check_param_group_count(saved_keys, optimizers)
    app_state = AppState(
        model,
        optimizers,
        progress,
        optimizer_state=not model_only,
        masters_in_optimizer_state=saved_keys is not None and _saved_masters_in_optimizer_state(saved_keys, optimizers),
        saved_keys=saved_keys,
        frozen_params=frozen_params,
        moe_balancer=moe_balancer,
    )
    dcp_load(
        state_dict={"app": app_state},
        storage_reader=storage_reader,
        planner=SafeLoadPlanner(),
        process_group=get_dcp_group(),
    )
    # DCP materializes the optimizer state with a zero-grad step, which allocates a full set of
    # gradients. Left in the allocator cache, those blocks fragment the pool and the first step
    # reserves on top of them instead of reusing them.
    gc.collect()
    torch.cuda.empty_cache()
    if model_only:
        for optimizer in optimizers:
            if isinstance(optimizer, OffloadOptimizer):
                optimizer.finish_model_only_checkpoint_load()
