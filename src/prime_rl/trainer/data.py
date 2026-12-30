import io
from collections import defaultdict
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import numpy as np
import torch
from jaxtyping import Bool, Int
from torch import Tensor
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset, get_worker_info
from torchdata.stateful_dataloader import StatefulDataLoader

from prime_rl.configs.components.trainer.data import BaseDataConfig
from prime_rl.utils.logger import get_logger


class Sample(TypedDict):
    input_ids: Int[np.ndarray, "seq"]
    position_ids: Int[np.ndarray, "seq"]
    loss_mask: Bool[np.ndarray, "seq"]
    target_ids: Int[np.ndarray, "seq"]
    seq_lens: list[int]
    mm_kwargs: dict[str, Tensor] | None
    mm_token_type_ids: Int[np.ndarray, "seq"] | None
    mutation_programs: NotRequired[list[str | None] | None]
    kv_unit_block_size: NotRequired[int]


class Batch(TypedDict):
    input_ids: Int[Tensor, "batch seq"]
    position_ids: Int[Tensor, "batch seq"]
    target_ids: Int[Tensor, "batch seq"]
    loss_mask: Bool[Tensor, "batch seq"]
    seq_lens: Int[Tensor, "packed"]
    mm_kwargs: dict[str, Tensor] | None
    mm_token_type_ids: Int[Tensor, "batch seq"] | None
    mutation_programs: NotRequired[list[str | None] | None]
    mvcc_plan: NotRequired[object | None]
    kv_unit_block_size: NotRequired[int]


class StatefulIterableDataset(Stateful, IterableDataset):
    """Iterable (infinite) and stateful (checkpointable) dataset, read by data rank ``dp_rank * num_workers +
    worker_id`` of ``dp_size * num_workers`` (`ParallelDims.data_parallel`)."""

    def __init__(self, dp_rank: int = 0, dp_size: int = 1):
        self.step, self.epoch = 0, 0
        self.num_samples = defaultdict(int)
        self.num_tokens = defaultdict(int)
        self.fast_forward = False
        self.dp_rank, self.dp_size = dp_rank, dp_size
        self._setup_world_info()

    def state_dict(self) -> dict:
        return {"step": self.step, "epoch": self.epoch}

    def load_state_dict(self, state_dict: dict):
        assert "step" in state_dict and "epoch" in state_dict
        self.fast_forward = True
        self.step = state_dict["step"]
        self.epoch = state_dict["epoch"]

    def _setup_world_info(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id, num_workers = 0, 1
        self.data_rank = self.dp_rank * num_workers + worker_id
        self.data_world_size = self.dp_size * num_workers


SKIP_DATALOADER = (
    "With ckpt.skip_dataloader the run resumes without the data state: the data starts over from step 0, in the same "
    "order as at the run's start (a different data.seed gives a different order)."
)


def due(read: np.ndarray, start: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """When the sources of a mixture are due (weighted fair queuing): what a source read (tokens in pretraining, draws
    in SFT) since the mixture last changed (``start``), over its weight; never for a source without weight."""
    with np.errstate(divide="ignore"):
        return np.where(weights > 0, (read - start) / weights, np.inf)


def mixture_changed(saved: dict[str, dict], now: dict[str, dict], log: bool) -> bool:
    """Whether the mixture of the sources ``now`` differs, in shares or order, from that of a checkpoint's sources
    ``saved`` (by name, each a weight and the facts of its data). Sources match by name: a kept source reads on where
    it stopped, which needs the same data, so one whose facts differ raises. With ``log``, a changed mixture logs a line
    per source."""
    for name, source in now.items():
        for key, value in source.items():
            if name in saved and key != "weight" and saved[name].get(key) != value:
                raise ValueError(
                    f"Source {name}: {key} {saved[name].get(key)!r} -> {value!r}, so it can't read on where it "
                    "stopped. Keep its data and the settings that size it, or rename the source to read it from the "
                    f"start. {SKIP_DATALOADER}"
                )

    def shares(sources: dict[str, dict]) -> dict[str, float]:
        total = sum(source["weight"] for source in sources.values())
        return {name: source["weight"] / total for name, source in sources.items()}

    # In order too: ties go to the first source.
    before, after = shares(saved), shares(now)
    if list(before.items()) == list(after.items()):
        return False
    if log:
        for name, share in after.items():
            change = f"kept, share {before[name]:.4g} -> {share:.4g}" if name in before else f"added, share {share:.4g}"
            get_logger().info(f"Source {name}: {change}")
        for name in [name for name in before if name not in after]:
            get_logger().info(f"Source {name}: removed, share {before[name]:.4g}")
    return True


class CatDataset(StatefulIterableDataset):
    """Pack samples into rows of at most `seq_len` tokens, padded to a multiple of `pad_to_multiple_of`."""

    def __init__(self, dataset: StatefulIterableDataset, seq_len: int, pad_to_multiple_of: int):
        self.logger = get_logger()
        self.dataset = dataset
        self.seq_len = seq_len
        self.pad_to_multiple_of = pad_to_multiple_of
        self.pending_sample: Sample | None = None

    def state_dict(self) -> dict:
        state = {
            "dataset": self.dataset.state_dict(),
            "progress": {
                "num_samples": dict(self.dataset.num_samples),
                "num_tokens": dict(self.dataset.num_tokens),
            },
        }
        if self.pending_sample is not None:
            pending = dict(self.pending_sample)
            if pending.get("mm_kwargs") is not None:
                # Copies: the queue of a dataloader worker moves the tensors it sends to shared memory in place, in a
                # background thread, while `__iter__` already packs this sample.
                pending["mm_kwargs"] = {key: value.clone() for key, value in pending["mm_kwargs"].items()}
            state["pending_sample"] = pending
        return state

    def load_state_dict(self, state_dict: dict):
        progress = state_dict.get("progress", {})
        self.dataset.num_samples.update(progress.get("num_samples", {}))
        self.dataset.num_tokens.update(progress.get("num_tokens", {}))
        self.dataset.load_state_dict(state_dict["dataset"])
        self.pending_sample = state_dict.get("pending_sample")

    def __iter__(self):
        packed_samples = defaultdict(list)
        packed_samples["mm_kwargs"] = None
        packed_samples["mm_token_type_ids"] = None
        packed_samples["kv_unit_block_size"] = None
        seq_len = 0

        pending_sample = self.pending_sample
        self.pending_sample = None

        def samples():
            if pending_sample is not None:
                yield pending_sample
            yield from self.dataset

        for sample in samples():
            sample_len = len(sample["input_ids"])
            would_overflow = seq_len + sample_len > self.seq_len
            if seq_len > 0 and would_overflow:
                self.pending_sample = sample
                yield self._finalize_pack(packed_samples, self.seq_len)
                self.pending_sample = None
                packed_samples = defaultdict(list)
                packed_samples["mm_kwargs"] = None
                packed_samples["mm_token_type_ids"] = None
                packed_samples["kv_unit_block_size"] = None
                seq_len = 0

            for key in ("input_ids", "position_ids", "loss_mask", "target_ids"):
                packed_samples[key].append(sample[key])
            packed_samples["seq_lens"].extend(sample["seq_lens"])
            sample_progs = sample.get("mutation_programs")
            if sample_progs is None:
                packed_samples["mutation_programs"].extend([None] * len(sample["seq_lens"]))
            else:
                packed_samples["mutation_programs"].extend(sample_progs)
            if sample.get("kv_unit_block_size") is not None:
                packed_samples["kv_unit_block_size"] = int(sample["kv_unit_block_size"])

            sample_mm_kwargs = sample.get("mm_kwargs")
            sample_mm_type_ids = sample.get("mm_token_type_ids")
            if sample_mm_kwargs is None:
                if packed_samples["mm_token_type_ids"] is not None:
                    packed_samples["mm_token_type_ids"].append(np.zeros(sample_len, dtype=np.int64))
            else:
                if packed_samples["mm_kwargs"] is not None and (
                    (packed_samples["mm_token_type_ids"] is None) != (sample_mm_type_ids is None)
                ):
                    raise ValueError("Cannot pack multimodal samples with mixed mm_token_type_ids")

                if packed_samples["mm_kwargs"] is None:
                    packed_samples["mm_kwargs"] = dict(sample_mm_kwargs)
                else:
                    if packed_samples["mm_kwargs"].keys() != sample_mm_kwargs.keys():
                        raise ValueError("Cannot pack multimodal samples with different mm_kwargs keys")
                    for key, value in sample_mm_kwargs.items():
                        packed_samples["mm_kwargs"][key] = torch.cat([packed_samples["mm_kwargs"][key], value], dim=0)

                if packed_samples["mm_token_type_ids"] is None and sample_mm_type_ids is not None:
                    packed_samples["mm_token_type_ids"] = [np.zeros(seq_len, dtype=np.int64)]
                if packed_samples["mm_token_type_ids"] is not None:
                    packed_samples["mm_token_type_ids"].append(sample_mm_type_ids)

            seq_len += sample_len

            if seq_len >= self.seq_len:
                yield self._finalize_pack(packed_samples, self.seq_len)
                packed_samples = defaultdict(list)
                packed_samples["mm_kwargs"] = None
                packed_samples["mm_token_type_ids"] = None
                packed_samples["kv_unit_block_size"] = None
                seq_len = 0

        if seq_len > 0:
            yield self._finalize_pack(packed_samples, self.seq_len)

    def _finalize_pack(self, packed: dict[str, Any], seq_len: int) -> dict:
        result: dict[str, Any] = {
            k: np.concatenate(packed[k])[:seq_len] for k in ("input_ids", "position_ids", "loss_mask", "target_ids")
        }
        result["seq_lens"] = []
        raw_progs: list[str | None] = packed.get("mutation_programs") or [None] * len(packed["seq_lens"])
        kept_progs: list[str | None] = []
        remaining = len(result["input_ids"])
        for sample_len, prog in zip(packed["seq_lens"], raw_progs):
            if remaining <= 0:
                break
            kept = min(sample_len, remaining)
            if kept > 0:
                if prog is not None and kept < sample_len:
                    from prime_rl.inference.vllm.kv_mutations.mutation_program import (
                        MutationProgram,
                        program_computed_length,
                    )

                    trunc_prog = MutationProgram.from_json(prog).truncate(kept)
                    actual_kept = program_computed_length(trunc_prog)
                    if actual_kept < kept:
                        # Multi-agent DAG truncation can back up to an earlier causally closed boundary.
                        trim = kept - actual_kept
                        for key in ("input_ids", "position_ids", "loss_mask", "target_ids"):
                            result[key] = result[key][:-trim]
                        kept = actual_kept
                    prog = trunc_prog.to_json() if kept > 0 else None
                if kept > 0:
                    result["seq_lens"].append(kept)
                    kept_progs.append(prog)
            remaining -= min(sample_len, remaining)
        content_len = len(result["input_ids"])
        pad_len = -content_len % self.pad_to_multiple_of
        if pad_len > 0:
            # Identical pad tokens route to the same MoE experts and can overload one EP rank, so text packs pad with
            # their own tokens. Multimodal packs keep a constant id: a repeated image placeholder would have no feature
            # to receive.
            if packed["mm_kwargs"] is None and content_len > 0:
                padding = np.resize(result["input_ids"], pad_len)
            else:
                padding = np.zeros(pad_len, dtype=np.int64)
            result["input_ids"] = np.concatenate([result["input_ids"], padding])
            result["position_ids"] = np.concatenate([result["position_ids"], np.arange(pad_len)])
            result["loss_mask"] = np.concatenate([result["loss_mask"], np.zeros(pad_len, dtype=bool)])
            result["target_ids"] = np.concatenate([result["target_ids"], np.zeros(pad_len, dtype=np.int64)])
            if result["seq_lens"]:
                result["seq_lens"][-1] += pad_len
            else:
                result["seq_lens"].append(pad_len)
                kept_progs.append(None)
        result["mm_kwargs"] = packed["mm_kwargs"]
        if packed["mm_token_type_ids"] is not None:
            type_ids = np.concatenate(packed["mm_token_type_ids"])[:content_len]
            result["mm_token_type_ids"] = np.concatenate([type_ids, np.zeros(pad_len, dtype=np.int64)])
        else:
            result["mm_token_type_ids"] = None
        if any(p is not None for p in kept_progs):
            result["mutation_programs"] = kept_progs
            if packed.get("kv_unit_block_size") is not None:
                result["kv_unit_block_size"] = int(packed["kv_unit_block_size"])
        return result


def cat_collate(samples: list[Sample]) -> Batch:
    # CPU tensors only: this runs in dataloader workers then the trainer moves batches to the GPU with async copies from pinned memory
    (sample,) = samples
    mm_kwargs = sample.get("mm_kwargs")
    mm_token_type_ids = sample.get("mm_token_type_ids")
    batch: Batch = {
        "input_ids": torch.from_numpy(sample["input_ids"]).unsqueeze(0),
        "position_ids": torch.from_numpy(sample["position_ids"]).unsqueeze(0),
        "loss_mask": torch.from_numpy(sample["loss_mask"]).unsqueeze(0),
        "target_ids": torch.from_numpy(sample["target_ids"]).unsqueeze(0),
        "seq_lens": torch.tensor(sample["seq_lens"], dtype=torch.long),
        "mm_kwargs": dict(mm_kwargs) if mm_kwargs is not None else None,
        "mm_token_type_ids": torch.from_numpy(mm_token_type_ids).unsqueeze(0)
        if mm_token_type_ids is not None
        else None,
    }
    if sample.get("mutation_programs") is not None:
        batch["mutation_programs"] = list(sample["mutation_programs"])
        if sample.get("kv_unit_block_size") is not None:
            batch["kv_unit_block_size"] = int(sample["kv_unit_block_size"])
    return batch


def setup_dataloader(dataset: StatefulIterableDataset, config: BaseDataConfig, cp: int) -> StatefulDataLoader:
    row_len = config.seq_len * config.micro_batch_size
    # Rows hold at most `row_len` tokens, so padding to a multiple of it pads every row to exactly `row_len`
    pad_to_multiple_of = row_len if config.pad_to_seq_len else cp
    packing_dataset = CatDataset(dataset, row_len, pad_to_multiple_of=pad_to_multiple_of)
    return StatefulDataLoader(
        packing_dataset,
        batch_size=1,
        collate_fn=cat_collate,
        num_workers=config.num_workers,
        pin_memory=True,
    )


NUMPY_ARRAY_GLOBALS = [
    np._core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    *(getattr(np.dtypes, name) for name in np.dtypes.__all__ if name != "ObjectDType"),
]
"""What ``torch.load(weights_only=True)`` needs to rebuild numpy arrays of plain dtypes."""


def load_dataloader_state(source: Path | io.BytesIO) -> dict:
    """A dataloader state file (``torch.save(dataloader.state_dict())``). It holds plain values, tensors and the
    numpy arrays of a sample drawn but not packed yet (``CatDataset.pending_sample``)."""
    with torch.serialization.safe_globals(NUMPY_ARRAY_GLOBALS):
        return torch.load(source, weights_only=True)


def get_dataset_state(dataloader: StatefulDataLoader) -> dict:
    """Dataset position per worker, parsed from the loader's state.

    The loader is the only source that is correct in every case: after a resume's
    ``load_state_dict`` the restored position exists solely in the loader's stashed
    state (it reaches the dataset copies inside workers when the iterator forks them;
    the main-process dataset object stays at position zero). Read from the stash, so
    the workers don't fork yet: ``state_dict()`` would start them. The keys are
    torchdata's private worker-snapshot layout."""
    state = dataloader.next_iter_state or dataloader.state_dict()
    if "_snapshot" not in state:
        ds_state = state.get("dataset_state", {})
        return {"worker_0": ds_state["dataset"]} if "dataset" in ds_state else {}
    snapshots = state["_snapshot"]["_worker_snapshots"]
    return {wid: snap["dataset_state"]["dataset"] for wid, snap in snapshots.items()}


def with_workers(state: dict, num_workers: int, dataset: dict | None = None) -> dict:
    """The dataloader state ``state`` for ``num_workers`` workers. With another number of workers, or a given dataset
    state ``dataset``, every worker reads on from ``dataset`` (else from the dataset state of the saved worker that got
    furthest), without the samples drawn but not packed, and the first worker keeps the sample counts of all. The keys
    are torchdata's private layout."""
    if "_snapshot" not in state:
        if num_workers != 0:
            raise ValueError(
                "Cannot resume a num_workers=0 dataloader checkpoint with num_workers > 0; "
                "keep num_workers=0 or set ckpt.skip_dataloader=true."
            )
        if dataset is None:
            return state
        ds_state = state.get("dataset_state", {})
        return {
            **state,
            "dataset_state": {
                "dataset": dataset,
                "progress": dict(ds_state.get("progress", {})),
            },
        }
    if num_workers == 0:
        raise ValueError(
            "Cannot resume a num_workers > 0 dataloader checkpoint with num_workers=0; "
            "keep num_workers >= 1 or set ckpt.skip_dataloader=true."
        )
    snapshot = state["_snapshot"]
    saved = list(snapshot["_worker_snapshots"].values())
    if len(saved) == num_workers and dataset is None:
        return state
    furthest = max(saved, key=lambda worker: worker["dataset_state"]["dataset"]["step"])
    dataset = furthest["dataset_state"]["dataset"] if dataset is None else dataset
    counts = {key: defaultdict(int) for key in ("num_samples", "num_tokens")}
    for worker in saved:
        for key, by_source in worker["dataset_state"].get("progress", {}).items():
            for name, count in by_source.items():
                counts[key][name] += count
    workers = {}
    for worker_id in range(num_workers):
        dataset_state = {"dataset": dataset}
        dataset_state["progress"] = {
            key: dict(by_source) if worker_id == 0 else {} for key, by_source in counts.items()
        }
        workers[f"worker_{worker_id}"] = {**furthest, "worker_id": worker_id, "dataset_state": dataset_state}
    main = {**snapshot["_main_snapshot"], "_num_workers": num_workers}
    snapshot = {
        **snapshot,
        "_main_snapshot": main,
        "_worker_snapshots": workers,
        "_last_yielded_worker_id": num_workers - 1,
    }
    return {**state, "_snapshot": snapshot, "_steps_since_snapshot": 0}


def get_dataset_progress(dataloader: StatefulDataLoader) -> dict:
    """Dataset position and aggregate counters from dataloader workers."""
    state = dataloader.state_dict()
    if "_snapshot" not in state:
        ds_state = state.get("dataset_state", {})
        progress = ds_state.get("progress", {})
        return {
            **ds_state.get("dataset", {}),
            "num_samples": dict(progress.get("num_samples", {})),
            "num_tokens": dict(progress.get("num_tokens", {})),
        }
    snapshot = state["_snapshot"]
    worker_snapshots = snapshot["_worker_snapshots"]
    positions = [worker_snapshot["dataset_state"]["dataset"] for worker_snapshot in worker_snapshots.values()]
    furthest = max(positions, key=lambda position: position["step"])
    num_samples = defaultdict(int)
    num_tokens = defaultdict(int)
    for worker_snapshot in worker_snapshots.values():
        progress = worker_snapshot["dataset_state"].get("progress", {})
        for name, count in progress.get("num_samples", {}).items():
            num_samples[name] += count
        for name, count in progress.get("num_tokens", {}).items():
            num_tokens[name] += count
    return {
        **furthest,
        "num_samples": dict(num_samples),
        "num_tokens": dict(num_tokens),
    }
