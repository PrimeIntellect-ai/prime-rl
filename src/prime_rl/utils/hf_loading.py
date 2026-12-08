"""Load a checkpoint stored in the other weight format (HF or PrimeRL) straight into a model's local shards.

Each decoder layer converts on its own. A dry run on meta tensors finds which checkpoint tensors feed which model
weights, so each rank reads only the rows of its shard where the conversion allows it, and the whole tensors it
needs otherwise. Nothing is written to disk and host memory holds a few layers at a time.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.conversion_ops import ChunkedConvOp, Conditional, ConvOp, Sequence, Stack, StateDict
from prime_rl.utils.logger import get_logger
from prime_rl.utils.weights import group_by_layer

# Layers read ahead of the one being copied to the device.
PREFETCH_GROUPS = 2

SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "BOOL": torch.bool,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "I8": torch.int8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "U8": torch.uint8,
}


def load_converted_state_dict(
    model: PreTrainedModelPrimeRL, state_dict: StateDict, snapshot_path: Path, to_prime: bool
) -> None:
    """Fill every tensor of ``state_dict`` in place from a snapshot in the other weight format.

    ``to_prime`` converts an HF snapshot to the PrimeRL format, otherwise a PrimeRL snapshot to the HF format.
    Raises when a weight is missing from the snapshot or its converted shape differs from the model's.
    """
    index = _index_safetensors(snapshot_path)
    convert = model.convert_to_prime if to_prime else model.convert_to_hf
    ops = model.conversion_chain(model.config)
    covered: set[str] = set()
    fallbacks: list[str] = []
    plans: list[_GroupPlan] = []
    for keys in group_by_layer(index).values():
        group_covered, plan = _plan_group(keys, index, state_dict, convert, ops, to_prime, fallbacks)
        covered.update(group_covered)
        if plan is not None:
            plans.append(plan)
    _check_coverage(covered, state_dict)
    if fallbacks:
        get_logger().warning(
            f"{len(fallbacks)} layers have no partial read plan and are read whole, e.g. {fallbacks[0]}"
        )
    cuda_device = next((_local(tensor).device for tensor in state_dict.values() if _local(tensor).is_cuda), None)
    pin = cuda_device is not None
    initializer = (lambda: torch.cuda.set_device(cuda_device)) if cuda_device is not None else None
    with ThreadPoolExecutor(max_workers=PREFETCH_GROUPS, initializer=initializer) as pool:
        for loaded in _prefetch(pool, plans, lambda plan: _read_group(plan, index, convert, pin)):
            _copy_group(loaded, state_dict, pin)
    if pin:
        torch.cuda.synchronize(cuda_device)
        torch.accelerator.memory.empty_host_cache()


class _Components:
    """Union-find over tensor objects: tensors a conversion op combines share a component."""

    def __init__(self, tensors: list[Tensor]) -> None:
        self.tensors = tensors
        self.parent = {id(tensor): id(tensor) for tensor in tensors}
        self.ops: dict[int, list[ConvOp]] = {}

    def known(self, tensor: Tensor) -> bool:
        return id(tensor) in self.parent

    def merge(self, tensors: list[Tensor], op: ConvOp) -> None:
        for tensor in tensors:
            if not self.known(tensor):
                # Holding the tensor keeps its id from being reused.
                self.tensors.append(tensor)
                self.parent[id(tensor)] = id(tensor)
        head, *rest = {self.root(tensor) for tensor in tensors}
        ops = self.ops.setdefault(head, [])
        for root in rest:
            self.parent[root] = head
            ops.extend(self.ops.pop(root, []))
        ops.append(op)

    def root(self, tensor: Tensor) -> int:
        node = id(tensor)
        while self.parent[node] != node:
            node = self.parent[node]
        return node


@dataclass
class _GroupPlan:
    reads: dict[str, _Read]
    # The local box to cut from each converted tensor, or None when the conversion yields the local shard itself.
    targets: dict[str, tuple[slice, ...] | None]


@dataclass(frozen=True)
class _Read:
    source: str
    start: int = 0
    rows: int | None = None


class _Recorder(dict):
    """A state dict that records the tensors an op reads and writes."""

    def __init__(self, items: StateDict) -> None:
        super().__init__(items)
        self.reads: list[Tensor] = []
        self.writes: list[Tensor] = []

    def __contains__(self, key: object) -> bool:
        found = super().__contains__(key)
        if found:
            self.reads.append(super().__getitem__(key))
        return found

    def __getitem__(self, key: str) -> Tensor:
        value = super().__getitem__(key)
        self.reads.append(value)
        return value

    def __setitem__(self, key: str, value: Tensor) -> None:
        self.writes.append(value)
        super().__setitem__(key, value)

    def get(self, key: str, default: Tensor | None = None) -> Tensor | None:
        if super().__contains__(key):
            value = super().__getitem__(key)
            self.reads.append(value)
            return value
        return default

    def pop(self, key: str, *default: Tensor | None) -> Tensor | None:
        if super().__contains__(key):
            self.reads.append(super().__getitem__(key))
        return super().pop(key, *default)

    def update(self, other: StateDict) -> None:
        for key, value in other.items():
            self[key] = value


@dataclass(frozen=True)
class _Source:
    path: Path
    shape: tuple[int, ...]
    dtype: torch.dtype

    def meta(self, rows: int | None = None) -> Tensor:
        shape = self.shape if rows is None else (rows, *self.shape[1:])
        return torch.empty(shape, dtype=self.dtype, device="meta")


@dataclass
class _Unit:
    sources: list[str]
    targets: list[str]
    ops: list[ConvOp]


def _check_coverage(covered: set[str], state_dict: StateDict) -> None:
    missing = sorted(set(state_dict) - covered)
    if missing:
        raise RuntimeError(f"The checkpoint does not provide {len(missing)} model weights, e.g. {missing[:5]}")


def _check_shapes(converted: StateDict, targets: list[str], state_dict: StateDict) -> None:
    mismatched = [
        f"{key}: checkpoint {tuple(converted[key].shape)}, model {tuple(state_dict[key].shape)}"
        for key in targets
        if converted[key].shape != state_dict[key].shape
    ]
    if mismatched:
        raise RuntimeError(f"Converted checkpoint shapes differ from the model: {mismatched[:5]}")


def _safetensors_paths(snapshot_path: Path) -> list[Path]:
    index_path = snapshot_path / SAFE_WEIGHTS_INDEX_NAME
    if not index_path.is_file():
        return sorted(snapshot_path.glob("*.safetensors"))
    listed = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    missing = [name for name in listed if not (snapshot_path / name).is_file()]
    if missing:
        raise RuntimeError(f"{index_path} lists missing safetensors files: {missing}")
    return [snapshot_path / name for name in listed]


def _chunked_reads(op: ChunkedConvOp, index: dict[str, _Source], window: tuple[int, int]) -> dict[str, _Read] | None:
    """Slice only the shards overlapping ``window``; non-overlapping shards yield 0-row empties without disk I/O."""
    keys = op.source_shard_keys()
    if not keys or any(key not in index for key in keys):
        return None
    start, rows = window
    end = start + rows
    reads: dict[str, _Read] = {}
    offset = 0
    for key in keys:
        shard_rows = index[key].shape[0]
        lo = max(start, offset)
        hi = min(end, offset + shard_rows)
        reads[key] = _Read(key, lo - offset, max(0, hi - lo))
        offset += shard_rows
    return reads


def _copy_group(loaded: StateDict, state_dict: StateDict, non_blocking: bool) -> None:
    for key, value in loaded.items():
        local = _local(state_dict[key])
        if local.shape != value.shape:
            raise RuntimeError(f"{key}: loaded shard {tuple(value.shape)}, model shard {tuple(local.shape)}")
        local.copy_(value, non_blocking=non_blocking)


def _expert_template(ops: list[ConvOp]) -> tuple[re.Pattern[str], str] | None:
    """Derive the ``{e}`` expert key segment regex and template from a unit's ``Stack`` ops."""
    templates = set()
    for op in ops:
        if not isinstance(op, Stack) or "{e}" not in op.item:
            continue
        parts = op.item.split(".")
        idx = next(i for i, part in enumerate(parts) if "{e}" in part)
        start_idx = idx - 1 if parts[idx] == "{e}" and idx > 0 else idx
        prefix = "." if start_idx > 0 else ""
        suffix = "." if idx < len(parts) - 1 else ""
        templates.add(prefix + ".".join(parts[start_idx : idx + 1]) + suffix)
    if len(templates) != 1:
        return None
    template = templates.pop()
    return re.compile(re.escape(template).replace(re.escape("{e}"), r"(\d+)")), template


def _expert_reads(
    sources: list[str], window: tuple[int, int], experts: int, pattern: re.Pattern[str], template: str
) -> dict[str, _Read] | None:
    """Read only the experts in ``window``, renumbered from 0 so their stack is the local shard."""
    ids = [int(match.group(1)) if (match := pattern.search(key)) else None for key in sources]
    if None in ids or sorted(set(ids)) != list(range(experts)):
        return None
    start, rows = window
    return {
        pattern.sub(template.format(e=expert - start), key, count=1): _Read(key)
        for key, expert in zip(sources, ids)
        if start <= expert < start + rows
    }


def _failed_targets(plan: _GroupPlan, converted: StateDict, reference: StateDict, state_dict: StateDict) -> set[str]:
    return {
        key
        for key, box in plan.targets.items()
        if not _matches(converted.get(key), reference[key], state_dict[key], box)
    }


def _fast_reads(
    unit: _Unit, index: dict[str, _Source], state_dict: StateDict, to_prime: bool
) -> dict[str, _Read] | None:
    window = _row_window([state_dict[key] for key in unit.targets])
    if window is None:
        return None
    rows = {index[key].shape[:1] for key in unit.sources} | {state_dict[key].shape[:1] for key in unit.targets}
    if len(rows) == 1 and all(op.preserves_rows for op in unit.ops):
        return {key: _Read(key, *window) for key in unit.sources}
    experts = {state_dict[key].shape[0] for key in unit.targets}
    stacks = all(op.preserves_rows or (isinstance(op, Stack) and op.dim == 0) for op in unit.ops)
    if to_prime and stacks and len(experts) == 1 and (expert_pattern := _expert_template(unit.ops)) is not None:
        return _expert_reads(unit.sources, window, experts.pop(), *expert_pattern)
    if to_prime and len(unit.ops) == 1 and isinstance(unit.ops[0], ChunkedConvOp):
        return _chunked_reads(unit.ops[0], index, window)
    return None


def _full_plan(sources: Iterable[str], targets: list[str], state_dict: StateDict) -> _GroupPlan:
    return _GroupPlan(
        {key: _Read(key) for key in sources},
        {key: _local_box(state_dict[key]) for key in targets},
    )


def _index_safetensors(snapshot_path: Path) -> dict[str, _Source]:
    paths = _safetensors_paths(snapshot_path)
    return {
        key: _Source(path, tuple(entry["shape"]), SAFETENSORS_DTYPES[entry["dtype"]])
        for path in paths
        for key, entry in _read_header(path).items()
    }


def _merge_plans(plans: Iterable[_GroupPlan]) -> _GroupPlan:
    merged = _GroupPlan({}, {})
    for plan in plans:
        merged.reads.update(plan.reads)
        merged.targets.update(plan.targets)
    return merged


def _leaf_ops(ops: list[ConvOp], state_dict: StateDict, to_prime: bool) -> Iterator[ConvOp]:
    """The ops a conversion applies, in order, resolving each branch against the state dict as it is then."""
    for op in ops if to_prime else reversed(ops):
        if isinstance(op, Sequence):
            yield from _leaf_ops(op.ops, state_dict, to_prime)
        elif isinstance(op, Conditional):
            yield from _leaf_ops(op.then if op.predicate(state_dict) else op.else_, state_dict, to_prime)
        else:
            yield op


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _local_box(tensor: Tensor) -> tuple[slice, ...]:
    shape, offset = _local_shape_and_offset(tensor)
    return tuple(slice(start, start + size) for start, size in zip(offset, shape))


def _local_shape_and_offset(tensor: Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(tensor, DTensor):
        return tuple(tensor.shape), (0,) * tensor.ndim
    shape, offset = compute_local_shape_and_global_offset(tensor.shape, tensor.device_mesh, tensor.placements)
    return tuple(shape), tuple(offset)


def _matches(value: Tensor | None, reference: Tensor, target: Tensor, box: tuple[slice, ...] | None) -> bool:
    expected = tuple(target.shape) if box is not None else _local_shape_and_offset(target)[0]
    return value is not None and value.dtype == reference.dtype and tuple(value.shape) == expected


def _plan_group(
    keys: list[str],
    index: dict[str, _Source],
    state_dict: StateDict,
    convert: Callable[[StateDict], StateDict],
    ops: list[ConvOp],
    to_prime: bool,
    fallbacks: list[str],
) -> tuple[list[str], _GroupPlan | None]:
    """Plan the reads of one layer. Returns ``(covered_keys, plan)``; plan is None when no non-empty weights live on this rank."""
    sources = {key: index[key].meta() for key in keys}
    reference = convert(dict(sources))
    covered = [key for key in reference if key in state_dict]
    if not covered:
        return [], None
    _check_shapes(reference, covered, state_dict)
    targets = [key for key in covered if _local(state_dict[key]).numel() > 0]
    if not targets:
        return covered, None
    final, components = _trace(ops, to_prime, sources)
    units = _units(sources, final, components, targets, to_prime)

    unit_plans = [_unit_plan(unit, index, state_dict, to_prime, fast=True) for unit in units]
    claimed = {key for unit in units for key in unit.sources}
    unclaimed = [key for key in keys if key not in claimed]
    traced_targets = {key for unit in units for key in unit.targets}
    untraced = [key for key in targets if key not in traced_targets]
    extra = _full_plan(unclaimed, untraced, state_dict) if untraced else _GroupPlan({}, {})

    plan = _merge_plans([*unit_plans, extra])
    converted = _run_meta(plan, index, convert)
    if converted is not None and not _failed_targets(plan, converted, reference, state_dict):
        return covered, plan

    fallbacks.append(keys[0])
    # Fall back per unit so one unit needing extra context does not force all experts in the layer to read whole.
    if converted is None:
        failed_units = [
            i
            for i, unit_plan in enumerate(unit_plans)
            if any(box is None for box in unit_plan.targets.values())
            and not _validates(unit_plan, index, reference, state_dict, convert)
        ]
    else:
        bad = _failed_targets(plan, converted, reference, state_dict)
        failed_units = [i for i, unit in enumerate(units) if bad.intersection(unit.targets)]

    if failed_units:
        for i in failed_units:
            unit_plans[i] = _unit_plan(units[i], index, state_dict, to_prime, fast=False)
        plan = _merge_plans([*unit_plans, extra])
        converted = _run_meta(plan, index, convert)
        if converted is not None and not _failed_targets(plan, converted, reference, state_dict):
            return covered, plan

    if unclaimed:
        extra_all = _full_plan(unclaimed, untraced, state_dict)
        plan = _merge_plans([*unit_plans, extra_all])
        converted = _run_meta(plan, index, convert)
        if converted is not None:
            bad = _failed_targets(plan, converted, reference, state_dict)
            if not bad:
                return covered, plan
            more_failed = [i for i, unit in enumerate(units) if bad.intersection(unit.targets)]
            if more_failed:
                for i in more_failed:
                    unit_plans[i] = _unit_plan(units[i], index, state_dict, to_prime, fast=False)
                plan = _merge_plans([*unit_plans, extra_all])
                if _validates(plan, index, reference, state_dict, convert):
                    return covered, plan

    return covered, _full_plan(keys, targets, state_dict)


def _prefetch(
    pool: ThreadPoolExecutor, plans: list[_GroupPlan], read: Callable[[_GroupPlan], StateDict]
) -> Iterator[StateDict]:
    pending = deque()
    for plan in plans:
        pending.append(pool.submit(read, plan))
        if len(pending) > PREFETCH_GROUPS:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _read_group(
    plan: _GroupPlan, index: dict[str, _Source], convert: Callable[[StateDict], StateDict], pin: bool
) -> StateDict:
    with ExitStack() as stack:
        paths = {index[read.source].path for read in plan.reads.values() if read.rows != 0}
        handles = {path: stack.enter_context(safe_open(path, framework="pt")) for path in paths}
        inputs = {
            name: _read_tensor(handles.get(index[read.source].path), index[read.source], read)
            for name, read in plan.reads.items()
        }
    converted = convert(inputs)
    loaded = {key: converted[key] if box is None else converted[key][box] for key, box in plan.targets.items()}
    return {key: value.pin_memory() for key, value in loaded.items()} if pin else loaded


def _read_header(path: Path) -> dict[str, dict]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise RuntimeError(f"{path} has a corrupt safetensors header")
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        if size == 0 or size > file_size - 8:
            raise RuntimeError(f"{path} has a corrupt safetensors header")
        raw = file.read(size)
    try:
        header = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{path} has a corrupt safetensors header") from error
    header.pop("__metadata__", None)
    end = max((entry["data_offsets"][1] for entry in header.values()), default=0)
    if file_size < 8 + size + end:
        raise RuntimeError(f"{path} is truncated: {file_size} bytes, header needs {8 + size + end}")
    return header


def _read_tensor(handle, source: _Source, read: _Read) -> Tensor:
    if read.rows == 0:
        return torch.empty((0, *source.shape[1:]), dtype=source.dtype)
    if read.rows is None:
        return handle.get_tensor(read.source)
    return handle.get_slice(read.source)[read.start : read.start + read.rows]


def _row_window(targets: list[Tensor]) -> tuple[int, int] | None:
    """The ``(start, rows)`` dim-0 shard all targets share, or None unless each is sharded on dim 0 alone."""
    windows = set()
    for target in targets:
        shape, offset = _local_shape_and_offset(target)
        if target.ndim == 0 or shape == tuple(target.shape) or shape[1:] != tuple(target.shape[1:]):
            return None
        windows.add((offset[0], shape[0]))
    return windows.pop() if len(windows) == 1 else None


def _trace(ops: list[ConvOp], to_prime: bool, sources: StateDict) -> tuple[StateDict, _Components]:
    """Run the op chain on meta tensors, grouping each new tensor with the tensors its op read."""
    state_dict = _Recorder(sources)
    components = _Components(list(sources.values()))
    for op in _leaf_ops(ops, state_dict, to_prime):
        (op.hf_to_prime if to_prime else op.prime_to_hf)(state_dict)
        created = [tensor for tensor in state_dict.writes if not components.known(tensor)]
        if created:
            components.merge([*state_dict.reads, *created], op)
        state_dict.reads.clear()
        state_dict.writes.clear()
    return dict(state_dict), components


def _run_meta(
    plan: _GroupPlan, index: dict[str, _Source], convert: Callable[[StateDict], StateDict]
) -> StateDict | None:
    try:
        return convert({name: index[read.source].meta(read.rows) for name, read in plan.reads.items()})
    except (KeyError, RuntimeError, ValueError):
        return None


def _unit_plan(
    unit: _Unit, index: dict[str, _Source], state_dict: StateDict, to_prime: bool, *, fast: bool
) -> _GroupPlan:
    reads = _fast_reads(unit, index, state_dict, to_prime) if fast else None
    if reads is None:
        return _full_plan(unit.sources, unit.targets, state_dict)
    return _GroupPlan(reads, dict.fromkeys(unit.targets))


def _units(
    sources: StateDict, final: StateDict, components: _Components, targets: list[str], to_prime: bool
) -> list[_Unit]:
    units: dict[int, _Unit] = {}
    for key in targets:
        if key not in final:
            continue
        root = components.root(final[key])
        units.setdefault(root, _Unit([], [], components.ops.get(root, []))).targets.append(key)
    for key, tensor in sources.items():
        root = components.root(tensor)
        if root in units:
            units[root].sources.append(key)
    if to_prime:
        for key in sources:
            weight = key.removesuffix(".scale") + ".weight"
            if (
                key.endswith(".scale")
                and weight in sources
                and components.root(sources[key]) not in units
                and (root := components.root(sources[weight])) in units
            ):
                units[root].sources.append(key)
    return list(units.values())


def _validates(
    plan: _GroupPlan,
    index: dict[str, _Source],
    reference: StateDict,
    state_dict: StateDict,
    convert: Callable[[StateDict], StateDict],
) -> bool:
    """Whether converting the planned reads yields every target at the planned shape and the reference dtype."""
    converted = _run_meta(plan, index, convert)
    return converted is not None and not _failed_targets(plan, converted, reference, state_dict)
