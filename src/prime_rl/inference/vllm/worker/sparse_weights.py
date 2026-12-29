"""Applies sparse weight updates (``docs/sparse-weight-updates.md``) to a vLLM worker's live parameters."""

import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from math import prod
from typing import Callable, Iterator, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import Module
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group, get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from prime_rl.inference.sparse_reader import PageChanges, SparseReader, TrainerMemory
from prime_rl.inference.vllm.untrained_weights import untrained_groups
from prime_rl.utils.sparse_weights import PAGE

logger = init_logger("vllm.prime_rl.sparse_weights")

WIRE_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32}
_TL_BITS = {2: tl.int16, 4: tl.int32, 8: tl.int64}

NARROWED = {torch.float32: torch.bfloat16, torch.int64: torch.int32}
"""The narrower dtype in which vLLM keeps some of the weights that the trainer sends in this one."""

# Changes per program that checks or applies them, and elements per program that sums the live weights
CHUNK = 1024
BLOCK = 4096

MAX_FULL_READS = 3
"""How often a worker reads all weights for one version before it gives up."""


@triton.jit
def _check_kernel(pages, starts, tables, sums, BITS: tl.constexpr):
    """The checksum of each page's changes."""
    pid = tl.program_id(0)
    page = tl.load(pages + pid)
    at = tl.load(starts + pid) + tl.arange(0, 1024)
    mask = at < tl.load(tables + page * 5)
    offset = tl.load(tl.load(tables + page * 5 + 1).to(tl.pointer_type(tl.int16)) + at, mask=mask, other=0)
    value = tl.load(tl.load(tables + page * 5 + 2).to(tl.pointer_type(BITS)) + at, mask=mask, other=0)
    marked = ((offset.to(tl.int64) & 65535) + 1) * (value.to(tl.int64) + 4294967296)
    tl.atomic_add(sums + page, tl.sum(tl.where(mask, marked, 0)))


@triton.jit
def _places(write, r, c, mask):
    """Where a write (a row of ``CheckpointWrites.writes``) keeps the elements at its rows ``r`` and columns ``c``."""
    order = tl.load(write + 11)
    ordered = tl.load(order.to(tl.pointer_type(tl.int32)) + r, mask=mask & (order != 0), other=0)
    r = tl.where(order == 0, r, ordered.to(tl.int64))
    c += tl.load(write + 8)
    block = tl.load(write + 9)
    in_block = (c // block) * tl.load(write + 10) + (c % block) * tl.load(write + 7)
    return tl.load(write + 5) + r * tl.load(write + 6) + in_block


@triton.jit
def _changes_kernel(
    pages,
    starts,
    tables,
    writes,
    num_cols,
    addresses,
    sums,
    BITS: tl.constexpr,
    PARAM_BITS: tl.constexpr,
    SHIFT: tl.constexpr,
    MAX_WRITES: tl.constexpr,
    WRITE: tl.constexpr,
):
    """Write each change to every place where the engine keeps its element, or only add up what that would add to the
    checksums of the live weights."""
    pid = tl.program_id(0)
    page = tl.load(pages + pid)
    at = tl.load(starts + pid) + tl.arange(0, 1024)
    mask = at < tl.load(tables + page * 5)
    offset = tl.load(tl.load(tables + page * 5 + 1).to(tl.pointer_type(tl.int16)) + at, mask=mask, other=0)
    value = tl.load(tl.load(tables + page * 5 + 2).to(tl.pointer_type(BITS)) + at, mask=mask, other=0)
    index = tl.load(tables + page * 5 + 3) + (offset.to(tl.int64) & 65535)
    name = tl.load(tables + page * 5 + 4)
    width = tl.load(num_cols + name)
    row, col = index // width, index % width
    added = tl.full([1024], 0, tl.int64)
    for k in tl.static_range(MAX_WRITES):
        write = writes + (name * MAX_WRITES + k) * 12
        r, c = row - tl.load(write), col - tl.load(write + 2)
        hit = mask & (r >= 0) & (r < tl.load(write + 1)) & (c >= 0) & (c < tl.load(write + 3))
        param = tl.load(addresses + tl.load(write + 4)).to(tl.pointer_type(PARAM_BITS))
        place = param + _places(write, r, c, hit)
        if WRITE:
            tl.store(place, value.to(PARAM_BITS) << SHIFT, mask=hit)
        else:
            live = tl.load(place, mask=hit, other=0) >> SHIFT
            added += tl.where(hit, value.to(tl.int64) - live.to(tl.int64), 0)
    if not WRITE:
        tl.atomic_add(sums + name, tl.sum((index + 1) * added))


@triton.jit
def _sum_kernel(
    pages,
    starts,
    writes,
    num_cols,
    addresses,
    sums,
    PARAM_BITS: tl.constexpr,
    SHIFT: tl.constexpr,
    MAX_WRITES: tl.constexpr,
):
    """The checksum of the elements that each write put into the live parameters."""
    pid = tl.program_id(0)
    number = tl.load(pages + pid)
    write, name = writes + number * 12, number // MAX_WRITES
    at = tl.load(starts + pid) + tl.arange(0, 4096)
    cols = tl.load(write + 3)
    mask = at < tl.load(write + 1) * cols
    r, c = at // cols, at % cols
    param = tl.load(addresses + tl.load(write + 4)).to(tl.pointer_type(PARAM_BITS))
    value = tl.load(param + _places(write, r, c, mask), mask=mask, other=0) >> SHIFT
    index = (tl.load(write) + r) * tl.load(num_cols + name) + tl.load(write + 2) + c
    tl.atomic_add(sums + name, tl.sum(tl.where(mask, (index + 1) * value.to(tl.int64), 0)))


class Write(NamedTuple):
    """A block of a checkpoint tensor and where the engine keeps it, in elements of the flat parameter."""

    row: int
    rows: int
    col: int
    cols: int
    param: int
    offset: int
    row_stride: int
    col_stride: int
    # For a matrix that vLLM rearranged after loading (``Arrangement``)
    first_col: int = 0
    block: int = 1 << 62
    block_stride: int = 0
    row_places: int = 0


class Arrangement(NamedTuple):
    """How a kernel wants a matrix: cut into blocks of columns, one after the other, and with its rows in another
    order."""

    rows: int
    cols: int
    block: int
    places: torch.Tensor
    """Where each row went."""

    def move(self, write: Write) -> Write:
        matrix, start = divmod(write.offset, self.rows * self.cols)
        row, col = divmod(start, self.cols)
        is_inside = row + write.rows <= self.rows and col + write.cols <= self.cols
        if not is_inside or write.col_stride != 1 or (write.rows > 1 and write.row_stride != self.cols):
            raise NotImplementedError("The engine's loader does more than copy blocks of single experts")
        return write._replace(
            offset=matrix * self.rows * self.cols,
            row_stride=self.block,
            first_col=col,
            block=self.block,
            block_stride=self.rows * self.block,
            row_places=self.places.data_ptr() + row * self.places.itemsize,
        )


def expert_arrangements(backend, moe_config, shapes: list[tuple[int, int]], device) -> list[Arrangement]:
    """How vLLM arranges the ``w13`` and ``w2`` matrices of an expert for a kernel. Found by letting it arrange
    matrices that hold the row, then the column of each of their elements."""
    moe_config = copy(moe_config)
    moe_config.intermediate_size_per_partition_unpadded = moe_config.intermediate_size_per_partition

    def arranged(dim: int) -> Iterator[torch.Tensor]:
        probes = []
        for shape in shapes:
            index = torch.arange(shape[dim], device=device).to(torch.int16)
            index = index[:, None] if dim == 0 else index
            probes.append(index.expand(1, *shape).contiguous().view(torch.bfloat16))
        for matrix in convert_to_unquantized_kernel_format(backend, moe_config, *probes):
            yield matrix.contiguous().view(torch.int16).flatten().long() & 65535

    found = []
    for (rows, cols), row, col in zip(shapes, arranged(0), arranged(1)):
        block = int((col.diff() != 1).nonzero()[0]) + 1
        order = row[::block][:rows]
        if row.numel() == rows * cols and cols % block == 0:
            expected_row = order[None, :, None].expand(cols // block, rows, block)
            expected_col = torch.arange(cols, device=device).view(-1, 1, block).expand(-1, rows, block)
            if torch.equal(row.view_as(expected_row), expected_row) and torch.equal(
                col.view_as(expected_col), expected_col
            ):
                found.append(Arrangement(rows, cols, block, order.argsort().to(torch.int32)))
                continue
        raise NotImplementedError(f"The layout of experts for {backend.value} is not known")
    return found


class InPlaceWrites(TorchDispatchMode):
    """Calls ``on_copy`` with target and source instead of every copy into a tensor, and ``on_write`` with every other
    operation that is about to change a tensor in place, and that tensor."""

    def __init__(
        self,
        on_copy: Callable[[torch.Tensor, torch.Tensor], None],
        on_write: Callable[[str, torch.Tensor], None],
    ):
        super().__init__()
        self.on_copy = on_copy
        self.on_write = on_write

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.copy_.default:
            self.on_copy(*args[:2])
            return args[0]
        for index, argument in enumerate(func._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = args[index] if index < len(args) else kwargs.get(argument.name)
                for tensor in value if isinstance(value, (list, tuple)) else [value]:
                    self.on_write(func._schema.name, tensor)
        return func(*args, **kwargs)


def extent(tensor: torch.Tensor) -> tuple[int, int]:
    """The first element of a tensor in its storage, and the one after its last."""
    last = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return tensor.storage_offset(), tensor.storage_offset() + last + 1


def never_written(model: Module, written: set[str]) -> set[str]:
    """The parameters that would silently keep old values, as the checksums only cover those that are ``written``.

    Not among them are the ones without memory, which the engine does not use, the matrices that latent attention
    derives from ``kv_b_proj``, and the weights that the trainer may leave out."""
    params = dict(model.named_parameters(remove_duplicate=False))
    storages = {name: param.untyped_storage()._cdata for name, param in params.items()}
    filled = {storages[name] for name in written}
    written = {name for name, storage in storages.items() if storage in filled}
    latent = [name for name, module in model.named_modules() if hasattr(module, "kv_b_proj")]
    derived = tuple(f"{name}.{matrix}" for name in latent for matrix in ("W_UK_T", "W_UV"))
    kept = {name for name, param in params.items() if not param.is_meta and not name.startswith(derived)} - written
    return kept.difference(*(group for group in untrained_groups(model) if group.isdisjoint(written)))


class CheckpointWrites:
    """Where the live vLLM parameters keep each element of the checkpoint's tensors.

    Built once by running the model's own loader on placeholder tensors, with every copy recorded instead of done, so it
    covers the loader's name mapping, packing (qkv, gate and up, experts) and slicing. Every copy must be of a block
    of rows and columns, and the loader may not change weights in another way than to fill padding. Of what vLLM does to
    parameters after loading, it knows how experts are rearranged for their kernel; other changes show in the checksums,
    which then never match."""

    def __init__(self, model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]):
        device = next(param.device for param in model.parameters() if not param.is_meta)
        params = {}
        for name, param in model.named_parameters():
            if param.storage_offset() == 0 and param.is_contiguous():
                params.setdefault(param.untyped_storage()._cdata, (len(params), name, param))
        # Weak references, so that nothing that the loader computes gets the address of a placeholder that is gone
        sources: dict[StorageWeakRef, str] = {}
        records: dict[str, list[Write]] = defaultdict(list)
        copied: dict[int, list[tuple[int, int]]] = defaultdict(list)

        def record_copy(target: torch.Tensor, source: torch.Tensor) -> None:
            if target.is_meta:
                # vLLM leaves parameters that it does not use without storage, such as vision weights of a text-only
                # engine
                return
            name = sources.get(StorageWeakRef(source.untyped_storage()))
            index, param_name, _ = params.get(target.untyped_storage()._cdata, (None, None, None))
            if name is None or index is None or source.shape != target.shape:
                raise NotImplementedError(
                    f"The engine's loader does more than copy blocks of {name or 'the checkpoint'} into {param_name}"
                )
            is_widened = (source.dtype, target.dtype) == (torch.bfloat16, torch.float32)
            if source.dtype != target.dtype and not is_widened and NARROWED.get(source.dtype) != target.dtype:
                raise NotImplementedError(
                    f"The engine keeps {name} as {target.dtype} in {param_name}, not as {source.dtype}"
                )
            copied[target.untyped_storage()._cdata].append(extent(target))
            shape = tensors[name][0]
            width = shape[-1] if shape else 1
            is_part_of_row = source.is_contiguous() and source.numel() <= width
            block = (1, -1) if is_part_of_row else (-1, source.shape[-1])
            try:
                source, target = source.view(block), target.view(block)
            except RuntimeError as error:
                raise NotImplementedError(f"The engine's loader reorders {name}") from error
            row, col = divmod(source.storage_offset(), width)
            rows, cols = source.shape
            if source.stride(1) != 1 or (rows > 1 and source.stride(0) != width) or col + cols > width:
                raise NotImplementedError(f"The engine's loader reorders {name}")
            records[name].append(Write(row, rows, col, cols, index, target.storage_offset(), *target.stride()))

        def placeholders() -> Iterator[tuple[str, torch.Tensor]]:
            for name, (shape, dtype) in tensors.items():
                tensor = torch.empty(shape, dtype=dtype, device=device)
                sources[StorageWeakRef(tensor.untyped_storage())] = name
                yield name, tensor

        owners = {
            tensor.untyped_storage()._cdata: name
            for name, tensor in (*model.named_parameters(), *model.named_buffers())
        }

        def check_write(operation: str, tensor: torch.Tensor) -> None:
            storage = tensor.untyped_storage()._cdata
            name = owners.get(storage) or sources.get(StorageWeakRef(tensor.untyped_storage()))
            if name is None or not tensor.numel():
                return
            start, end = extent(tensor)
            is_padding = storage in owners and all(end <= first or last <= start for first, last in copied[storage])
            if not is_padding or operation not in ("aten::fill_", "aten::zero_"):
                raise NotImplementedError(f"The engine's loader changes {name} in place, not only by copying")

        with InPlaceWrites(record_copy, check_write):
            model.load_weights(placeholders())
        self.model = model
        self.param_names = [name for _, name, _ in params.values()]
        if kept := never_written(model, {self.param_names[x.param] for writes in records.values() for x in writes}):
            raise NotImplementedError(f"The trainer does not send {len(kept)} of the engine's weights: {min(kept)}")
        self.records = dict(records)
        live = dict(model.named_parameters())
        sent = {(self.param_names[write.param], tensors[name][1]) for name in records for write in records[name]}
        self.wide = {name: live[name].to(dtype) for name, dtype in sent if NARROWED.get(dtype) == live[name].dtype}
        """Copies, in the dtype that the trainer sends, of the parameters that the engine keeps in a narrower one.
        Updates write these, and the checksums are of their values."""
        self.names = {name: index for index, name in enumerate(records)}
        self.elements = {name: sum(write.rows * write.cols for write in writes) for name, writes in records.items()}
        self.arrangements = {
            params[param.untyped_storage()._cdata][0]: arrangement
            for param, arrangement in self._arranged_experts(model, device)
            if param.untyped_storage()._cdata in params
        }
        for writes in records.values():
            writes[:] = [self.arrangements[x.param].move(x) if x.param in self.arrangements else x for x in writes]
        self.max_writes = max(map(len, records.values()), default=1)
        padding = Write(0, 0, 0, 1, 0, 0, 0, 0)
        table = [[*writes, *[padding] * (self.max_writes - len(writes))] for writes in records.values()]
        self.writes = torch.tensor(table, dtype=torch.int64, device=device).view(-1, len(Write._fields))
        widths = [tensors[name][0][-1] if tensors[name][0] else 1 for name in records]
        self.num_cols = torch.tensor(widths, dtype=torch.int64, device=device)
        # (Bytes of a value on the wire, bytes of the parameter's elements) -> the tensors' names
        self.sizes: dict[tuple[int, int], list[str]] = defaultdict(list)
        self.kept_sizes = np.zeros(len(records), np.int64)
        targets = self.targets()
        for name, writes in records.items():
            kept = {targets[self.param_names[write.param]].itemsize for write in writes}
            if len(kept) > 1:
                raise NotImplementedError(f"The engine keeps {name} in several dtypes")
            self.kept_sizes[self.names[name]] = kept.pop()
            self.sizes[tensors[name][1].itemsize, int(self.kept_sizes[self.names[name]])].append(name)

    @staticmethod
    def _arranged_experts(model: Module, device) -> Iterator[tuple[torch.Tensor, Arrangement]]:
        """The expert parameters, which vLLM rearranges in place after loading."""
        known = {}
        for module in model.modules():
            backend = getattr(getattr(module, "quant_method", None), "unquantized_backend", None)
            if backend is None:
                continue
            weights = module.w13_weight, module.w2_weight
            shapes = tuple(tuple(weight.shape[1:]) for weight in weights)
            key = backend, shapes, module.moe_config.is_act_and_mul
            if key not in known:
                known[key] = expert_arrangements(backend, module.moe_config, shapes, device)
            yield from zip(weights, known[key])

    def rows(self) -> dict[str, tuple[int, int]]:
        """The rows of each checkpoint tensor that this worker holds."""
        return {
            name: (min(write.row for write in writes), max(write.row + write.rows for write in writes))
            for name, writes in self.records.items()
        }

    def targets(self) -> dict[str, torch.Tensor]:
        """What updates write: the live parameters, or their ``wide`` copies."""
        return {**dict(self.model.named_parameters()), **self.wide}

    def narrow(self) -> None:
        """Bring the live parameters to what their ``wide`` copies hold."""
        live = dict(self.model.named_parameters())
        for name, wide in self.wide.items():
            live[name].copy_(wide)

    def addresses(self) -> torch.Tensor:
        """Where the parameters are."""
        targets = self.targets()
        return torch.tensor([targets[name].data_ptr() for name in self.param_names]).to(self.writes.device)

    def types(self, wire: int, kept: int) -> dict:
        """The kernel variant for values of ``wire`` bytes in parameters of ``kept``: bf16 is the upper half of fp32."""
        return {"PARAM_BITS": _TL_BITS[kept], "SHIFT": 8 * (kept - wire), "MAX_WRITES": self.max_writes}

    def checksums(self) -> torch.Tensor:
        """The checksums of the live elements of each tensor in ``names``."""
        device = self.writes.device
        sums = torch.zeros(len(self.names), dtype=torch.int64, device=device)
        addresses = self.addresses()
        for sizes, names in self.sizes.items():
            numbers = [self.names[name] * self.max_writes + k for name in names for k in range(len(self.records[name]))]
            counts = [write.rows * write.cols for name in names for write in self.records[name]]
            programs = split(np.array(numbers), np.array(counts), BLOCK, device)
            _sum_kernel[(len(programs[0]),)](
                *programs, self.writes, self.num_cols, addresses, sums, **self.types(*sizes)
            )
        return sums


def split(ids: np.ndarray, counts: np.ndarray, size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Programs of up to ``size`` elements that cover ``counts`` elements of each id: their ids and first elements."""
    programs = -(-counts // size)
    owners = np.repeat(np.arange(len(ids)), programs)
    starts = (np.arange(len(owners)) - (np.cumsum(programs) - programs)[owners]) * size
    return torch.from_numpy(ids[owners].astype(np.int64)).to(device), torch.from_numpy(starts).to(device)


def gpu_memory(num_bytes: int, device: torch.device) -> torch.Tensor | None:
    """Memory for ``num_bytes``, or None if the GPU has little room."""
    # Updates tend to grow a bit each time. PyTorch would then take new memory for every one, and keep all of it.
    size = 1 << (num_bytes - 1).bit_length()
    if torch.cuda.mem_get_info(device)[0] < 2 * size:
        return None
    return torch.empty(size, dtype=torch.uint8, device=device)[:num_bytes]


def sum_over_group(values: torch.Tensor, group: GroupCoordinator | None = None) -> torch.Tensor:
    """The sum over the workers of ``group``, by default the tensor-parallel group."""
    group = group or get_tp_group()
    if group.world_size == 1:
        return values
    values = values.clone()
    is_on_cpu = values.device.type == "cpu"
    torch.distributed.all_reduce(values, group=group.cpu_group if is_on_cpu else group.device_group)
    return values


def anywhere(flag: bool, device: torch.device, group: GroupCoordinator | None = None) -> bool:
    """Whether ``flag`` is set on a worker of ``group``, by default the tensor-parallel group."""
    return bool(sum_over_group(torch.tensor(int(flag), device=device), group))


@contextmanager
def together(device: torch.device, group: GroupCoordinator | None = None) -> Iterator[None]:
    """Raise on every worker of ``group``, by default the tensor-parallel group, if one of them does, so that none
    waits for it in a collective."""
    error = None
    try:
        yield
    except Exception as caught:
        error = caught
    failed = anywhere(error is not None, device, group)
    if error is not None:
        raise error
    if failed:
        raise RuntimeError("Another worker of the engine failed")


class SparseWeights:
    """Brings the live parameters of this worker to the trainer's versions."""

    @torch.no_grad()
    def __init__(self, model: Module, server_url: str, device: torch.device, version_uid: str):
        """Find where this engine keeps the trainer's tensors. Runs the model's loader, so nothing else may use the
        model."""
        self.device = device
        self.held_version: int | None = None
        """The version in the live parameters, None if that is unknown, as after a load from disk or from another
        engine."""
        self.sums: torch.Tensor | None = None
        """The checksums of the elements of every tensor that this worker holds, at that version."""

        with together(self.device):
            self.stream = torch.cuda.Stream(device)
            self.reader = SparseReader(TrainerMemory(server_url, device.index, version_uid), version_uid)
            if missing := {layout.dtype for layout in self.reader.layouts} - WIRE_DTYPES.keys():
                raise NotImplementedError(f"The vLLM worker does not support {sorted(missing)} weights")
            tensors = {name: (shape, WIRE_DTYPES[dtype]) for name, (shape, dtype) in self.reader.tensors.items()}
            self.writes = CheckpointWrites(model, tensors)
            self.reader.hold(self.writes.rows())
            self.names = list(tensors)
            # The tensors' numbers here and in ``writes``, which only has the ones that this worker holds
            self.numbers = np.array([self.writes.names.get(name, -1) for name in tensors])
            self.held = torch.tensor([self.names.index(name) for name in self.writes.names], device=device)
            numel = torch.tensor([prod(shape) for shape, _ in tensors.values()], device=device)
            held = torch.tensor([self.writes.elements.get(name, 0) for name in tensors], device=device)
        # Workers of a tensor-parallel group compare a tensor's checksum if each holds all of it, or all hold it once
        self.whole, self.once = held == numel, sum_over_group(held) == numel
        self.not_compared = [self.names[i] for i in ((held > 0) & ~self.whole & ~self.once).nonzero().flatten()]
        if self.not_compared:
            count, example = len(self.not_compared), self.not_compared[0]
            logger.warning("%d weights are not compared after an update, such as %s", count, example)
        if wide := self.writes.wide:
            logger.info("%d weights are in a narrower dtype than the trainer's, such as %s", len(wide), min(wide))
        self.every_offset = torch.arange(PAGE, dtype=torch.int32, device=device).to(torch.int16)
        self._changes: torch.Tensor | None = None
        """The memory of the pulled changes, if they are on the GPU."""
        self._thread = ThreadPoolExecutor(1)
        self._pull: Future

    def close(self) -> None:
        self._thread.shutdown()
        self.reader.memory.close()

    def _finish_writes(self) -> None:
        """Bring what the engine derives from the written weights up to date."""
        self.writes.narrow()
        # What the engine computes from the weights once, such as the matrices of latent attention
        finalize_model_weights(self.writes.model)

    def _live_sums(self) -> torch.Tensor:
        """The checksums of the live elements of every tensor."""
        sums = torch.zeros(len(self.names), dtype=torch.int64, device=self.device)
        sums[self.held] = self.writes.checksums()
        return sums

    def _mismatch(self, sums: torch.Tensor, expected: torch.Tensor) -> str | None:
        """Which weights of the tensor-parallel group do not have the trainer's checksums, None if all do."""
        wrong = self.whole & (sums != expected)
        wrong |= self.once & (sum_over_group(sums) != expected)
        wrong = wrong.nonzero().flatten().tolist()
        if not anywhere(bool(wrong), self.device):
            return None
        if not wrong:
            return "weights of another worker differ from the trainer's"
        return f"{len(wrong)} weights differ from the trainer's, such as {self.names[wrong[0]]}"

    def start_pull(self, version_uid: str, version: int) -> None:
        """Read what a version changed, in a thread next to the engine."""
        self._pull = self._thread.submit(self.pull, version_uid, version)

    def pull_done(self) -> bool:
        """Whether the read has ended. Raises what it raised."""
        if self._pull.done():
            self._pull.result()
        return self._pull.done()

    @torch.no_grad()
    def pull(self, version_uid: str, version: int) -> None:
        """Read the changes that lead to a version from the trainer and check them. Leaves the live weights alone."""
        start = time.perf_counter()
        torch.cuda.set_device(self.device)
        changes, states = self.reader.read(version_uid, version, self.held_version)
        read_s = time.perf_counter() - start
        with torch.cuda.stream(self.stream):
            pages = None if changes is None else [self._pages_on_gpu(part) for part in self._to_gpu(changes)]
            if pages is not None and not all([self._is_intact(*x) for x in zip(changes, pages)]):
                logger.warning("The changes of v%d do not match their checksums", version)
                pages = None
            expected = torch.from_numpy(states.view(np.int64)).to(self.device)
            if self.held_version is None and self.not_compared:
                # The checksums cannot tell whether this worker holds the trainer's weights
                pages = None
            # Several updates can change the same element, and the later ones do not replace what is live now
            is_one = pages is not None and self.sums is not None and self.reader.num_updates == 1
            sums = self.sums + self._added(pages) if is_one else None
        self.stream.synchronize()
        self._pulled = version_uid, version, pages, sums, expected
        if pages is not None:
            num_gb, check_s = self.reader.changes.numel() / 1e9, time.perf_counter() - start - read_s
            message = "Pulled the changes of v%d: %.4f GB in %.3fs, checked in %.3fs"
            logger.info(message, version, num_gb, read_s, check_s)

    def _to_gpu(self, changes: list[PageChanges]) -> list[PageChanges]:
        """The changes in GPU memory, which shortens the pause, or where they are if there is little room."""
        data = self.reader.changes
        self._changes = gpu_memory(data.numel(), self.device)
        if self._changes is None:
            return changes
        self._changes.copy_(data)
        moved = self._changes.data_ptr() - data.data_ptr()
        return [part._replace(offsets=part.offsets + moved, values=part.values + moved) for part in changes]

    def _pages_on_gpu(self, changes: PageChanges) -> tuple[torch.Tensor, list[tuple]]:
        """The kernels' table of the pages, and the programs of every kernel variant that applies them."""
        numbers = self.numbers[changes.tensors]
        columns = changes.counts, changes.offsets, changes.values, changes.starts, numbers
        table = torch.from_numpy(np.stack(columns, 1)).to(self.device)
        kept_sizes = self.writes.kept_sizes[numbers]
        variants = []
        for kept in np.unique(kept_sizes):
            pages = np.flatnonzero(kept_sizes == kept)
            programs = split(pages, changes.counts[pages], CHUNK, self.device)
            types = {"BITS": _TL_BITS[changes.itemsize], **self.writes.types(changes.itemsize, int(kept))}
            variants.append((programs, types))
        return table, variants

    def _is_intact(self, changes: PageChanges, pages: tuple[torch.Tensor, list[tuple]]) -> bool:
        """Whether the checksums of all pages are right."""
        table, variants = pages
        sums = torch.zeros(len(table), dtype=torch.int64, device=self.device)
        for programs, types in variants:
            _check_kernel[(len(programs[0]),)](*programs, table, sums, BITS=types["BITS"])
        return torch.equal(sums, torch.from_numpy(changes.checksums.view(np.int64)).to(self.device))

    def _run_on_changes(self, pages: list[tuple[torch.Tensor, list[tuple]]], sums: torch.Tensor, write: bool) -> None:
        writes, addresses = self.writes, self.writes.addresses()
        for table, variants in pages:
            for programs, types in variants:
                _changes_kernel[(len(programs[0]),)](
                    *programs, table, writes.writes, writes.num_cols, addresses, sums, **types, WRITE=write
                )

    def _write(self, pages: list[tuple[torch.Tensor, list[tuple]]]) -> None:
        self._run_on_changes(pages, self.held, write=True)

    def _added(self, pages: list[tuple[torch.Tensor, list[tuple]]]) -> torch.Tensor:
        """What it would add to the checksum of each tensor to write these changes now: 0 once they are written."""
        held = torch.zeros(len(self.held), dtype=torch.int64, device=self.device)
        self._run_on_changes(pages, held, write=False)
        added = torch.zeros(len(self.names), dtype=torch.int64, device=self.device)
        added[self.held] = held
        return added

    def _read_all_from_trainer(self, version_uid: str) -> None:
        """Write every weight that this worker holds from the trainer's copy into the live parameters. The checksums
        of the version tell afterwards whether they are right, wherever they came from."""
        for changes in self.reader.read_all(version_uid, self.every_offset.data_ptr()):
            self._write([self._pages_on_gpu(part) for part in changes])
            torch.cuda.current_stream().synchronize()

    @torch.no_grad()
    def apply(self) -> None:
        """Bring the live parameters to the pulled version. Raises on all ranks of a data parallel engine if one
        fails: vLLM resumes them only as a whole, so the others would wait for the one that stays paused."""
        # On the CPU, as the first collective of a group on GPUs takes seconds, and nothing else uses this group's
        with together(torch.device("cpu"), get_world_group()):
            self._apply()

    def _apply(self) -> None:
        """Write the changes of the pulled version, or all weights if they do not lead on from what is here. Returns
        only if the checksums are then the trainer's."""
        version_uid, version, pages, sums, expected = self._pulled
        self._pulled = self.held_version = self.sums = None
        mismatch = "its changes do not lead on from the weights here"
        if not anywhere(pages is None, self.device):
            start = time.perf_counter()
            is_checked = not anywhere(sums is None, self.device)
            # Known before anything is written if the checksums of the live weights are
            mismatch = self._mismatch(sums, expected) if is_checked else None
            if mismatch is None:
                with together(self.device):
                    self._write(pages)
                    if is_checked and self._added(pages).any():
                        raise RuntimeError(f"The changes of v{version} did not reach the live weights")
                    self._finish_writes()
                    sums = sums if is_checked else self._live_sums()
                mismatch = None if is_checked else self._mismatch(sums, expected)
            seconds, known = time.perf_counter() - start, "their" if is_checked else "all"
            logger.info("Wrote the changes of v%d in %.3fs, with %s checksums compared", version, seconds, known)
        for _ in range(MAX_FULL_READS):
            if mismatch is None:
                break
            logger.info("Reading all weights of v%d: %s", version, mismatch)
            start = time.perf_counter()
            with together(self.device):
                self._read_all_from_trainer(version_uid)
                self._finish_writes()
                sums = self._live_sums()
            logger.info("Read all weights of v%d in %.3fs", version, time.perf_counter() - start)
            mismatch = self._mismatch(sums, expected)
        if mismatch is not None:
            raise RuntimeError(f"After reading all weights of v{version} {MAX_FULL_READS} times, {mismatch}")
        self.held_version, self.sums, self._changes = version, sums, None
