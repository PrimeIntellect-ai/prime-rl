"""Applies sparse weight updates (``docs/sparse-weight-updates.md``) to a vLLM worker's live parameters."""

import time
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
from math import prod
from typing import Iterator, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch.nn import Module
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format

from prime_rl.inference.sparse_reader import PageChanges, Refused, SparseReader, TrainerMemory

logger = init_logger("vllm.prime_rl.sparse_weights")

WIRE_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32}
_TL_BITS = {2: tl.int16, 4: tl.int32, 8: tl.int64}

# Changes per program that checks or applies them, and elements per program that sums the live weights
CHUNK = 1024
BLOCK = 4096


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
def _apply_kernel(
    pages,
    starts,
    tables,
    writes,
    num_cols,
    addresses,
    BITS: tl.constexpr,
    PARAM_BITS: tl.constexpr,
    SHIFT: tl.constexpr,
    MAX_WRITES: tl.constexpr,
):
    """Write each change to every place where the engine keeps its element."""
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
    for k in tl.static_range(MAX_WRITES):
        write = writes + (name * MAX_WRITES + k) * 12
        r, c = row - tl.load(write), col - tl.load(write + 2)
        hit = mask & (r >= 0) & (r < tl.load(write + 1)) & (c >= 0) & (c < tl.load(write + 3))
        param = tl.load(addresses + tl.load(write + 4)).to(tl.pointer_type(PARAM_BITS))
        tl.store(param + _places(write, r, c, hit), value.to(PARAM_BITS) << SHIFT, mask=hit)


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
            raise Refused("the engine's loader does more than copy blocks of single experts")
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
        raise Refused(f"the layout of experts for {backend.value} is not known")
    return found


class CheckpointWrites:
    """Where the live vLLM parameters keep each element of the checkpoint's tensors.

    Built once by running the model's own loader on placeholder tensors with ``Tensor.copy_`` replaced by a recorder, so
    it covers the loader's name mapping, packing (qkv, gate and up, experts) and slicing. Every copy must be of a block
    of rows and columns. Of what vLLM does to parameters after loading, it knows how experts are rearranged for their
    kernel; other changes show in the checksums of the first update."""

    def __init__(self, model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]):
        device = next(model.parameters()).device
        params = {}
        for name, param in model.named_parameters():
            if param.storage_offset() == 0 and param.is_contiguous():
                params.setdefault(param.untyped_storage()._cdata, (len(params), name, param))
        sources: dict[int, str] = {}
        records: dict[str, list[Write]] = defaultdict(list)

        def record_copy(target: torch.Tensor, source: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
            name = sources.get(source.untyped_storage()._cdata)
            index, param_name, _ = params.get(target.untyped_storage()._cdata, (None, None, None))
            if name is None or index is None or source.shape != target.shape:
                raise Refused(f"the engine's loader does more than copy blocks of {name} into {param_name}")
            if source.dtype != target.dtype and (source.dtype, target.dtype) != (torch.bfloat16, torch.float32):
                raise Refused(f"the engine keeps {name} as {target.dtype} in {param_name}, not as {source.dtype}")
            shape = tensors[name][0]
            width = shape[-1] if shape else 1
            try:
                source, target = (x.view(-1, x.shape[-1] if x.dim() > 1 else x.numel()) for x in (source, target))
            except RuntimeError as error:
                raise Refused(f"the engine's loader reorders {name}") from error
            if source.stride(1) != 1 or (source.shape[0] > 1 and source.stride(0) != width):
                raise Refused(f"the engine's loader reorders {name}")
            row, col = divmod(source.storage_offset(), width)
            rows, cols = source.shape
            records[name].append(Write(row, rows, col, cols, index, target.storage_offset(), *target.stride()))
            return target

        def placeholders() -> Iterator[tuple[str, torch.Tensor]]:
            for name, (shape, dtype) in tensors.items():
                tensor = torch.empty(shape, dtype=dtype, device=device)
                sources[tensor.untyped_storage()._cdata] = name
                yield name, tensor

        original = torch.Tensor.copy_
        torch.Tensor.copy_ = record_copy
        try:
            model.load_weights(placeholders())
        finally:
            torch.Tensor.copy_ = original
        self.model = model
        self.param_names = [name for _, name, _ in params.values()]
        self.records = dict(records)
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
        dtypes = [param.dtype for _, _, param in params.values()]
        for name, writes in records.items():
            kept = {dtypes[write.param].itemsize for write in writes}
            if len(kept) > 1:
                raise Refused(f"the engine keeps {name} in several dtypes")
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

    def addresses(self) -> torch.Tensor:
        """Where the parameters are now: a full update may replace them."""
        live = dict(self.model.named_parameters())
        return torch.tensor([live[name].data_ptr() for name in self.param_names]).to(self.writes.device)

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


class SparseWeights:
    """Pulls sparse versions, and applies them to the live parameters of this worker."""

    @torch.no_grad()
    def __init__(self, model: Module, server_url: str, device: torch.device, version_uid: str):
        """Find where this engine keeps the trainer's tensors. Runs the model's loader, so nothing else may use the
        model."""
        self.device = device
        self.stream = torch.cuda.Stream(device)
        with self._together():
            self.reader = SparseReader(TrainerMemory(server_url, device.index), version_uid)
            if missing := {layout.dtype for layout in self.reader.layouts} - WIRE_DTYPES.keys():
                raise Refused(f"it does not support {sorted(missing)} weights")
            tensors = {name: (shape, WIRE_DTYPES[dtype]) for name, (shape, dtype) in self.reader.tensors.items()}
            self.writes = CheckpointWrites(model, tensors)
        self.reader.hold(self.writes.rows())
        self.names = list(tensors)
        # The tensors' numbers here and in ``writes``, which only has the ones that this worker holds
        self.numbers = np.array([self.writes.names.get(name, -1) for name in tensors])
        self.held = torch.tensor([self.names.index(name) for name in self.writes.names], device=device)
        # Workers of a tensor-parallel group compare a tensor's checksum if each holds all of it, or all hold it once
        numel = torch.tensor([prod(shape) for shape, _ in tensors.values()], device=device)
        held = torch.tensor([self.writes.elements.get(name, 0) for name in tensors], device=device)
        self.whole, self.once = held == numel, self._sum_over_group(held) == numel
        self.not_compared = [self.names[i] for i in ((held > 0) & ~self.whole & ~self.once).nonzero().flatten()]
        if self.not_compared:
            count, example = len(self.not_compared), self.not_compared[0]
            logger.warning("%d weights are not compared after an update, such as %s", count, example)
        self._pulled = None

    def _sum_over_group(self, values: torch.Tensor) -> torch.Tensor:
        group = get_tp_group()
        if group.world_size == 1:
            return values
        values = values.clone()
        torch.distributed.all_reduce(values, group=group.device_group)
        return values

    @contextmanager
    def _together(self) -> Iterator[None]:
        """Raise on every worker of the tensor-parallel group if one of them does, so that none waits for it in a
        collective."""
        error = None
        try:
            yield
        except Exception as caught:
            error = caught
        failed = self._sum_over_group(torch.tensor(int(error is not None), device=self.device))
        if error is not None:
            raise error
        if failed.item():
            raise Refused("another worker of its tensor-parallel group cannot")

    @torch.no_grad()
    def pull(self, version_uid: str, version: int, held_version: int | None) -> None:
        """Read the changes of a version from the trainer and check them. Leaves the live weights alone, so it can run
        next to the engine."""
        self._pulled = None
        if held_version is None and self.not_compared:
            raise Refused(f"it cannot tell whether it holds the trainer's {self.not_compared[0]}")
        start = time.perf_counter()
        torch.cuda.set_device(self.device)
        changes, states = self.reader.read(version_uid, version, held_version)
        read_s = time.perf_counter() - start
        with torch.cuda.stream(self.stream):
            groups = [group for part in changes for group in self._check(part)]
            expected = torch.from_numpy(states.view(np.int64)).to(self.device)
        self.stream.synchronize()
        self._pulled = groups, expected
        num_gb, check_s = self.reader.num_bytes / 1e9, time.perf_counter() - start - read_s
        logger.info("Pulled the changes of v%d: %.4f GB in %.3fs, checked in %.3fs", version, num_gb, read_s, check_s)

    def _check(self, changes: PageChanges) -> Iterator[tuple]:
        """Compare the checksums of the pages, and group the pages by the kernel variant that applies them."""
        numbers = self.numbers[changes.tensors]
        columns = changes.counts, changes.offsets, changes.values, changes.starts, numbers
        table = torch.from_numpy(np.stack(columns, 1)).to(self.device)
        sums = torch.zeros(len(table), dtype=torch.int64, device=self.device)
        programs = split(np.arange(len(table)), changes.counts, CHUNK, self.device)
        _check_kernel[(len(programs[0]),)](*programs, table, sums, BITS=_TL_BITS[changes.itemsize])
        wrong = int((sums != torch.from_numpy(changes.checksums.view(np.int64)).to(self.device)).sum())
        if wrong:
            raise Refused(f"the changes of {wrong} of {len(table)} pages do not match their checksums")
        kept_sizes = self.writes.kept_sizes[numbers]
        for kept in np.unique(kept_sizes):
            pages = np.flatnonzero(kept_sizes == kept)
            yield changes.itemsize, int(kept), split(pages, changes.counts[pages], CHUNK, self.device), table

    @torch.no_grad()
    def apply(self) -> None:
        """Write the pulled changes into the live parameters, and compare the result with the trainer's weights."""
        groups, expected = self._pulled
        self._pulled = None
        writes, addresses = self.writes, self.writes.addresses()
        live = torch.zeros_like(expected)
        with self._together():
            for wire, kept, programs, table in groups:
                types = {"BITS": _TL_BITS[wire], **writes.types(wire, kept)}
                _apply_kernel[(len(programs[0]),)](*programs, table, writes.writes, writes.num_cols, addresses, **types)
            for module in writes.model.modules():
                # MLA attention keeps matrices that vLLM derives from this one after loading
                if hasattr(module, "kv_b_proj") and hasattr(module, "process_weights_after_loading"):
                    module.process_weights_after_loading()
            live[self.held] = writes.checksums()
        wrong = self.whole & (live != expected)
        wrong |= self.once & (self._sum_over_group(live) != expected)
        wrong = wrong.nonzero().flatten().tolist()
        if wrong:
            message = f"{len(wrong)} weights differ from the trainer's, such as {self.names[wrong[0]]}"
            # Without changes it is not an update that went wrong: this engine did not hold the trainer's weights
            raise RuntimeError(message) if groups else Refused(message)
