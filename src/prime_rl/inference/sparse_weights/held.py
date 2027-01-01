"""Where one worker of an engine keeps the checkpoint's tensors, and the kernels that write changes there. Works for
every engine that keeps its weights in PyTorch tensors on a CUDA GPU; the engine only lists the places."""

import math
from collections import defaultdict
from typing import Callable, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from prime_rl.inference.sparse_weights.reader import PageChanges
from prime_rl.utils.device_address import device_address

_TL_BITS = {1: tl.uint8, 2: tl.int16, 4: tl.int32, 8: tl.int64}

NARROWED = {torch.float32: torch.bfloat16, torch.int64: torch.int32}
"""The narrower dtype in which an engine may keep the weights that the trainer sends in this one."""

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
    """Where a write (a row of ``HeldWeights.table``) keeps the elements at its rows ``r`` and columns ``c``."""
    is_transposed = tl.load(write + 13) != 0
    r, c = tl.where(is_transposed, c, r), tl.where(is_transposed, r, c)
    row_offsets = tl.load(write + 11)
    arranged = tl.load(row_offsets.to(tl.pointer_type(tl.int64)) + r, mask=mask & (row_offsets != 0), other=0)
    row_offset = tl.where(row_offsets == 0, r * tl.load(write + 6), arranged)
    c += tl.load(write + 8)
    block = tl.load(write + 9)
    in_row = (c // block) * tl.load(write + 10) + (c % block) * tl.load(write + 7)
    return tl.load(write + 5) + row_offset + in_row


@triton.jit
def _changes_kernel(
    pages,
    starts,
    tables,
    writes,
    candidates,
    shapes,
    addresses,
    sums,
    BITS: tl.constexpr,
    PARAM_BITS: tl.constexpr,
    SHIFT: tl.constexpr,
    IS_STACK: tl.constexpr,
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
    width = tl.load(shapes + name * 3)
    row, col = index // width, index % width
    matrix = tl.load(shapes + name * 3 + 1)
    if IS_STACK:
        matrix = matrix + row // tl.load(shapes + name * 3 + 2)
    added = tl.full([1024], 0, tl.int64)
    for k in tl.static_range(MAX_WRITES):
        write = writes + tl.load(candidates + matrix * MAX_WRITES + k) * 15
        r, c = row - tl.load(write), col - tl.load(write + 2)
        hit = mask & (r >= 0) & (c >= 0) & (c < tl.load(write + 3))
        step = tl.load(write + 12)
        hit &= r % step == 0
        r = r // step
        hit &= r < tl.load(write + 1)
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
    shapes,
    addresses,
    sums,
    PARAM_BITS: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """The checksum of the elements that each write put into the live parameters."""
    pid = tl.program_id(0)
    write = writes + tl.load(pages + pid) * 15
    name = tl.load(write + 14)
    at = tl.load(starts + pid) + tl.arange(0, 4096)
    cols = tl.load(write + 3)
    mask = at < tl.load(write + 1) * cols
    r, c = at // cols, at % cols
    param = tl.load(addresses + tl.load(write + 4)).to(tl.pointer_type(PARAM_BITS))
    value = tl.load(param + _places(write, r, c, mask), mask=mask, other=0) >> SHIFT
    index = (tl.load(write) + r * tl.load(write + 12)) * tl.load(shapes + name * 3) + tl.load(write + 2) + c
    tl.atomic_add(sums + name, tl.sum(tl.where(mask, (index + 1) * value.to(tl.int64), 0)))


class Write(NamedTuple):
    """A block of a checkpoint tensor and where the engine keeps it, in elements of the flat parameter."""

    row: int
    rows: int
    col: int
    cols: int
    param: str
    offset: int
    row_stride: int
    col_stride: int
    # For a matrix that is cut into blocks of columns, and has its rows in another order
    first_col: int = 0
    block: int = 1 << 62
    block_stride: int = 0
    row_offsets: torch.Tensor | None = None
    """Where each row starts (int64), None if they are in order."""
    row_step: int = 1
    """From one row of the checkpoint tensor to the next one of this block."""
    is_transposed: bool = False
    """Whether the rows of the checkpoint tensor are the columns of the engine's matrix, which is what the fields from
    ``row_stride`` to ``row_offsets`` are about."""


class Prepared(NamedTuple):
    """Changes as the kernels take them."""

    pages: torch.Tensor
    variants: list[tuple[tuple[torch.Tensor, torch.Tensor], dict]]
    """The programs of every kernel variant that these changes need, and its constants."""

    checksums: np.ndarray


class HeldWeights:
    """What the updater needs to know of an engine: which elements of the checkpoint's tensors this worker holds, and
    how to write and sum them."""

    def __init__(
        self,
        tensors: dict[str, tuple[tuple[int, ...], torch.dtype]],
        writes: dict[str, list[Write]],
        params: Callable[[], dict[str, torch.Tensor]],
        finish: Callable[[], None],
    ):
        """``tensors``: shape and dtype of all that the trainer sends. ``writes``: where this worker keeps blocks of
        them, none for a tensor that it does not hold. ``params``: the live parameters by name, asked for each time, as
        an engine may replace them. ``finish``: brings what the engine derives from its weights up to date."""
        self.names, self.writes, self._params, self._finish = list(tensors), writes, params, finish
        live = params()
        self.param_names = sorted({write.param for blocks in writes.values() for write in blocks})
        # Large tables may be in page-locked host memory
        self.device = next(live[name].device for name in self.param_names if live[name].is_cuda)
        sent = {(write.param, tensors[name][1]) for name, blocks in writes.items() for write in blocks}
        self.wide = {
            param: live[param].to(self.device, dtype)
            for param, dtype in sent
            if NARROWED.get(dtype) == live[param].dtype
        }
        """Copies, in the dtype that the trainer sends, of the parameters that the engine keeps in a narrower one.
        Updates write these, and the checksums are of their values."""
        targets = {**live, **self.wide}
        self.kept_sizes = np.zeros(len(tensors), np.int64)
        """Bytes of the elements of each tensor in the engine, 0 for one that this worker does not hold."""
        # (Bytes of a value on the wire, bytes in the engine) -> the tensors' numbers
        self.sizes: dict[tuple[int, int], list[int]] = defaultdict(list)
        for number, (name, (_, dtype)) in enumerate(tensors.items()):
            kept = {targets[write.param].dtype: write.param for write in writes.get(name, ())}
            for other, param in kept.items():
                if other != dtype and (dtype, other) != (torch.bfloat16, torch.float32):
                    raise NotImplementedError(f"The engine keeps {name} as {other} in {param}, not as {dtype}")
            if len(kept) > 1:
                raise NotImplementedError(f"The engine keeps {name} in several dtypes")
            for other in kept:
                self.kept_sizes[number] = other.itemsize
                self.sizes[dtype.itemsize, other.itemsize].append(number)
        params_at = {name: number for number, name in enumerate(self.param_names)}
        rows, self.numbers = [], {}
        """The tables' rows of each tensor's writes."""
        for number, name in enumerate(self.names):
            self.numbers[name] = range(len(rows), len(rows) + len(writes.get(name, ())))
            for write in writes.get(name, ()):
                offsets = 0 if write.row_offsets is None else write.row_offsets.data_ptr()
                rows.append((*write._replace(param=params_at[write.param], row_offsets=offsets), number))
        # A stack of matrices, such as experts, may have writes for each of them. A change looks only at its matrix's
        self.is_stack = np.array([len(shape) > 2 for shape, _ in tensors.values()])
        shapes, by_matrix = [], []
        for name, (shape, _) in tensors.items():
            num_rows = math.prod(shape[1:-1]) if len(shape) > 2 else 1 << 62
            shapes.append((shape[-1] if shape else 1, len(by_matrix), num_rows))
            matrices = [[] for _ in range(shape[0] if len(shape) > 2 else 1)]
            for at, write in zip(self.numbers[name], writes.get(name, ())):
                last = write.row + (write.rows - 1) * write.row_step
                for matrix in matrices[write.row // num_rows : last // num_rows + 1]:
                    matrix.append(at)
            by_matrix += matrices
        self.max_writes = max(map(len, by_matrix))
        # The last write has no elements
        nothing = Write(0, 0, 0, 1, 0, 0, 0, 0, block=1, row_offsets=0)
        candidates = np.full((len(by_matrix), self.max_writes), len(rows))
        for matrix, numbers in zip(candidates, by_matrix):
            matrix[: len(numbers)] = numbers
        self.table = torch.tensor([*rows, (*nothing, 0)], dtype=torch.int64, device=self.device)
        self.candidates = torch.from_numpy(candidates).to(self.device)
        self.shapes = torch.tensor(shapes, dtype=torch.int64, device=self.device)

    def rows(self) -> dict[str, tuple[int, int]]:
        """The rows of each checkpoint tensor that this worker holds."""
        return {
            name: (
                min(write.row for write in writes),
                max(write.row + (write.rows - 1) * write.row_step + 1 for write in writes),
            )
            for name, writes in self.writes.items()
        }

    def elements(self) -> torch.Tensor:
        """How many elements of each tensor this worker holds."""
        counts = [sum(write.rows * write.cols for write in self.writes.get(name, ())) for name in self.names]
        return torch.tensor(counts, device=self.device)

    def prepare(self, changes: PageChanges) -> Prepared:
        """Bring the table of the changes to the GPU. Runs while the engine serves."""
        columns = changes.counts, changes.offsets, changes.values, changes.starts, changes.tensors
        kinds = np.stack([self.kept_sizes[changes.tensors], self.is_stack[changes.tensors]], 1)
        variants = []
        for kept, is_stack in np.unique(kinds, axis=0).tolist():
            pages = np.flatnonzero((kinds == (kept, is_stack)).all(1))
            programs = split(pages, changes.counts[pages], CHUNK, self.device)
            types = {"BITS": _TL_BITS[changes.itemsize], **self._types(changes.itemsize, kept)}
            variants.append((programs, {**types, "IS_STACK": bool(is_stack)}))
        return Prepared(torch.from_numpy(np.stack(columns, 1)).to(self.device), variants, changes.checksums)

    def is_intact(self, changes: Prepared) -> bool:
        """Whether the checksums of all pages are right."""
        sums = torch.zeros(len(changes.pages), dtype=torch.int64, device=self.device)
        for programs, types in changes.variants:
            _check_kernel[(len(programs[0]),)](*programs, changes.pages, sums, BITS=types["BITS"])
        return torch.equal(sums, torch.from_numpy(changes.checksums.view(np.int64)).to(self.device))

    def added(self, changes: list[Prepared]) -> torch.Tensor:
        """What it would add to the checksum of each tensor to write these changes now: 0 once they are written."""
        sums = torch.zeros(len(self.names), dtype=torch.int64, device=self.device)
        self._run(changes, sums, write=False)
        return sums

    def write(self, changes: list[Prepared]) -> None:
        """Write the changes. ``finish`` must follow before the engine goes on."""
        self._run(changes, self.shapes, write=True)

    def finish(self) -> None:
        """Bring all that depends on the written weights up to date."""
        live = self._params()
        for name, wide in self.wide.items():
            live[name].copy_(wide)
        self._finish()

    def checksums(self) -> torch.Tensor:
        """The checksums of the live elements of each tensor, 0 for one that this worker does not hold."""
        sums = torch.zeros(len(self.names), dtype=torch.int64, device=self.device)
        addresses = self._addresses()
        for sizes, numbers in self.sizes.items():
            names = [self.names[number] for number in numbers]
            counts = np.array([write.rows * write.cols for name in names for write in self.writes[name]])
            programs = split(np.concatenate([self.numbers[name] for name in names]), counts, BLOCK, self.device)
            _sum_kernel[(len(programs[0]),)](*programs, self.table, self.shapes, addresses, sums, **self._types(*sizes))
        return sums

    def _addresses(self) -> torch.Tensor:
        """Where the parameters, or their ``wide`` copies, are."""
        targets = {**self._params(), **self.wide}
        return torch.tensor([device_address(targets[name]) for name in self.param_names]).to(self.device)

    def _types(self, wire: int, kept: int) -> dict:
        """The kernel variant for values of ``wire`` bytes in parameters of ``kept``: bf16 is the upper half of fp32."""
        return {"PARAM_BITS": _TL_BITS[kept], "SHIFT": 8 * (kept - wire)}

    def _run(self, changes: list[Prepared], sums: torch.Tensor, write: bool) -> None:
        tables = self.table, self.candidates, self.shapes, self._addresses()
        constants = {"MAX_WRITES": self.max_writes, "WRITE": write}
        for part in changes:
            for programs, types in part.variants:
                _changes_kernel[(len(programs[0]),)](*programs, part.pages, *tables, sums, **types, **constants)


def split(ids: np.ndarray, counts: np.ndarray, size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Programs of up to ``size`` elements that cover ``counts`` elements of each id: their ids and first elements."""
    programs = -(-counts // size)
    owners = np.repeat(np.arange(len(ids)), programs)
    starts = (np.arange(len(owners)) - (np.cumsum(programs) - programs)[owners]) * size
    return torch.from_numpy(ids[owners].astype(np.int64)).to(device), torch.from_numpy(starts).to(device)
