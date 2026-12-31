"""Where the elements of the checkpoint's tensors are in the trainer's, for ``SparseEncoder``. A checkpoint may have in
one tensor what the trainer has in several, or have it transposed."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from prime_rl.utils.sparse_weights import Piece

KEY_SHIFT = 40
"""A place is the number of a trainer tensor, shifted by this, plus an element's place in this rank's shard of it."""


class Block(NamedTuple):
    """A part of a checkpoint tensor that is a view of the trainer tensor ``key``, both in elements."""

    key: str
    shape: tuple[int, ...]
    start: int
    strides: tuple[int, ...]
    key_start: int
    key_strides: tuple[int, ...]

    @property
    def is_contiguous(self) -> bool:
        return is_contiguous(self.shape, self.strides) and is_contiguous(self.shape, self.key_strides)


class Scattered(NamedTuple):
    """The places of a piece that is not contiguous in the trainer: an element's is that of its row plus that of its
    column. The numbers in them count ``keys``."""

    keys: tuple[str, ...]
    rows: np.ndarray
    cols: np.ndarray


def row_major(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(math.prod(shape[dim + 1 :]) for dim in range(len(shape)))


def is_contiguous(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    return all(size == 1 or stride == wanted for size, stride, wanted in zip(shape, strides, row_major(shape)))


class RecordedJoins(TorchDispatchMode):
    """Replays a conversion on meta tensors, and remembers which tensors a concatenated or stacked one consists of."""

    def __init__(self, keys: dict[int, str]):
        """``keys``: the trainer tensors' names by the ids of their storages."""
        super().__init__()
        self.keys = keys
        self.joins: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.cat.default, torch.ops.aten.stack.default):
            tensors, dim = args[0], args[1] if len(args) > 1 else 0
            is_stack = func is torch.ops.aten.stack.default
            parts = result.unbind(dim) if is_stack else result.split([tensor.shape[dim] for tensor in tensors], dim)
            self.joins[result.untyped_storage()._cdata] = list(zip(parts, tensors))
        return result

    def blocks(self, name: str, tensor: torch.Tensor) -> list[Block]:
        shape, storage = tuple(tensor.shape), tensor.untyped_storage()._cdata
        if storage in self.keys:
            return [Block(self.keys[storage], shape, 0, row_major(shape), tensor.storage_offset(), tensor.stride())]
        joined = self.joins.get(storage, [])
        sources = [self.keys.get(source.untyped_storage()._cdata) for _, source in joined]
        if not joined or None in sources or not tensor.is_contiguous():
            raise NotImplementedError(f"Sparse weight updates cannot map {name} to the trainer's tensors")
        return [
            Block(
                key,
                tuple(source.shape),
                part.storage_offset() - tensor.storage_offset(),
                part.stride(),
                source.storage_offset(),
                source.stride(),
            )
            for key, (part, source) in zip(sources, joined)
        ]


def places(blocks: list[Block], shards: dict[str, tuple[torch.Tensor, int] | None], elements: np.ndarray) -> np.ndarray:
    """The places of elements of a checkpoint tensor, -1 for those of other ranks."""
    found = np.full(len(elements), -1, np.int64)
    for number, block in enumerate(blocks):
        if shards[block.key] is None:
            continue
        local, first = shards[block.key]
        rest, place = elements - block.start, np.full(len(elements), block.key_start, np.int64)
        is_here = rest >= 0
        dims = (dim for dim in zip(block.strides, block.shape, block.key_strides) if dim[1] > 1)
        for stride, size, key_stride in sorted(dims, reverse=True):
            index, rest = np.divmod(rest, stride)
            is_here &= index < size
            place += index * key_stride
        is_here &= (rest == 0) & (place >= first) & (place < first + local.numel())
        index = np.unravel_index(place[is_here] - first, local.shape)
        found[is_here] = (number << KEY_SHIFT) + sum(i * stride for i, stride in zip(index, local.stride()))
    return found


def scattered_piece(
    name: str, shape: tuple[int, ...], blocks: list[Block], shards: dict[str, tuple[torch.Tensor, int] | None]
) -> tuple[Piece, Scattered] | None:
    """What this rank has of a checkpoint tensor, which must be whole slices of its first dimension."""
    size, width = math.prod(shape[1:]), shape[-1]
    here = np.flatnonzero(places(blocks, shards, np.arange(shape[0]) * size) >= 0)
    if not len(here):
        return None
    start, end = int(here[0]) * size, (int(here[-1]) + 1) * size
    rows = places(blocks, shards, np.arange(start, end, width))
    cols = places(blocks, shards, np.arange(start, start + width))
    # Evenly spread, with the first and last one
    checked = np.linspace(start, end - 1, 1 << 16).astype(np.int64)
    row, col = np.divmod(checked - start, width)
    expected = places(blocks, shards, checked)
    if min(rows.min(), cols.min(), expected.min()) < 0 or np.any(rows[row] + cols[col] - cols[0] != expected):
        raise NotImplementedError(f"Sparse weight updates cannot map {name} to the trainer's shards")
    piece = Piece(name, shape, start, end - start)
    return piece, Scattered(tuple(block.key for block in blocks), rows, cols - cols[0])
