"""Finds what changed in this rank's weight shards since the last published version, on the GPU, and writes it into
the buffers that engines pull (``prime_rl.utils.sparse_weights``)."""

import math
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from prime_rl.trainer.models.fusions import get_model_packed_parameters, join_module_path
from prime_rl.trainer.models.layers.quantized_weights import master_tensor
from prime_rl.trainer.utils import empty_pinned
from prime_rl.transports.weights.sender.checkpoint_places import KEY_SHIFT, RecordedJoins, Scattered, scattered_piece
from prime_rl.utils.device_address import device_address
from prime_rl.utils.sparse_weights import (
    ITEMSIZES,
    MXFP8,
    MXFP8_BLOCK,
    PAGE,
    Layout,
    PartBuffer,
    Piece,
    mxfp8_names,
)
from prime_rl.utils.weights import convert_state_dict_to_hf, drop_frozen_ngram_tables, resolve_fqn, resolve_wire_dtype

WIRE_NAMES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int64: "I64", torch.int32: "I32"}
_TL_TYPES = {
    "BF16": tl.bfloat16,
    "F32": tl.float32,
    "I32": tl.int32,
    "I64": tl.int64,
    "F8_E4M3": tl.float8e4nv,
    "U8": tl.uint8,
}
_TL_BITS = {1: tl.uint8, 2: tl.int16, 4: tl.int32, 8: tl.int64}
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# Trainer's weights per program
BLOCK = 4096
CHUNK_BYTES = 1 << 30
"""How much of the last version is on the GPU at once if it has to come from host memory. There are two such buffers."""

SNAPSHOT_MEMORY_SHARE = 0.9
"""Of the GPU's memory. Without room for a copy of the weights below it, the last version comes from host memory."""


@triton.jit
def _load_bits(
    live,
    lengths,
    block_pieces,
    block_starts,
    tables,
    places,
    SOURCE: tl.constexpr,
    WIRE: tl.constexpr,
    BITS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    MX: tl.constexpr,
):
    """A block of the live weights as they go out. ``MX`` 1 are MXFP8 values and 2 their scales, one per 32 weights.

    ``tables`` and ``places`` are None if each piece is contiguous in the live weights too. Otherwise they have the
    places of ``Scattered`` pieces, and ``live`` the trainer's tensors."""
    pid = tl.program_id(0)
    piece = tl.load(block_pieces + pid)
    first, length = tl.load(block_starts + pid), tl.load(lengths + piece)
    offsets = first + tl.arange(0, ELEMENTS)
    mask = offsets < length
    start = first * (4096 // ELEMENTS)
    weights = start + tl.arange(0, 4096)
    is_weight = weights < length * (4096 // ELEMENTS)
    if tables is None:
        source = tl.load(live + piece).to(tl.pointer_type(SOURCE)) + weights
    else:
        width = tl.load(tables + piece * 3)
        first_row = start // width
        in_rows = (start - first_row * width).to(tl.int32) + tl.arange(0, 4096)
        row = in_rows // width.to(tl.int32)
        col = in_rows - row * width.to(tl.int32)
        place = tl.load(places + tl.load(tables + piece * 3 + 1) + first_row + row, mask=is_weight, other=0)
        place += tl.load(places + tl.load(tables + piece * 3 + 2) + col, mask=is_weight, other=0)
        source = tl.load(live + (place >> 40), mask=is_weight, other=0).to(tl.pointer_type(SOURCE))
        source += place & 1099511627775
    values = tl.load(source, mask=is_weight, other=0)
    if MX == 0:
        bits = values.to(WIRE).to(BITS, bitcast=True)
    else:
        # The rule of docs/sparse-weight-updates.md, on the bits of 128 times 32 bf16 weights
        values = tl.reshape(values.to(tl.bfloat16), (128, 32))
        value_bits = values.to(tl.int16, bitcast=True).to(tl.int32)
        largest = tl.max(value_bits & 32767, axis=1)
        scales = tl.minimum(tl.maximum((largest >> 7) - 8 + ((largest & 127) > 96).to(tl.int32), 0), 254)
        if MX == 1:
            factors = ((254 - scales) << 23).to(tl.float32, bitcast=True)
            rounded = (values.to(tl.float32) * factors[:, None]).to(WIRE).to(BITS, bitcast=True)
            zeros = ((value_bits >> 8) & 128).to(BITS)
            bits = tl.reshape(tl.where(scales[:, None] == 0, zeros, rounded), (4096,))
        else:
            bits = scales.to(BITS)
    return pid, piece, offsets, mask, bits


@triton.jit
def _snapshot_kernel(
    live,
    held,
    lengths,
    block_pieces,
    block_starts,
    tables,
    places,
    starts,
    states,
    SOURCE: tl.constexpr,
    WIRE: tl.constexpr,
    BITS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    MX: tl.constexpr,
):
    """Copy the live weights, and each piece's part of its tensor's checksum."""
    _, piece, offsets, mask, new = _load_bits(
        live, lengths, block_pieces, block_starts, tables, places, SOURCE, WIRE, BITS, ELEMENTS, MX
    )
    tl.store(tl.load(held + piece).to(tl.pointer_type(BITS)) + offsets, new, mask=mask)
    weights = tl.load(starts + piece) + offsets + 1
    tl.atomic_add(states + piece, tl.sum(tl.where(mask, weights * new.to(tl.int64), 0)))


@triton.jit
def _count_kernel(
    live,
    last,
    lengths,
    block_pieces,
    block_starts,
    tables,
    places,
    starts,
    counts,
    states,
    SOURCE: tl.constexpr,
    WIRE: tl.constexpr,
    BITS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    MX: tl.constexpr,
):
    """Changes per block, and each piece's part of its tensor's checksum."""
    pid, piece, offsets, mask, new = _load_bits(
        live, lengths, block_pieces, block_starts, tables, places, SOURCE, WIRE, BITS, ELEMENTS, MX
    )
    old = tl.load(tl.load(last + piece).to(tl.pointer_type(BITS)) + offsets, mask=mask, other=0)
    tl.store(counts + pid, tl.sum(((old != new) & mask).to(tl.int32)))
    weights = tl.load(starts + piece) + offsets + 1
    tl.atomic_add(states + piece, tl.sum(tl.where(mask, weights * new.to(tl.int64), 0)))


@triton.jit
def _write_kernel(
    live,
    last,
    held,
    lengths,
    block_pieces,
    block_starts,
    tables,
    places,
    block_pages,
    ends,
    checksums,
    changed_offsets,
    changed_values,
    SOURCE: tl.constexpr,
    WIRE: tl.constexpr,
    BITS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    MX: tl.constexpr,
):
    """Write each block's changes up to its end, and take them over into the copy in host memory."""
    pid, piece, offsets, mask, new = _load_bits(
        live, lengths, block_pieces, block_starts, tables, places, SOURCE, WIRE, BITS, ELEMENTS, MX
    )
    old = tl.load(tl.load(last + piece).to(tl.pointer_type(BITS)) + offsets, mask=mask, other=0)
    changed = (old != new) & mask
    count = changed.to(tl.int32)
    position = tl.load(ends + pid) - tl.sum(count) + tl.cumsum(count, 0) - count
    in_page = offsets % 65536
    tl.store(changed_offsets + position, in_page.to(tl.int16), mask=changed)
    tl.store(changed_values + position, new, mask=changed)
    tl.store(tl.load(held + piece).to(tl.pointer_type(BITS)) + offsets, new, mask=changed)
    marked = (in_page + 1) * (new.to(tl.int64) + 4294967296)
    tl.atomic_add(checksums + tl.load(block_pages + pid), tl.sum(tl.where(changed, marked, 0)))


def trainer_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state-dict entries except frozen n-gram tables, without running the model's state-dict hooks (no
    collectives). A packed parameter (``fusions``) whose packing dimension is sharded stays packed: its checkpoint
    entries would be gathered copies."""
    tensors = dict(model.named_parameters(remove_duplicate=False))
    for name, module in model.named_modules(remove_duplicate=False):
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer_name not in module._non_persistent_buffers_set:
                tensors[join_module_path(name, buffer_name)] = buffer
    keys = {id(tensor): key for key, tensor in tensors.items()}
    for packed in get_model_packed_parameters(model):
        param, spec = packed.parameter, packed.spec
        sharded = isinstance(param, DTensor) and any(placement.is_shard(spec.dim) for placement in param.placements)
        if sharded or id(param) not in keys:
            continue
        prefix = keys[id(param)].removesuffix(spec.name)
        del tensors[keys[id(param)]]
        tensors.update(zip([prefix + name for name in spec.logical_names], spec.split_into_logical_views(param)))
    return drop_frozen_ngram_tables(model, tensors)


def local_shard(key: str, value: torch.Tensor, is_master: bool) -> tuple[torch.Tensor, int] | None:
    """This rank's slice of ``value`` and the index of its first element, or None when another rank sends the elements.
    The slice is of the first dimension that has more than one element, so it is contiguous."""
    if not isinstance(value, DTensor):
        return (value.detach(), 0) if is_master else None
    if all(placement.is_replicate() for placement in value.placements):
        return (master_tensor(value).detach(), 0) if is_master else None
    # HSDP repeats each shard along its replicate dimensions: only the first replica sends it
    coordinate = value.device_mesh.get_coordinate()
    if coordinate is None or any(p.is_replicate() and i != 0 for p, i in zip(value.placements, coordinate)):
        return None
    dim = next((dim for dim, size in enumerate(value.shape) if size > 1), 0)
    # PyTorch lists every row to find the first one, which takes a minute for an n-gram table. With equal shards, one
    # row for each is enough.
    num_shards = math.prod(size for size, p in zip(value.device_mesh.shape, value.placements) if not p.is_replicate())
    rows = value.shape[dim] // num_shards if value.shape[dim] % num_shards == 0 else 1
    reduced = (*value.shape[:dim], value.shape[dim] // rows, *value.shape[dim + 1 :])
    shape, offset = compute_local_shape_and_global_offset(reduced, value.device_mesh, value.placements)
    if tuple(shape[dim + 1 :]) != tuple(value.shape[dim + 1 :]):
        raise NotImplementedError(f"Sparse weight updates need dim-0 shards ({key}: {value.placements})")
    local = master_tensor(value).detach().narrow(dim, 0, rows * shape[dim])
    return local, rows * offset[dim] * math.prod(value.shape[dim + 1 :])


class Source(NamedTuple):
    """Where a piece's elements are: from ``first`` elements after the start of this rank's shard of ``key``."""

    key: str
    first: int


class SparseEncoder:
    """The changes of this rank's weights since the last published version, in checkpoint coordinates.

    The conversion to the checkpoint's tensors is replayed once on meta tensors, which shows where in the trainer's
    tensors their elements are (``checkpoint_places``). The last version's bits stay in pinned host memory for the engines
    that read all weights. The kernels compare the live weights with them, chunk by chunk, or with a copy on the GPU from
    right before the optimizer step (``snapshot``)."""

    def __init__(
        self,
        model: nn.Module,
        is_master: bool,
        buffer_fraction: float,
        ask_formats: Callable[[dict[str, tuple[str, tuple[int, ...]]]], dict[str, list[str]]],
    ):
        """``ask_formats``: takes dtype and shape of all of the checkpoint's tensors, and returns in which formats
        engines keep them, "" for as they are. A tensor goes out once in each."""
        self.model, self.is_master, self.ask_formats = model, is_master, ask_formats
        device = torch.device("cuda", torch.cuda.current_device())
        self.parts = [_Part(*kind[:2], rows, buffer_fraction, device) for kind, rows in self._pieces().items()]
        self._is_first = True
        self._peak_memory: int | None = None
        """The most that was allocated without a snapshot, None before the first optimizer step."""
        self.has_snapshot = False
        """Whether the last ``count`` had the last version on the GPU."""

    def _pieces(self) -> dict[tuple[str, torch.dtype, bool], list[tuple[Piece, Source | Scattered]]]:
        """This rank's pieces by their dtype on the wire and in the trainer, and whether they are ``Scattered``."""
        keep_in_fp32 = getattr(self.model, "keep_in_fp32_for_weight_transfer", None)
        # A tied weight goes out once, under its first name
        tensors: dict[int, tuple[str, torch.Tensor]] = {}
        for key, value in trainer_tensors(self.model).items():
            tensors.setdefault(id(value), (key, value))
        wire, canonical, owners = {}, {}, {}
        for key, value in tensors.values():
            # ModelExpress sends every floating-point tensor in its wire dtype, buffers too
            floating = value.is_floating_point()
            wire[key] = resolve_wire_dtype(keep_in_fp32, key, torch.bfloat16) if floating else value.dtype
            tensor = canonical[resolve_fqn(self.model, key)] = torch.empty(value.shape, dtype=wire[key], device="meta")
            owners[tensor.untyped_storage()._cdata] = key
        meta = dict(canonical)  # keeps the ids in ``owners`` alive
        for packed in get_model_packed_parameters(self.model):
            if packed.fqn in canonical:
                # The checkpoint names of packed parameters are views of them
                views = packed.spec.split_into_logical_views(canonical.pop(packed.fqn))
                canonical.update(zip(packed.logical_fqns, views))
        segments, scattered = defaultdict(list), []
        with RecordedJoins(owners) as joins:
            converted = convert_state_dict_to_hf(self.model, canonical)
        for name, tensor in converted.items():
            shape, blocks = tuple(tensor.shape), joins.blocks(name, tensor)
            if not all(block.is_contiguous for block in blocks):
                scattered.append((name, shape, blocks))
                continue
            for block in blocks:
                segments[block.key].append((block.key_start, name, shape, block.start, math.prod(block.shape)))
        del meta
        shapes = {name: (WIRE_NAMES[tensor.dtype], tuple(tensor.shape)) for name, tensor in converted.items()}
        engine_formats, pieces = self.ask_formats(shapes), defaultdict(list)

        def add(dtype: torch.dtype, held: torch.dtype, piece: Piece, source: Source | Scattered) -> None:
            """``dtype``: on the wire. ``held``: in the trainer."""
            name, shape, start, count = piece
            formats, is_scattered = engine_formats.get(name, [""]), isinstance(source, Scattered)
            if "" in formats:
                pieces[WIRE_NAMES[dtype], held, is_scattered].append((piece, source))
            if MXFP8 in formats:
                if shape[-1] % MXFP8_BLOCK or dtype != torch.bfloat16:
                    raise ValueError(f"{name} ({dtype}, {shape}) cannot be in MXFP8")
                values, scales = mxfp8_names(name)
                pieces["F8_E4M3", held, is_scattered].append((piece._replace(name=values), source))
                blocks = (*shape[:-1], shape[-1] // MXFP8_BLOCK), start // MXFP8_BLOCK, count // MXFP8_BLOCK
                pieces["U8", held, is_scattered].append((Piece(scales, *blocks), source))
            if unknown := {*formats} - {"", MXFP8}:
                raise NotImplementedError(f"An engine keeps {name} in a format that is not known: {unknown}")

        shards = {key: local_shard(key, value, self.is_master) for key, value in tensors.values()}
        self._sent = {key for key, shard in shards.items() if shard is not None}
        for key, shard in shards.items():
            if shard is None:
                continue
            local, offset = shard
            for start, name, shape, at, count in sorted(segments[key]):
                begin, end = max(start, offset), min(start + count, offset + local.numel())
                if begin == end or begin > end:
                    continue
                # A piece is contiguous in the parameter, also in a strided view of it
                first, last = (
                    sum(int(i) * stride for i, stride in zip(np.unravel_index(at, local.shape), local.stride()))
                    for at in (begin - offset, end - 1 - offset)
                )
                assert last - first == end - 1 - begin
                piece = Piece(name, shape, at + begin - start, end - begin)
                add(wire[key], local.dtype, piece, Source(key, first))
        for name, shape, blocks in scattered:
            if (found := scattered_piece(name, shape, blocks, shards)) is None:
                continue
            dtypes = {(wire[block.key], shards[block.key][0].dtype) for block in blocks}
            if len(dtypes) > 1:
                raise NotImplementedError(f"The trainer has {name} in several dtypes")
            add(*dtypes.pop(), *found)
        return pieces

    def _addresses(self) -> dict[str, int]:
        """Where the live shards are. Looked up each time: a module may replace a buffer."""
        tensors = trainer_tensors(self.model).items()
        return {key: master_tensor(value).data_ptr() for key, value in tensors if key in self._sent}

    @torch.no_grad()
    def snapshot(self) -> None:
        """Copy the last version to the GPU for the next ``count``, which then need not read it from host memory, if
        there is room. Call right before the optimizer step: activations are gone, and the live weights are still that
        version."""
        num_bytes = sum(part.previous.numel() for part in self.parts)
        room = SNAPSHOT_MEMORY_SHARE * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        if self._peak_memory is None or self._peak_memory + num_bytes > room:
            return
        addresses = self._addresses()
        for part in self.parts:
            part.snapshot(addresses)

    @torch.no_grad()
    def count(self) -> None:
        """Find the changes since the last version (``_Part.num_changes``), and take the live weights as that. ``write``
        must follow."""
        if not self._is_first:
            snapshots = sum(part.old.numel() for part in self.parts if part.old is not None)
            self.has_snapshot = snapshots > 0
            self._peak_memory = max(self._peak_memory or 0, torch.cuda.max_memory_allocated() - snapshots)
        self._is_first = False
        addresses = self._addresses()
        for part in self.parts:
            part.count(addresses)

    @torch.no_grad()
    def write(self, version: int, base_version: int) -> None:
        """Write the changes into the logs, or none of them if the version is its own base version."""
        addresses = self._addresses()
        for part in self.parts:
            part.write(addresses, version, base_version)
        torch.cuda.current_stream().synchronize()
        for part in self.parts:
            part.seal()


class _Part:
    """The pieces of one dtype: their bits in the last version, the tables of the kernels, and the buffer with the
    changes of the last versions. Engines read the changes, or all bits."""

    def __init__(
        self,
        wire: str,
        source: torch.dtype,
        rows: list[tuple[Piece, Source]] | list[tuple[Piece, Scattered]],
        buffer_fraction: float,
        device: torch.device,
    ):
        pieces, sources = zip(*rows)
        self.layout = Layout(wire, pieces)
        self.itemsize = ITEMSIZES[wire]
        # A program that makes scales reads 32 weights for each
        block = BLOCK // MXFP8_BLOCK if wire == "U8" else BLOCK
        self.constants = {
            "SOURCE": _TL_TYPES[WIRE_NAMES[source]],
            "WIRE": _TL_TYPES[wire],
            "BITS": _TL_BITS[self.itemsize],
            "ELEMENTS": block,
            "MX": {"F8_E4M3": 1, "U8": 2}.get(wire, 0),
        }
        numel = self.layout.numel
        # An optimizer step changes nearly every fp32 value, of which there are few
        capacity = 8 * numel if self.itemsize >= 4 else max(math.ceil(numel * buffer_fraction), min(numel, 4096))
        self.buffer = PartBuffer(self.layout, self.itemsize, capacity)
        self.memory = empty_pinned((self.buffer.num_bytes,), torch.uint8)
        self.buffer.attach(self.memory.numpy())
        self.previous = empty_pinned((self.layout.numel * self.itemsize,), torch.uint8)
        self.old: torch.Tensor | None = None
        """The last version on the GPU, only between ``snapshot`` and ``count``."""
        self.num_changes = 0
        self.changes: list[tuple[torch.Tensor, torch.Tensor]] = []
        """The offsets and values of the counted changes, only between ``count`` and ``write``."""
        self.states = np.zeros(len(pieces), np.uint64)
        """The pieces' checksums."""

        header = self.buffer.header
        counts = np.array([piece.count for piece in pieces], np.int64)
        num_blocks = -(-counts // block)
        first_blocks = np.cumsum(num_blocks) - num_blocks
        block_pieces = np.repeat(np.arange(len(pieces)), num_blocks)
        block_starts = (np.arange(len(block_pieces)) - first_blocks[block_pieces]) * block
        block_pages = self.layout.first_pages[block_pieces] + block_starts // PAGE

        def table(values, dtype=torch.int64) -> torch.Tensor:
            return torch.as_tensor(np.asarray(values), dtype=dtype).to(device)

        self.places = np.cumsum(counts) - counts
        self.places_in_bytes = table(self.places * self.itemsize)
        self.held = device_address(self.previous) + self.places_in_bytes
        self.lengths = table(counts)
        self.block_pieces, self.block_starts = table(block_pieces, torch.int32), table(block_starts)
        self.first_bytes = np.append(self.places[block_pieces] + block_starts, numel) * self.itemsize
        """Where each block begins in the copy of all weights, and its end."""
        self.starts, self.block_pages = table([piece.start for piece in pieces]), table(block_pages, torch.int32)
        self.last_blocks = table(np.searchsorted(block_pages, np.arange(header.num_pages), side="right") - 1)
        self.block_bytes = block * self.itemsize
        self.num_chunk_blocks = CHUNK_BYTES // self.block_bytes
        self.scattered = (None, None)
        """For each of the ``Scattered`` pieces the length of its rows, and where in the second table its
        rows and columns begin."""
        if isinstance(sources[0], Scattered):
            tables, places, keys, at = [], [], [], 0
            for names, rows, cols in sources:
                tables.append((len(cols), at, at + len(rows)))
                places += [rows + (len(keys) << KEY_SHIFT), cols]
                keys += names
                at += len(rows) + len(cols)
            self.scattered = table(tables).flatten(), table(np.concatenate(places))
            sources = [Source(key, 0) for key in keys]
        self.sources = sources
        """Where each piece begins, or the tensors that the places of ``Scattered`` pieces count."""
        self.source_offsets = np.array([first for _, first in sources], np.int64) * source.itemsize

    def _live(self, addresses: dict[str, int]) -> torch.Tensor:
        live = np.array([addresses[key] for key, _ in self.sources], np.int64) + self.source_offsets
        return torch.from_numpy(live).to(self.held.device)

    def _last_version(self) -> Iterator[tuple[slice, torch.Tensor]]:
        """The last version on the GPU in chunks of blocks, with a table of where its pieces would begin."""
        num_blocks = len(self.block_pages)
        if self.old is not None:
            yield slice(0, num_blocks), self.old.data_ptr() + self.places_in_bytes
            return
        first, stream = self.first_bytes, torch.cuda.Stream()
        size = min(self.num_chunk_blocks * self.block_bytes, self.previous.numel())
        buffers = [torch.empty(size, dtype=torch.uint8, device=self.held.device) for _ in range(2)]

        def load(begin: int) -> None:
            source = self.previous[int(first[begin]) : int(first[min(begin + self.num_chunk_blocks, num_blocks)])]
            # The kernels are done with what the buffer had before
            with torch.cuda.stream(stream):
                buffers[begin // self.num_chunk_blocks % 2][: source.numel()].copy_(source, non_blocking=True)

        load(0)
        for begin in range(0, num_blocks, self.num_chunk_blocks):
            end = min(begin + self.num_chunk_blocks, num_blocks)
            stream.synchronize()
            if end < num_blocks:
                load(end)
            start = buffers[begin // self.num_chunk_blocks % 2].data_ptr() - int(first[begin])
            yield slice(begin, end), start + self.places_in_bytes

    def _copy_live(self, addresses: dict[str, int], target: torch.Tensor) -> np.ndarray:
        """Copy the live pieces to where the table ``target`` says. Returns their checksums."""
        states = torch.zeros(self.buffer.header.num_pieces, dtype=torch.int64, device=self.held.device)
        grid = (len(self.block_pages),)
        tables = self._live(addresses), target, self.lengths, self.block_pieces, self.block_starts
        _snapshot_kernel[grid](*tables, *self.scattered, self.starts, states, **self.constants)
        return states.cpu().numpy().view(np.uint64)

    def snapshot(self, addresses: dict[str, int]) -> None:
        self.old = torch.empty(self.previous.numel(), dtype=torch.uint8, device=self.held.device)
        states = self._copy_live(addresses, self.old.data_ptr() + self.places_in_bytes)
        # Forward passes change some buffers, such as a router's bias, so these differ from the last version already
        for number in np.flatnonzero(states != self.states):
            at = int(self.places[number]) * self.itemsize
            piece = slice(at, at + self.layout.pieces[number].count * self.itemsize)
            self.old[piece].copy_(self.previous[piece])

    @property
    def fill(self) -> float:
        """How much of the log the counted changes need. They do not fit if it is more than 1. 0 for a log that has room
        for every element."""
        capacity = self.buffer.capacity
        return self.num_changes / capacity if capacity < self.layout.numel else 0.0

    def count(self, addresses: dict[str, int]) -> None:
        device, live = self.held.device, self._live(addresses)
        counts = torch.empty(len(self.block_pages), dtype=torch.int32, device=device)
        states = torch.zeros(self.buffer.header.num_pieces, dtype=torch.int64, device=device)
        checksums = torch.zeros(self.buffer.header.num_pages, dtype=torch.int64, device=device)
        self.num_changes, self.changes = 0, []
        for blocks, last in self._last_version():
            tables = self.lengths, self.block_pieces[blocks], self.block_starts[blocks], *self.scattered
            grid = (blocks.stop - blocks.start,)
            _count_kernel[grid](live, last, *tables, self.starts, counts[blocks], states, **self.constants)
            ends = counts[blocks].cumsum(0)
            num_changes = int(ends[-1])
            self.num_changes += num_changes
            if num_changes and self.num_changes <= self.buffer.capacity:
                offsets = torch.empty(num_changes, dtype=torch.int16, device=device)
                values = torch.empty(num_changes, dtype=_BITS[self.itemsize], device=device)
                self.changes.append((offsets, values))
                pages, outputs = self.block_pages[blocks], (offsets, values)
                _write_kernel[grid](live, last, self.held, *tables, pages, ends, checksums, *outputs, **self.constants)
                # The next chunk takes the place of this one
                torch.cuda.current_stream().synchronize()
        self.old = None
        self.states = states.cpu().numpy().view(np.uint64)
        self.page_checksums = checksums.cpu().numpy().view(np.uint64)
        self.page_ends = counts.cumsum(0)[self.last_blocks].cpu().numpy()

    def write(self, addresses: dict[str, int], version: int, base_version: int) -> None:
        """Start to fill the log. ``seal`` must follow once the GPU is done."""
        if base_version == version:
            self.num_changes = 0
        self.update, self.index = update, index = self.buffer.begin(version, base_version, self.num_changes)
        index.states[:] = self.states
        if base_version == version:
            self._copy_live(addresses, self.held)
            index.first[:] = index.counts[:] = index.checksums[:] = 0
        else:
            index.first[:] = np.concatenate([[0], self.page_ends[:-1]])
            index.counts[:] = self.page_ends - index.first
            index.checksums[:] = self.page_checksums
            for at, changes in zip(self.buffer.header.changes_at(update), zip(*self.changes)):
                for part in changes:
                    data = part.view(torch.uint8)
                    self.memory[at : at + data.numel()].copy_(data, non_blocking=True)
                    at += data.numel()
        self.changes = []

    def seal(self) -> None:
        self.buffer.seal(self.update, self.index)
