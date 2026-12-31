"""Where a vLLM worker keeps the checkpoint's tensors, for sparse weight updates (``docs/sparse-weight-updates.md``)."""

import math
from collections import defaultdict
from copy import copy
from typing import Iterator, NamedTuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import Module
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map_only
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from prime_rl.inference.sparse_weights.held import HeldWeights, Write
from prime_rl.inference.sparse_weights.reader import SparseReader
from prime_rl.inference.sparse_weights.updater import SparseUpdater, WorkerGroup
from prime_rl.inference.vllm.untrained_weights import untrained_groups

logger = init_logger("vllm.prime_rl.sparse_weights")

MAX_COMPUTED_BYTES = 256 << 20
"""How much a worker holds of the checkpoint's tensors for a loader that does more than copy them. Large weights should
not take that detour."""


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
        rows, cols = (write.cols, write.rows) if write.is_transposed else (write.rows, write.cols)
        is_inside = row + rows <= self.rows and col + cols <= self.cols
        if not is_inside or write.col_stride != 1 or (rows > 1 and write.row_stride != self.cols):
            raise NotImplementedError("The engine's loader does more than copy blocks of single experts")
        return write._replace(
            offset=matrix * self.rows * self.cols,
            row_stride=self.block,
            first_col=col,
            block=self.block,
            block_stride=self.rows * self.block,
            row_places=self.places[row:],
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
    # A loader may also write buffers
    filled = {storages[name] for name in written if name in storages}
    written = {name for name, storage in storages.items() if storage in filled}
    latent = [name for name, module in model.named_modules() if hasattr(module, "kv_b_proj")]
    derived = tuple(f"{name}.{matrix}" for name in latent for matrix in ("W_UK_T", "W_UV"))
    kept = {name for name, param in params.items() if not param.is_meta and not name.startswith(derived)} - written
    return kept.difference(*(group for group in untrained_groups(model) if group.isdisjoint(written)))


def arranged_experts(model: Module, device) -> Iterator[tuple[torch.Tensor, Arrangement]]:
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


class RecordedLoader(TorchDispatchMode):
    """Runs a model's own loader on placeholders without memory, with every copy recorded instead of done, so this covers
    its name mapping, packing (qkv, gate and up, experts) and slicing.

    ``writes`` then has where the loader copies blocks of rows and columns of the checkpoint's tensors. ``computed`` has
    the tensors for which it does more, such as scaling them, with the reason."""

    def __init__(self, model: Module, params: dict[int, str]):
        """``params``: the names of the contiguous parameters by the id of their storage."""
        super().__init__()
        self.params = params
        # A buffer may be a view of a parameter, which then owns the memory
        self.owners = {
            tensor.untyped_storage()._cdata: name
            for name, tensor in (*model.named_buffers(), *model.named_parameters())
        }
        self.writes: dict[str, list[Write]] = defaultdict(list)
        self.computed: dict[str, str] = {}
        self.filled: set[str] = set()
        """The parameters into which the loader wrote anything."""
        self.rewritten: set[str] = set()
        """Those into which it writes again for the ``computed`` tensors."""
        self._shapes: dict[str, tuple[int, ...]] = {}
        # Weak references, so that nothing that the loader computes gets the address of a tensor that is gone
        self._placeholders: dict[StorageWeakRef, str] = {}
        self._derived: dict[StorageWeakRef, set[str]] = {}
        """The checkpoint tensors from which the loader computed other tensors."""
        self._copied: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        self._reasons: dict[int, str] = {}
        """Why a parameter cannot be written by copying alone."""

    def run(self, model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> None:
        def placeholders() -> Iterator[tuple[str, torch.Tensor]]:
            for name, (shape, dtype) in tensors.items():
                tensor = torch.empty(shape, dtype=dtype, device="meta")
                self._shapes[name] = shape
                self._placeholders[StorageWeakRef(tensor.untyped_storage())] = name
                yield name, tensor

        with self:
            model.load_weights(placeholders())
        for storage, reason in self._reasons.items():
            self.computed.update(dict.fromkeys((name for _, _, name in self._copied[storage]), reason))
        for name in self.computed:
            self.writes.pop(name, None)
        for storage, copied in self._copied.items():
            if any(name in self.computed for _, _, name in copied):
                self.rewritten.add(self.owners[storage])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.copy_.default:
            self._copy(*args[:2])
            return args[0]
        if func in (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
            if self._placeholder(args[0]) is not None and kwargs.get("dtype") in (None, args[0].dtype):
                # Also a move to the GPU
                return args[0]
        for index, argument in enumerate(func._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = args[index] if index < len(args) else kwargs.get(argument.name)
                for tensor in value if isinstance(value, (list, tuple)) else [value]:
                    self._change(func._schema.name, tensor)
        inputs = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        if any(x.is_meta for x in inputs):
            # A loader may compute with the checkpoint's tensors and others together
            args, kwargs = tree_map_only(torch.Tensor, lambda x: x.to("meta"), (args, kwargs))
            if "device" in kwargs:
                kwargs["device"] = "meta"
        result = func(*args, **kwargs)
        outputs = [x for x in tree_leaves(result) if isinstance(x, torch.Tensor)]
        known = {tensor.untyped_storage()._cdata for tensor in inputs}
        # Most operations only make views
        if new := [tensor for tensor in outputs if tensor.untyped_storage()._cdata not in known]:
            names = set().union(*map(self._sources, inputs))
            self._derived.update((StorageWeakRef(tensor.untyped_storage()), names) for tensor in new)
        return result

    def _placeholder(self, tensor: torch.Tensor) -> str | None:
        return self._placeholders.get(StorageWeakRef(tensor.untyped_storage()))

    def _sources(self, tensor: torch.Tensor) -> set[str]:
        """The checkpoint tensors on which this tensor depends."""
        if (name := self._placeholder(tensor)) is not None:
            return {name}
        copied = {name for _, _, name in self._copied.get(tensor.untyped_storage()._cdata, ())}
        return copied | self._derived.get(StorageWeakRef(tensor.untyped_storage()), set())

    @staticmethod
    def _is_whole(tensor: torch.Tensor) -> bool:
        return tensor.is_contiguous() and tensor.numel() * tensor.itemsize == tensor.untyped_storage().nbytes()

    def _is_uncopied(self, tensor: torch.Tensor) -> bool:
        start, end = extent(tensor)
        copied = self._copied[tensor.untyped_storage()._cdata]
        return all(end <= first or last <= start for first, last, _ in copied)

    def _copy(self, target: torch.Tensor, source: torch.Tensor) -> None:
        storage, names = target.untyped_storage()._cdata, self._sources(source)
        if not target.numel() or (target.is_meta and storage in self.owners):
            # vLLM leaves parameters that it does not use without storage, such as vision weights of a text-only engine
            return
        if storage not in self.owners:
            reference, name = StorageWeakRef(target.untyped_storage()), self._placeholder(source)
            is_same = (target.shape, target.dtype) == (source.shape, source.dtype)
            if name is not None and is_same and self._is_whole(source) and self._is_whole(target):
                # Such a copy, for example in host memory, is as good as the placeholder
                self._placeholders[reference] = name
            else:
                self._derived[reference] = names | self._sources(target)
                self._placeholders.pop(reference, None)
            return
        self.filled.add(self.owners[storage])
        if not names and self._is_uncopied(target):
            # Padding
            return
        name, param = self._placeholder(source), self.params.get(storage)
        found = [] if name is None or param is None else self._blocks(name, param, target, source)
        if found:
            self.writes[name] += found
        else:
            what = " and ".join(sorted(names)) or "the checkpoint"
            self._reasons[storage] = f"does more than copy blocks of {what} into {self.owners[storage]}"
        self._copied[storage] += [(*extent(target), name) for name in names]

    def _blocks(self, name: str, param: str, target: torch.Tensor, source: torch.Tensor) -> list[Write]:
        """A copy as blocks of rows and columns of the checkpoint tensor, none if it is not that."""
        if source.shape != target.shape:
            return []
        order = sorted(range(source.dim()), key=source.stride, reverse=True)
        source, target = source.permute(order), target.permute(order)
        width = self._shapes[name][-1] if self._shapes[name] else 1
        is_part_of_row = source.is_contiguous() and source.numel() <= width
        block = (1, -1) if is_part_of_row else (-1, source.shape[-1])
        try:
            source, target = source.view(block), target.view(block)
        except RuntimeError:
            if source.dim() < 3:
                return []
            parts = [self._blocks(name, param, *pair) for pair in zip(target, source)]
            return [write for part in parts for write in part] if all(parts) else []
        row, col = divmod(source.storage_offset(), width)
        rows, cols = source.shape
        step, rest = divmod(source.stride(0), width) if rows > 1 else (1, 0)
        if source.stride(1) != 1 or rest or not step or col + cols > width:
            return []
        strides, is_transposed = target.stride(), rows > 1 and cols > 1 and target.stride(0) < target.stride(1)
        strides = strides[::-1] if is_transposed else strides
        offset = target.storage_offset()
        return [Write(row, rows, col, cols, param, offset, *strides, row_step=step, is_transposed=is_transposed)]

    def _change(self, operation: str, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()._cdata
        name = self._placeholder(tensor)
        if name is not None:
            self.computed[name] = f"changes {name} in place"
        elif storage in self.owners and tensor.numel():
            self.filled.add(self.owners[storage])
            if operation in ("aten::fill_", "aten::zero_") and self._is_uncopied(tensor):
                return
            reason = f"changes {self.owners[storage]} in place, not only by copying"
            if not self._copied[storage]:
                raise NotImplementedError(f"The engine's loader {reason}")
            self._reasons[storage] = reason


def held_weights(model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> HeldWeights:
    """What a model of vLLM's holds of the trainer's tensors. Runs its loader, so nothing else may use the model.

    Where the loader does more than copy, this holds a copy of the checkpoint's tensors and runs the loader on them
    after every update. The checksums are of these copies.

    Of what vLLM does to parameters after loading, this knows how experts are rearranged for their kernel. Other changes
    show in the checksums, which then never match."""
    device = next(param.device for param in model.parameters() if not param.is_meta)
    params: dict[int, str] = {}
    for name, param in model.named_parameters():
        if param.storage_offset() == 0 and param.is_contiguous():
            params.setdefault(param.untyped_storage()._cdata, name)
    loader = RecordedLoader(model, params)
    loader.run(model, tensors)
    writes = dict(loader.writes)
    if kept := never_written(model, loader.filled):
        raise NotImplementedError(f"The trainer does not send {len(kept)} of the engine's weights: {min(kept)}")
    sizes = {name: math.prod(tensors[name][0]) * tensors[name][1].itemsize for name in loader.computed}
    arrangements = {
        params.get(param.untyped_storage()._cdata): arrangement
        for param, arrangement in arranged_experts(model, device)
    }
    # The loader does not know that experts are rearranged since
    if sum(sizes.values()) > MAX_COMPUTED_BYTES or loader.rewritten & arrangements.keys():
        name = max(sizes, key=sizes.get)
        raise NotImplementedError(f"The engine's loader {loader.computed[name]}")
    for blocks in writes.values():
        blocks[:] = [arrangements[x.param].move(x) if x.param in arrangements else x for x in blocks]
    copies = {}
    for name in sizes:
        shape, dtype = tensors[name]
        copies[f"checkpoint.{name}"] = torch.zeros(shape, dtype=dtype, device=device)
        width = shape[-1] if shape else 1
        writes[name] = [Write(0, math.prod(shape) // width, 0, width, f"checkpoint.{name}", 0, width, 1)]
    if copies:
        logger.info("Holding copies of %d weights that the loader computes with, such as %s", len(sizes), min(sizes))

    # Some of our own models check in ``load_weights`` that they get everything
    load = getattr(model, "load_some_weights", model.load_weights)

    def finish() -> None:
        if copies:
            # A loader may change what it gets
            load((name, copies[f"checkpoint.{name}"].clone()) for name in tensors if name in sizes)
        # What vLLM computes from the weights once, such as the matrices of latent attention
        finalize_model_weights(model)

    return HeldWeights(tensors, writes, lambda: {**dict(model.named_parameters()), **copies}, finish)


def shard_workers(device: torch.device) -> WorkerGroup:
    return WorkerGroup(get_tp_group().device_group, device)


def sparse_updater(model: Module, reader: SparseReader, device: torch.device) -> SparseUpdater:
    with shard_workers(device).together():
        weights = held_weights(model, reader.tensors)
    # vLLM pauses and resumes the ranks of a data parallel engine only as a whole
    engine = WorkerGroup(get_world_group().cpu_group, torch.device("cpu"))
    return SparseUpdater(reader, weights, shard_workers(device), engine, logger)
