"""Where a vLLM worker keeps the checkpoint's tensors, for sparse weight updates (``docs/sparse-weight-updates.md``)."""

from collections import defaultdict
from copy import copy
from functools import partial
from typing import Callable, Iterator, NamedTuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import Module
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from prime_rl.inference.sparse_weights.held import HeldWeights, Write
from prime_rl.inference.sparse_weights.reader import SparseReader
from prime_rl.inference.sparse_weights.updater import SparseUpdater, WorkerGroup
from prime_rl.inference.vllm.untrained_weights import untrained_groups

logger = init_logger("vllm.prime_rl.sparse_weights")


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
        if func is torch.ops.aten._to_copy.default and args[0].is_meta:
            if kwargs.get("dtype") in (None, args[0].dtype):
                # A loader moves a placeholder to the GPU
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


def recorded_writes(
    model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]], params: dict[int, str]
) -> dict[str, list[Write]]:
    """Where the model's own loader puts each of the checkpoint's tensors.

    It runs on placeholders without memory, with every copy recorded instead of done, so this covers its name mapping,
    packing (qkv, gate and up, experts) and slicing. Every copy must be of a block of rows and columns, and the loader
    may not change weights in another way than to fill padding. ``params``: names by the id of their storage."""
    # Weak references, so that nothing that the loader computes gets the address of a placeholder that is gone
    sources: dict[StorageWeakRef, str] = {}
    records: dict[str, list[Write]] = defaultdict(list)
    copied: dict[int, list[tuple[int, int]]] = defaultdict(list)
    owners = {
        tensor.untyped_storage()._cdata: name for name, tensor in (*model.named_parameters(), *model.named_buffers())
    }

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
        self.written = {self.param_names[write.param] for writes in records.values() for write in writes}
        """The parameters that hold a tensor of the trainer."""
        if kept := never_written(model, self.written):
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
        records[name].append(Write(row, rows, col, cols, param, target.storage_offset(), *target.stride()))

    def check_write(operation: str, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()._cdata
        name = owners.get(storage) or sources.get(StorageWeakRef(tensor.untyped_storage()))
        if name is None or not tensor.numel():
            return
        start, end = extent(tensor)
        is_padding = storage in owners and all(end <= first or last <= start for first, last in copied[storage])
        if not is_padding or operation not in ("aten::fill_", "aten::zero_"):
            raise NotImplementedError(f"The engine's loader changes {name} in place, not only by copying")

    def placeholders() -> Iterator[tuple[str, torch.Tensor]]:
        for name, (shape, dtype) in tensors.items():
            tensor = torch.empty(shape, dtype=dtype, device="meta")
            sources[StorageWeakRef(tensor.untyped_storage())] = name
            yield name, tensor

    with InPlaceWrites(record_copy, check_write):
        model.load_weights(placeholders())
    return dict(records)


def held_weights(model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> HeldWeights:
    """What a model of vLLM's holds of the trainer's tensors. Runs its loader, so nothing else may use the model.

    Of what vLLM does to parameters after loading, this knows how experts are rearranged for their kernel. Other changes
    show in the checksums, which then never match."""
    device = next(param.device for param in model.parameters() if not param.is_meta)
    params: dict[int, str] = {}
    for name, param in model.named_parameters():
        if param.storage_offset() == 0 and param.is_contiguous():
            params.setdefault(param.untyped_storage()._cdata, name)
    writes = recorded_writes(model, tensors, params)
    if kept := never_written(model, {write.param for blocks in writes.values() for write in blocks}):
        raise NotImplementedError(f"The trainer does not send {len(kept)} of the engine's weights: {min(kept)}")
    arrangements = {
        params.get(param.untyped_storage()._cdata): arrangement
        for param, arrangement in arranged_experts(model, device)
    }
    for blocks in writes.values():
        blocks[:] = [arrangements[x.param].move(x) if x.param in arrangements else x for x in blocks]
    # What vLLM computes from the weights once, such as the matrices of latent attention, has to follow every update
    finish = partial(finalize_model_weights, model)
    return HeldWeights(tensors, writes, lambda: dict(model.named_parameters()), finish)


def shard_workers(device: torch.device) -> WorkerGroup:
    return WorkerGroup(get_tp_group().device_group, device)


def sparse_updater(model: Module, reader: SparseReader, device: torch.device) -> SparseUpdater:
    with shard_workers(device).together():
        weights = held_weights(model, reader.tensors)
    # vLLM pauses and resumes the ranks of a data parallel engine only as a whole
    engine = WorkerGroup(get_world_group().cpu_group, torch.device("cpu"))
    return SparseUpdater(reader, weights, shard_workers(device), engine, logger)
