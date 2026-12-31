"""Where a vLLM worker keeps the checkpoint's tensors, for sparse weight updates (``docs/sparse-weight-updates.md``)."""

import math
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
from functools import partial
from types import SimpleNamespace
from typing import Callable, Iterator, NamedTuple, Sequence

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import Module, Parameter
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map_only
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.fp8 import convert_to_fp8_moe_kernel_format
from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerBlockOnlineLinearMethod, Fp8PerBlockOnlineMoEMethod
from vllm.model_executor.layers.quantization.online.mxfp8 import Mxfp8OnlineLinearMethod, Mxfp8OnlineMoEMethod
from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO, _get_original_loader, _get_weight_loader
from vllm.model_executor.model_loader.reload.meta import restore_layer_on_meta
from vllm.model_executor.model_loader.reload.utils import get_layer_params_buffers, get_layer_tensors
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from prime_rl.inference.sparse_weights.held import HeldWeights, Write
from prime_rl.inference.sparse_weights.reader import SparseReader, checkpoint_tensors
from prime_rl.inference.sparse_weights.updater import SparseUpdater, WorkerGroup
from prime_rl.inference.vllm.untrained_weights import untrained_groups
from prime_rl.utils.sparse_weights import FP8_BLOCKS, MXFP8, SCALE_BLOCKS, quantized_names

logger = init_logger("vllm.prime_rl.sparse_weights")

MAX_COMPUTED_BYTES = 256 << 20
"""How much a worker holds of the checkpoint's tensors for a loader that does more than copy them. Large weights should
not take that detour."""


SCALE_NAMES = {MXFP8: "scale", FP8_BLOCKS: "scale_inv"}
"""What vLLM adds to the name of a parameter for that of its scales."""


MORE_THAN_MOVED = (
    "A kernel does more than reorder and pad the weights. DeepGEMM does for FP8, and on Hopper "
    "VLLM_USE_DEEP_GEMM_E8M0=0 turns that off"
)


class Arrangement(NamedTuple):
    """How a kernel wants the matrices of a parameter, or of its scales: with the rows in another order, and the
    columns cut into blocks."""

    rows: int
    cols: int
    """Of the matrix of weights."""
    size: int
    """Elements of a matrix as the kernel wants it, which may have padding."""
    row_offsets: torch.Tensor
    """Where each row starts."""
    block: int
    block_stride: int
    shared: tuple[int, int] = (1, 1)
    """The rows and columns of weights that share an element here."""

    def move(self, write: Write, shape: tuple[int, ...]) -> Write:
        """``shape``: that of the checkpoint tensor."""
        matrix, start = divmod(write.offset, self.rows * self.cols)
        row, col = divmod(start, self.cols)
        num_rows, num_cols = (write.cols, write.rows) if write.is_transposed else (write.rows, write.cols)
        is_inside = row + num_rows <= self.rows and col + num_cols <= self.cols
        if not is_inside or write.col_stride != 1 or (num_rows > 1 and write.row_stride != self.cols):
            raise NotImplementedError("The engine's loader does more than copy blocks of single matrices")
        height, width = self.shared
        if (write.is_transposed and self.shared != (1, 1)) or (write.row_step > 1 and height > 1):
            raise NotImplementedError("The engine has the weights that share a scale in another order")
        # Only at the end of the checkpoint tensor may a block have fewer weights
        ends = (write.row + write.rows, height, math.prod(shape[:-1])), (write.col + write.cols, width, shape[-1])
        if (
            any(x % height for x in (write.row, row))
            or any(x % width for x in (write.col, col))
            or any(end % size and end != last for end, size, last in ends)
        ):
            raise NotImplementedError("The engine cuts the weights inside of blocks that share a scale")
        return write._replace(
            row=write.row // height,
            rows=-(-write.rows // height),
            col=write.col // width,
            cols=-(-write.cols // width),
            offset=matrix * self.size,
            row_stride=0,
            first_col=col // width,
            block=self.block,
            block_stride=self.block_stride,
            row_offsets=self.row_offsets[row // height :],
        )


def bf16_experts(backend, moe_config, *weights: torch.Tensor) -> Sequence[torch.Tensor]:
    """The ``w13`` and ``w2`` matrices of experts as vLLM arranges them for a kernel in bf16."""
    moe_config = copy(moe_config)
    moe_config.intermediate_size_per_partition_unpadded = moe_config.intermediate_size_per_partition
    return convert_to_unquantized_kernel_format(backend, moe_config, *weights)


def fp8_experts(experts_cls, module: Module, *weights: torch.Tensor) -> Sequence[torch.Tensor]:
    """The ``w13`` and ``w2`` matrices of experts, and the scales of both, as vLLM arranges them for a kernel in
    MXFP8 or FP8 blocks."""
    # vLLM notes the padded sizes in the config
    layer = SimpleNamespace(
        moe_config=copy(module.moe_config), activation=module.activation, weight_block_size=module.weight_block_size
    )
    return convert_to_fp8_moe_kernel_format(experts_cls, layer, *weights, None, None)


def fp8_linear(kernel, kind: str, *weights: torch.Tensor) -> Sequence[torch.Tensor]:
    """The weight of a linear layer and its scales as vLLM arranges them for a kernel in MXFP8 or FP8 blocks."""
    layer = Module()
    # As in the engine, vLLM puts what it rearranged into new memory
    layer.quant_method = SimpleNamespace(uses_meta_device=True)
    layer.weight_block_size, names = list(SCALE_BLOCKS[kind]), ("weight", f"weight_{SCALE_NAMES[kind]}")
    for name, tensor in zip(names, weights):
        setattr(layer, name, Parameter(tensor[0], requires_grad=False))
    kernel.process_weights_after_loading(layer)
    return [getattr(layer, name).data[None] for name in names]


def find_arrangements(
    transform: Callable[..., Sequence[torch.Tensor]], shapes: list[tuple[int, int]], kind: str, device
) -> list[Arrangement]:
    """How ``transform`` arranges matrices of each shape for a kernel in bf16 (""), or in the format ``kind``. The
    matrices of their scales follow then. Found by letting it move the elements' numbers, of which each pass has as many
    bits as an element, except for scales in fp32, which take whole numbers."""
    dtypes, shared = [torch.float8_e4m3fn if kind else torch.bfloat16] * len(shapes), [(1, 1)] * len(shapes)
    if kind:
        dtypes += [{MXFP8: torch.uint8, FP8_BLOCKS: torch.float32}[kind]] * len(shapes)
        shared += [SCALE_BLOCKS[kind]] * len(shapes)
        shapes = [*shapes, *shapes]
    bits = 8 * dtypes[0].itemsize
    integer, mask = {8: torch.uint8, 16: torch.int16}[bits], (1 << bits) - 1
    grids = [(-(-rows // height), -(-cols // width)) for (rows, cols), (height, width) in zip(shapes, shared)]
    # They start at 1, as padding may be 0. It may also be 127, the scale 1.0, which makes numbers above all others.
    numbers = [
        torch.arange(rows * cols, dtype=torch.int32, device=device).view(1, rows, cols) + 1 for rows, cols in grids
    ]
    moved = [0] * len(shapes)
    for shift in range(0, 32, bits):
        matrices = [
            x.float() if dtype == torch.float32 else (x >> shift & mask).to(integer).view(dtype)
            for x, dtype in zip(numbers, dtypes)
        ]
        for i, (matrix, dtype) in enumerate(zip(transform(*matrices), dtypes)):
            # Column by column, if the kernel wants it transposed
            flat = matrix if matrix.is_contiguous() else matrix.mT
            if not flat.is_contiguous() or (dtype == torch.float32 and matrix.dtype != dtype):
                raise NotImplementedError(MORE_THAN_MOVED)
            if dtype == torch.float32:
                moved[i] = flat.flatten().int()
            else:
                moved[i] = moved[i] | (flat.view(integer).flatten().int() & mask) << shift
    found = []
    for shape, (rows, cols), block_of_weights, number in zip(shapes, grids, shared, moved):
        at = ((number > 0) & (number <= rows * cols)).nonzero().flatten()
        places = torch.full((rows * cols,), -1, device=device)
        places[number[at].long() - 1] = at
        places = places.view(rows, cols)
        row_offsets, in_row = places[:, 0].clone(), places[0] - places[0, 0]
        jumps = (in_row.diff() != 1).nonzero()
        block = int(jumps[0]) + 1 if len(jumps) else cols
        block_stride = int(in_row[block]) if block < cols else 0
        col = torch.arange(cols, device=device)
        expected = row_offsets[:, None] + col // block * block_stride + col % block
        if len(at) != rows * cols or not torch.equal(places, expected):
            raise NotImplementedError(MORE_THAN_MOVED)
        found.append(Arrangement(*shape, number.numel(), row_offsets, block, block_stride, block_of_weights))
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
    # GLM-5.3-Flash has its layers under two names
    modules = model.named_modules(remove_duplicate=False)
    latent = [name for name, module in modules if hasattr(module, "kv_b_proj")]
    derived = tuple(f"{name}.{matrix}" for name in latent for matrix in ("W_UK_T", "W_UV"))
    kept = {name for name, param in params.items() if not param.is_meta and not name.startswith(derived)} - written
    return kept.difference(*(group for group in untrained_groups(model) if group.isdisjoint(written)))


@contextmanager
def loadable(model: Module) -> Iterator[set[int]]:
    """Give the layers that vLLM quantized after loading the parameters back that its loader fills, without memory (on
    the meta device). Yields the storages of these."""
    changed = []
    try:
        for layer in model.modules():
            info, live = LAYERWISE_INFO.get(layer), layer._parameters
            if info is None or all(
                live.get(name) is not None and (live[name].dtype, live[name].shape) == (param.dtype, param.shape)
                for name, param in info.restore_metadata[0].items()
            ):
                continue
            changed.append((layer, *get_layer_params_buffers(layer), set(layer._non_persistent_buffers_set), {}))
            restore_layer_on_meta(layer, info)
            for name, param in get_layer_params_buffers(layer)[0].items():
                changed[-1][-1][name] = param, _get_weight_loader(param)
                param.weight_loader = _get_original_loader(param)
        yield {param.untyped_storage()._cdata for *_, loaders in changed for param, _ in loaders.values()}
    finally:
        for layer, params, buffers, non_persistent, loaders in changed:
            for param, loader in loaders.values():
                param.weight_loader = loader
            for name in get_layer_tensors(layer):
                delattr(layer, name)
            for name, param in params.items():
                layer.register_parameter(name, param)
            for name, buffer in buffers.items():
                layer.register_buffer(name, buffer, persistent=name not in non_persistent)


def online_format(module: Module) -> str:
    """To what vLLM quantized the weights of a layer after loading them, "" if it did not."""
    method = getattr(module, "quant_method", None)
    if isinstance(method, (Mxfp8OnlineLinearMethod, Mxfp8OnlineMoEMethod)):
        return MXFP8
    return FP8_BLOCKS if isinstance(method, (Fp8PerBlockOnlineLinearMethod, Fp8PerBlockOnlineMoEMethod)) else ""


def find_kernel_layouts(model: Module, shapes: dict[str, torch.Size], device) -> Iterator[tuple[str, Arrangement]]:
    """How the parameters are arranged that vLLM rearranges after loading. ``shapes``: of those that its loader
    fills. For a quantized one, that of its scales follows."""
    known = {}
    for path, module in model.named_modules():
        method, kind = getattr(module, "quant_method", None), online_format(module)
        names = ["w13_weight", "w2_weight"]
        if isinstance(method, (Mxfp8OnlineLinearMethod, Fp8PerBlockOnlineLinearMethod)):
            linear_kernel = method.kernel if kind == MXFP8 else method.fp8_linear
            names, kernel = ["weight"], type(linear_kernel)
            transform = partial(fp8_linear, linear_kernel, kind)
        elif kind:
            kernel = method.experts_cls, module.moe_config.is_act_and_mul
            transform = partial(fp8_experts, method.experts_cls, module)
        elif backend := getattr(method, "unquantized_backend", None):
            kernel = backend, module.moe_config.is_act_and_mul
            transform = partial(bf16_experts, backend, module.moe_config)
        else:
            continue
        matrices = [tuple(shapes[f"{path}.{name}"][-2:]) for name in names]
        key = kind, kernel, *matrices
        if key not in known:
            known[key] = find_arrangements(transform, matrices, kind, device)
        if kind:
            names += [f"{name}_{SCALE_NAMES[kind]}" for name in names]
        yield from zip((f"{path}.{name}" for name in names), known[key])


class RecordedLoader(TorchDispatchMode):
    """Runs a model's own loader on placeholders without memory, with every copy recorded instead of done, so this covers
    its name mapping, packing (qkv, gate and up, experts) and slicing.

    ``writes`` then has where the loader copies blocks of rows and columns of the checkpoint's tensors. ``computed`` has
    the tensors for which it does more, such as scaling them, with the reason."""

    def __init__(self, model: Module, params: dict[int, str], restored: set[int]):
        """``params``: the names of the contiguous parameters by the id of their storage. ``restored``: the storages of
        parameters that have no memory only while this runs (``loadable``)."""
        super().__init__()
        self.params, self.restored = params, restored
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
        is_unused = target.is_meta and storage in self.owners and storage not in self.restored
        if not target.numel() or is_unused:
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


def recorded_loader(
    model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]
) -> tuple[RecordedLoader, dict[str, torch.Size]]:
    """What the model's own loader does with the checkpoint's tensors, and the shapes of the parameters that it fills.
    vLLM may have quantized and rearranged these since."""
    with loadable(model) as restored:
        params: dict[int, tuple[str, torch.Size]] = {}
        for name, param in model.named_parameters():
            if param.storage_offset() == 0 and param.is_contiguous():
                params.setdefault(param.untyped_storage()._cdata, (name, param.shape))
        loader = RecordedLoader(model, {storage: name for storage, (name, _) in params.items()}, restored)
        loader.run(model, tensors)
        # vLLM ignores what the loader would write again into a layer that it has quantized
        if lost := loader.rewritten & {loader.owners.get(storage) for storage in restored}:
            raise NotImplementedError(
                f"The engine's loader does more than copy weights into {min(lost)}, in a layer that vLLM quantizes"
            )
    return loader, dict(params.values())


def param_device(model: Module) -> torch.device:
    return next(param.device for param in model.parameters() if not param.is_meta)


def quantized_params(model: Module) -> dict[str, str]:
    """The format of every parameter that vLLM quantized after loading. Not among them are others of the same layers,
    such as biases."""
    return {
        f"{path}.{name}": kind
        for path, module in model.named_modules()
        if (kind := online_format(module))
        for name in module._parameters
        if f"{name}_{SCALE_NAMES[kind]}" in module._parameters
    }


def weight_formats(model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> dict[str, str]:
    """The checkpoint's tensors that this worker holds, and in which format if not as they are (""). Runs the model's
    loader, so nothing else may use the model."""
    loader, _ = recorded_loader(model, tensors)
    quantized = quantized_params(model)
    formats = {
        name: max((quantized.get(x.param, "") for x in blocks), default="") for name, blocks in loader.writes.items()
    }
    return formats | dict.fromkeys(loader.computed, "")


def held_weights(model: Module, tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> HeldWeights:
    """What a model of vLLM's holds of the trainer's tensors. Runs its loader, so nothing else may use the model.

    Where the loader does more than copy, this holds a copy of the checkpoint's tensors and runs the loader on them
    after every update. The checksums are of these copies.

    Of what vLLM does to parameters after loading, this knows how weights are quantized to MXFP8 or FP8 blocks and
    rearranged for their kernel. Other changes show in the checksums, which then never match."""
    device, checkpoint = param_device(model), checkpoint_tensors(tensors)
    loader, shapes = recorded_loader(model, checkpoint)
    arrangements = dict(find_kernel_layouts(model, shapes, device))
    quantized = quantized_params(model)
    sizes = {name: math.prod(checkpoint[name][0]) * checkpoint[name][1].itemsize for name in loader.computed}
    # The loader does not know that experts are rearranged since
    if sum(sizes.values()) > MAX_COMPUTED_BYTES or loader.rewritten & arrangements.keys():
        name = max(sizes, key=sizes.get)
        raise NotImplementedError(f"The engine's loader {loader.computed[name]}")
    writes: dict[str, list[Write]] = {}
    for name, blocks in loader.writes.items():
        shape, kinds = checkpoint[name][0], {quantized.get(write.param, "") for write in blocks}
        if len(kinds) > 1:
            raise NotImplementedError(f"The engine keeps only a part of {name} in {max(kinds)}")
        moved = [arrangements[x.param].move(x, shape) if x.param in arrangements else x for x in blocks]
        if kind := max(kinds, default=""):
            values, scales = quantized_names(name, kind)
            writes[values], writes[scales] = moved, []
            for write in blocks:
                param = f"{write.param}_{SCALE_NAMES[kind]}"
                writes[scales].append(arrangements[param].move(write, shape)._replace(param=param))
        else:
            writes[name] = moved
    if other := sorted((writes.keys() | sizes.keys()) - tensors.keys()):
        raise NotImplementedError(
            f"The trainer does not send {len(other)} tensors in the format of this engine, such as {other[0]}. "
            "It asks the engines for their formats only once, when it starts"
        )
    written = loader.filled | {write.param for blocks in writes.values() for write in blocks}
    if kept := never_written(model, written):
        raise NotImplementedError(f"The trainer does not send {len(kept)} of the engine's weights: {min(kept)}")
    for name, kind in quantized.items():
        if kind == MXFP8:
            # vLLM keeps the sign of a value that rounds to zero, and the trainer sends every zero as +0.
            # In parts for less memory, and as views, because some kernels keep a weight transposed
            bits = model.get_parameter(name).data.view(torch.uint8)
            for part in bits.chunk(bits.numel() // (1 << 28) + 1):
                part.masked_fill_(part == 0x80, 0)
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
