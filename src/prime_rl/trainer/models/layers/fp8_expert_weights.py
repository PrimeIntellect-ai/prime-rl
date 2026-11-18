"""FP8 all-gather of the routed experts' weights under FSDP2.

FSDP casts each expert weight's BF16-rounded master shard to 128 x 128-block FP8 once per all-gather and all-gathers
the FP8 blocks with their scales. The FP8 expert GEMMs use them directly, so the forward, the activation-checkpoint
recompute and every micro-step reuse one cast of the weight, and the all-gather moves half the bytes. The
input-gradient GEMM's blocks are the transpose of the same blocks.
"""

import torch
import torch.utils._pytree as pytree
from torch import nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.kernels.fp8_blocks import BLOCK, cast_weight, transpose_blocks

_TRANSPOSED_BLOCKS: dict[tuple[int, torch.Size], tuple[torch.Tensor, torch.Tensor]] = {}


def _transposed_blocks(weight_data: torch.Tensor, weight_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The input-gradient GEMM's blocks (the transpose of the all-gathered ones), made once per all-gather. Keyed by
    the gathered data's address, because under torch.compile the caller sees new tensor objects for the same buffer;
    every all-gather clears the cache, so an address is never reused for other data while its entry lives."""
    key = (weight_data.data_ptr(), weight_data.shape)
    if key not in _TRANSPOSED_BLOCKS:
        _TRANSPOSED_BLOCKS[key] = transpose_blocks(weight_data, weight_scale)
    return _TRANSPOSED_BLOCKS[key]


class Fp8ExpertWeight(torch.Tensor):
    """An all-gathered expert weight ``[experts, out, in]`` as FP8 128 x 128 blocks and their scales, standing in for
    the bf16 weight (its shape and dtype). ``transposed`` marks the ``[experts, in, out]`` view."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, transposed: bool = False):
        groups, rows, cols = data.shape
        shape, strides = ((groups, cols, rows), (rows * cols, 1, cols)) if transposed else (data.shape, data.stride())
        return torch.Tensor._make_wrapper_subclass(cls, shape, strides=strides, dtype=dtype, device=data.device)

    def __init__(self, data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, transposed: bool = False):
        self._data = data
        self._scale = scale
        self._transposed = transposed

    def _like(self, transposed: bool) -> "Fp8ExpertWeight":
        return Fp8ExpertWeight(self._data, self._scale, self.dtype, transposed)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        kwargs = kwargs or {}
        aten = torch.ops.aten
        if func in (aten.detach.default, aten.alias.default):
            return args[0]._like(args[0]._transposed)
        if func in (aten.view.default, aten.as_strided.default, aten._unsafe_view.default) and tuple(args[1]) == tuple(
            args[0].shape
        ):
            return args[0]._like(args[0]._transposed)
        if func == aten.transpose.int and {d % 3 for d in args[1:3]} == {1, 2}:
            return args[0]._like(not args[0]._transposed)
        if func in (aten.zeros_like.default, aten.empty_like.default):
            return func(torch.empty(args[0].shape, dtype=args[0].dtype, device=args[0].device), **kwargs)
        raise NotImplementedError(f"{func} is not supported on an FP8 all-gathered expert weight")

    def __tensor_flatten__(self):
        return ["_data", "_scale"], (self.dtype, self._transposed)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        dtype, transposed = metadata
        return Fp8ExpertWeight(inner_tensors["_data"], inner_tensors["_scale"], dtype, transposed)

    def __repr__(self):
        return f"Fp8ExpertWeight(shape={tuple(self.shape)}, transposed={self._transposed})"


_OPS_KEEPING_MASTER = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class Fp8ExpertMaster(torch.Tensor):
    """An expert weight's local master shard. Every op runs on the wrapped tensor, and the ops FSDP uses to pad and
    copy the shard keep the subclass. FSDP all-gathers it as FP8 blocks (``fsdp_pre_all_gather``) into an
    ``Fp8ExpertWeight`` (``fsdp_post_all_gather``). The blocks are cast from the BF16-rounded master shard on every
    all-gather and live only as long as the all-gather's input. With ``interleave_rows`` the blocks are those of the
    rows reordered from gate rows then up rows to gate row j at 2j and up row j at 2j + 1. Checkpoints and other
    pickles hold the plain tensor, so they load with the FP8 all-gather on or off."""

    @staticmethod
    def __new__(cls, tensor: torch.Tensor, interleave_rows: bool = False):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor: torch.Tensor, interleave_rows: bool = False):
        self._tensor = tensor
        self._interleave_rows = interleave_rows

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return Fp8ExpertMaster(args[0]._tensor, args[0]._interleave_rows)
        interleave_rows = next(
            (t._interleave_rows for t in pytree.tree_leaves((args, kwargs)) if isinstance(t, Fp8ExpertMaster)), False
        )
        args, kwargs = pytree.tree_map_only(Fp8ExpertMaster, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        if func not in _OPS_KEEPING_MASTER:
            return out
        return pytree.tree_map_only(torch.Tensor, lambda t: Fp8ExpertMaster(t, interleave_rows), out)

    def __tensor_flatten__(self):
        return ["_tensor"], self._interleave_rows

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        return Fp8ExpertMaster(inner_tensors["_tensor"], metadata)

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        """The shard's FP8 blocks and scales; on a 1-rank mesh, where FSDP copies a single input instead of
        all-gathering, both packed into one byte buffer."""
        tensor = self._tensor.contiguous()
        if mesh.size() > 1:
            blocks = cast_weight(tensor, self._interleave_rows, transpose=False)
            return (blocks.data, blocks.scale), None
        experts, rows, cols = tensor.shape
        data_shape, scale_shape = tensor.shape, torch.Size((experts, rows // BLOCK, cols // BLOCK))
        packed = torch.empty(data_shape.numel() + 4 * scale_shape.numel(), dtype=torch.uint8, device=tensor.device)
        data = packed[: data_shape.numel()].view(torch.float8_e4m3fn).view(data_shape)
        scale = packed[data_shape.numel() :].view(torch.float32).view(scale_shape)
        cast_weight(tensor, self._interleave_rows, transpose=False, out=(data, scale))
        return (packed,), (data_shape, scale_shape)

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        """The all-gathered blocks as an ``Fp8ExpertWeight``; with ``out``, FSDP refilled the buffers it views."""
        _TRANSPOSED_BLOCKS.clear()
        if out is not None:
            return
        if len(all_gather_outputs) == 1:
            (packed,) = all_gather_outputs
            data_shape, scale_shape = metadata
            data = packed[: data_shape.numel()].view(torch.float8_e4m3fn).view(data_shape)
            scale = packed[data_shape.numel() :].view(torch.float32).view(scale_shape)
        else:
            data, scale = all_gather_outputs
        return Fp8ExpertWeight(data, scale, param_dtype), ()

    def __reduce_ex__(self, protocol):
        return self._tensor.__reduce_ex__(protocol)

    def __repr__(self):
        return f"Fp8ExpertMaster({self._tensor})"


def all_gather_expert_weights_in_fp8(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights as FP8 blocks, with the gate_up weight's rows interleaved
    (`Fp8ExpertMaster`). Call before ``fully_shard``, which shards them on the expert dimension over ``shard_size``
    ranks: each rank casts whole experts, so the blocks and their scales line up after the all-gather only with equal
    shards."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % shard_size:
            raise ValueError(
                f"model.moe.compute.fp8_all_gather needs this rank's {local_experts} experts to split evenly over the "
                f"{shard_size} FSDP ranks that shard them"
            )
        interleave_rows = name == "gate_up_proj"
        if isinstance(param, DTensor):
            local = Fp8ExpertMaster(param.to_local(), interleave_rows)
            wrapped = DTensor.from_local(
                local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
            )
        else:
            wrapped = Fp8ExpertMaster(param.data, interleave_rows)
        experts.register_parameter(name, nn.Parameter(wrapped, requires_grad=param.requires_grad))
