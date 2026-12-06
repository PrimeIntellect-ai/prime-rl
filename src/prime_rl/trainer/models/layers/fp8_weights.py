"""FSDP all-gather of FP8 weights, cast once per optimizer step.

A weight's local shard (its master) is wrapped in `Fp8WeightShard`, which FSDP all-gathers as the 128 x 128-block FP8
cast the DeepGEMM GEMMs read instead of as a bf16 copy: half the all-gather bytes, and the gathered weight
(`Fp8Weight`) goes straight into the GEMMs. Each shard is cast on its first all-gather after `clear_fp8_weight_casts`,
which the trainer calls at every optimizer step, so every micro step, activation-checkpoint recompute and backward of
a step reuses one cast instead of casting the weight in each GEMM. The cast starts from the master's rounding to the
FSDP param dtype, so the blocks are bitwise those the GEMMs cast from the bf16 all-gathered weight.

Each rank casts its own blocks, so a shard must hold whole blocks: a dense weight's rows split into whole 128-row
blocks on every rank, an expert weight's experts split evenly.
"""

import torch
import torch.utils._pytree as pytree
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.kernels.fp8_utils import (
    GROUP_ALIGNMENT,
    grouped_per_block_cast_to_fp8_triton,
    ue8m0_for_device,
)

BLOCK = GROUP_ALIGNMENT


class Fp8Weight(torch.Tensor):
    """An all-gathered weight ``[..., out, in]`` as FP8 data and its 128 x 128-block scales ``[..., out / 128, in /
    128]``, standing in for the bf16 weight. ``transposed`` marks the ``[..., in, out]`` view of the last two dims."""

    @staticmethod
    def __new__(cls, data: Tensor, scale: Tensor, dtype: torch.dtype, transposed: bool = False):
        shape, stride = data.shape, data.stride()
        if transposed:
            shape = (*shape[:-2], shape[-1], shape[-2])
            stride = (*stride[:-2], stride[-1], stride[-2])
        return torch.Tensor._make_wrapper_subclass(cls, shape, strides=stride, dtype=dtype, device=data.device)

    def __init__(self, data: Tensor, scale: Tensor, dtype: torch.dtype, transposed: bool = False):
        self._data = data
        self._scale = scale
        self._transposed = transposed

    def _like(self, transposed: bool) -> "Fp8Weight":
        return Fp8Weight(self._data, self._scale, self.dtype, transposed)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        aten = torch.ops.aten
        weight = args[0]
        if func in (aten.detach.default, aten.alias.default):
            return weight._like(weight._transposed)
        # FSDP views the gathered weight in its own shape
        if func in (aten.view.default, aten.as_strided.default, aten._unsafe_view.default) and tuple(args[1]) == tuple(
            weight.shape
        ):
            return weight._like(weight._transposed)
        if func == aten.transpose.int and {d % weight.ndim for d in args[1:3]} == {weight.ndim - 2, weight.ndim - 1}:
            return weight._like(not weight._transposed)
        if func in (aten.zeros_like.default, aten.empty_like.default):
            return func(torch.empty(weight.shape, dtype=weight.dtype, device=weight.device), **(kwargs or {}))
        raise NotImplementedError(f"{func} is not supported on an FP8 all-gathered weight")

    def __tensor_flatten__(self):
        return ["_data", "_scale"], (self.dtype, self._transposed)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        dtype, transposed = metadata
        return Fp8Weight(inner_tensors["_data"], inner_tensors["_scale"], dtype, transposed)

    def __repr__(self):
        return f"Fp8Weight(shape={tuple(self.shape)}, transposed={self._transposed})"


def blocks(weight: Fp8Weight) -> tuple[Tensor, Tensor]:
    """The FP8 blocks of ``weight`` as the GEMM operand of its current orientation: the gathered ones, or their
    transpose (a block's scale is the same either way, so the transpose is the same quantization)."""
    if not weight._transposed:
        return weight._data, weight._scale
    data, scale = weight._data, weight._scale
    data_t = data.view(torch.uint8).transpose(-2, -1).contiguous().view(data.dtype)
    return data_t, scale.transpose(-2, -1).contiguous()


# The shard casts made since the last `clear_fp8_weight_casts`, keyed by the master shard's address: FSDP and the
# optimizer wrap the same storage in new tensor objects.
_CASTS: dict[tuple[int, torch.Size], tuple[Tensor, ...]] = {}


def clear_fp8_weight_casts() -> None:
    """Drop the cached shard casts. Call whenever the master weights change (every optimizer step)."""
    _CASTS.clear()


# FSDP shards, pads, and materializes the parameter with these; they keep the shard subclass.
_OPS_KEEPING_SHARD = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten.clone.default,
}


class Fp8WeightShard(torch.Tensor):
    """A weight's local master shard. Every op runs on the wrapped tensor; FSDP all-gathers it as its FP8 blocks
    (``fsdp_pre_all_gather``) into an `Fp8Weight` (``fsdp_post_all_gather``)."""

    @staticmethod
    def __new__(cls, tensor: Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor: Tensor):
        self._tensor = tensor

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return Fp8WeightShard(args[0]._tensor)
        args, kwargs = pytree.tree_map_only(Fp8WeightShard, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        if func not in _OPS_KEEPING_SHARD:
            return out
        return pytree.tree_map_only(Tensor, Fp8WeightShard, out)

    def __tensor_flatten__(self):
        return ["_tensor"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        return Fp8WeightShard(inner_tensors["_tensor"])

    def _all_gather_inputs(self, mesh_size: int, dtype: torch.dtype) -> tuple[Tensor, ...]:
        key = (self._tensor.data_ptr(), self._tensor.shape)
        if key not in _CASTS:
            shard = self._tensor.to(dtype)
            data, scale = grouped_per_block_cast_to_fp8_triton(
                shard if shard.ndim == 3 else shard.unsqueeze(0), ue8m0_for_device(shard.device), BLOCK
            )
            data, scale = data.view(shard.shape), scale.view(*shard.shape[:-2], *scale.shape[-2:])
            # FSDP copies the single input of a one-rank mesh instead of all-gathering: pack both into one byte buffer
            _CASTS[key] = (
                (torch.cat((data.view(torch.uint8).flatten(), scale.view(torch.uint8).flatten())),)
                if mesh_size == 1
                else (data, scale)
            )
        return _CASTS[key]

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        shard_rows = outer_size[0] // mesh.size()
        if self._tensor.shape != (shard_rows, *outer_size[1:]):
            raise ValueError(
                f"FP8 all-gather needs FSDP to shard dim 0 evenly, got a shard {tuple(self._tensor.shape)}"
            )
        dtype = mp_policy.param_dtype or self.dtype
        inputs = self._all_gather_inputs(mesh.size(), dtype)
        scale_shape = (
            *self._tensor.shape[:-2],
            -(-self._tensor.shape[-2] // BLOCK),
            -(-self._tensor.shape[-1] // BLOCK),
        )
        return inputs, (self._tensor.shape, torch.Size(scale_shape))

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if out is not None:  # FSDP refilled the buffers the gathered weight views
            return
        if len(all_gather_outputs) == 1:
            (packed,) = all_gather_outputs
            data_shape, scale_shape = metadata
            data = packed[: data_shape.numel()].view(torch.float8_e4m3fn).view(data_shape)
            scale = packed[data_shape.numel() :].view(torch.float32).view(scale_shape)
        else:
            data, scale = all_gather_outputs
        return Fp8Weight(data, scale, param_dtype), ()

    def __reduce_ex__(self, protocol):
        # Pickles hold the plain tensor
        return self._tensor.__reduce_ex__(protocol)

    def __repr__(self):
        return f"Fp8WeightShard({self._tensor})"


def _wrap(param: nn.Parameter) -> nn.Parameter:
    if isinstance(param, DTensor):
        local = Fp8WeightShard(param.to_local())
        wrapped = DTensor.from_local(
            local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
        )
    else:
        wrapped = Fp8WeightShard(param.data)
    return nn.Parameter(wrapped, requires_grad=param.requires_grad)


def all_gather_dense_weight_in_fp8(linear: nn.Linear, shard_size: int) -> bool:
    """Make FSDP all-gather ``linear``'s weight in FP8 if its rows split into whole 128-row blocks over the
    ``shard_size`` ranks that shard it. Call before ``fully_shard``. Returns whether it did."""
    if linear.weight.shape[0] % (BLOCK * shard_size):
        return False
    linear.weight = _wrap(linear.weight)
    return True


def all_gather_expert_weights_in_fp8(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights in FP8. Call before ``fully_shard``, which shards them on the
    expert dimension over ``shard_size`` ranks: each rank casts whole experts, so the experts must split evenly."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % shard_size:
            raise ValueError(
                f"model.moe.compute.fp8_all_gather needs the {local_experts} experts of each rank to split evenly over "
                f"the {shard_size} FSDP ranks that shard them"
            )
        experts.register_parameter(name, _wrap(param))
