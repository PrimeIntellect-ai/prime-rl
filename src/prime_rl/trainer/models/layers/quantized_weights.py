"""FSDP all-gather of quantized weights, cast once per optimizer step.

A weight's local master shard is wrapped in its format's `QuantizedWeightShard`, which FSDP all-gathers as the
shard's quantized cast (`QuantizedWeightShard.cast`) instead of as a bf16 copy. The gathered operands become the
format's `QuantizedWeight` (`QuantizedWeightShard.gathered`), which goes straight into the format's GEMMs. Each shard
is cast on its first all-gather after `clear_weight_casts`, which the trainers call before every optimizer step, so
every micro step, activation-checkpoint recompute and backward of a step reuses one cast instead of casting the weight
in each GEMM. The cast starts from the master's rounding to the FSDP param dtype, the input the GEMMs cast from the
bf16 all-gathered weight. Weight transfers read the masters (`unwrap_quantized_shards`).

A format implements a `QuantizedWeightShard` (``cast``, ``gathered``) and a `QuantizedWeight` (its inner tensors and
the GEMM operands of each orientation); `fp8_weights` is the 128 x 128-block FP8 format.
"""

import torch
import torch.utils._pytree as pytree
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

# The shard casts made since the last `clear_weight_casts`, keyed by the master shard's address: FSDP and the
# optimizer wrap the same storage in new tensor objects.
_CASTS: dict[tuple, tuple[Tensor, ...]] = {}


def clear_weight_casts() -> None:
    """Drop the cached shard casts. Call whenever the master weights change (before every optimizer step)."""
    _CASTS.clear()


class QuantizedWeight(torch.Tensor):
    """An all-gathered weight as its quantized operands, standing in for the bf16 weight ``[..., out, in]``.
    ``transposed`` marks the ``[..., in, out]`` view of the last two dims. Subclasses name their inner tensors in
    ``INNER`` and take them as the leading arguments of their constructor, followed by ``dtype`` and
    ``transposed``."""

    INNER: tuple[str, ...] = ()

    @staticmethod
    def __new__(cls, *args, **kwargs):
        raise NotImplementedError

    def _make(self, transposed: bool) -> "QuantizedWeight":
        return type(self)(*(getattr(self, name) for name in self.INNER), self.dtype, transposed)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        aten = torch.ops.aten
        weight = args[0]
        if func in (aten.detach.default, aten.alias.default):
            return weight._make(weight._transposed)
        # FSDP views the gathered weight in its own shape
        if func in (aten.view.default, aten.as_strided.default, aten._unsafe_view.default) and tuple(args[1]) == tuple(
            weight.shape
        ):
            return weight._make(weight._transposed)
        if func == aten.transpose.int and {d % weight.ndim for d in args[1:3]} == {weight.ndim - 2, weight.ndim - 1}:
            return weight._make(not weight._transposed)
        if func in (aten.zeros_like.default, aten.empty_like.default):
            return func(torch.empty(weight.shape, dtype=weight.dtype, device=weight.device), **(kwargs or {}))
        raise NotImplementedError(f"{func} is not supported on a quantized all-gathered weight ({cls.__name__})")

    def __tensor_flatten__(self):
        return list(self.INNER), (self.dtype, self._transposed)

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        dtype, transposed = metadata
        return cls(*(inner_tensors[name] for name in cls.INNER), dtype, transposed)

    def __repr__(self):
        return f"{type(self).__name__}(shape={tuple(self.shape)}, transposed={self._transposed})"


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

# Byte alignment of each operand in the packed buffer of a one-rank mesh
_PACK_ALIGNMENT = 16


class QuantizedWeightShard(torch.Tensor):
    """A weight's local master shard. Every op runs on the wrapped tensor; FSDP all-gathers it as its quantized cast
    (``fsdp_pre_all_gather``) into the format's `QuantizedWeight` (``fsdp_post_all_gather``).

    Subclasses implement ``cast`` and ``gathered``, and ``_like`` if they hold state beyond the wrapped tensor."""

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

    def _like(self, tensor: Tensor) -> "QuantizedWeightShard":
        return type(self)(tensor)

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        """The quantized operands of ``shard`` (the master shard in the param dtype), each split on dim 0 like the
        weight, so that FSDP's dim-0 all-gather of each gives the full weight's operand."""
        raise NotImplementedError

    def gathered(self, operands: tuple[Tensor, ...], dtype: torch.dtype) -> QuantizedWeight:
        """The gathered weight from the all-gathered ``operands``."""
        raise NotImplementedError

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return args[0]._like(args[0]._tensor)
        shard = next(a for a in pytree.tree_leaves((args, kwargs)) if isinstance(a, QuantizedWeightShard))
        args, kwargs = pytree.tree_map_only(QuantizedWeightShard, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        if func not in _OPS_KEEPING_SHARD:
            return out
        return pytree.tree_map_only(Tensor, shard._like, out)

    # No __tensor_flatten__: compiled optimizer steps then run the shard's updates eagerly instead of tracing it,
    # which dynamo fails to do for a flattened view of it with dynamic shapes

    def _all_gather_inputs(self, mesh_size: int, dtype: torch.dtype) -> tuple[tuple[Tensor, ...], list]:
        key = (type(self), self._tensor.data_ptr(), self._tensor.shape)
        if key not in _CASTS:
            operands = self.cast(self._tensor.to(dtype))
            layout = [(operand.shape, operand.dtype) for operand in operands]
            # FSDP copies the single input of a one-rank mesh instead of all-gathering: pack all into one byte buffer
            _CASTS[key] = ((_pack(operands),) if mesh_size == 1 else operands), layout
        return _CASTS[key]

    def _check_even_shard(self, mesh, outer_size) -> None:
        if self._tensor.shape != (outer_size[0] // mesh.size(), *outer_size[1:]):
            raise ValueError(
                f"Quantized all-gather needs FSDP to shard dim 0 evenly, got a shard {tuple(self._tensor.shape)}"
            )

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        self._check_even_shard(mesh, outer_size)
        inputs, layout = self._all_gather_inputs(mesh.size(), mp_policy.param_dtype or self.dtype)
        return inputs, layout if mesh.size() == 1 else None

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if out is not None:  # FSDP refilled the buffers the gathered weight views
            return
        operands = tuple(all_gather_outputs) if metadata is None else _unpack(all_gather_outputs[0], metadata)
        return self.gathered(operands, param_dtype), ()

    def __reduce_ex__(self, protocol):
        # Pickles hold the plain tensor
        return self._tensor.__reduce_ex__(protocol)

    def __repr__(self):
        return f"{type(self).__name__}({self._tensor})"


def _pack(operands: tuple[Tensor, ...]) -> Tensor:
    parts = []
    for operand in operands:
        part = operand.contiguous().view(torch.uint8).flatten()
        parts.append(torch.nn.functional.pad(part, (0, -part.numel() % _PACK_ALIGNMENT)))
    return torch.cat(parts)


def _unpack(packed: Tensor, layout: list[tuple[torch.Size, torch.dtype]]) -> tuple[Tensor, ...]:
    operands, offset = [], 0
    for shape, dtype in layout:
        size = shape.numel() * dtype.itemsize
        operands.append(packed[offset : offset + size].view(dtype).view(shape))
        offset += size + -size % _PACK_ALIGNMENT
    return tuple(operands)


def wrap_parameter(param: nn.Parameter, shard_cls: type[QuantizedWeightShard]) -> nn.Parameter:
    """``param`` with its (local) data wrapped in ``shard_cls``. Call before ``fully_shard``."""
    if isinstance(param, DTensor):
        local = shard_cls(param.to_local())
        wrapped = DTensor.from_local(
            local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
        )
    else:
        wrapped = shard_cls(param.data)
    return nn.Parameter(wrapped, requires_grad=param.requires_grad)


def unwrap_quantized_shards(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """``state_dict`` with each wrapped master shard as its plain tensor (same storage), for weight transfers, which
    read the masters and must not see the shard subclass."""
    out = {}
    for key, value in state_dict.items():
        local = value._local_tensor if isinstance(value, DTensor) else value
        if isinstance(local, QuantizedWeightShard):
            value = (
                DTensor.from_local(
                    local._tensor,
                    value.device_mesh,
                    value.placements,
                    run_check=False,
                    shape=value.shape,
                    stride=value.stride(),
                )
                if isinstance(value, DTensor)
                else local._tensor
            )
        out[key] = value
    return out
