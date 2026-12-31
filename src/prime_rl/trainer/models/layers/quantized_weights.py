"""FSDP2 all-gather of quantized weights.

A weight's local master shard is wrapped in its format's `QuantizedMaster`. On every all-gather FSDP casts the shard
(``cast``, from the master's rounding to the FSDP param dtype) and all-gathers the quantized operands instead of a
bf16 copy, into the format's `QuantizedWeight`, which the format's GEMMs read: the forward, the activation-checkpoint
recompute and the backward of one all-gather share one cast, and the all-gather moves the quantized bytes. With
`cache_casts_per_optimizer_step`, every all-gather of an optimizer step shares one cast. Operands a
GEMM derives from the gathered weight, such as the input-gradient GEMM's transposed blocks, are cached until the next
all-gather (`cached_operand`). The model's state dict holds the plain masters (`state_dict_holds_masters`), so
checkpoints and weight transfers never see the wrapper.

A format implements a `QuantizedMaster` (``cast``, ``gathered``) and a `QuantizedWeight` (``INNER``, the inner tensors).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.utils._pytree as pytree
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor
from torch.optim.optimizer import register_optimizer_step_pre_hook

# FSDP pads and copies the local shard when it shards the parameter; these keep the master subclass.
_OPS_KEEPING_MASTER = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}

# Byte alignment of each operand in the packed buffer of a one-rank mesh
_PACK_ALIGNMENT = 16

# Operands derived from all-gathered weights, kept until the next all-gather. Keyed by the gathered data's address:
# under torch.compile the GEMM ops see new tensor objects for the same buffer. Every all-gather clears the cache, so an
# address is never reused for other data while its entry lives.
_OPERANDS: dict[tuple, tuple[Tensor, ...]] = {}


def cached_operand(key: tuple, make: Callable[[], tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    """``make()``, computed once per all-gather for ``key``."""
    if key not in _OPERANDS:
        _OPERANDS[key] = make()
    return _OPERANDS[key]


# The casts of the current optimizer step, when `cache_casts_per_optimizer_step` turned the cache on (None: off).
# Keyed by the master shard's address: FSDP and the optimizer wrap the same storage in new tensor objects.
_STEP_CASTS: dict[tuple, object] | None = None


def _clear_step_casts(*args) -> None:
    if _STEP_CASTS is not None:
        _STEP_CASTS.clear()


def cache_casts_per_optimizer_step(model: nn.Module) -> None:
    """Cast each quantized master once per optimizer step: its first all-gather of the step casts it, and every later
    all-gather of the step (each micro step's forward, recompute and backward) reuses the cast, which holds one
    quantized copy of each local shard until the step. Every optimizer step and every load into ``model`` drops the
    casts, so the next all-gather casts the new masters."""
    global _STEP_CASTS
    if _STEP_CASTS is None:
        _STEP_CASTS = {}
        register_optimizer_step_pre_hook(_clear_step_casts)
    model.register_load_state_dict_post_hook(_clear_step_casts)


class QuantizedWeight(torch.Tensor):
    """An all-gathered weight ``[..., out, in]`` as its quantized operands, standing in for the bf16 weight (its shape
    and dtype). ``transposed`` marks the ``[..., in, out]`` view. ``INNER`` names the inner tensors, which the
    constructor takes first, followed by the dtype and ``transposed``. The outer shape is ``INNER[0]``'s unless a
    format overrides ``_outer``."""

    INNER: tuple[str, ...] = ()

    @classmethod
    def _outer(cls, inner: tuple[Tensor, ...]) -> tuple[torch.Size, tuple[int, ...]]:
        return inner[0].shape, inner[0].stride()

    @staticmethod
    def __new__(cls, *args):
        inner, (dtype, *rest) = args[: len(cls.INNER)], args[len(cls.INNER) :]
        shape, stride = cls._outer(inner)
        if rest and rest[0]:
            shape, stride = (*shape[:-2], shape[-1], shape[-2]), (*stride[:-2], stride[-1], stride[-2])
        return torch.Tensor._make_wrapper_subclass(cls, shape, strides=stride, dtype=dtype, device=inner[0].device)

    def __init__(self, *args):
        for name, tensor in zip(self.INNER, args):
            setattr(self, name, tensor)
        rest = args[len(self.INNER) + 1 :]
        self._transposed = bool(rest and rest[0])

    def _like(self, transposed: bool) -> "QuantizedWeight":
        return type(self)(*(getattr(self, name) for name in self.INNER), self.dtype, transposed)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        kwargs = kwargs or {}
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
            return func(torch.empty(weight.shape, dtype=weight.dtype, device=weight.device), **kwargs)
        raise NotImplementedError(
            f"{func} is not supported on an all-gathered {cls.__name__} of shape {tuple(weight.shape)}: the model "
            "reads the weight of a module directly instead of calling the module. Keep that module on the bf16 "
            "all-gather with model.quantization.all_gather_ignore_patterns."
        )

    def __tensor_flatten__(self):
        return list(self.INNER), (self.dtype, self._transposed)

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        dtype, transposed = metadata
        return cls(*(inner_tensors[name] for name in cls.INNER), dtype, transposed)

    def __repr__(self):
        return f"{type(self).__name__}(shape={tuple(self.shape)}, transposed={self._transposed})"


@dataclass
class _ForwardGather:
    param: FSDPParam
    outputs: list[Tensor]


def bind_forward_operands(model: nn.Module) -> None:
    """Look up the live FSDP phase by owner, even if loading or offload replaces a master shard."""
    bindings: dict[nn.Module, list[tuple[FSDPParam, FSDPParamGroup]]] = {}
    states = dict.fromkeys(m._get_fsdp_state() for m in model.modules() if isinstance(m, FSDPModule))
    for state in states:
        for group in state._fsdp_param_groups:
            for param in group.fsdp_params:
                weight = param._sharded_local_tensor
                if isinstance(weight, QuantizedMaster) and weight.forward_operands is not None:
                    bindings.setdefault(param._module_info.module, []).append((param, group))
    for module, params in bindings.items():
        module._quantized_fsdp_params = params


class QuantizedMaster(torch.Tensor):
    """A weight's local master shard. Every op runs on the wrapped tensor; FSDP all-gathers it as its quantized cast
    (``fsdp_pre_all_gather``) into the format's `QuantizedWeight` (``fsdp_post_all_gather``). The cast is made from the
    master shard on every all-gather and lives only as long as the all-gather's input (no cached copy). A format
    implements ``cast`` and ``gathered``, and ``_state`` if it takes constructor arguments after the tensor."""

    # Indices into cast() used by forward. None means all operands. Backward always gets the full tuple.
    forward_operands: tuple[int, ...] | None = None

    @staticmethod
    def __new__(cls, tensor: Tensor, *state):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor: Tensor, *state):
        self._tensor = tensor

    def _state(self) -> tuple:
        """The constructor arguments after the tensor."""
        return ()

    def _like(self, tensor: Tensor) -> "QuantizedMaster":
        return type(self)(tensor, *self._state())

    @classmethod
    def expert_master(
        cls, experts: nn.Module, name: str, num_shards: int
    ) -> Callable[[Tensor], "QuantizedMaster"] | None:
        """The master of ``experts``' weight ``name``, sharded on the expert dimension over ``num_shards`` FSDP ranks
        (`all_gather_expert_weights`), or None to keep the bf16 all-gather. Raises if the format cannot all-gather
        it."""
        return cls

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
        if func == torch.ops.aten.copy_.default:  # in place: the destination keeps its identity
            destination = args[0]
            func(*pytree.tree_map_only(QuantizedMaster, lambda t: t._tensor, args), **(kwargs or {}))
            return destination
        master = next(t for t in pytree.tree_leaves((args, kwargs)) if isinstance(t, QuantizedMaster))
        args, kwargs = pytree.tree_map_only(QuantizedMaster, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        if func not in _OPS_KEEPING_MASTER:
            return out
        return pytree.tree_map_only(Tensor, master._like, out)

    def __tensor_flatten__(self):
        return ["_tensor"], self._state()

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        return cls(inner_tensors["_tensor"], *metadata)

    def _stable_hash_for_caching(self) -> str:
        """The compile cache key of this weight: its type, state and the tensor it wraps."""
        inner = self._tensor
        wrapped = inner._stable_hash_for_caching() if hasattr(inner, "_stable_hash_for_caching") else None
        return repr(
            (
                type(self).__qualname__,
                self._state(),
                type(inner).__qualname__,
                tuple(inner.shape),
                tuple(inner.stride()),
                str(inner.dtype),
                inner.requires_grad,
                self.requires_grad,
                wrapped,
            )
        )

    def cast_once(self, tag: tuple, make: Callable[[], object]) -> object:
        """``make()``, the all-gather inputs (or a cast) of this shard named by ``tag``. With the casts cached per
        optimizer step (`cache_casts_per_optimizer_step`), it is made on the step's first all-gather and reused until
        the next optimizer step; otherwise on every call."""
        if _STEP_CASTS is None:
            return make()
        key = (type(self), self._state(), tag, self._tensor.data_ptr(), self._tensor.shape)
        if key not in _STEP_CASTS:
            _STEP_CASTS[key] = make()
        return _STEP_CASTS[key]

    def _all_gather_inputs(self, mesh_size: int, dtype: torch.dtype) -> tuple[tuple[Tensor, ...], list | None]:
        operands = self.cast(self._tensor.to(dtype))
        if mesh_size == 1:  # FSDP copies a single input instead of all-gathering: pack all into one byte buffer
            parts = [operand.contiguous().view(torch.uint8).flatten() for operand in operands]
            packed = torch.cat([nn.functional.pad(part, (0, -part.numel() % _PACK_ALIGNMENT)) for part in parts])
            return (packed,), [(operand.shape, operand.dtype) for operand in operands]
        return operands, None

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        # The same answer on every rank: FSDP gives the last rank of an uneven split a shorter shard
        if outer_size[0] % mesh.size() or self._tensor.shape != (outer_size[0] // mesh.size(), *outer_size[1:]):
            raise ValueError(
                f"{type(self).__name__} needs FSDP to shard dim 0 evenly, got {outer_size[0]} rows over {mesh.size()} "
                "ranks"
            )
        dtype = mp_policy.param_dtype or self.dtype
        operands, metadata = self.cast_once(
            ("all_gather", mesh.size(), dtype), lambda: self._all_gather_inputs(mesh.size(), dtype)
        )
        # Select after caching so a backward unshard can reuse the full cast.
        indices = self.forward_operands
        if indices is None or metadata is not None:
            return operands, metadata
        for param, group in getattr(module, "_quantized_fsdp_params", ()):
            if param._sharded_local_tensor is not self:
                continue
            outputs = param.all_gather_outputs
            # The first gather creates the persistent views for every operand. A forward that
            # keeps the weight unsharded must also supply everything backward will read.
            if (
                len(outputs) == len(operands)
                and group._training_state == TrainingState.FORWARD
                and group._reshard_after_forward
                and not group._use_post_forward_mesh
                and group.unshard_in_backward
            ):
                param.all_gather_outputs = [outputs[i] for i in indices]
                return tuple(operands[i] for i in indices), _ForwardGather(param, outputs)
            break
        return operands, metadata

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        _OPERANDS.clear()
        if isinstance(metadata, _ForwardGather):
            # Compiled graphs can receive every view as an argument, including unused operands.
            metadata.param.all_gather_outputs = metadata.outputs
            metadata.param.alloc_all_gather_outputs()
        if out is not None:  # FSDP refilled the same buffers that the weight views
            return
        if metadata is None:
            operands = tuple(all_gather_outputs)
        else:
            (packed,), operands, offset = all_gather_outputs, [], 0
            for shape, dtype in metadata:
                size = shape.numel() * dtype.itemsize
                operands.append(packed[offset : offset + size].view(dtype).view(shape))
                offset += size + -size % _PACK_ALIGNMENT
        return self.gathered(tuple(operands), param_dtype), ()

    def __reduce_ex__(self, protocol):
        # Checkpoints and other pickles hold the plain tensor, so they load with the quantized all-gather off.
        return self._tensor.__reduce_ex__(protocol)

    def __repr__(self):
        return f"{type(self).__name__}({self._tensor})"


def wrap_master(param: nn.Parameter, master: Callable[[Tensor], QuantizedMaster]) -> nn.Parameter:
    """``param`` with its local data wrapped by ``master``. Call before ``fully_shard``."""
    if isinstance(param, DTensor):
        local = master(param.to_local())
        wrapped = DTensor.from_local(
            local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
        )
    else:
        wrapped = master(param.data)
    return nn.Parameter(wrapped, requires_grad=param.requires_grad)


def all_gather_expert_weights(experts: nn.Module, master_cls: type[QuantizedMaster], num_shards: int) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights as ``master_cls``'s quantized operands (its ``expert_master``).
    Call before ``fully_shard``, which shards them on the expert dimension over ``num_shards`` ranks: each rank casts
    whole experts, so the blocks and their scales line up after the all-gather only with equal shards."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % num_shards:
            raise ValueError(
                f"model.moe.compute.quantized_all_gather needs this rank's {local_experts} experts to split evenly over "
                f"the {num_shards} FSDP ranks that shard them"
            )
        master = master_cls.expert_master(experts, name, num_shards)
        if master is not None:
            experts.register_parameter(name, wrap_master(param, master))


def master_tensor(tensor: Tensor) -> Tensor:
    """The plain local tensor of a parameter: its master if it is wrapped. The attribute, not ``to_local()``, which is
    an autograd function, too slow for code that reads every parameter often."""
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    return local._tensor if isinstance(local, QuantizedMaster) else local


def num_masters(model: nn.Module) -> int:
    return sum(
        isinstance(p._local_tensor if isinstance(p, DTensor) else p, QuantizedMaster) for p in model.parameters()
    )


def _plain_masters(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    for key, value in state_dict.items():
        local = value._local_tensor if isinstance(value, DTensor) else value
        if isinstance(local, QuantizedMaster):
            state_dict[key] = (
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


def state_dict_holds_masters(model: nn.Module, num_wrapped: int) -> None:
    """Check that the ``num_wrapped`` weights wrapped before ``fully_shard`` kept their wrapper, and make the model's
    state dict hold their plain masters (same storage), for checkpoints and weight transfers. Call after
    ``fully_shard``. The hook is on the root: per-module hooks of fused weights replace their entries first."""
    kept = num_masters(model)
    if kept != num_wrapped:
        raise RuntimeError(f"{num_wrapped - kept} of {num_wrapped} quantized all-gather weights lost their wrapper")
    if num_wrapped:
        model.register_state_dict_post_hook(_plain_masters)
