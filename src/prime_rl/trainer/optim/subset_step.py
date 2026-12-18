from collections.abc import Callable, Collection, Sequence
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor
from torch.optim import AdamW, Optimizer

from prime_rl.trainer.optim.muon import Muon, _num_shards

DEFAULT_CHUNK_BYTES = 128 * 2**20


def shard_numel(param: Tensor) -> int:
    """Rank-invariant estimate of one rank's local shard size (global numel divided by sharded mesh size)."""
    return param.numel() // _num_shards(param)


def align_up(value: int, alignment: int = 256) -> int:
    return (value + alignment - 1) // alignment * alignment


@runtime_checkable
class SubsetStep(Protocol):
    @property
    def units(self) -> list[list[Tensor]]: ...

    def step_params(self, params: Collection[Tensor]) -> None: ...


@runtime_checkable
class SupportsSubsetStep(Protocol):
    def begin_subset_step(self) -> SubsetStep: ...


class _ParamGroupSubsetStep:
    """SubsetStep adapter for standard PyTorch optimizers (AdamW, SignSGD, etc.) that step each parameter
    independently within its param group."""

    def __init__(self, optimizer: Optimizer, units: list[list[Tensor]]):
        self._optimizer = optimizer
        self._units = units
        self._group_by_param_id = {id(param): group for group in optimizer.param_groups for param in group["params"]}

    @property
    def units(self) -> list[list[Tensor]]:
        return self._units

    def step_params(self, params: Collection[Tensor]) -> None:
        if not params:
            return
        by_group: dict[int, tuple[dict, list[Tensor]]] = {}
        for param in params:
            group = self._group_by_param_id[id(param)]
            gid = id(group)
            if gid not in by_group:
                by_group[gid] = (group, [])
            by_group[gid][1].append(param)
        saved_groups = self._optimizer.param_groups
        try:
            self._optimizer.param_groups = [
                {**group, "params": group_params} for group, group_params in by_group.values()
            ]
            self._optimizer.step()
        finally:
            self._optimizer.param_groups = saved_groups


def _adamw_units(optimizer: AdamW, chunk_bytes: int) -> list[list[Tensor]]:
    units: list[list[Tensor]] = []
    for group in optimizer.param_groups:
        chunk: list[Tensor] = []
        chunk_size = 0
        for param in group["params"]:
            if param.grad is None:
                continue
            # exp_avg + exp_avg_sq (plus max_exp_avg_sq if amsgrad), each in param.dtype
            n_states = 3 if group.get("amsgrad", False) else 2
            nbytes = n_states * param.element_size() * shard_numel(param)
            if chunk and chunk_size + nbytes > chunk_bytes:
                units.append(chunk)
                chunk, chunk_size = [], 0
            chunk.append(param)
            chunk_size += nbytes
        if chunk:
            units.append(chunk)
    return units


def subset_step_for(optimizer: Optimizer, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> SubsetStep:
    """Return a rank-invariant ``SubsetStep`` for ``optimizer``."""
    if isinstance(optimizer, SupportsSubsetStep):
        return optimizer.begin_subset_step()
    if isinstance(optimizer, AdamW):
        return _ParamGroupSubsetStep(optimizer, _adamw_units(optimizer, chunk_bytes))
    units = [[p for p in group["params"] if p.grad is not None] for group in optimizer.param_groups]
    return _ParamGroupSubsetStep(optimizer, [u for u in units if u])


def pack_units(
    units: Sequence[list[Tensor]],
    *,
    unit_bytes: Callable[[list[Tensor]], int],
    max_bytes: int,
) -> list[list[Tensor]]:
    """Coalesce adjacent atomic units into chunks up to ``max_bytes`` without splitting any unit.

    ``unit_bytes`` MUST be rank-invariant (e.g. based on ``shard_numel``) so every rank produces identical chunk
    boundaries for distributed collectives.
    """
    chunks: list[list[Tensor]] = []
    current: list[Tensor] = []
    current_bytes = 0
    for unit in units:
        if not unit:
            continue
        size = unit_bytes(unit)
        if current and current_bytes + size > max_bytes:
            chunks.append(current)
            current, current_bytes = [], 0
        current.extend(unit)
        current_bytes += size
    if current:
        chunks.append(current)
    return chunks


def expected_state_specs(optimizer: Optimizer, param: Tensor, group: dict) -> list[tuple[str, torch.dtype]]:
    """The (key, dtype) pairs of parameter-sized state tensors maintained by ``optimizer`` for ``param``."""
    if isinstance(optimizer, Muon):
        algorithm = group["algorithm"]
        if algorithm == "adamw":
            return [("momentum", param.dtype), ("variance", param.dtype)]
        bf16_momentum = group.get("bf16_momentum", optimizer.bf16_momentum)
        dtype = torch.bfloat16 if bf16_momentum else param.dtype
        return [("momentum", dtype)]
    if isinstance(optimizer, AdamW):
        specs = [("exp_avg", param.dtype), ("exp_avg_sq", param.dtype)]
        if group.get("amsgrad", False):
            specs.append(("max_exp_avg_sq", param.dtype))
        return specs
    # Custom/unknown optimizer: infer from any already-populated tensor state matching param shape
    state = optimizer.state.get(param)
    if not state:
        return []
    local_shape = param._local_tensor.shape if hasattr(param, "_local_tensor") else param.shape
    return [
        (key, val.dtype)
        for key, val in state.items()
        if key != "step"
        and isinstance(val, Tensor)
        and (val._local_tensor.shape if hasattr(val, "_local_tensor") else val.shape) == local_shape
    ]
