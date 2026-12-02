import copy

import torch
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from prime_rl.trainer.optim.base import OffloadOptimizer
from prime_rl.trainer.utils import empty_pinned


def _adamw_chunks(groups: list[dict], chunk_bytes: int):
    """Yield per-chunk views of each param group, leaving ``groups`` intact for the scheduler and DCP.

    Uses each parameter's local shard byte size; AdamW is purely elementwise with no collectives,
    so ranks do not need identical chunk boundaries. Whole tensors stay intact, so a parameter
    whose local shard alone exceeds ``chunk_bytes`` runs in its own chunk.
    """
    for group in groups:
        params = []
        size = 0
        for param in group["params"]:
            local = param._local_tensor if isinstance(param, DTensor) else param
            nbytes = local.numel() * local.element_size()
            if params and size + nbytes > chunk_bytes:
                yield {**group, "params": params}
                params, size = [], 0
            params.append(param)
            size += nbytes
        if params:
            yield {**group, "params": params}


class CPUOffloadOptimizer(OffloadOptimizer):
    """Wraps an optimizer to keep states on CPU, moving to GPU only for step().

    Unlike FSDP's CPUOffload which offloads weights too, this keeps weights on GPU.
    With activation checkpointing, activations and optimizer states are never on GPU
    at the same time: peak memory becomes max(activations, opt_states) instead of sum.
    """

    def __init__(self, optimizer: Optimizer, pin_memory: bool = True, chunk_bytes: int | None = None):
        if chunk_bytes is not None and chunk_bytes <= 0:
            raise ValueError(f"chunk_bytes must be positive or None, got {chunk_bytes}")
        self.optimizer = optimizer
        self.pin_memory = pin_memory
        self.chunk_bytes = chunk_bytes
        self._initialized = False
        self._cpu_buffers: dict[tuple[torch.Tensor, str], torch.Tensor] = {}

    def _offload_to_cpu(self, param: torch.Tensor, key: str, src: torch.Tensor) -> torch.Tensor:
        if not self.pin_memory:
            return src.to("cpu", non_blocking=True)
        buffer = self._cpu_buffers.get((param, key))
        if buffer is None or buffer.shape != src.shape or buffer.dtype != src.dtype:
            buffer = empty_pinned(src.shape, src.dtype)
            self._cpu_buffers[(param, key)] = buffer
        if buffer is not src:
            buffer.copy_(src, non_blocking=True)
        return buffer

    def _move_states(self, device: str, params=None, *, sync: bool = True):
        """Move optimizer states (of ``params``, default all) to CPU or back to GPU.

        `step` stays on the CPU, where non-fused AdamW reads it on the host per parameter.
        """
        for param in self.optimizer.state if params is None else params:
            if param not in self.optimizer.state:
                continue
            state = self.optimizer.state[param]
            for key, value in state.items():
                if key == "step":
                    continue
                if isinstance(value, DTensor):
                    local_tensor = value._local_tensor
                    if device == "cpu":
                        new_local = self._offload_to_cpu(param, key, local_tensor)
                    else:
                        new_local = local_tensor.to(device, non_blocking=True)
                    new_dtensor = copy.copy(value)
                    new_dtensor._local_tensor = new_local
                    state[key] = new_dtensor
                elif isinstance(value, torch.Tensor):
                    if device == "cpu":
                        state[key] = self._offload_to_cpu(param, key, value)
                    else:
                        state[key] = value.to(device, non_blocking=True)
        if sync and device == "cpu" and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def step(self, closure=None):
        """Step one chunk (for AdamW with ``chunk_bytes``) or one param group at a time.

        Only the active chunk/group's states are staged on GPU, and its gradients are freed once
        applied (callers must not read them after ``step``). D2H copies stay stream-ordered with
        a single device sync after the last chunk rather than one per chunk.
        """
        param_groups = self.optimizer.param_groups
        result = None
        if closure is not None:
            with torch.enable_grad():
                result = closure()
        groups = (
            _adamw_chunks(param_groups, self.chunk_bytes)
            if type(self.optimizer) is torch.optim.AdamW and self.chunk_bytes is not None
            else param_groups
        )
        try:
            for group in groups:
                self._move_states("cuda", group["params"])
                self.optimizer.param_groups = [group]
                self.optimizer.step()
                self._move_states("cpu", group["params"], sync=False)
                for param in group["params"]:
                    param.grad = None
        finally:
            self.optimizer.param_groups = param_groups
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        self._initialized = True
        return result

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        # Move to GPU temporarily for consistent state dict
        if self._initialized:
            self._move_states("cuda")
            torch.cuda.synchronize()
        state_dict = self.optimizer.state_dict()
        if self._initialized:
            self._move_states("cpu")
        return state_dict

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
        self._move_states("cpu")
        self._initialized = True

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self.optimizer.param_groups = value

    @property
    def state(self):
        return self.optimizer.state

    @property
    def base_optimizer(self) -> Optimizer:
        return self.optimizer

    def checkpoint_optimizer(self) -> Optimizer:
        return self.optimizer

    def prepare_checkpoint_save(self) -> None:
        if self._initialized:
            self._move_states("cuda")
            torch.cuda.synchronize()

    def finish_checkpoint_save(self) -> None:
        self._move_states("cpu")

    def finish_checkpoint_load(self) -> None:
        self._initialized = True
