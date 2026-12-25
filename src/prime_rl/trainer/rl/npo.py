"""The anchor policy of Nesterov Policy Optimization (NPO, https://arxiv.org/abs/2612.41057)."""

import torch
from torch import Tensor, nn
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.layers.quantized_weights import master_tensor

# Prefixes that activation checkpointing and torch.compile add to parameter names
_WRAPPER_PREFIXES = ("_checkpoint_wrapped_module.", "_orig_mod.")


def _canonical(name: str) -> str:
    for prefix in _WRAPPER_PREFIXES:
        name = name.replace(prefix, "")
    return name


class NesterovAnchor(Stateful):
    """NPO's anchor policy: ``anchor``, a second copy of ``model`` sharded like it, holds the weights
    ``phi = alpha * theta + (1 - alpha) * m``, where the slow average ``m`` follows the model's weights ``theta`` after
    every optimizer step, ``m = beta * m + (1 - beta) * theta`` (`step`). Both start at the model's weights (`reset`).
    ``m`` is FP32, so that the small steps ``(1 - beta) * (theta - m)`` do not vanish in the model's dtype, and ``phi``
    is computed from ``m`` directly rather than updated. The updates are elementwise on the local shards. The state is
    ``m``: ``phi`` follows from it and the model's weights."""

    def __init__(self, model: nn.Module, anchor: nn.Module, beta: float, alpha: float) -> None:
        self.anchor, self.beta, self.alpha = anchor, beta, alpha
        anchor.requires_grad_(False)
        named = list(model.named_parameters())
        anchor_named = list(anchor.named_parameters())
        if [_canonical(n) for n, _ in named] != [_canonical(n) for n, _ in anchor_named]:
            raise ValueError("The NPO anchor must have the model's parameters, in the same order.")
        self.names = [_canonical(name) for name, _ in named]
        self.params = [param for _, param in named]
        self.anchor_params = [param for _, param in anchor_named]
        self.buffers = list(zip(model.buffers(), anchor.buffers(), strict=True))
        self.slow = [torch.empty_like(master_tensor(param), dtype=torch.float32) for param in self.params]
        self.loaded = False
        """Whether `load_state_dict` restored ``m`` from a checkpoint (else `reset` starts it at the weights)."""

    @torch.no_grad()
    def reset(self) -> None:
        """Start ``m`` and the anchor at the model's weights."""
        for param, slow in zip(self.params, self.slow):
            slow.copy_(master_tensor(param))
        self._materialize()

    @torch.no_grad()
    def step(self) -> None:
        """Move ``m`` and the anchor toward the model's weights, after an optimizer step."""
        for param, slow in zip(self.params, self.slow):
            slow.mul_(self.beta).add_(master_tensor(param).float(), alpha=1 - self.beta)
        self._materialize()

    def _materialize(self) -> None:
        for param, slow, anchor_param in zip(self.params, self.slow, self.anchor_params):
            master_tensor(anchor_param).copy_(master_tensor(param).float() * self.alpha + slow * (1 - self.alpha))
        # Buffers are not learned: the anchor reads the model's
        for buffer, anchor_buffer in self.buffers:
            anchor_buffer.copy_(buffer)

    def state_dict(self) -> dict[str, Tensor]:
        # Sharded like the parameters, so that a checkpoint resumes on another world size
        return {
            f"slow_average.{name}": DTensor.from_local(
                slow, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
            )
            if isinstance(param, DTensor)
            else slow
            for name, param, slow in zip(self.names, self.params, self.slow)
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        for name, slow in zip(self.names, self.slow):
            loaded = state_dict[f"slow_average.{name}"]
            slow.copy_(loaded._local_tensor if isinstance(loaded, DTensor) else loaded)
        self._materialize()
        self.loaded = True
