"""Capture of the policy's decoder layer outputs for the drafter.

`nn.Module.__call__` runs a module's `_compiled_call_impl` when it is set (the compiled forward after
`module.compile()`) and `_call_impl` otherwise. The capture replaces that attribute on each target layer with a call
that runs the original and records its output, so the compiled code and its guards stay as they are. The trainer
compiles and FSDP-wraps the outer module of a layer, the activation checkpoint wrapper when there is one; the
backward's recompute reruns only the wrapped block, never the outer call, so a layer records once per forward.
"""

from functools import partial

import torch
from torch import Tensor, nn


class LayerOutputCapture:
    """Records the outputs of `layers[i]` for `layer_ids`, detached, during each armed forward. Each layer's output
    is this rank's whole row: with context parallelism it would be a shard."""

    def __init__(self, layers: nn.ModuleList, layer_ids: list[int]):
        self.layer_ids = layer_ids
        self.outputs: dict[int, Tensor] | None = None
        for layer_id in layer_ids:
            layer = layers[layer_id]
            call = layer._compiled_call_impl or layer._call_impl
            layer._compiled_call_impl = partial(self._record, layer_id, call)

    def _record(self, layer_id: int, call, *args, **kwargs):
        output = call(*args, **kwargs)
        if self.outputs is not None:
            if layer_id in self.outputs:
                raise RuntimeError(f"Decoder layer {layer_id} ran twice in one armed forward")
            self.outputs[layer_id] = output.detach()
        return output

    def arm(self) -> None:
        """Record the next forward."""
        self.outputs = {}

    def collect(self) -> Tensor:
        """The recorded outputs, concatenated in `layer_ids` order on the hidden dimension. Disarms the capture."""
        outputs, self.outputs = self.outputs, None
        return torch.cat([outputs[layer_id] for layer_id in self.layer_ids], dim=-1)
