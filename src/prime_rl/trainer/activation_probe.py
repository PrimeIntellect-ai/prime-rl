"""Linear activation probe on the LM-head input, read out in the trainer's forward pass.

Set ``PRIME_ACTIVATION_PROBE_PATH`` to a safetensors file with ``weight`` ``[K, H]`` (or ``[H]``) and an optional
``bias`` ``[K]``. Each LM-head call then leaves the fp32 ``[batch, seq, K]`` scores ``hidden @ weight.T + bias`` under
``"scores"`` in the returned dict, where row t is the LM-head input after the model read token t. The probe runs
outside autograd and outside the module tree, so training is unchanged and FSDP, the optimizer and checkpoints never
see it.
"""

import os

import torch
from safetensors.torch import load_file
from torch import nn

# Rows upcast to fp32 at a time, so a long packed sequence is never upcast whole.
CHUNK_SIZE = 8192


def setup_activation_probe(model: nn.Module, device: str = "cuda") -> dict[str, torch.Tensor] | None:
    if not (path := os.environ.get("PRIME_ACTIVATION_PROBE_PATH")):
        return None
    tensors = load_file(path)  # torch's "cuda" is this rank's device; safetensors' would be cuda:0
    weight = torch.atleast_2d(tensors["weight"].to(device, torch.float32))
    if weight.ndim != 2 or weight.shape[1] != model.lm_head.in_features:
        raise ValueError(f"Activation probe weight {tuple(weight.shape)} does not match the model's hidden size")
    bias = tensors["bias"].to(weight).reshape(len(weight)) if "bias" in tensors else weight.new_zeros(len(weight))
    probe = {}

    @torch.no_grad()
    def score(module: nn.Module, args: tuple) -> None:
        hidden = args[0]
        rows = [torch.addmm(bias, chunk.float(), weight.T) for chunk in hidden.flatten(0, -2).split(CHUNK_SIZE)]
        probe["scores"] = torch.cat(rows).unflatten(0, hidden.shape[:-1])

    model.lm_head.register_forward_pre_hook(score)
    return probe
