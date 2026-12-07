"""Activation probes on the residual stream, read out in the trainer's forward pass.

Set ``PRIME_ACTIVATION_PROBE`` to the import path (``my_probes.refusal.RefusalCosine``) of an ``nn.Module``, or of a
function or class that builds one, with
- ``layers``: the decoder layers whose output it reads, i.e. the residual stream at the end of each (``-1`` is the last
  layer). Layer ``i`` is HF ``hidden_states[i + 1]`` and vLLM aux hidden state ``i + 1``, except that the last layer's
  output is read before the final norm, while HF ``hidden_states[-1]`` is after it.
- ``forward(*hiddens)``: one fp32 ``[rows, hidden]`` tensor per entry of ``layers`` to ``[rows, K]`` (or ``[rows]``)
  scores. It must be row-wise (row r of the output reads only row r of each input), as linear, cosine-similarity and
  MLP probes are.

Once the last layer it reads has run, the probe scores that forward's rows CHUNK_SIZE at a time under no_grad and leaves
the fp32 ``[batch, seq, K]`` scores under ``"scores"`` in the returned dict. It stays outside the module tree, so FSDP,
the optimizer and checkpoints never see it, and training is unchanged.
"""

import os

import torch
from torch import nn

from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.utils import import_object

# Rows upcast to fp32 at a time, so a long packed sequence is never upcast whole.
CHUNK_SIZE = 8192


def read_after(layer: nn.Module, read) -> None:
    """Call ``read(output)`` eagerly after each call of ``layer``. A module hook would be traced into the layer's
    compiled graph (``nn.Module.compile`` compiles ``_call_impl``, which runs the hooks) and recompile it once per hooked
    layer, so this wraps the compiled call instead. On the outer, checkpoint-wrapped layer it never runs in the backward
    recompute."""
    call = layer._compiled_call_impl or layer._call_impl

    def call_and_read(*args, **kwargs):
        output = call(*args, **kwargs)
        read(output)
        return output

    layer._compiled_call_impl = call_and_read


def setup_activation_probe(model: nn.Module, device: str = "cuda") -> dict[str, torch.Tensor] | None:
    if not (path := os.environ.get("PRIME_ACTIVATION_PROBE")):
        return None
    probe = import_object(path)
    probe = (probe if isinstance(probe, nn.Module) else probe()).to(device, torch.float32).eval()
    language_model = get_language_model(model)
    layers, hidden_size = language_model.layers, language_model.config.hidden_size
    if not probe.layers or not all(-len(layers) <= i < len(layers) for i in probe.layers):
        raise ValueError(f"Activation probe layers {list(probe.layers)} must be non-empty and within the model")
    taps = [i % len(layers) for i in probe.layers]
    hiddens, out = {}, {}

    @torch.no_grad()
    def read(i: int, output: torch.Tensor | tuple) -> None:
        # Some layers also return integer indices (glm_moe_dsa). Layers that also return float states (hyper-connection
        # streams, block residuals) have no single residual stream, so they are rejected rather than collapsed.
        hidden, *rest = output if isinstance(output, tuple) else (output,)
        if not (isinstance(hidden, torch.Tensor) and hidden.ndim == 3 and hidden.shape[-1] == hidden_size) or any(
            isinstance(t, torch.Tensor) and t.is_floating_point() for t in rest
        ):
            raise ValueError(f"Activation probe layer {i} does not return one residual stream")
        hiddens[i] = hidden
        if i < max(taps):
            return
        rows = [hiddens[j].flatten(0, 1) for j in taps]
        hiddens.clear()
        scores = []
        for start in range(0, len(rows[0]), CHUNK_SIZE):
            chunk = probe(*(r[start : start + CHUNK_SIZE].float() for r in rows)).float()
            scores.append(chunk.reshape(len(chunk), -1))
        out["scores"] = torch.cat(scores).unflatten(0, hidden.shape[:2])

    for i in sorted(set(taps)):
        read_after(layers[i], lambda output, i=i: read(i, output))
    return out
