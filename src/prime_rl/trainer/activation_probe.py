"""Activation probes on the residual stream, read out in the trainer's forward pass.

Set ``PRIME_ACTIVATION_PROBE`` to the import path (``my_probes.refusal.RefusalProbe``) of an ``nn.Module``, or of a
function or class that builds one, with
- ``layers``: the decoder layers whose output it reads, i.e. the residual stream at the end of each (``-1`` is the last
  layer). Layer ``i`` is HF ``hidden_states[i + 1]`` and vLLM aux hidden state ``i + 1``, except that the last layer's
  output is read before the final norm, while HF ``hidden_states[-1]`` is after it.
- ``forward(*hiddens, mask)``: called once per sequence with one fp32 ``[seq_len, hidden]`` tensor per entry of
  ``layers`` (row t is the state after the model read token t) and the bool ``[seq_len]`` mask of the tokens the model
  wrote. It may mix tokens and layers freely, and returns ``[K]`` (one score per sequence) or ``[seq_len, K]`` (one per
  token).
- ``names`` (optional): one metric name per output column.

The read only keeps references to the tapped layers' outputs, which autograd holds until the backward anyway; the
probe runs after the backward, under no_grad. It stays outside the module tree, so FSDP, the optimizer and checkpoints
never see it, and training is unchanged.
"""

import os

import torch
from torch import nn

from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.cp import gather_for_cp_wo_grad
from prime_rl.utils.utils import import_object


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


def setup_activation_probe(model: nn.Module, device: str = "cuda"):
    """Tap the probe's layers. Returns None without ``PRIME_ACTIVATION_PROBE``, else ``score``: call it once per micro
    batch after its forward to run the probe on each packed sequence and get ``{key: (values, mask, env_ids)}`` to fold
    into ``TensorStats``."""
    if not (path := os.environ.get("PRIME_ACTIVATION_PROBE")):
        return None
    probe = import_object(path)
    probe = (probe if isinstance(probe, nn.Module) else probe()).to(device, torch.float32).eval()
    language_model = get_language_model(model)
    layers, hidden_size = language_model.layers, language_model.config.hidden_size
    if not probe.layers or not all(-len(layers) <= i < len(layers) for i in probe.layers):
        raise ValueError(f"Activation probe layers {list(probe.layers)} must be non-empty and within the model")
    taps = [i % len(layers) for i in probe.layers]
    names = list(getattr(probe, "names", None) or [])
    hiddens = {}

    def read(i: int, output: torch.Tensor | tuple) -> None:
        # Some layers also return integer indices (glm_moe_dsa). Layers that also return float states (hyper-connection
        # streams, block residuals) have no single residual stream, so they are rejected rather than collapsed.
        hidden, *rest = output if isinstance(output, tuple) else (output,)
        if not (isinstance(hidden, torch.Tensor) and hidden.ndim == 3 and hidden.shape[-1] == hidden_size) or any(
            isinstance(t, torch.Tensor) and t.is_floating_point() for t in rest
        ):
            raise ValueError(f"Activation probe layer {i} does not return one residual stream")
        hiddens[i] = hidden

    for i in set(taps):
        read_after(layers[i], lambda output, i=i: read(i, output))

    @torch.no_grad()
    def score(sequence_lengths, loss_mask, env_ids, cp_size: int = 1, cp_group=None):
        """``loss_mask`` and ``env_ids`` cover the whole micro batch. Under CP the read rows are this rank's shard, so
        the tapped layers are gathered first."""
        gathered = {i: gather_for_cp_wo_grad(h, cp_size, cp_group) if cp_size > 1 else h for i, h in hiddens.items()}
        hiddens.clear()
        rows = [gathered[i].flatten(0, 1) for i in taps]
        mask, env_ids = loss_mask.reshape(-1).bool(), env_ids.reshape(-1)
        bounds = torch.tensor([0, *sequence_lengths]).cumsum(0).tolist()
        spans = list(zip(bounds[:-1], bounds[1:]))
        outputs = [probe(*(r[s:e].float() for r in rows), mask=mask[s:e]).float() for s, e in spans]
        if outputs[0].ndim < 2:  # one score per sequence, folded where the sequence has tokens to score
            values = torch.stack([o.reshape(-1) for o in outputs])
            mask = torch.stack([mask[s:e].any() for s, e in spans])
            env_ids = env_ids[[s for s, _ in spans]]
        else:
            values = torch.cat(outputs)
        return {
            f"activation_probe/{names[k] if k < len(names) else k}": (values[:, k], mask, env_ids)
            for k in range(values.shape[1])
        }

    return score
