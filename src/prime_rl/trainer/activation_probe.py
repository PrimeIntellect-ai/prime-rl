"""Activation probes: user modules that score the model's hidden states during RL training.

A probe is an ``nn.Module`` with
- ``layers``: the indices of HF ``output_hidden_states`` it reads. For L decoder layers, ``k`` < L is the input of
  decoder layer ``k`` (0 is the embeddings), and L or -1 the final normed state (the LM head's input). Only these are
  kept.
- ``forward(hidden_states, tokens, mask)``: called once per sample (one rollout branch, possibly several turns) with
  - ``hidden_states``: a tuple like HF's, with ``[seq_len, hidden]`` tensors in the model's dtype at ``layers`` and
    None elsewhere; row t is the state at token t;
  - ``tokens``: the token ids;
  - ``mask``: the loss mask, i.e. the tokens the model wrote and is trained on.

  It returns ``[K]`` (per sample) or ``[seq_len, K]`` (per token). Only samples and tokens in ``mask`` are counted, but
  the probe also runs on samples with an empty mask, so it must not fail on one.
- ``names`` (optional): one name per output.

Metrics are ``activation_probe/<name>`` for one unnamed output, ``activation_probe/<name>/<i>`` for several, and
``activation_probe/<name>/<output name>`` with ``names``.

Probes reuse the hidden states of the training forward and run after the backward, without gradients. Keeping the
hidden states until then costs extra GPU memory only with activation offloading or context parallelism.
"""

import torch
from torch import nn

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.cp import gather_for_cp_wo_grad
from prime_rl.utils.utils import import_object


def read_input(module: nn.Module, read) -> None:
    """Call ``read`` on the hidden states ``module`` receives. Wraps the compiled call, since ``layer.compile()`` would
    compile a hook into the layer's graph and recompile it."""
    call = module._compiled_call_impl or module._call_impl

    def read_and_call(*args, **kwargs):
        read(args[0] if args else kwargs["hidden_states"])
        return call(*args, **kwargs)

    module._compiled_call_impl = read_and_call


def score_probe(name: str, probe: nn.Module, inputs: list[tuple]) -> dict:
    """Run one probe on each sample's ``(hidden_states, tokens, mask)`` and return ``{metric: (values, mask)}``."""
    outputs = [probe(*args).float() for args in inputs]
    masks = [mask for *_, mask in inputs]
    if outputs[0].ndim < 2:  # [K] per sample
        values, mask = torch.stack([output.reshape(-1) for output in outputs]), torch.stack([m.any() for m in masks])
    else:  # [seq_len, K] per sample
        values, mask = torch.cat(outputs), torch.cat(masks)
    keys = getattr(probe, "names", None) or (range(values.shape[1]) if values.shape[1] > 1 else [None])
    return {
        f"activation_probe/{name}" + ("" if key is None else f"/{key}"): (column, mask)
        for key, column in zip(keys, values.T, strict=True)
    }


def load_probe(config: ActivationProbeConfig, num_states: int, device) -> tuple[str, nn.Module, set[int]]:
    """Build a probe; return its metric name, the probe, and the hidden-state indices it reads."""
    probe = import_object(config.import_path)(**config.kwargs).to(device).eval()
    return config.metric_name, probe, {k % num_states for k in probe.layers}


def setup_activation_probe(model: nn.Module, configs: list[ActivationProbeConfig], device: str = "cuda"):
    """Load the probes and wrap the modules whose inputs they read; call after ``setup_model``. Returns ``score``, to
    call once per micro batch after its backward, or None if there are no probes."""
    if not configs:
        return None
    layers = get_language_model(model).layers
    num_states = len(layers) + 1  # HF hidden_states: the input of each decoder layer, then the LM head's input
    probes = [load_probe(config, num_states, device) for config in configs]
    hiddens = {}
    for k in set().union(*(indices for *_, indices in probes)):  # every hidden state some probe reads
        module = layers[k] if k < len(layers) else model.lm_head
        read_input(module, lambda hidden, k=k: hiddens.__setitem__(k, hidden))

    @torch.no_grad()
    def score(sequence_lengths, loss_mask, input_ids, padding=0, cp_group=None):
        """``loss_mask`` and ``input_ids`` cover the whole micro batch, so under CP the hidden states are gathered
        first. The trailing ``padding`` is trimmed."""
        lengths = [*sequence_lengths[:-1], sequence_lengths[-1] - padding]
        num_tokens = sum(lengths)
        states = {}
        for k, hidden in hiddens.items():
            if cp_group is not None:
                hidden = gather_for_cp_wo_grad(hidden, cp_group.size(), cp_group)
            states[k] = hidden.flatten(0, 1)[:num_tokens].split(lengths)
        hiddens.clear()
        masks = loss_mask.reshape(-1)[:num_tokens].split(lengths)
        tokens = input_ids.reshape(-1)[:num_tokens].to(loss_mask.device).split(lengths)
        stats = {}
        for name, probe, indices in probes:
            inputs = [
                (tuple(states[k][i] if k in indices else None for k in range(num_states)), tokens[i], masks[i])
                for i in range(len(lengths))
            ]
            stats |= score_probe(name, probe, inputs)
        return stats

    return score
