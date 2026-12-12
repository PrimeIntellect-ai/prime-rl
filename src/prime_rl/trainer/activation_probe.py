"""Activation probes: user modules that score the model's hidden states during RL training.

A probe is an ``nn.Module`` with
- ``layers``: the indices of HF ``output_hidden_states`` it reads. For L decoder layers, 0 is the embeddings, ``k``
  (1 to L - 1) the output of decoder layer ``k - 1``, and L or -1 the final normed state (the LM head's input). Only
  these are kept after the forward.
- ``forward(hidden_states, tokens, mask)``: called once per sample (one rollout branch, possibly several turns) with
  - ``hidden_states``: a tuple like HF's, with ``[seq_len, hidden]`` tensors in the model's dtype at ``layers`` and
    None elsewhere; row t is the state at token t;
  - ``tokens``: the token ids;
  - ``mask``: the loss mask, i.e. the tokens the model wrote and is trained on.

  It returns ``[K]`` (per sample) or ``[seq_len, K]`` (per token); per-token scores outside ``mask`` are ignored.
  Samples with an empty mask are skipped. Probes are not cast, so a probe casts its inputs itself.
- ``names`` (optional): one name per output.

Metrics are ``activation_probe/<probe>`` for one unnamed output, ``activation_probe/<probe>/<i>`` for several, and
``activation_probe/<probe>/<output name>`` with ``names``. ``<probe>`` is the entry's ``name``, else the probe's
``name`` attribute, else the last part of ``import_path``.

Probes reuse the hidden states of the training forward and run after the backward, without gradients. Keeping the hidden
states until then costs extra GPU memory only with activation offloading (they stay on the GPU) or context
parallelism (each rank gathers them for the whole micro batch). Probes are not part of the model, so FSDP, the
optimizer and checkpoints never see them.
"""

from itertools import accumulate

import torch
from torch import nn

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.cp import gather_for_cp_wo_grad
from prime_rl.utils.utils import import_object


def read_around(module: nn.Module, before=None, after=None) -> None:
    """Call ``before(args, kwargs)`` and ``after(output)`` around each call of ``module``. This wraps the compiled call
    instead of registering a hook, because ``layer.compile()`` compiles hooks into the layer's graph and would recompile
    every hooked layer. On a checkpointed layer the wrap sits outside the checkpoint, so the backward recompute skips
    it."""
    call = module._compiled_call_impl or module._call_impl

    def call_and_read(*args, **kwargs):
        if before is not None:
            before(args, kwargs)
        output = call(*args, **kwargs)
        if after is not None:
            after(output)
        return output

    module._compiled_call_impl = call_and_read


def score_probe(name, probe, names, inputs, scored, mask, env_ids, starts):
    """Run one probe on each sample's ``(hidden_states, tokens, mask)`` and return its metrics as ``{key: (values,
    mask, env_ids)}``."""
    outputs = [probe(*args).float() if s else None for args, s in zip(inputs, scored)]
    first = next(o for o in outputs if o is not None)
    per_sequence = first.ndim < 2
    num_outputs = first.numel() if per_sequence else first.shape[-1]
    if names and (len(names) != num_outputs or len(set(names)) != num_outputs):
        raise ValueError(
            f"Activation probe {name}: `names` {names} must be {num_outputs} distinct names, one per output"
        )
    values = []
    for output, (_, tokens, _) in zip(outputs, inputs):
        if output is None:
            output = torch.zeros(1 if per_sequence else len(tokens), num_outputs, device=mask.device)
        elif per_sequence and output.ndim < 2:
            output = output.reshape(1, -1)
        if output.shape != ((1, num_outputs) if per_sequence else (len(tokens), num_outputs)):
            raise ValueError(f"Activation probe {name} returned {tuple(output.shape)}, not [K] or [seq_len, K]")
        values.append(output)
    values = torch.cat(values)
    if per_sequence:  # one value per sample, counted only for scored samples
        mask, env_ids = torch.tensor(scored, device=mask.device), env_ids[starts]
    keys = names or (range(num_outputs) if num_outputs > 1 else [None])
    return {
        f"activation_probe/{name}" + ("" if key is None else f"/{key}"): (values[:, k], mask, env_ids)
        for k, key in enumerate(keys)
    }


def setup_activation_probe(model: nn.Module, configs: list[ActivationProbeConfig], device: str = "cuda"):
    """Load the probes and wrap the modules whose hidden states they read; call after ``setup_model`` has compiled and
    wrapped them. Returns ``score``, to call once per micro batch after its backward, or None if there are no probes."""
    if not configs:
        return None
    language_model = get_language_model(model)
    layers, hidden_size = language_model.layers, language_model.config.hidden_size
    num_states = len(layers) + 1  # entries of HF output_hidden_states
    probes = []  # (name, probe, read indices, output names)
    for config in configs:
        probe = import_object(config.import_path)
        if isinstance(probe, nn.Module) and config.kwargs:
            raise ValueError(f"Activation probe {config.import_path} is a module instance and takes no kwargs")
        # Not cast: the probe keeps its own dtype and casts its inputs itself
        probe = (probe if isinstance(probe, nn.Module) else probe(**config.kwargs)).to(device).eval()
        name = config.name or getattr(probe, "name", None) or config.import_path.rpartition(".")[2]
        if not probe.layers or not all(-num_states <= k < num_states for k in probe.layers):
            raise ValueError(
                f"Activation probe {name}'s layers {list(probe.layers)} must be non-empty, "
                f"with indices in [-{num_states}, {num_states})"
            )
        names = [str(n) for n in getattr(probe, "names", None) or []]
        if any("/" in n or not n for n in [name, *names]):
            raise ValueError(
                f"Activation probe {name!r} and its output names {names} must be non-empty and without '/'"
            )
        probes.append((name, probe, {k % num_states for k in probe.layers}, names))
    if len({p[0] for p in probes}) != len(probes):
        raise ValueError(f"Activation probe names {[p[0] for p in probes]} collide; set `name` on the entries")
    hiddens = {}

    def read(k: int, value: torch.Tensor | tuple | None) -> None:
        # Integer side outputs (glm_moe_dsa's indices) are ignored. A layer that also returns float states
        # (hyper-connections, block residuals) has no single residual stream, so it is rejected.
        hidden, *rest = value if isinstance(value, tuple) else (value,)
        if not (isinstance(hidden, torch.Tensor) and hidden.ndim == 3 and hidden.shape[-1] == hidden_size) or any(
            isinstance(t, torch.Tensor) and t.is_floating_point() for t in rest
        ):
            raise ValueError(f"Activation probe: hidden_states[{k}] is not a single residual stream in this model")
        hiddens[k] = hidden

    # muse_glimmer folds a logit scale into its final norm; divide it out to match HF hidden_states[-1]
    scale = getattr(getattr(language_model, "norm", None), "output_scale", 1.0)
    for k in set().union(*(read_indices for _, _, read_indices, _ in probes)):
        if k == 0:  # embeddings: the first layer's input
            read_around(layers[0], before=lambda a, kw: read(0, a[0] if a else kw.get("hidden_states")))
        elif k == len(layers):  # final normed state: the LM head's input
            read_around(model.lm_head, before=lambda a, kw, k=k: read(k, a[0] if scale == 1 else a[0] / scale))
        else:  # output of decoder layer k - 1
            read_around(layers[k - 1], after=lambda output, k=k: read(k, output))

    @torch.no_grad()
    def score(sequence_lengths, loss_mask, env_ids, input_ids, padding=0, cp_group=None):
        """``loss_mask``, ``env_ids`` and ``input_ids`` cover the whole micro batch, unsharded; under CP, hidden states are
        gathered to match. Trailing ``padding`` is trimmed, and samples with an empty mask are skipped."""
        lengths = [*sequence_lengths[:-1], sequence_lengths[-1] - padding]
        bounds = [0, *accumulate(lengths)]
        rows = {}
        for k, h in hiddens.items():
            if cp_group is not None:
                h = gather_for_cp_wo_grad(h, cp_group.size(), cp_group)
            rows[k] = h.flatten(0, 1)[: bounds[-1]]
        hiddens.clear()
        mask, env_ids = loss_mask.reshape(-1)[: bounds[-1]], env_ids.reshape(-1)[: bounds[-1]]
        masks = mask.split(lengths)
        scored = torch.stack([m.any() for m in masks]).tolist()  # one host sync per micro batch
        if not any(scored):
            return {}
        tokens = input_ids.reshape(-1)[: bounds[-1]].to(mask.device).split(lengths)
        sequences = {k: r.split(lengths) for k, r in rows.items()}
        stats = {}
        for name, probe, read_indices, names in probes:
            inputs = [
                (tuple(sequences[k][i] if k in read_indices else None for k in range(num_states)), tokens[i], masks[i])
                for i in range(len(lengths))
            ]
            stats |= score_probe(name, probe, names, inputs, scored, mask, env_ids, bounds[:-1])
        return stats

    return score
