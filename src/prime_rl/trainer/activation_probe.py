"""Activation probes on the model's hidden states, read out in the trainer's forward pass.

Each ``[[activation_probe]]`` entry names (``import_path``) an ``nn.Module``, or a function or class that builds one
from the entry's ``kwargs``, with
- ``layers``: the indices of HF ``output_hidden_states`` it reads (``0`` is the embeddings, ``k`` the residual stream
  at the end of decoder layer ``k - 1``, and the number of layers, or ``-1``, the final, normed state the LM head
  reads). Only these are kept, since hidden states exist only during the forward.
- ``forward(hidden_states, tokens, mask)``: called once per training sample (one packed sequence: a rollout branch,
  possibly several turns) with the sample's HF-style ``hidden_states`` tuple (``[seq_len, hidden]`` tensors in the
  model's own dtype at the probe's ``layers``, ``None`` elsewhere; row t is the state after the model read token t), its
  token ids ``tokens`` and its bool loss mask ``mask`` (the model-written tokens it trains on). It may use them freely,
  and returns ``[K]`` (one score per sequence) or ``[seq_len, K]`` (one per token). Samples without masked-in tokens
  are skipped.
- ``names`` (optional): one distinct metric name per output.

The probe's metrics are ``activation_probe/<probe>`` for a single unnamed output, ``activation_probe/<probe>/<k>`` for
several and ``activation_probe/<probe>/<output name>`` with ``names``, where ``<probe>`` is the entry's ``name``, else
the probe's ``name`` attribute, else the last part of ``import_path``.

The hidden states the probes read are read once per forward; the read only keeps references to them, and the
probes run after the backward, under no_grad. Autograd holds those states until the backward anyway, except with
activation offloading, where holding them keeps ``read hidden states x tokens per rank x hidden`` bf16 on the GPU
through the backward. Under CP each rank gathers them for the whole micro batch. Probes stay outside the module tree,
so FSDP, the optimizer and checkpoints never see them, and training is unchanged.
"""

from itertools import accumulate

import torch
from torch import nn

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.cp import gather_for_cp_wo_grad
from prime_rl.utils.utils import import_object


def read_around(module: nn.Module, before=None, after=None) -> None:
    """Call ``before(args, kwargs)`` and ``after(output)`` eagerly around each call of ``module``. A module hook would be
    traced into a layer's compiled graph (``nn.Module.compile`` compiles ``_call_impl``, which runs the hooks) and
    recompile it once per hooked layer, so this wraps the compiled call instead. On the outer, checkpoint-wrapped layer
    it never runs in the backward recompute."""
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
    """Run one probe on the micro batch's sequences (``inputs``: one ``(hidden_states, tokens, mask)`` each) and
    return its ``{key: (values, mask, env_ids)}``."""
    outputs = [probe(*args).float() if s else None for args, s in zip(inputs, scored)]
    first = next(o for o in outputs if o is not None)
    per_sequence = first.ndim < 2
    num_outputs = first.numel() if per_sequence else first.shape[-1]
    if names and (len(names) != num_outputs or len(set(names)) != num_outputs):
        raise ValueError(f"Activation probe {name}'s names {names} do not name its {num_outputs} distinct outputs")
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
    if per_sequence:  # one score per sequence, folded where the sequence has tokens to score
        mask, env_ids = torch.tensor(scored, device=mask.device), env_ids[starts]
    keys = names or (range(num_outputs) if num_outputs > 1 else [None])
    return {
        f"activation_probe/{name}" + ("" if key is None else f"/{key}"): (values[:, k], mask, env_ids)
        for k, key in enumerate(keys)
    }


def setup_activation_probe(model: nn.Module, configs: list[ActivationProbeConfig], device: str = "cuda"):
    """Load the probes and tap the hidden states they read. Returns None without probes, else ``score``: call it once
    per micro batch after its forward to run every probe on each packed sequence and get ``{key: (values, mask,
    env_ids)}`` to fold into ``TensorStats``."""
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
        # Moved to the device only: the probe keeps its own dtype and casts its inputs as it needs
        probe = (probe if isinstance(probe, nn.Module) else probe(**config.kwargs)).to(device).eval()
        name = config.name or getattr(probe, "name", None) or config.import_path.rpartition(".")[2]
        if not probe.layers or not all(-num_states <= k < num_states for k in probe.layers):
            raise ValueError(f"Activation probe {name}'s layers {list(probe.layers)} must be hidden_states indices")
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
        # Some layers also return integer indices (glm_moe_dsa). Layers that also return float states (hyper-connection
        # streams, block residuals) have no single residual stream, so they are rejected rather than collapsed.
        hidden, *rest = value if isinstance(value, tuple) else (value,)
        if not (isinstance(hidden, torch.Tensor) and hidden.ndim == 3 and hidden.shape[-1] == hidden_size) or any(
            isinstance(t, torch.Tensor) and t.is_floating_point() for t in rest
        ):
            raise ValueError(f"Activation probe cannot read one residual stream at hidden_states[{k}]")
        hiddens[k] = hidden

    # The LM head's input without a logit scale folded into the final norm (muse_glimmer folds one)
    scale = getattr(getattr(language_model, "norm", None), "output_scale", 1.0)
    for k in set().union(*(read_indices for _, _, read_indices, _ in probes)):
        if k == 0:  # the embeddings: the first layer's input
            read_around(layers[0], before=lambda a, kw: read(0, a[0] if a else kw.get("hidden_states")))
        elif k == len(layers):  # the final, normed state: the LM head's input
            read_around(model.lm_head, before=lambda a, kw, k=k: read(k, a[0] if scale == 1 else a[0] / scale))
        else:  # the residual stream at the end of decoder layer k - 1
            read_around(layers[k - 1], after=lambda output, k=k: read(k, output))

    @torch.no_grad()
    def score(sequence_lengths, loss_mask, env_ids, input_ids, padding=0, cp_size=1, cp_group=None):
        """``loss_mask``, ``env_ids`` and ``input_ids`` cover the whole micro batch. Under CP the read rows are this
        rank's shard, so the read hidden states are gathered first. The trailing ``padding`` rows (folded into the last
        sequence's length) are never shown to the probes, and sequences without tokens to score are skipped."""
        lengths = [*sequence_lengths[:-1], sequence_lengths[-1] - padding]
        bounds = [0, *accumulate(lengths)]
        rows = {
            k: (gather_for_cp_wo_grad(h, cp_size, cp_group) if cp_size > 1 else h).flatten(0, 1)[: bounds[-1]]
            for k, h in hiddens.items()
        }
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
