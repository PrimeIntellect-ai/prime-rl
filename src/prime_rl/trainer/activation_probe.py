"""Activation probes on the residual stream, read out in the trainer's forward pass.

Set ``PRIME_ACTIVATION_PROBE`` to the import path (``my_probes.refusal.RefusalProbe``) of an ``nn.Module``, or of a
function or class that builds one, with
- ``layers``: indices into HF ``output_hidden_states``, so a probe fit on ``hidden_states[k]`` reads ``layers=[k]``:
  ``0`` is the embeddings, ``k`` the residual stream at the end of decoder layer ``k - 1``, and the number of layers
  (or ``-1``) the final, normed state the LM head reads.
- ``forward(*hiddens, mask)``: called once per training sample (one packed sequence: a rollout branch, possibly
  several turns) with one fp32 ``[seq_len, hidden]`` tensor per entry of ``layers`` (row t is the state after the model
  read token t) and the sample's bool ``[seq_len]`` loss mask (the model-written tokens it trains on). It may mix
  tokens and layers freely, and returns ``[K]`` (one score per sequence) or ``[seq_len, K]`` (one per token). Samples
  without masked-in tokens are skipped.
- ``names`` (optional): one distinct metric name per output.

The read only keeps references to the tapped hidden states, and the probe runs after the backward, under no_grad.
Autograd holds those outputs until the backward anyway, except with activation offloading, where holding them keeps
``len(layers) x tokens per rank x hidden`` bf16 on the GPU through the backward. Under CP each rank gathers the
tapped layers for the whole micro batch. The probe stays outside the module tree, so FSDP, the optimizer and
checkpoints never see it, and training is unchanged.
"""

import os
from itertools import accumulate

import torch
from torch import nn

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
    if not probe.layers or not all(-len(layers) - 1 <= k <= len(layers) for k in probe.layers):
        raise ValueError(f"Activation probe layers {list(probe.layers)} must be non-empty hidden_states indices")
    taps = [k % (len(layers) + 1) for k in probe.layers]
    names = list(getattr(probe, "names", None) or [])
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

    for k in set(taps):
        if k == 0:  # the embeddings: the first layer's input
            read_around(
                layers[0], before=lambda args, kwargs: read(0, args[0] if args else kwargs.get("hidden_states"))
            )
        elif k == len(
            layers
        ):  # the final, normed state: the LM head's input, without a logit scale folded into the norm
            scale = getattr(getattr(language_model, "norm", None), "output_scale", 1.0)  # muse_glimmer
            read_around(
                model.lm_head, before=lambda args, kwargs, k=k: read(k, args[0] if scale == 1 else args[0] / scale)
            )
        else:  # the residual stream at the end of decoder layer k - 1
            read_around(layers[k - 1], after=lambda output, k=k: read(k, output))

    @torch.no_grad()
    def score(sequence_lengths, loss_mask, env_ids, padding: int = 0, cp_size: int = 1, cp_group=None):
        """``loss_mask`` and ``env_ids`` cover the whole micro batch. Under CP the read rows are this rank's shard, so
        the tapped hidden states are gathered first. The trailing ``padding`` rows (folded into the last sequence's length)
        are never shown to the probe, and sequences without tokens to score are skipped."""
        gathered = {i: gather_for_cp_wo_grad(h, cp_size, cp_group) if cp_size > 1 else h for i, h in hiddens.items()}
        hiddens.clear()
        lengths = [*sequence_lengths[:-1], sequence_lengths[-1] - padding]
        bounds = [0, *accumulate(lengths)]
        mask, env_ids = loss_mask.reshape(-1)[: bounds[-1]], env_ids.reshape(-1)[: bounds[-1]]
        sequences = zip(*(gathered[i].flatten(0, 1)[: bounds[-1]].split(lengths) for i in taps))
        masks = mask.split(lengths)
        scored = torch.stack([m.any() for m in masks]).tolist()  # one host sync per micro batch
        outputs = [
            probe(*(h.float() for h in seq), mask=m).float() if s else None
            for seq, m, s in zip(sequences, masks, scored)
        ]
        if not any(scored):
            return {}
        first = next(o for o in outputs if o is not None)
        per_sequence = first.ndim < 2
        num_outputs = first.numel() if per_sequence else first.shape[-1]
        if names and (len(names) != num_outputs or len(set(names)) != num_outputs):
            raise ValueError(f"Activation probe names {names} do not name its {num_outputs} distinct outputs")
        values = []
        for output, m in zip(outputs, masks):
            if output is None:
                output = torch.zeros(1 if per_sequence else len(m), num_outputs, device=mask.device)
            elif per_sequence and output.ndim < 2:
                output = output.reshape(1, -1)
            if output.shape != ((1, num_outputs) if per_sequence else (len(m), num_outputs)):
                raise ValueError(f"Activation probe returned {tuple(output.shape)}, not [K] or [seq_len, K]")
            values.append(output)
        values = torch.cat(values)
        if per_sequence:  # one score per sequence, folded where the sequence has tokens to score
            mask, env_ids = torch.tensor(scored, device=mask.device), env_ids[bounds[:-1]]
        return {
            f"activation_probe/{names[k] if names else k}": (values[:, k], mask, env_ids) for k in range(num_outputs)
        }

    return score
