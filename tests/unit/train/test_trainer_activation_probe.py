from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import set_checkpoint_early_stop

from prime_rl.trainer import activation_probe
from prime_rl.trainer.activation_probe import setup_activation_probe

H = 8


class Layer(nn.Module):
    def __init__(self, extra: torch.Tensor | None = None):
        super().__init__()
        self.linear, self.extra = nn.Linear(H, H), extra

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.linear(hidden_states).tanh()
        return hidden_states if self.extra is None else (hidden_states, self.extra)


class CosineProbe(nn.Module):
    """Cosine similarity to two directions of the residual stream after the last, the first and the middle layer."""

    layers = [-1, 0, 1]

    def __init__(self):
        super().__init__()
        self.register_buffer("directions", torch.randn(2, H, generator=torch.Generator().manual_seed(0)))

    def forward(self, *hiddens):
        directions = F.normalize(self.directions, dim=-1)
        return torch.cat([F.normalize(hidden, dim=-1) @ directions.T for hidden in hiddens], dim=-1)


def make_model(extra: torch.Tensor | None = None) -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.config = SimpleNamespace(hidden_size=H)
    model.model.layers = nn.ModuleList(Layer(extra) for _ in range(3))
    return model


def layer_outputs(model: nn.Module, hidden: torch.Tensor) -> list[torch.Tensor]:
    """Runs the layers like a decoder backbone and returns each layer's output residual stream."""
    outputs = []
    for layer in model.model.layers:
        output = layer(hidden)
        hidden = output[0] if isinstance(output, tuple) else output
        outputs.append(hidden)
    return outputs


@pytest.mark.parametrize("extra", [None, torch.zeros(1, dtype=torch.long)])
def test_probe_scores_the_residual_stream_once_per_forward(monkeypatch, extra):
    """Without the env var nothing is wrapped. With it, a cosine probe over several layers scores their output residual
    streams once per forward, chunk by chunk: after a compiled layer, after a checkpointed one (not again in its backward
    recompute), and past the integer indices some layers also return."""
    model = make_model(extra)
    model.model.layers[1].compile(backend="eager", fullgraph=True)
    model.model.layers[2] = checkpoint_wrapper(model.model.layers[2])
    monkeypatch.delenv("PRIME_ACTIVATION_PROBE", raising=False)
    assert setup_activation_probe(model, device="cpu") is None

    monkeypatch.setenv("PRIME_ACTIVATION_PROBE", f"{__name__}.CosineProbe")
    monkeypatch.setattr(activation_probe, "CHUNK_SIZE", 3)  # several chunks per forward
    probe = setup_activation_probe(model, device="cpu")
    for seq_len in (5, 7):
        with set_checkpoint_early_stop(False):  # the recompute runs the whole checkpointed layer
            outputs = layer_outputs(model, torch.randn(1, seq_len, H, requires_grad=True))
            scores = probe.pop("scores")
            outputs[-1].sum().backward()
        assert "scores" not in probe
        expected = CosineProbe()(*(outputs[i].detach() for i in CosineProbe.layers))
        torch.testing.assert_close(scores, expected)
        assert scores.shape == (1, seq_len, 6) and not scores.requires_grad


def test_probe_rejects_bad_layers_and_layers_without_one_residual_stream(monkeypatch):
    monkeypatch.setenv("PRIME_ACTIVATION_PROBE", f"{__name__}.CosineProbe")
    monkeypatch.setattr(CosineProbe, "layers", [3])
    with pytest.raises(ValueError, match="layers"):
        setup_activation_probe(make_model(), device="cpu")

    monkeypatch.setattr(CosineProbe, "layers", [0])
    model = make_model(extra=torch.zeros(1, 5, 2, H))  # float states next to the residual, like block residuals
    setup_activation_probe(model, device="cpu")
    with pytest.raises(ValueError, match="residual stream"):
        layer_outputs(model, torch.randn(1, 5, H))
