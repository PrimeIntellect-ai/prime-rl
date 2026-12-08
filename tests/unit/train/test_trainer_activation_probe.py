from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import set_checkpoint_early_stop

from prime_rl.trainer.activation_probe import setup_activation_probe

H = 8
# Three packed sequences, the last with no tokens to score and one trailing padding row folded into its length
LENGTHS, PADDING = [3, 4, 3], 1
SPANS = [(0, 3), (3, 7), (7, 9)]
MASK = torch.tensor([[False, True, True, False, True, False, True, False, False, False]])
ENV_IDS = torch.tensor([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])


class Layer(nn.Module):
    def __init__(self, extra: torch.Tensor | None = None):
        super().__init__()
        self.linear, self.extra = nn.Linear(H, H), extra
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, hidden_states):
        self.calls += 1  # so a backward recompute's output differs from the forward's
        hidden_states = hidden_states + self.linear(hidden_states).tanh() + self.calls
        return hidden_states if self.extra is None else (hidden_states, self.extra)


class Norm(nn.LayerNorm):
    """A final norm that may fold a logit scale into its output, as muse_glimmer's does."""

    output_scale = 1.0

    def forward(self, hidden_states):
        return super().forward(hidden_states) * self.output_scale


class AttentionPoolingProbe(nn.Module):
    """Attends over the written tokens with a query read at the embeddings, pools the final normed state and the
    residual stream after the second layer, and scores the pooled state by cosine similarity to two directions: one
    score per sequence."""

    layers = [-1, 0, 2]

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.register_buffer("query", torch.randn(H, generator=generator))
        self.register_buffer("directions", torch.randn(2, H, generator=generator))

    def forward(self, final, embeddings, middle, mask):
        assert mask.any(), "sequences without tokens to score are skipped"
        weights = (embeddings @ self.query).masked_fill(~mask, -torch.inf).softmax(0)
        return F.normalize(weights @ (final - 0.5 * middle), dim=-1) @ F.normalize(self.directions, dim=-1).T


class TokenProbe(nn.Module):
    """One cosine score per token against the residual stream after the first layer, and that layer's update."""

    layers = [1, 0]
    names = ["cosine", "update"]

    def forward(self, first, embeddings, mask):
        direction = torch.ones(H)
        return torch.stack([F.cosine_similarity(first, direction, dim=-1), (first - embeddings).norm(dim=-1)], dim=-1)


def make_model(extra: torch.Tensor | None = None, output_scale: float = 1.0) -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.config = SimpleNamespace(hidden_size=H)
    model.model.layers = nn.ModuleList(Layer(extra) for _ in range(3))
    model.model.norm = Norm(H)
    model.model.norm.output_scale = output_scale
    model.lm_head = nn.Linear(H, 5, bias=False)
    return model


def hidden_states(model: nn.Module, embeddings: torch.Tensor) -> list[torch.Tensor]:
    """Runs the model like a decoder and returns what HF ``output_hidden_states`` would: the embeddings, each layer's
    output residual stream, with the last replaced by the final normed state (without a folded logit scale)."""
    states = [embeddings]
    for layer in model.model.layers:
        output = layer(states[-1])
        states.append(output[0] if isinstance(output, tuple) else output)
    normed = model.model.norm(states[-1])
    model.lm_head(normed)
    states[-1] = normed / model.model.norm.output_scale
    return states


@pytest.mark.parametrize("output_scale", [1.0, 0.25])
@pytest.mark.parametrize("extra", [None, torch.zeros(1, dtype=torch.long)])
def test_probe_reads_hf_hidden_states_across_layers_and_tokens(monkeypatch, extra, output_scale):
    """Without the env var nothing is wrapped. With it, the probe gets each packed sequence's HF hidden_states at its
    indices (the embeddings, a layer's output, the final normed state without a logit scale folded into the norm), in
    its order and without the padding, and
    pools over tokens; sequences without tokens to score are skipped and masked out. The embeddings are read before a
    compiled layer, and a checkpointed then compiled layer's output once per forward (a backward recompute would give
    other values), past the integer indices some layers also return."""
    model = make_model(extra, output_scale)
    model.model.layers[0].compile(backend="eager", fullgraph=True)
    model.model.layers[1] = checkpoint_wrapper(model.model.layers[1])
    model.model.layers[1].compile(backend="eager")
    monkeypatch.delenv("PRIME_ACTIVATION_PROBE", raising=False)
    assert setup_activation_probe(model, device="cpu") is None

    monkeypatch.setenv("PRIME_ACTIVATION_PROBE", f"{__name__}.AttentionPoolingProbe")
    score = setup_activation_probe(model, device="cpu")
    with set_checkpoint_early_stop(False):  # the recompute runs the whole checkpointed layer
        states = hidden_states(model, torch.randn(1, sum(LENGTHS), H, requires_grad=True))
        states[-1].sum().backward()
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)

    probe, states = AttentionPoolingProbe(), [state[0].detach() for state in states]
    expected = [probe(*(states[k][s:e] for k in probe.layers), mask=MASK[0, s:e]) for s, e in SPANS[:2]]
    assert stats.keys() == {"activation_probe/0", "activation_probe/1"}
    for k in range(2):
        values, mask, env_ids = stats[f"activation_probe/{k}"]
        torch.testing.assert_close(values[:2], torch.stack([e[k] for e in expected]))
        assert mask.tolist() == [True, True, False] and env_ids.tolist() == [0, 1, 0]


@pytest.mark.parametrize("layers", [[1, 0], [-3, -4]])  # negative indices wrap like HF hidden_states
def test_probe_scores_tokens_under_its_names(monkeypatch, layers):
    monkeypatch.setenv("PRIME_ACTIVATION_PROBE", f"{__name__}.TokenProbe")
    monkeypatch.setattr(TokenProbe, "layers", layers)
    model = make_model()
    score = setup_activation_probe(model, device="cpu")
    states = [state[0] for state in hidden_states(model, torch.randn(1, sum(LENGTHS), H))]
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)
    n = sum(LENGTHS) - PADDING
    expected = [TokenProbe()(states[1][s:e], states[0][s:e], mask=MASK[0, s:e]) for s, e in SPANS[:2]]
    for k, name in enumerate(TokenProbe.names):
        values, mask, env_ids = stats[f"activation_probe/{name}"]
        torch.testing.assert_close(values[:7], torch.cat(expected)[:, k])
        assert values.shape == (n,) and torch.equal(mask, MASK[0, :n]) and torch.equal(env_ids, ENV_IDS[:n])


def test_probe_rejects_bad_layers_outputs_and_layers_without_one_residual_stream(monkeypatch):
    monkeypatch.setenv("PRIME_ACTIVATION_PROBE", f"{__name__}.TokenProbe")
    for layers in ([4], [-5]):  # hidden_states of a 3-layer model has 4 entries
        monkeypatch.setattr(TokenProbe, "layers", layers)
        with pytest.raises(ValueError, match="layers"):
            setup_activation_probe(make_model(), device="cpu")

    monkeypatch.setattr(TokenProbe, "layers", [1, 0])
    for names, forward, match in [
        (["cosine"], TokenProbe.forward, "names"),
        (None, lambda self, first, embeddings, mask: first.sum(-1)[None], "returned"),  # [1, seq_len], not [seq_len, K]
    ]:
        monkeypatch.setattr(TokenProbe, "names", names)
        monkeypatch.setattr(TokenProbe, "forward", forward)
        model = make_model()
        score = setup_activation_probe(model, device="cpu")
        hidden_states(model, torch.randn(1, sum(LENGTHS), H))
        with pytest.raises(ValueError, match=match):
            score(LENGTHS, MASK, ENV_IDS, PADDING)

    monkeypatch.setattr(TokenProbe, "layers", [1])
    model = make_model(extra=torch.zeros(1, 5, 2, H))  # float states next to the residual, like block residuals
    setup_activation_probe(model, device="cpu")
    with pytest.raises(ValueError, match="residual stream"):
        hidden_states(model, torch.randn(1, 5, H))
