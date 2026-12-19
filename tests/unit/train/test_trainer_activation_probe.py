from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig, check_probe_names
from prime_rl.trainer.activation_probe import setup_activation_probe

H = 8
# Three packed sequences; the last has an empty mask and ends with one padding token counted in its length
LENGTHS, PADDING = [3, 4, 3], 1
SPANS = [(0, 3), (3, 7), (7, 9)]
MASK = torch.tensor([[False, True, True, False, True, False, True, False, False, False]])
TOKENS = torch.arange(100, 110)[None]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(H, H)

    def forward(self, hidden_states):
        return hidden_states + self.linear(hidden_states).tanh()


class AttentionPoolingProbe(nn.Module):
    """Attention-pools hidden states -1 and 2 over the tokens in ``mask``, with attention weights from hidden state 0:
    two unnamed cosine scores per sample."""

    layers = [-1, 0, 2]

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.register_buffer("query", torch.randn(H, generator=generator))
        self.register_buffer("directions", torch.randn(2, H, generator=generator))

    def forward(self, hidden_states, tokens, mask):
        assert hidden_states[1] is None, "only the probe's layers are kept"
        weights = (hidden_states[0] @ self.query).masked_fill(~mask, -torch.inf).softmax(0)
        pooled = weights @ (hidden_states[-1] - 0.5 * hidden_states[2])
        return F.normalize(pooled, dim=-1) @ F.normalize(self.directions, dim=-1).T


class TokenProbe(nn.Module):
    """Two named scores per token: a cosine similarity and the first layer's update norm."""

    layers = [1, 0]
    names = ["cosine", "update"]

    def forward(self, hidden_states, tokens, mask):
        first, embeddings = hidden_states[1], hidden_states[0]
        return torch.stack([F.cosine_similarity(first, torch.ones(H), dim=-1), (first - embeddings).norm(dim=-1)], -1)


class EchoProbe(nn.Module):
    """Echoes each token's id and mask."""

    layers = [1]
    names = ["token", "mask"]

    def forward(self, hidden_states, tokens, mask):
        return torch.stack([tokens.float(), mask.float()], dim=-1)


class NormProbe(nn.Module):
    """One unnamed score per sample: the scaled mean norm of the masked embeddings."""

    layers = [0]

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, hidden_states, tokens, mask):
        return hidden_states[0][mask].norm(dim=-1).mean() * self.scale


class HalfProbe(nn.Module):
    """A bf16 probe, which gets the bf16 model's activations as they are."""

    layers = [1]

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(H, 1, bias=False)
        nn.init.constant_(self.linear.weight, 0.5)
        self.linear.to(torch.bfloat16)

    def forward(self, hidden_states, tokens, mask):
        assert hidden_states[1].dtype == torch.bfloat16
        return self.linear(hidden_states[1][mask]).mean()


def probes(*paths: str, **names: str) -> list[ActivationProbeConfig]:
    return [ActivationProbeConfig(import_path=f"{__name__}.{path}", name=names.get(path)) for path in paths]


def make_model() -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.config = SimpleNamespace(hidden_size=H)
    model.model.layers = nn.ModuleList(Layer() for _ in range(3))
    model.model.norm = nn.LayerNorm(H)
    model.lm_head = nn.Linear(H, 5, bias=False)
    return model


def hidden_states(model: nn.Module, embeddings: torch.Tensor) -> list[torch.Tensor]:
    """Run the model and return what HF ``output_hidden_states`` would."""
    states = [embeddings]
    for layer in model.model.layers:
        states.append(layer(states[-1]))
    states[-1] = model.model.norm(states[-1])
    model.lm_head(states[-1])
    return states


def expected(probe: nn.Module, states: list[torch.Tensor]) -> list[torch.Tensor]:
    """The probe applied to each sample's HF-style hidden states."""
    kept = {range(len(states))[k] for k in probe.layers}
    return [
        probe(
            tuple(h[0, s:e].detach() if k in kept else None for k, h in enumerate(states)), TOKENS[0, s:e], MASK[0, s:e]
        )
        for s, e in SPANS
    ]


def test_probe_reads_hf_hidden_states_across_layers_and_tokens():
    """Each sample gets HF-style hidden states at the probe's layers without padding, also through compiled and
    checkpointed layers; samples with an empty mask are not counted."""
    model = make_model()
    model.model.layers[0].compile(backend="eager", fullgraph=True)
    model.model.layers[1] = checkpoint_wrapper(model.model.layers[1])
    model.model.layers[1].compile(backend="eager")
    assert setup_activation_probe(model, [], device="cpu") is None

    score = setup_activation_probe(model, probes("AttentionPoolingProbe"), device="cpu")
    states = hidden_states(model, torch.randn(1, sum(LENGTHS), H, requires_grad=True))
    states[-1].sum().backward()
    stats = score(LENGTHS, MASK, TOKENS, PADDING)

    reference = expected(AttentionPoolingProbe(), states)
    assert stats.keys() == {"activation_probe/AttentionPoolingProbe/0", "activation_probe/AttentionPoolingProbe/1"}
    for k in range(2):
        values, mask = stats[f"activation_probe/AttentionPoolingProbe/{k}"]
        torch.testing.assert_close(values[:2], torch.stack([r[k] for r in reference[:2]]))
        assert mask.tolist() == [True, True, False]


@pytest.mark.parametrize("layers", [[1, 0], [-3, -4]])  # negative indices wrap like HF hidden_states
def test_probe_scores_tokens_under_its_names(monkeypatch, layers):
    monkeypatch.setattr(TokenProbe, "layers", layers)
    model = make_model()
    score = setup_activation_probe(model, probes("TokenProbe"), device="cpu")
    states = hidden_states(model, torch.randn(1, sum(LENGTHS), H))
    stats = score(LENGTHS, MASK, TOKENS, PADDING)
    for k, name in enumerate(TokenProbe.names):
        values, mask = stats[f"activation_probe/TokenProbe/{name}"]
        torch.testing.assert_close(values, torch.cat(expected(TokenProbe(), states))[:, k])
        assert torch.equal(mask, MASK[0, :9])


def test_probe_gets_each_samples_tokens_and_mask():
    model = make_model()
    score = setup_activation_probe(model, probes("EchoProbe"), device="cpu")
    hidden_states(model, torch.randn(1, sum(LENGTHS), H))
    stats = score(LENGTHS, MASK, TOKENS, PADDING)
    assert stats["activation_probe/EchoProbe/token"][0].tolist() == TOKENS[0, :9].tolist()  # the padding is trimmed
    assert stats["activation_probe/EchoProbe/mask"][0].tolist() == MASK[0, :9].float().tolist()


def test_several_probes_run_under_their_names_with_their_kwargs():
    model = make_model()
    doubled = ActivationProbeConfig(import_path=f"{__name__}.NormProbe", name="norm2", kwargs={"scale": 2.0})
    configs = [*probes("AttentionPoolingProbe", "TokenProbe", "NormProbe", TokenProbe="tok"), doubled]
    score = setup_activation_probe(model, configs, device="cpu")
    states = hidden_states(model, torch.randn(1, sum(LENGTHS), H))
    stats = score(LENGTHS, MASK, TOKENS, PADDING)
    assert stats.keys() == {
        "activation_probe/AttentionPoolingProbe/0",
        "activation_probe/AttentionPoolingProbe/1",
        "activation_probe/tok/cosine",
        "activation_probe/tok/update",
        "activation_probe/NormProbe",
        "activation_probe/norm2",
    }
    values, _ = stats["activation_probe/NormProbe"]
    torch.testing.assert_close(values[:2], torch.stack(expected(NormProbe(), states)[:2]))
    torch.testing.assert_close(stats["activation_probe/norm2"][0][:2], 2 * values[:2])


def test_probe_gets_activations_in_the_models_dtype():
    model = make_model().to(torch.bfloat16)
    score = setup_activation_probe(model, probes("HalfProbe"), device="cpu")
    states = hidden_states(model, torch.randn(1, sum(LENGTHS), H, dtype=torch.bfloat16))
    values, _ = score(LENGTHS, MASK, TOKENS, PADDING)["activation_probe/HalfProbe"]
    torch.testing.assert_close(values[:2], torch.stack(expected(HalfProbe(), states)[:2]).float())


def test_probe_configs_reject_colliding_names():
    with pytest.raises(ValueError, match="collide"):
        check_probe_names(probes("NormProbe", "NormProbe"))
    with pytest.raises(ValueError, match="collide"):
        check_probe_names([ActivationProbeConfig(import_path="a.Probe"), ActivationProbeConfig(import_path="b.Probe")])
    check_probe_names([*probes("NormProbe"), ActivationProbeConfig(import_path="a.NormProbe", name="other")])
