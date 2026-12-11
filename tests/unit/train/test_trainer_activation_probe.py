from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import set_checkpoint_early_stop

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig, check_probe_names
from prime_rl.trainer import activation_probe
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
    residual stream after the second layer, and scores the pooled state by cosine similarity to two directions: two
    unnamed scores per sequence."""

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


class ContextProbe(nn.Module):
    """Echoes each token's turn index and token id."""

    layers = [1]
    names = ["turn", "token"]

    def forward(self, hidden, mask, tokens, turns):
        return torch.stack([turns.float(), tokens.float()], dim=-1)


class NormProbe(nn.Module):
    """One unnamed score per sequence: the scaled mean norm of the written tokens' embeddings, under the probe's own
    name."""

    name = "norm"
    layers = [0]

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, embeddings, mask):
        return embeddings[mask].norm(dim=-1).mean() * self.scale


NORM_PROBE = NormProbe()


class HalfProbe(nn.Module):
    """A probe kept in bf16, which takes the activations in the model's own dtype."""

    layers = [1]

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(H, 1)
        nn.init.constant_(self.linear.weight, 0.5)
        nn.init.zeros_(self.linear.bias)
        self.linear.to(torch.bfloat16)

    def forward(self, hidden, mask):
        assert hidden.dtype == torch.bfloat16
        return self.linear(hidden[mask]).mean()


def probes(*paths: str, **names: str) -> list[ActivationProbeConfig]:
    return [ActivationProbeConfig(import_path=f"{__name__}.{path}", name=names.get(path)) for path in paths]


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
def test_probe_reads_hf_hidden_states_across_layers_and_tokens(extra, output_scale):
    """Without probes nothing is wrapped. With one, it gets each packed sequence's HF hidden_states at its indices (the
    embeddings, a layer's output, the final normed state without a logit scale folded into the norm), in its order
    and without the padding, and pools over tokens; sequences without tokens to score are skipped and masked out. The
    embeddings are read before a compiled layer, and a checkpointed then compiled layer's output once per forward (a
    backward recompute would give other values), past the integer indices some layers also return."""
    model = make_model(extra, output_scale)
    model.model.layers[0].compile(backend="eager", fullgraph=True)
    model.model.layers[1] = checkpoint_wrapper(model.model.layers[1])
    model.model.layers[1].compile(backend="eager")
    assert setup_activation_probe(model, [], device="cpu") is None

    score = setup_activation_probe(model, probes("AttentionPoolingProbe"), device="cpu")
    with set_checkpoint_early_stop(False):  # the recompute runs the whole checkpointed layer
        states = hidden_states(model, torch.randn(1, sum(LENGTHS), H, requires_grad=True))
        states[-1].sum().backward()
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)

    probe, states = AttentionPoolingProbe(), [state[0].detach() for state in states]
    expected = [probe(*(states[k][s:e] for k in probe.layers), mask=MASK[0, s:e]) for s, e in SPANS[:2]]
    assert stats.keys() == {"activation_probe/AttentionPoolingProbe/0", "activation_probe/AttentionPoolingProbe/1"}
    for k in range(2):
        values, mask, env_ids = stats[f"activation_probe/AttentionPoolingProbe/{k}"]
        torch.testing.assert_close(values[:2], torch.stack([e[k] for e in expected]))
        assert mask.tolist() == [True, True, False] and env_ids.tolist() == [0, 1, 0]


@pytest.mark.parametrize("layers", [[1, 0], [-3, -4]])  # negative indices wrap like HF hidden_states
def test_probe_scores_tokens_under_its_names(monkeypatch, layers):
    monkeypatch.setattr(TokenProbe, "layers", layers)
    model = make_model()
    score = setup_activation_probe(model, probes("TokenProbe"), device="cpu")
    states = [state[0] for state in hidden_states(model, torch.randn(1, sum(LENGTHS), H))]
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)
    n = sum(LENGTHS) - PADDING
    expected = [TokenProbe()(states[1][s:e], states[0][s:e], mask=MASK[0, s:e]) for s, e in SPANS[:2]]
    for k, name in enumerate(TokenProbe.names):
        values, mask, env_ids = stats[f"activation_probe/TokenProbe/{name}"]
        torch.testing.assert_close(values[:7], torch.cat(expected)[:, k])
        assert values.shape == (n,) and torch.equal(mask, MASK[0, :n]) and torch.equal(env_ids, ENV_IDS[:n])


@pytest.mark.parametrize("with_staleness", [True, False])
@pytest.mark.parametrize("var_keyword", [False, True])
def test_probe_gets_tokens_and_turns_if_it_takes_them(monkeypatch, with_staleness, var_keyword):
    """A turn ends with the last token of a reply the model sampled, and restarts at 0 in each packed sequence.
    Staleness marks every sampled token, so a stale reply that the loss mask drops still ends a turn; a sequence
    without staleness (its -1 fill) falls back to the loss mask. Padding is trimmed from tokens and turns alike."""
    if var_keyword:

        def forward(self, hidden, **context):
            return torch.stack([context["turns"].float(), context["tokens"].float()], dim=-1)

        monkeypatch.setattr(ContextProbe, "forward", forward)
    model = make_model()
    score = setup_activation_probe(model, probes("ContextProbe"), device="cpu")
    hidden_states(model, torch.randn(1, 13, H))
    # Sequence 0 (8 tokens): two replies, the second stale. Sequence 1 (5 tokens, the last one padding): no staleness.
    mask = torch.tensor([[False, True, True, False, False, False, False, False, False, True, False, True, False]])
    staleness = torch.tensor([[-1, 0, 0, -1, -1, 2, 2, -1, -1, -1, -1, -1, -1]], dtype=torch.int16)
    stats = score(
        [8, 5],
        mask,
        torch.zeros(13, dtype=torch.long),
        padding=1,
        input_ids=torch.arange(100, 113)[None],
        staleness=staleness if with_staleness else None,
    )
    first = [0, 0, 0, 1, 1, 1, 1, 2] if with_staleness else [0, 0, 0, 1, 1, 1, 1, 1]
    assert stats["activation_probe/ContextProbe/turn"][0].tolist() == [*first, 0, 0, 1, 1]
    assert stats["activation_probe/ContextProbe/token"][0].tolist() == list(range(100, 112))


def test_several_probes_share_reads_and_get_distinct_names(monkeypatch):
    """Each probe is keyed by its entry's name, else its own ``name``, else its class name; a single unnamed output is
    the probe's own key. Each hidden state is read once however many probes read it, and each probe is scored on its
    own. Colliding names are rejected."""
    wraps = []
    read_around = activation_probe.read_around
    monkeypatch.setattr(
        activation_probe, "read_around", lambda *args, **kwargs: wraps.append(1) or read_around(*args, **kwargs)
    )
    model = make_model()
    score = setup_activation_probe(
        model, probes("AttentionPoolingProbe", "TokenProbe", "NormProbe", TokenProbe="tok"), device="cpu"
    )
    assert len(wraps) == 4  # hidden_states[0] (read by all three), [1], [2] and [3]
    states = [state[0] for state in hidden_states(model, torch.randn(1, sum(LENGTHS), H))]
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)
    assert stats.keys() == {
        "activation_probe/AttentionPoolingProbe/0",
        "activation_probe/AttentionPoolingProbe/1",
        "activation_probe/tok/cosine",
        "activation_probe/tok/update",
        "activation_probe/norm",
    }
    values, mask, _ = stats["activation_probe/norm"]
    torch.testing.assert_close(
        values[:2], torch.stack([NormProbe()(states[0][s:e], mask=MASK[0, s:e]) for s, e in SPANS[:2]])
    )
    assert mask.tolist() == [True, True, False]
    values, mask, _ = stats["activation_probe/tok/cosine"]
    expected = torch.cat([TokenProbe()(states[1][s:e], states[0][s:e], mask=MASK[0, s:e]) for s, e in SPANS[:2]])
    torch.testing.assert_close(values[:7], expected[:, 0])
    assert torch.equal(mask, MASK[0, : sum(LENGTHS) - PADDING])

    with pytest.raises(ValueError, match="collide"):
        setup_activation_probe(
            make_model(), probes("NormProbe", "AttentionPoolingProbe", AttentionPoolingProbe="norm"), device="cpu"
        )


def test_probe_gets_activations_in_the_models_dtype_and_keeps_its_own():
    model = make_model().to(torch.bfloat16)
    score = setup_activation_probe(model, probes("HalfProbe"), device="cpu")
    states = [state[0] for state in hidden_states(model, torch.randn(1, sum(LENGTHS), H, dtype=torch.bfloat16))]
    values, _, _ = score(LENGTHS, MASK, ENV_IDS, PADDING)["activation_probe/HalfProbe"]
    expected = torch.stack([HalfProbe()(states[1][s:e], mask=MASK[0, s:e]) for s, e in SPANS[:2]]).float()
    torch.testing.assert_close(values[:2], expected)


def test_probe_entries_pass_kwargs_to_the_probe_builder():
    """The same probe runs twice, built with different kwargs under distinct names; an instance takes no kwargs."""
    model = make_model()
    config = ActivationProbeConfig(import_path=f"{__name__}.NormProbe", name="norm2", kwargs={"scale": 2.0})
    score = setup_activation_probe(model, [*probes("NormProbe"), config], device="cpu")
    hidden_states(model, torch.randn(1, sum(LENGTHS), H))
    stats = score(LENGTHS, MASK, ENV_IDS, PADDING)
    torch.testing.assert_close(stats["activation_probe/norm2"][0], 2 * stats["activation_probe/norm"][0])

    instance = ActivationProbeConfig(import_path=f"{__name__}.NORM_PROBE", kwargs={"scale": 2.0})
    with pytest.raises(ValueError, match="takes no kwargs"):
        setup_activation_probe(make_model(), [instance], device="cpu")


def test_probe_configs_reject_names_that_would_collide():
    with pytest.raises(ValidationError):
        ActivationProbeConfig(import_path="my_probes.RefusalProbe", name="a/b")
    with pytest.raises(ValueError, match="collide"):
        check_probe_names(probes("NormProbe", "NormProbe"))
    other = ActivationProbeConfig(import_path=f"{__name__}.NormProbe", name="other")
    check_probe_names([other, *probes("NormProbe")])  # the same probe twice under distinct names is fine


def test_probe_rejects_bad_layers_outputs_and_layers_without_one_residual_stream(monkeypatch):
    for layers in ([4], [-5]):  # hidden_states of a 3-layer model has 4 entries
        monkeypatch.setattr(TokenProbe, "layers", layers)
        with pytest.raises(ValueError, match="layers"):
            setup_activation_probe(make_model(), probes("TokenProbe"), device="cpu")

    monkeypatch.setattr(TokenProbe, "layers", [1, 0])
    for names, forward, match in [
        (["cosine"], TokenProbe.forward, "names"),
        (None, lambda self, first, embeddings, mask: first.sum(-1)[None], "returned"),  # [1, seq_len], not [seq_len, K]
    ]:
        monkeypatch.setattr(TokenProbe, "names", names)
        monkeypatch.setattr(TokenProbe, "forward", forward)
        model = make_model()
        score = setup_activation_probe(model, probes("TokenProbe"), device="cpu")
        hidden_states(model, torch.randn(1, sum(LENGTHS), H))
        with pytest.raises(ValueError, match=match):
            score(LENGTHS, MASK, ENV_IDS, PADDING)

    monkeypatch.setattr(TokenProbe, "layers", [1])
    model = make_model(extra=torch.zeros(1, 5, 2, H))  # float states next to the residual, like block residuals
    setup_activation_probe(model, probes("TokenProbe"), device="cpu")
    with pytest.raises(ValueError, match="residual stream"):
        hidden_states(model, torch.randn(1, 5, H))
