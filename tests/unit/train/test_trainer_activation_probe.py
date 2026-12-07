import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from prime_rl.trainer.activation_probe import setup_activation_probe


def test_probe_scores_the_lm_head_input_outside_autograd(tmp_path, monkeypatch):
    """Without the env var nothing is hooked; with it, each LM-head call leaves hidden @ W.T + b with no grad, an
    [H] weight is one probe, and a weight that does not read the hidden size is rejected."""
    model = nn.Module()
    model.lm_head = nn.Linear(8, 16, bias=False)
    monkeypatch.delenv("PRIME_ACTIVATION_PROBE_PATH", raising=False)
    assert setup_activation_probe(model, device="cpu") is None

    weight, bias = torch.randn(8), torch.randn(1)
    save_file({"weight": weight, "bias": bias}, str(tmp_path / "probe.safetensors"))
    monkeypatch.setenv("PRIME_ACTIVATION_PROBE_PATH", str(tmp_path / "probe.safetensors"))
    probe = setup_activation_probe(model, device="cpu")
    hidden = torch.randn(1, 5, 8, requires_grad=True)
    model.lm_head(hidden)
    torch.testing.assert_close(probe["scores"], (hidden @ weight + bias)[..., None])
    assert not probe["scores"].requires_grad

    model.lm_head = nn.Linear(4, 16, bias=False)
    with pytest.raises(ValueError, match="hidden size"):
        setup_activation_probe(model, device="cpu")
