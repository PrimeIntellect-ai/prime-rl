"""Regression test: Laguna HF->prime conversion gives experts.e_score_correction_bias precedence over gate."""

from types import SimpleNamespace

import torch

from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.laguna.converting_laguna import conversion_chain


def test_laguna_conversion_prefers_experts_bias_when_both_keys_present():
    """When both experts and gate bias keys are present, experts must win and gate must be dropped."""
    ops = conversion_chain(SimpleNamespace(num_hidden_layers=1))
    sd_both = {
        "model.layers.0.mlp.experts.e_score_correction_bias": torch.tensor([1.0, 2.0]),
        "model.layers.0.mlp.gate.e_score_correction_bias": torch.tensor([9.0, 9.0]),
    }
    out_both = apply_hf_to_prime(sd_both, ops)
    torch.testing.assert_close(out_both["model.layers.0.mlp.router.selection_bias"], torch.tensor([1.0, 2.0]))
    assert "model.layers.0.mlp.gate.e_score_correction_bias" not in out_both

    back_both = apply_prime_to_hf(dict(out_both), ops)
    torch.testing.assert_close(
        back_both["model.layers.0.mlp.experts.e_score_correction_bias"], torch.tensor([1.0, 2.0])
    )
    assert "model.layers.0.mlp.gate.e_score_correction_bias" not in back_both

    sd_gate = {"model.layers.0.mlp.gate.e_score_correction_bias": torch.tensor([3.0, 4.0])}
    out_gate = apply_hf_to_prime(sd_gate, ops)
    torch.testing.assert_close(out_gate["model.layers.0.mlp.router.selection_bias"], torch.tensor([3.0, 4.0]))
