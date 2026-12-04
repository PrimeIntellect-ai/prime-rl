import pytest
import torch

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import load_dcp_from_hf
from prime_rl.trainer.models.laguna.configuration_laguna import LagunaConfig
from prime_rl.trainer.models.laguna.modeling_laguna import LagunaForCausalLM
from prime_rl.utils.weights import convert_checkpoint_by_layer, load_state_dict, save_state_dict


@pytest.fixture
def model() -> LagunaForCausalLM:
    config = LagunaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts_per_tok=2,
        num_experts=4,
        sliding_window=None,
        layer_types=["full_attention", "full_attention"],
    )
    with torch.device("meta"):
        return LagunaForCausalLM(config)


@pytest.mark.gpu
def test_load_dcp_from_hf_keeps_checkpoint_selection_bias(model, tmp_path, monkeypatch):
    """Checkpoint values for the persistent selection bias must survive loading."""
    expected = torch.tensor([0.1, 0.2, 0.3, 0.4])

    def fake_dcp_load(state_dict, storage_reader=None, process_group=None):
        buffer = state_dict["model.layers.1.mlp.router.selection_bias"]
        buffer.copy_(expected.to(device=buffer.device, dtype=buffer.dtype))

    monkeypatch.setattr("prime_rl.trainer.model.dcp_load", fake_dcp_load)
    monkeypatch.setattr("prime_rl.trainer.model.load_state_dict_keys", lambda path: model.state_dict().keys())
    monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr("prime_rl.trainer.model.wait_for_master", lambda *args, **kwargs: None)
    monkeypatch.setattr("prime_rl.trainer.model.get_dcp_group", lambda: None)

    load_dcp_from_hf(model, TrainerModelConfig(name=str(tmp_path)))

    selection_bias = model.model.layers[1].mlp.router.selection_bias
    torch.testing.assert_close(selection_bias.cpu(), expected.to(selection_bias.dtype))


def test_convert_checkpoint_by_layer_matches_whole_checkpoint(model, tmp_path):
    """Converting an HF checkpoint layer by layer writes the same PrimeRL weights as converting it whole."""
    torch.manual_seed(0)
    state_dict = {
        key: torch.randn(tensor.shape) for key, tensor in model.state_dict().items() if tensor.is_floating_point()
    }
    save_state_dict(model.convert_to_hf(state_dict), tmp_path / "hf")
    expected = model.convert_to_prime(load_state_dict(tmp_path / "hf"))

    convert_checkpoint_by_layer(tmp_path / "hf", tmp_path / "prime", model.convert_to_prime)

    converted = load_state_dict(tmp_path / "prime")
    assert converted.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(converted[key], tensor), key
