import torch

from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.kimi_linear import KimiLinearConfig, KimiLinearForCausalLM


def test_config_and_checkpoint_roundtrip():
    config = KimiLinearConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        linear_attn_config={
            "kda_layers": [1],
            "full_attn_layers": [2],
            "num_heads": 2,
            "head_dim": 8,
            "short_conv_kernel_size": 4,
        },
        num_experts=4,
        num_experts_per_token=2,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
    )
    restored = KimiLinearConfig.from_dict(config.to_dict())
    assert restored.layer_types == ["linear_attention", "full_attention"]
    assert restored.mlp_layer_types == ["dense", "sparse"]
    model = KimiLinearForCausalLM(restored)
    model.init_buffers_post_meta()
    original = {
        name: torch.randn_like(value) if value.is_floating_point() else value.clone()
        for name, value in model.state_dict().items()
    }
    converted = dict(original)
    operations = model.conversion_chain(restored)
    apply_prime_to_hf(converted, operations)
    assert model.is_hf_state_dict(converted) and not model.is_prime_state_dict(converted)
    assert converted["model.layers.0.self_attn.A_log"].shape == (1, 1, 2, 1)
    assert "model.layers.0.self_attn.dt_bias" in converted
    assert "model.layers.1.block_sparse_moe.gate.e_score_correction_bias" in converted
    assert "model.layers.1.block_sparse_moe.experts.3.w2.weight" in converted
    assert "model.layers.1.block_sparse_moe.shared_experts.down_proj.weight" in converted
    apply_hf_to_prime(converted, operations)
    assert converted.keys() == original.keys()
    for name, value in original.items():
        torch.testing.assert_close(converted[name], value, rtol=0, atol=0)
