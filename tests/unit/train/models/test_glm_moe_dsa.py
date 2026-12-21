import math

import pytest

from prime_rl.trainer.models.glm_moe_dsa.sparse_mla_attention import GlmMoeDsaAttention, SparseMlaAttentionArgs

YARN = {
    "rope_type": "yarn",
    "rope_theta": 10000.0,
    "factor": 40.0,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


def _attention(rope_parameters):
    return GlmMoeDsaAttention(
        SparseMlaAttentionArgs(
            hidden_size=256,
            num_attention_heads=2,
            kv_lora_rank=64,
            q_lora_rank=64,
            qk_rope_head_dim=64,
            qk_nope_head_dim=192,
            qk_head_dim=256,
            v_head_dim=64,
            attention_bias=False,
            rms_norm_eps=1e-5,
            index_n_heads=2,
            index_head_dim=128,
            index_topk=128,
            dsa_backend="tilelang",
            rope_parameters=rope_parameters,
        )
    )


def test_yarn_mscale_scales_softmax():
    # HF GlmMoeDsaAttention scaling for this config is 0.11711588794328916.
    expected = 256**-0.5 * (0.1 * math.log(40.0) + 1.0) ** 2
    assert _attention(YARN).scaling == pytest.approx(expected)
    assert _attention(YARN).scaling == pytest.approx(0.11711588794328916)


@pytest.mark.parametrize(
    "rope_parameters",
    [None, {"rope_type": "default", "rope_theta": 1000000.0}, {**YARN, "mscale_all_dim": 0.0}],
)
def test_no_mscale_keeps_base_scaling(rope_parameters):
    assert _attention(rope_parameters).scaling == pytest.approx(256**-0.5)
