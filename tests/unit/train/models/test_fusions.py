import copy

import torch
from torch import nn

from prime_rl.trainer.models.fusions import (
    apply_model_fusions,
    get_model_packed_parameters,
    join_loaded_optimizer_state_for_runtime,
    split_packed_optimizer_state_for_checkpoint,
)
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.moe import GroupedExperts

NUM_EXPERTS, DIM, HIDDEN = 4, 16, 24
NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 4, 2, 8


def build_experts(expert_type="gated"):
    experts = GroupedExperts(dim=DIM, hidden_dim=HIDDEN, num_experts=NUM_EXPERTS, expert_type=expert_type)
    for parameter in experts.parameters():
        nn.init.normal_(parameter)
    return experts


def build_attention(attention_bias=True):
    config = AttentionConfig(
        hidden_size=DIM,
        head_dim=HEAD_DIM,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        is_causal=True,
        attention_bias=attention_bias,
        use_qk_norm=False,
        rms_norm_eps=1e-6,
    )
    attention = FlashAttention(config)
    for parameter in attention.parameters():
        nn.init.normal_(parameter)
    return attention


def assert_state_dict_stays_canonical(unfused, fusion):
    """Packing a module must not change what its state dict contains, or how it loads."""
    fused = copy.deepcopy(unfused)
    apply_model_fusions(fused, [fusion])
    expected = unfused.state_dict()

    assert set(fused.state_dict()) == set(expected)
    for name, tensor in expected.items():
        assert torch.equal(fused.state_dict()[name], tensor), name

    reloaded = copy.deepcopy(unfused)
    apply_model_fusions(reloaded, [fusion])
    reloaded.load_state_dict(expected)
    for packed_info, reloaded_info in zip(get_model_packed_parameters(fused), get_model_packed_parameters(reloaded)):
        assert torch.equal(reloaded_info.parameter, packed_info.parameter), packed_info.fqn
    return fused


def test_gate_up_packs_the_output_dimension():
    fused = assert_state_dict_stays_canonical(build_experts(), "gate_up")

    (packed_info,) = get_model_packed_parameters(fused)
    assert packed_info.fqn == "gate_up_proj"
    assert packed_info.logical_fqns == ("gate_proj", "up_proj")
    assert packed_info.parameter.shape == (NUM_EXPERTS, 2 * HIDDEN, DIM)
    assert packed_info.spec.muon_matrix_partitions(packed_info.parameter) == (HIDDEN, HIDDEN)
    assert fused.gate_proj is None and fused.up_proj is None


def test_fp8_momentum_scales_split_and_pack_with_their_parameter():
    """An FP8 momentum's block scales (the parameter's shape but the last dim) split along the packing dim too."""
    fused = copy.deepcopy(build_experts())
    apply_model_fusions(fused, ["gate_up"])
    values = torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM).to(torch.float8_e4m3fn)
    scales = torch.rand(NUM_EXPERTS, 2 * HIDDEN, 1)
    runtime = {
        "state": {"gate_up_proj": {"momentum_fp8": values, "momentum_scale": scales.clone()}},
        "param_groups": [{"params": ["gate_up_proj"]}],
    }
    checkpoint = split_packed_optimizer_state_for_checkpoint(fused, runtime)
    for fqn, rows in (("gate_proj", slice(0, HIDDEN)), ("up_proj", slice(HIDDEN, None))):
        assert torch.equal(checkpoint["state"][fqn]["momentum_scale"], scales[:, rows])
        assert torch.equal(
            checkpoint["state"][fqn]["momentum_fp8"].view(torch.uint8), values[:, rows].view(torch.uint8)
        )
    # The logical entries alias the packed state: the load writes into a fresh one
    runtime["state"]["gate_up_proj"]["momentum_scale"] = torch.zeros_like(scales)
    join_loaded_optimizer_state_for_runtime(fused, checkpoint, runtime)
    assert torch.equal(runtime["state"]["gate_up_proj"]["momentum_scale"], scales)


def test_qkv_packs_weights_and_biases():
    fused = assert_state_dict_stays_canonical(build_attention(), "qkv")

    weight, bias = get_model_packed_parameters(fused)
    query_size, key_size = NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
    assert weight.fqn == "qkv_proj.weight"
    assert weight.logical_fqns == ("q_proj.weight", "k_proj.weight", "v_proj.weight")
    assert weight.parameter.shape == (query_size + 2 * key_size, DIM)
    assert weight.spec.muon_matrix_partitions(weight.parameter) == (query_size, key_size, key_size)

    assert bias.fqn == "qkv_proj.bias"
    assert bias.logical_fqns == ("q_proj.bias", "k_proj.bias", "v_proj.bias")
    # A one-dimensional parameter has no output dimension to partition
    assert bias.spec.muon_matrix_partitions(bias.parameter) is None


def test_qkv_without_bias_packs_only_weights():
    fused = assert_state_dict_stays_canonical(build_attention(attention_bias=False), "qkv")
    assert [packed_info.fqn for packed_info in get_model_packed_parameters(fused)] == ["qkv_proj.weight"]


def test_qkv_projections_match_the_unpacked_ones():
    unfused = build_attention()
    fused = copy.deepcopy(unfused)
    apply_model_fusions(fused, ["qkv"])

    hidden_states = torch.randn(1, 8, DIM)
    for fused_projection, unfused_projection in zip(
        fused.project_qkv(hidden_states), unfused.project_qkv(hidden_states)
    ):
        assert torch.equal(fused_projection, unfused_projection)


def test_unsupported_fusions_are_skipped():
    assert apply_model_fusions(build_experts(), ["qkv"]) == {}
    assert apply_model_fusions(build_experts(expert_type="non_gated"), ["gate_up"]) == {}
