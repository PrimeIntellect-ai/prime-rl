"""Merging a LoRA adapter into its base weights reproduces the adapted forward, whatever the weight's sharding."""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.lora import apply_lora_to_model, merge_adapter, policy_state_dict
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.lora import LoRAGptOssGroupedExperts, LoRALinear
from prime_rl.trainer.models.layers.lora.base import merge_lora_weight
from prime_rl.trainer.models.layers.moe import GroupedExperts

TOLERANCES = {"rtol": 1e-4, "atol": 1e-4}


def _randomized(module: nn.Module) -> nn.Module:
    """A fresh adapter has B = 0, under which any merge looks right."""
    torch.manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            param.normal_()
    return module


@torch.no_grad()
def test_linear_merge_matches_forward():
    lora = _randomized(LoRALinear(nn.Linear(16, 24), rank=4, alpha=8.0))
    x = torch.randn(5, 16)
    merged = lora.merged_weights()["weight"]
    torch.testing.assert_close(nn.functional.linear(x, merged, lora.base_layer.bias), lora(x), **TOLERANCES)


@torch.no_grad()
def test_gpt_oss_merge_splits_the_interleaved_gate_up_adapter():
    lora = _randomized(LoRAGptOssGroupedExperts(GroupedExperts(16, 8, 3, bias=True), rank=8, alpha=16.0))
    base, merged = lora.base_layer, lora.merged_weights()
    x = torch.randn(5, 16)
    for expert in range(3):
        gate_up = lora.scaling * (x @ lora.gate_up_lora_A[expert].T @ lora.gate_up_lora_B[expert].T)
        for proj, rows in (("gate_proj", slice(0, None, 2)), ("up_proj", slice(1, None, 2))):
            expected = x @ getattr(base, proj)[expert].T + gate_up[:, rows]
            torch.testing.assert_close(x @ merged[proj][expert].T, expected, **TOLERANCES)


@torch.no_grad()
def test_policy_state_dict_serves_merged_weights_under_the_base_names():
    model = nn.ModuleDict({"q_proj": nn.Linear(16, 16), "o_proj": nn.Linear(16, 16)})
    base_keys = model.state_dict().keys()
    apply_lora_to_model(model, LoRAConfig(rank=4, alpha=8.0, target_modules=["q_proj"]))
    model.q_proj.lora_B.normal_()

    state_dict = policy_state_dict(model)

    assert state_dict.keys() == base_keys
    assert torch.equal(state_dict["q_proj.weight"], model.q_proj.merged_weights()["weight"])


def _sharded_worker(rank: int, world_size: int, tmp_dir: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/process_group", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        torch.manual_seed(0)
        # Uneven rows (3, 3, 3, 1), a single-row weight FSDP splits by column, experts with an empty shard
        for shape, placement in (((10, 16), Shard(0)), ((1, 16), Shard(1)), ((6, 8, 16), Shard(0))):
            *experts, out_features, in_features = shape
            weight = torch.randn(shape)
            lora_A, lora_B = torch.randn(*experts, 4, in_features), torch.randn(*experts, out_features, 4)
            merged = merge_lora_weight(
                distribute_tensor(weight, mesh, [placement]),
                distribute_tensor(lora_A, mesh, [Shard(0)]),
                distribute_tensor(lora_B, mesh, [Shard(0)]),
                2.0,
            )
            torch.testing.assert_close(merged.full_tensor(), merge_lora_weight(weight, lora_A, lora_B, 2.0))
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def test_merge_adapter_merges_a_checkpointed_adapter_into_a_model_without_lora():
    """An adapter as a checkpoint holds it merges into the base layers of a model, linear and grouped experts alike,
    the way the adapted modules merge it themselves."""

    def model() -> nn.Module:
        torch.manual_seed(0)
        module = nn.Module()
        module.q_proj = nn.Linear(16, 16)
        module.experts = GroupedExperts(16, 16, 4, expert_type="non_gated", activation="relu2")
        return module

    adapted = model()
    apply_lora_to_model(adapted, LoRAConfig(rank=8, alpha=4.0, target_modules=["q_proj", "experts"]))
    _randomized(adapted)
    adapter = {key: value for key, value in adapted.state_dict().items() if "lora_" in key}
    plain = model()
    plain.load_state_dict({key: value for key, value in adapted.state_dict().items() if "lora_" not in key})

    merge_adapter(plain, adapter, scaling=adapted.q_proj.scaling)

    expected = {f"q_proj.{key}": value for key, value in adapted.q_proj.merged_weights().items()}
    expected |= {f"experts.{key}": value for key, value in adapted.experts.merged_weights().items()}
    for name, weight in expected.items():
        torch.testing.assert_close(plain.get_parameter(name), weight, rtol=0, atol=0)


@torch.no_grad()
def test_merge_adapter_reaches_fused_projections():
    """A full run fuses q/k/v into one parameter at runtime; an adapter on the unfused projections still merges."""

    def attention() -> nn.Module:
        torch.manual_seed(0)
        config = AttentionConfig(
            hidden_size=16,
            head_dim=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            is_causal=True,
            attention_bias=False,
            use_qk_norm=False,
            rms_norm_eps=1e-6,
        )
        return _randomized(FlashAttention(config))

    adapted = attention()
    apply_lora_to_model(adapted, LoRAConfig(rank=8, alpha=4.0, target_modules=["q_proj", "k_proj", "v_proj"]))
    _randomized(adapted)
    adapter = {key: value for key, value in adapted.state_dict().items() if "lora_" in key}
    fused = attention()
    apply_model_fusions(fused, ["qkv"])
    fused.load_state_dict({key: value for key, value in adapted.state_dict().items() if "lora_" not in key})

    merge_adapter(fused, adapter, scaling=adapted.q_proj.scaling)

    for proj in ("q_proj", "k_proj", "v_proj"):
        merged = getattr(adapted, proj).merged_weights()["weight"]
        torch.testing.assert_close(fused.state_dict()[f"{proj}.weight"], merged, rtol=0, atol=0)


def test_sharded_merge_matches_unsharded(tmp_path):
    mp.spawn(_sharded_worker, args=(4, str(tmp_path)), nprocs=4, join=True)
