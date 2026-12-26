from types import SimpleNamespace

import pytest
import torch

from prime_rl.trainer.models.afmoe.converting_afmoe import conversion_chain as afmoe_conversion_chain
from prime_rl.trainer.models.afmoe.modeling_afmoe import AfmoePreTrainedModel
from prime_rl.trainer.models.conversion_ops import ConvOp, apply_hf_to_prime, apply_prime_to_hf, view_mapping
from prime_rl.trainer.models.glm4_moe.converting_glm4_moe import conversion_chain as glm4_moe_conversion_chain
from prime_rl.trainer.models.laguna.converting_laguna import conversion_chain as laguna_conversion_chain
from prime_rl.trainer.models.laguna.modeling_laguna import LagunaPreTrainedModel
from prime_rl.trainer.models.minimax_m2.converting_minimax_m2 import conversion_chain as minimax_conversion_chain
from prime_rl.trainer.models.minimax_m2.modeling_minimax_m2 import MiniMaxM2PreTrainedModel


def _afmoe_state_dict() -> dict[str, torch.Tensor]:
    prefix = "model.layers.0.mlp"
    state_dict = {
        f"{prefix}.router.gate.weight": torch.randn(2, 4),
        f"{prefix}.expert_bias": torch.randn(2),
        f"{prefix}.shared_experts.gate_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_experts.up_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_experts.down_proj.weight": torch.randn(4, 3),
    }
    for expert in range(2):
        state_dict[f"{prefix}.experts.{expert}.gate_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.up_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.down_proj.weight"] = torch.randn(4, 3)
    return state_dict


def _glm4_moe_state_dict() -> dict[str, torch.Tensor]:
    prefix = "model.layers.0.mlp"
    state_dict = {
        f"{prefix}.gate.weight": torch.randn(2, 4),
        f"{prefix}.gate.e_score_correction_bias": torch.randn(2),
        f"{prefix}.shared_experts.gate_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_experts.up_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_experts.down_proj.weight": torch.randn(4, 3),
    }
    for expert in range(2):
        state_dict[f"{prefix}.experts.{expert}.gate_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.up_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.down_proj.weight"] = torch.randn(4, 3)
    return state_dict


def _laguna_state_dict() -> dict[str, torch.Tensor]:
    prefix = "model.layers.0.mlp"
    state_dict = {
        f"{prefix}.gate.weight": torch.randn(2, 4),
        f"{prefix}.experts.e_score_correction_bias": torch.randn(2),
        f"{prefix}.shared_expert.gate_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_expert.up_proj.weight": torch.randn(3, 4),
        f"{prefix}.shared_expert.down_proj.weight": torch.randn(4, 3),
    }
    for expert in range(2):
        state_dict[f"{prefix}.experts.{expert}.gate_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.up_proj.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.down_proj.weight"] = torch.randn(4, 3)
    return state_dict


def _minimax_state_dict() -> dict[str, torch.Tensor]:
    prefix = "model.layers.0.block_sparse_moe"
    state_dict = {
        f"{prefix}.gate.weight": torch.randn(2, 4),
        f"{prefix}.e_score_correction_bias": torch.randn(2),
    }
    for expert in range(2):
        state_dict[f"{prefix}.experts.{expert}.w1.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.w3.weight"] = torch.randn(3, 4)
        state_dict[f"{prefix}.experts.{expert}.w2.weight"] = torch.randn(4, 3)
    return state_dict


@pytest.mark.parametrize(
    ("model_cls", "operations", "hf_state_dict"),
    [
        (AfmoePreTrainedModel, afmoe_conversion_chain(SimpleNamespace(num_hidden_layers=1)), _afmoe_state_dict()),
        (LagunaPreTrainedModel, laguna_conversion_chain(SimpleNamespace(num_hidden_layers=1)), _laguna_state_dict()),
        (
            MiniMaxM2PreTrainedModel,
            minimax_conversion_chain(SimpleNamespace(num_hidden_layers=1)),
            _minimax_state_dict(),
        ),
    ],
)
def test_current_hf_moe_conversion_roundtrip(model_cls, operations, hf_state_dict):
    original = {name: tensor.clone() for name, tensor in hf_state_dict.items()}

    assert model_cls.is_hf_state_dict(hf_state_dict)
    assert not model_cls.is_prime_state_dict(hf_state_dict)

    apply_hf_to_prime(hf_state_dict, operations)

    assert model_cls.is_prime_state_dict(hf_state_dict)
    assert not model_cls.is_hf_state_dict(hf_state_dict)
    assert {
        "model.layers.0.mlp.router.gate.weight",
        "model.layers.0.mlp.experts.gate_proj",
        "model.layers.0.mlp.experts.up_proj",
        "model.layers.0.mlp.experts.down_proj",
    } <= hf_state_dict.keys()

    apply_prime_to_hf(hf_state_dict, operations)

    assert hf_state_dict.keys() == original.keys()
    for name, tensor in original.items():
        torch.testing.assert_close(hf_state_dict[name], tensor, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("operations", "hf_state_dict", "singleton_shared_experts"),
    [
        (laguna_conversion_chain(SimpleNamespace(num_hidden_layers=1)), _laguna_state_dict(), False),
        (glm4_moe_conversion_chain(SimpleNamespace(num_hidden_layers=1)), _glm4_moe_state_dict(), True),
    ],
)
def test_view_mapping_matches_prime_to_hf(operations, hf_state_dict, singleton_shared_experts):
    prime_state_dict = apply_hf_to_prime(hf_state_dict, operations)
    prime_state_dict["model.layers.0.mlp.tokens_per_expert"] = torch.zeros(2)
    for name in [n for n in prime_state_dict if ".shared_expert." in n and singleton_shared_experts]:
        prime_state_dict[name] = prime_state_dict[name].unsqueeze(0)

    views = view_mapping(operations, {name: tensor.shape for name, tensor in prime_state_dict.items()})
    assert views is not None

    torch.testing.assert_close(
        {name: prime_state_dict[view["from"]][tuple(view["index"])] for name, view in views.items()},
        apply_prime_to_hf(dict(prime_state_dict), operations),
        rtol=0,
        atol=0,
    )


def test_view_mapping_supports_lora_merges_and_concatenations():
    from prime_rl.trainer.models.conversion_ops import SplitConcat

    ops: list[ConvOp] = [
        SplitConcat(
            combined="model.layers.0.mlp.experts.gate_up_proj",
            parts=[
                ("model.layers.0.mlp.experts.gate_proj", None),
                ("model.layers.0.mlp.experts.up_proj", None),
            ],
            dim=1,
        )
    ]
    shapes = {
        "model.layers.0.self_attn.q_proj.weight": torch.Size([4, 3]),
        "model.layers.0.self_attn.q_proj.lora_A": torch.Size([2, 3]),
        "model.layers.0.self_attn.q_proj.lora_B": torch.Size([4, 2]),
        "model.layers.0.mlp.experts.gate_proj": torch.Size([2, 4, 3]),
        "model.layers.0.mlp.experts.gate_proj_lora_A": torch.Size([2, 2, 3]),
        "model.layers.0.mlp.experts.gate_proj_lora_B": torch.Size([2, 4, 2]),
        "model.layers.0.mlp.experts.up_proj": torch.Size([2, 4, 3]),
        "model.layers.0.mlp.experts.up_proj_lora_A": torch.Size([2, 2, 3]),
        "model.layers.0.mlp.experts.up_proj_lora_B": torch.Size([2, 4, 2]),
    }
    loras = {
        "model.layers.0.self_attn.q_proj.weight": (
            "model.layers.0.self_attn.q_proj.lora_A",
            "model.layers.0.self_attn.q_proj.lora_B",
            2.0,
        ),
        "model.layers.0.mlp.experts.gate_proj": (
            "model.layers.0.mlp.experts.gate_proj_lora_A",
            "model.layers.0.mlp.experts.gate_proj_lora_B",
            1.5,
        ),
        "model.layers.0.mlp.experts.up_proj": (
            "model.layers.0.mlp.experts.up_proj_lora_A",
            "model.layers.0.mlp.experts.up_proj_lora_B",
            1.5,
        ),
    }

    mapping = view_mapping(ops, shapes, loras=loras)

    assert mapping == {
        "model.layers.0.self_attn.q_proj.weight": {
            "base": {"from": "model.layers.0.self_attn.q_proj.weight", "index": []},
            "lora_a": {"from": "model.layers.0.self_attn.q_proj.lora_A", "index": []},
            "lora_b": {"from": "model.layers.0.self_attn.q_proj.lora_B", "index": []},
            "scale": 2.0,
        },
        "model.layers.0.mlp.experts.gate_up_proj": {
            "concat": [
                {
                    "base": {"from": "model.layers.0.mlp.experts.gate_proj", "index": []},
                    "lora_a": {"from": "model.layers.0.mlp.experts.gate_proj_lora_A", "index": []},
                    "lora_b": {"from": "model.layers.0.mlp.experts.gate_proj_lora_B", "index": []},
                    "scale": 1.5,
                },
                {
                    "base": {"from": "model.layers.0.mlp.experts.up_proj", "index": []},
                    "lora_a": {"from": "model.layers.0.mlp.experts.up_proj_lora_A", "index": []},
                    "lora_b": {"from": "model.layers.0.mlp.experts.up_proj_lora_B", "index": []},
                    "scale": 1.5,
                },
            ],
            "dim": 1,
        },
    }


def test_view_mapping_returns_none_for_unregistered_lora_keys():
    from prime_rl.trainer.models.conversion_ops import Drop

    shapes = {
        "model.layers.0.self_attn.q_proj.weight": torch.Size([4, 3]),
        "model.layers.0.self_attn.q_proj.lora_A": torch.Size([2, 3]),
        "model.layers.0.self_attn.q_proj.lora_B": torch.Size([4, 2]),
    }

    assert view_mapping([], shapes) is None
    # Dropping a LoRA-adapted base weight must fail closed rather than silently losing the adapter.
    loras = {
        "model.layers.0.self_attn.q_proj.weight": (
            "model.layers.0.self_attn.q_proj.lora_A",
            "model.layers.0.self_attn.q_proj.lora_B",
            2.0,
        )
    }
    assert view_mapping([Drop("model.layers.0.self_attn.q_proj.weight")], shapes, loras=loras) is None


def test_view_mapping_supports_per_expert_stack_with_lora():
    from prime_rl.trainer.models.conversion_ops import Stack

    ops: list[ConvOp] = [
        Stack(
            stacked="model.layers.0.mlp.experts.down_proj",
            item="model.layers.0.mlp.experts.{e}.down_proj.weight",
        )
    ]
    shapes = {
        "model.layers.0.mlp.experts.down_proj": torch.Size([2, 3, 4]),
        "model.layers.0.mlp.experts.down_proj_lora_A": torch.Size([2, 2, 4]),
        "model.layers.0.mlp.experts.down_proj_lora_B": torch.Size([2, 3, 2]),
    }
    loras = {
        "model.layers.0.mlp.experts.down_proj": (
            "model.layers.0.mlp.experts.down_proj_lora_A",
            "model.layers.0.mlp.experts.down_proj_lora_B",
            0.5,
        )
    }
    mapping = view_mapping(ops, shapes, loras=loras)
    assert mapping == {
        f"model.layers.0.mlp.experts.{e}.down_proj.weight": {
            "base": {"from": "model.layers.0.mlp.experts.down_proj", "index": [e]},
            "lora_a": {"from": "model.layers.0.mlp.experts.down_proj_lora_A", "index": [e]},
            "lora_b": {"from": "model.layers.0.mlp.experts.down_proj_lora_B", "index": [e]},
            "scale": 0.5,
        }
        for e in range(2)
    }


def test_lora_adapters_extracts_linear_and_rejects_gpt_oss():
    from torch import nn

    from prime_rl.trainer.ckpt import _lora_adapters
    from prime_rl.trainer.models.layers.lora import LoRAGptOssGroupedExperts, LoRALinear

    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = LoRALinear(nn.Linear(8, 16, bias=False), rank=4, alpha=16.0)

    toy = _Toy()
    shapes = {k: v.shape for k, v in toy.state_dict().items()}
    adapters = _lora_adapters(toy, shapes)
    assert adapters == {"proj.weight": ("proj.lora_A", "proj.lora_B", 4.0)}

    toy.bad = LoRAGptOssGroupedExperts.__new__(LoRAGptOssGroupedExperts)
    nn.Module.__init__(toy.bad)
    assert _lora_adapters(toy, shapes) is None
