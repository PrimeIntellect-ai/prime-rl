from types import SimpleNamespace

import pytest
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import TrtLlmBf16ExpertsBase
from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import TrtLlmBf16LoRAExperts

from prime_rl.inference.patches import monkey_patch_trtllm_bf16_swiglu_clamp


@pytest.mark.parametrize(
    ("activation", "swiglu_limit", "expected"),
    [
        pytest.param(MoEActivation.SILU, 10.0, [10.0] * 4, id="silu-with-limit"),
        pytest.param(MoEActivation.SILU, None, None, id="silu-without-limit"),
        pytest.param(MoEActivation.SWIGLUSTEP, 5.0, [5.0] * 4, id="swiglustep-keeps-its-limit"),
    ],
)
def test_bf16_trtllm_experts_get_the_swiglu_limit(monkeypatch, activation, swiglu_limit, expected):
    monkeypatch.setattr(TrtLlmBf16ExpertsBase, "__init__", TrtLlmBf16ExpertsBase.__init__)
    monkey_patch_trtllm_bf16_swiglu_clamp()
    moe_config = SimpleNamespace(
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=None,
        swiglu_beta=None,
        num_local_experts=4,
        routing_method=None,
        experts_per_token=2,
        intermediate_size_per_partition=128,
        hidden_dim=256,
        moe_parallel_config=SimpleNamespace(ep_rank=0),
        device="cpu",
    )
    experts = TrtLlmBf16ExpertsBase(moe_config, FusedMoEQuantConfig.make(gemm1_clamp_limit=swiglu_limit))

    limit = experts.gemm1_activation_params.get("gemm1_clamp_limit")
    assert (None if limit is None else limit.tolist()) == expected


def test_bf16_trtllm_lora_experts_refuse_a_swiglu_limit(monkeypatch):
    monkeypatch.setattr(TrtLlmBf16ExpertsBase, "__init__", TrtLlmBf16ExpertsBase.__init__)
    monkeypatch.setattr(TrtLlmBf16LoRAExperts, "__init__", TrtLlmBf16LoRAExperts.__init__)
    monkey_patch_trtllm_bf16_swiglu_clamp()
    moe_config = SimpleNamespace(activation=MoEActivation.SILU, swiglu_limit=10.0)

    with pytest.raises(NotImplementedError, match="swiglu_limit"):
        TrtLlmBf16LoRAExperts(moe_config, FusedMoEQuantConfig.make())
