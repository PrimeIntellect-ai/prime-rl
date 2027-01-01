from types import SimpleNamespace

import pytest
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import TritonOrDeepGemmExperts
from vllm.model_executor.models.config import ERGO_STRICT_THINKING, ErgoForCausalLMConfig
from vllm.models.ergo.nvidia.moe import ErgoMoE

from prime_rl.inference.patches import (
    monkey_patch_disable_ergo_strict_thinking,
    monkey_patch_ergo_fallback_experts_hook,
)


@pytest.mark.parametrize(
    ("initial_processors", "expected_processors"),
    [
        pytest.param(None, None, id="none-stays-none"),
        pytest.param([], [], id="empty-stays-empty"),
        pytest.param(["custom.pkg:MyProcessor"], ["custom.pkg:MyProcessor"], id="preserves-other-processors"),
        pytest.param([ERGO_STRICT_THINKING], [ERGO_STRICT_THINKING], id="honors-explicit-strict-thinking"),
    ],
)
def test_ergo_strict_thinking_not_auto_appended(monkeypatch, initial_processors, expected_processors):
    monkeypatch.setattr(
        ErgoForCausalLMConfig,
        "verify_and_update_model_config",
        staticmethod(ErgoForCausalLMConfig.verify_and_update_model_config),
    )
    monkey_patch_disable_ergo_strict_thinking()

    model_config = SimpleNamespace(
        skip_tokenizer_init=False,
        tokenizer_mode="ergo",
        logits_processors=None if initial_processors is None else list(initial_processors),
    )
    ErgoForCausalLMConfig.verify_and_update_model_config(model_config)

    assert model_config.logits_processors == expected_processors


def test_ergo_fallback_experts_receives_post_gemm2_hook(monkeypatch):
    monkeypatch.setattr(ErgoMoE, "process_weights_after_loading", ErgoMoE.process_weights_after_loading)
    monkey_patch_ergo_fallback_experts_hook()

    wrapper = object.__new__(TritonOrDeepGemmExperts)
    wrapper.post_gemm2_hook = None
    wrapper.experts = SimpleNamespace(post_gemm2_hook=None)
    wrapper.fallback_experts = SimpleNamespace(post_gemm2_hook=None)

    finalize = object()
    fake_moe = SimpleNamespace(
        _finalize_routes=finalize,
        experts=SimpleNamespace(
            routed_experts=SimpleNamespace(
                quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=wrapper))
            )
        ),
    )

    ErgoMoE.process_weights_after_loading(fake_moe)

    assert wrapper.post_gemm2_hook is finalize
    assert wrapper.experts.post_gemm2_hook is finalize
    assert wrapper.fallback_experts.post_gemm2_hook is finalize
