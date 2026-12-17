# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register Inkling2 with transformers and the vLLM model registry."""

ARCHITECTURE = "Inkling2ForConditionalGeneration"
LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"


def _patch_deep_gemm_situ() -> None:
    """Let the FP8-block DeepGEMM experts run Inkling2's SiTU activation.

    `DeepGemmExperts._supports_activation` lists only the fused-kernel
    activations; its `_act_mul_quant` already has an unfused fallback (activation
    through `apply_moe_activation`, then FP8 requantization) that is exact for
    SiTU. Allowing SiTU here lets vLLM pick DeepGEMM when it is available.
    """
    import os

    if os.environ.get("INKLING2_DISABLE_DEEPGEMM") == "1":
        return
    # Opt-in: DeepGEMM's unfused SiTU path rounds activation scales differently
    # from the exact Triton path (max |dlogprob| 0.27 over 651 values on a
    # 6-layer probe, no token flips). Enabling it also requires
    # `use_deep_gemm = true` (or VLLM_USE_DEEP_GEMM=1/VLLM_MOE_USE_DEEP_GEMM=1).
    if os.environ.get("INKLING2_ENABLE_DEEPGEMM") != "1":
        return

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import deep_gemm_moe

    for name in ("DeepGemmExperts", "BatchedDeepGemmExperts"):
        cls = getattr(deep_gemm_moe, name, None)
        if cls is None:
            continue
        original = cls._supports_activation
        if getattr(original, "_prime_rl_allows_situ", False):
            continue

        def _supports_activation(activation, _original=original):
            return _original(activation) or activation == MoEActivation.SITU

        _supports_activation._prime_rl_allows_situ = True
        cls._supports_activation = staticmethod(_supports_activation)


def _register_parsers() -> None:
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    from .parsers import Inkling2ReasoningParser, Inkling2ToolParser

    ReasoningParserManager.register_module(["inkling2"], module=Inkling2ReasoningParser)
    ToolParserManager.register_module(["inkling2"], module=Inkling2ToolParser)


def _vllm_ships_inkling2() -> bool:
    """Whether this vLLM has its own Inkling 2 model, as builds newer than the release prime-rl pins do."""
    from vllm.model_executor.models.registry import ModelRegistry

    entry = ModelRegistry.models.get(ARCHITECTURE)
    return getattr(entry, "module_name", "").startswith("vllm.")


def register() -> None:
    if _vllm_ships_inkling2():
        # The port below is written against the internals of the pinned release and does not import on such a
        # build. vLLM runs every general plugin unguarded, so an import error here would stop the server.
        from vllm.logger import init_logger

        init_logger("vllm.prime_rl.inkling2").warning(
            "The prime-rl inkling2 plugin is inactive: this vLLM ships its own Inkling 2 (%s)", ARCHITECTURE
        )
        return
    _patch_deep_gemm_situ()
    _register_parsers()
    from transformers import AutoConfig
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from .configs import Inkling2LoopMMConfig, Inkling2MMConfig, Inkling2ModelConfig
    from .model import Inkling2ForCausalLM

    for model_type, config_cls in (
        ("inkling2", Inkling2MMConfig),
        ("inkling2_loop", Inkling2LoopMMConfig),
        ("inkling2_model", Inkling2ModelConfig),
    ):
        AutoConfig.register(model_type, config_cls, exist_ok=True)
        # vLLM registers its own Inkling 2 configs under these model types when it loads a checkpoint; they default
        # differently (no expert softcaps, no local layers), so point vLLM at the ones this model reads.
        _CONFIG_REGISTRY[model_type] = config_cls
    # One class serves both: it builds the looped model from the config's loop_config.
    ModelRegistry.register_model(ARCHITECTURE, Inkling2ForCausalLM)
    ModelRegistry.register_model(LOOP_ARCHITECTURE, Inkling2ForCausalLM)
