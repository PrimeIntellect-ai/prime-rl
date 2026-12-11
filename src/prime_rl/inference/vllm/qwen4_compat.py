"""Compatibility shim enabling Qwen4 MoE (``qwen4_moe``) on vLLM 0.34.

Qwen4 MoE is architecturally identical to Qwen3.8 Flash Next (``qwen4_exp``), which vLLM 0.34
already implements with generic Triton hyper-connection, GDN, QSA, and PLE kernels. Remove once
prime-rl bumps to vLLM >= 0.35 (vllm-project/vllm#71659).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

_QWEN4_MOE_ARCHS = ("Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration")


def _register_qwen4_parsers() -> None:
    from vllm.parser.engine.adapters import make_adapters
    from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
    from vllm.parser.qwen3 import Qwen3Parser, qwen3_config
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    @functools.cache
    def _qwen4_config(thinking: bool) -> ParserEngineConfig:
        config = qwen3_config(
            thinking,
            name="qwen4",
            turn_boundary_tokens=Qwen3Parser.TURN_BOUNDARIES,
        )
        # Drop Qwen3's bare `<function=` fallback outside a `<tool_call>` control token.
        transitions = dict(config.transitions)
        transitions.pop((ParserState.CONTENT, "FUNC_PREFIX"), None)
        return dataclasses.replace(config, transitions=transitions)

    class Qwen4Parser(Qwen3Parser):
        CONFIG_NAME = "qwen4"

        def __init__(
            self,
            tokenizer: TokenizerLike,
            tools: list[Tool] | None = None,
            **kwargs,
        ) -> None:
            chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
            toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
            effort = chat_kwargs.get("reasoning_effort")
            thinking = toggle is not False and effort not in ("off", "none")
            chat_kwargs["enable_thinking"] = thinking
            kwargs["chat_template_kwargs"] = chat_kwargs
            kwargs.setdefault("parser_engine_config", _qwen4_config(thinking))
            super().__init__(tokenizer, tools, **kwargs)

        def adjust_request(
            self, request: ChatCompletionRequest | ResponsesRequest
        ) -> ChatCompletionRequest | ResponsesRequest:
            request = super().adjust_request(request)
            if "spaces_between_special_tokens" not in request.model_fields_set:
                request.spaces_between_special_tokens = False
            return request

    reasoning_adapter, tool_adapter = make_adapters(Qwen4Parser)

    class Qwen4EngineToolParser(tool_adapter):  # type: ignore[valid-type, misc]
        structural_tag_model = "qwen_3_coder"

    if "qwen4" not in ReasoningParserManager.list_registered():
        ReasoningParserManager.register_module(["qwen4"], module=reasoning_adapter)
    if "qwen4" not in ToolParserManager.list_registered():
        ToolParserManager.register_module(["qwen4"], module=Qwen4EngineToolParser)


def _patch_qwen4_config_loading() -> None:
    import huggingface_hub
    from transformers import AutoConfig, PreTrainedConfig, Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.transformers_utils import config as vllm_config_utils

    # Ensure AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True) can
    # resolve qwen4_moe when prime_rl.trainer.models is not imported in the vLLM worker process,
    # without overwriting prime_rl's own trainer config if already registered.
    class _Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)

    class _Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        model_type = "qwen4_moe_vision"

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)

    class _Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)

    if "qwen4_moe" not in CONFIG_MAPPING:
        AutoConfig.register("qwen4_moe", _Qwen4MoeConfig, exist_ok=True)
    if "qwen4_moe_text" not in CONFIG_MAPPING:
        AutoConfig.register("qwen4_moe_text", _Qwen4MoeTextConfig, exist_ok=True)
    if "qwen4_moe_vision" not in CONFIG_MAPPING:
        AutoConfig.register("qwen4_moe_vision", _Qwen4MoeVisionConfig, exist_ok=True)

    parser_cls = vllm_config_utils.HFConfigParser
    original_parse = parser_cls.parse
    if getattr(original_parse, "_prime_rl_qwen4_moe", False):
        return

    def parse(self, model, trust_remote_code, revision=None, code_revision=None, **kwargs):
        clean_kwargs = {
            **vllm_config_utils.without_trust_remote_code(kwargs),
            "local_files_only": huggingface_hub.constants.HF_HUB_OFFLINE,
        }
        hf_overrides = clean_kwargs.pop("hf_overrides", None)
        config_dict, _ = PreTrainedConfig.get_config_dict(
            model,
            revision=revision,
            code_revision=code_revision,
            **clean_kwargs,
        )
        model_type = config_dict.get("model_type")
        if model_type in ("qwen4_moe", "qwen4_moe_text"):
            adapted = copy.deepcopy(config_dict)
            from_dict_kwargs = dict(clean_kwargs)
            from_dict_kwargs.setdefault("name_or_path", str(model))
            if model_type == "qwen4_moe":
                for section in ("text", "vision"):
                    if f"{section}_config" in adapted:
                        adapted[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
                adapted["model_type"] = "qwen4_exp"
                config = Qwen4ExpConfig.from_dict(adapted, **from_dict_kwargs)
            else:
                adapted["model_type"] = "qwen4_exp_text"
                config = Qwen4ExpTextConfig.from_dict(adapted, **from_dict_kwargs)
            if hf_overrides is not None:
                if callable(hf_overrides):
                    config = hf_overrides(config)
                elif isinstance(hf_overrides, dict):
                    for k, v in hf_overrides.items():
                        setattr(config, k, v)
            config = vllm_config_utils._maybe_remap_hf_config_attrs(config)
            return adapted, config
        return original_parse(
            self,
            model,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )

    parse._prime_rl_qwen4_moe = True
    parser_cls.parse = parse


def patch_qwen4_moe() -> None:
    """Register Qwen4 MoE (``Qwen4MoeForConditionalGeneration``) and ``qwen4`` parsers on vLLM 0.34."""
    from vllm.config import engram as engram_cfg
    from vllm.config import vllm as vllm_cfg
    from vllm.model_executor.models import config as model_configs
    from vllm.model_executor.models.registry import ModelRegistry

    supported = ModelRegistry.get_supported_archs()
    if all(arch in supported for arch in _QWEN4_MOE_ARCHS):
        return

    _patch_qwen4_config_loading()
    ModelRegistry.register_model(
        "Qwen4MoeForCausalLM",
        "vllm.models.qwen4_exp:Qwen4ExpForCausalLM",
    )
    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
    )
    model_configs.MODELS_CONFIG_MAP.setdefault("Qwen4MoeForCausalLM", model_configs.Qwen4ExpForCausalLMConfig)
    model_configs.MODELS_CONFIG_MAP.setdefault(
        "Qwen4MoeForConditionalGeneration", model_configs.Qwen4ExpForConditionalGenerationConfig
    )
    for arch in _QWEN4_MOE_ARCHS:
        engram_cfg._NGRAM_LAYER_FIELDS.setdefault(arch, "ple_layer_ids")
    vllm_cfg.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = vllm_cfg.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES | frozenset(
        _QWEN4_MOE_ARCHS
    )
    vllm_cfg.default_breakable_cudagraph_architectures.cache_clear()
    _register_qwen4_parsers()
