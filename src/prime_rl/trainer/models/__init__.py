"""PrimeRL model implementations, registered by the HF config class they are built from."""

import importlib

import torch
from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from prime_rl.trainer.models.afmoe import AfmoeConfig
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.deepseek_v4 import DeepseekV4Config
from prime_rl.trainer.models.deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from prime_rl.trainer.models.glm4_moe import Glm4MoeConfig
from prime_rl.trainer.models.glm5_next import Glm5NextConfig, Glm5NextTextConfig
from prime_rl.trainer.models.glm_moe_dsa import GlmMoeDsaConfig
from prime_rl.trainer.models.gpt_oss import GptOssConfig
from prime_rl.trainer.models.inkling2 import (
    Inkling2Config,
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
)
from prime_rl.trainer.models.laguna import LagunaConfig
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput, cast_float_and_contiguous
from prime_rl.trainer.models.minimax_m2 import MiniMaxM2Config
from prime_rl.trainer.models.muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig
from prime_rl.trainer.models.nemotron4 import Nemotron4Config, Nemotron4TextConfig
from prime_rl.trainer.models.nemotron_h import NemotronHConfig, NemotronHOmniConfig
from prime_rl.trainer.models.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)
from prime_rl.trainer.models.qwen3_8_flash_next import (
    Qwen3_8FlashNextConfig,
    Qwen3_8FlashNextTextConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from prime_rl.trainer.models.qwen3_moe import Qwen3MoeConfig

# Make custom config discoverable by AutoConfig
AutoConfig.register("afmoe", AfmoeConfig, exist_ok=True)
AutoConfig.register("deepseek_v4", DeepseekV4Config, exist_ok=True)
AutoConfig.register("deepseek_v41", DeepseekV41Config, exist_ok=True)
AutoConfig.register("deepseek_v41_text", DeepseekV41TextConfig, exist_ok=True)
AutoConfig.register("glm4_moe", Glm4MoeConfig, exist_ok=True)
AutoConfig.register("glm5_next", Glm5NextConfig, exist_ok=True)
AutoConfig.register("glm5_next_text", Glm5NextTextConfig, exist_ok=True)
AutoConfig.register("glm_moe_dsa", GlmMoeDsaConfig, exist_ok=True)
AutoConfig.register("gpt_oss", GptOssConfig, exist_ok=True)
AutoConfig.register("inkling2", Inkling2Config, exist_ok=True)
AutoConfig.register("inkling2_text", Inkling2TextConfig, exist_ok=True)
AutoConfig.register("inkling2_loop", Inkling2LoopConfig, exist_ok=True)
AutoConfig.register("inkling2_loop_text", Inkling2LoopTextConfig, exist_ok=True)
AutoConfig.register("laguna", LagunaConfig, exist_ok=True)
AutoConfig.register("minimax_m2", MiniMaxM2Config, exist_ok=True)
AutoConfig.register("muse_glimmer", MuseGlimmerConfig, exist_ok=True)
AutoConfig.register("muse_glimmer_text", MuseGlimmerTextConfig, exist_ok=True)
AutoConfig.register("nemotron4", Nemotron4Config, exist_ok=True)
AutoConfig.register("nemotron4_text", Nemotron4TextConfig, exist_ok=True)
AutoConfig.register("nemotron_h", NemotronHConfig, exist_ok=True)
AutoConfig.register("nemotron_h_omni", NemotronHOmniConfig, exist_ok=True)
AutoConfig.register("qwen3_moe", Qwen3MoeConfig, exist_ok=True)
AutoConfig.register("qwen3_5", Qwen3_5Config, exist_ok=True)
AutoConfig.register("qwen3_5_text", Qwen3_5TextConfig, exist_ok=True)
AutoConfig.register("qwen3_5_moe", Qwen3_5MoeConfig, exist_ok=True)
AutoConfig.register("qwen3_5_moe_text", Qwen3_5MoeTextConfig, exist_ok=True)
AutoConfig.register("qwen3_5_vision", Qwen3_5VisionConfig, exist_ok=True)
AutoConfig.register("qwen4_exp", Qwen3_8FlashNextConfig, exist_ok=True)
AutoConfig.register("qwen4_exp_text", Qwen3_8FlashNextTextConfig, exist_ok=True)
AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)
AutoConfig.register("qwen4_moe_vision", Qwen4MoeVisionConfig, exist_ok=True)

# Each config class with its model class as "<family>.<class>", defined in the family's `modeling_<family>` module.
# The modeling code imports its kernels' packages (mamba_ssm, fla, tilelang), so `_load_model_cls` imports it only
# for the model a run trains.
_CUSTOM_CAUSAL_LM_MODELS: tuple[tuple[type[PretrainedConfig], str], ...] = (
    (LlamaConfig, "llama.LlamaForCausalLM"),
    (Qwen3Config, "qwen3.Qwen3ForCausalLM"),
    (AfmoeConfig, "afmoe.AfmoeForCausalLM"),
    (DeepseekV4Config, "deepseek_v4.DeepseekV4ForCausalLM"),
    (DeepseekV41Config, "deepseek_v41.DeepseekV41ForCausalLM"),
    (DeepseekV41TextConfig, "deepseek_v41.DeepseekV41ForCausalLM"),
    (Glm4MoeConfig, "glm4_moe.Glm4MoeForCausalLM"),
    (Glm5NextTextConfig, "glm5_next.Glm5NextForCausalLM"),
    (Glm5NextConfig, "glm5_next.Glm5NextForCausalLM"),
    (GlmMoeDsaConfig, "glm_moe_dsa.GlmMoeDsaForCausalLM"),
    (LagunaConfig, "laguna.LagunaForCausalLM"),
    (MiniMaxM2Config, "minimax_m2.MiniMaxM2ForCausalLM"),
    (MuseGlimmerTextConfig, "muse_glimmer.MuseGlimmerForCausalLM"),
    (MuseGlimmerConfig, "muse_glimmer.MuseGlimmerForCausalLM"),
    (Nemotron4TextConfig, "nemotron4.Nemotron4ForCausalLM"),
    (Nemotron4Config, "nemotron4.Nemotron4ForCausalLM"),
    (NemotronHConfig, "nemotron_h.NemotronHForCausalLM"),
    (NemotronHOmniConfig, "nemotron_h.NemotronHForCausalLM"),
    (Qwen3MoeConfig, "qwen3_moe.Qwen3MoeForCausalLM"),
    (Qwen3_5TextConfig, "qwen3_5.Qwen3_5ForCausalLM"),
    (Qwen3_5MoeTextConfig, "qwen3_5.Qwen3_5ForCausalLM"),
    (Qwen3_5Config, "qwen3_5.Qwen3_5ForCausalLM"),
    (Qwen3_5MoeConfig, "qwen3_5.Qwen3_5ForCausalLM"),
    (Qwen3_8FlashNextTextConfig, "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM"),
    (Qwen3_8FlashNextConfig, "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM"),
    (Qwen4MoeTextConfig, "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM"),
    (Qwen4MoeConfig, "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM"),
    (GptOssConfig, "gpt_oss.GptOssForCausalLM"),
    (Inkling2TextConfig, "inkling2.Inkling2ForCausalLM"),
    (Inkling2Config, "inkling2.Inkling2ForCausalLM"),
    (Inkling2LoopTextConfig, "inkling2.Inkling2LoopForCausalLM"),
    (Inkling2LoopConfig, "inkling2.Inkling2LoopForCausalLM"),
)
_CUSTOM_CAUSAL_LM_MAPPING: dict[type[PretrainedConfig], str] = dict(_CUSTOM_CAUSAL_LM_MODELS)

_CUSTOM_CAUSAL_LM_BY_MODEL_TYPE = {config_cls.model_type: name for config_cls, name in _CUSTOM_CAUSAL_LM_MODELS}
assert len(_CUSTOM_CAUSAL_LM_BY_MODEL_TYPE) == len(_CUSTOM_CAUSAL_LM_MODELS), (
    "registered config model types must be unique"
)

_TEXT_ONLY_COMPOSITE_CONFIGS: frozenset[type[PretrainedConfig]] = frozenset({Qwen3_5Config})


def _load_model_cls(name: str) -> type[PreTrainedModelPrimeRL]:
    family, cls_name = name.split(".")
    return getattr(importlib.import_module(f"{__name__}.{family}.modeling_{family}"), cls_name)


def custom_causal_lm_from_config(
    config: PretrainedConfig, *, attn_implementation: str | None = None, dtype: torch.dtype | None = None
) -> PreTrainedModelPrimeRL:
    """Build the model registered for the config's class, from its text config for a text-only composite config."""
    model_cls = _load_model_cls(_CUSTOM_CAUSAL_LM_MAPPING[type(config)])
    if type(config) in _TEXT_ONLY_COMPOSITE_CONFIGS:
        config = config.get_text_config()
    return model_cls.from_config(config, attn_implementation=attn_implementation, dtype=dtype)


def get_custom_causal_lm_cls(model_config: PretrainedConfig) -> type[PreTrainedModelPrimeRL]:
    """Resolve the PrimeRL model class from a possibly non-PrimeRL config instance."""
    return _load_model_cls(_CUSTOM_CAUSAL_LM_BY_MODEL_TYPE[model_config.model_type])


def supports_custom_impl(model_config: PretrainedConfig) -> bool:
    """Check if the model configuration supports the custom PrimeRL implementation.

    Args:
        model_config: The model configuration to check.

    Returns:
        True if the model supports custom implementation, False otherwise.
    """
    return type(model_config) in _CUSTOM_CAUSAL_LM_MAPPING


# Mapping from HF composite VLM model_type to custom PrimeRL class, named as in `_CUSTOM_CAUSAL_LM_MODELS`.
# Used by get_model() to dispatch VLMs that have a custom text model implementation.
# Points to the same unified class — the config drives text-only vs VLM behavior.
_CUSTOM_VLM_MAPPING: dict[str, str] = {
    "qwen3_5": "qwen3_5.Qwen3_5ForCausalLM",
    "qwen3_5_moe": "qwen3_5.Qwen3_5ForCausalLM",
    "qwen4_exp": "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM",
    "qwen4_moe": "qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM",
    "glm5_next": "glm5_next.Glm5NextForCausalLM",
    "muse_glimmer": "muse_glimmer.MuseGlimmerForCausalLM",
}


def get_custom_vlm_cls(model_config: PretrainedConfig) -> type[PreTrainedModelPrimeRL] | None:
    """Return the custom PrimeRL VLM class for this config, or None if unsupported."""
    name = _CUSTOM_VLM_MAPPING.get(getattr(model_config, "model_type", None))
    return _load_model_cls(name) if name is not None else None


__all__ = [
    "PreTrainedModelPrimeRL",
    "custom_causal_lm_from_config",
    "get_custom_causal_lm_cls",
    "supports_custom_impl",
    "get_custom_vlm_cls",
    "PrimeLmOutput",
    "cast_float_and_contiguous",
]
