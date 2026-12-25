"""Register stitched VLMs (``model_type`` ``stitched_vlm``, architecture ``StitchedVLM``) with vLLM."""

CONFIG_MODULE = "prime_rl.trainer.models.stitched_vlm.configuration_stitched_vlm"
MODEL_CLASS = "prime_rl.inference.vllm.models.stitched_vlm.model:StitchedVLMForConditionalGeneration"


def register() -> None:
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils import configs
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    # Both resolve on first use: importing them imports prime_rl.trainer.models, which registers the trainer's
    # configs with transformers, so only a server of a stitched VLM may import them.
    configs._CLASS_TO_MODULE["StitchedVLMConfig"] = CONFIG_MODULE
    _CONFIG_REGISTRY["stitched_vlm"] = "StitchedVLMConfig"
    ModelRegistry.register_model("StitchedVLM", MODEL_CLASS)
