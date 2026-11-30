import logging.config
import os

from prime_rl.configs.inference import InferenceConfig, setup_dummy_load
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import is_checkpoint_step_dir


def setup_model_source(config: InferenceConfig) -> None:
    """A checkpoint step directory as ``model.name`` holds no HF weights: vLLM builds the model from its config.json and
    starts with placeholder weights, which the trainer's startup broadcast replaces."""
    if not is_checkpoint_step_dir(config.vllm.model):
        return
    if config.vllm.enable_lora:
        raise ValueError(
            f"LoRA sends only the adapter, so inference loads the base weights from model.name, but {config.vllm.model} "
            "is a checkpoint step directory without HF weights: export it with tools/convert_dcp_to_bf16.py and set "
            "model.name to the export"
        )
    setup_dummy_load(config, dummy=True)


def setup_model_defaults(config: InferenceConfig) -> None:
    """vLLM settings prime-rl defaults per model, picked by the ``model_type`` in the served model's HF config (the
    model is often a local path, so its name cannot tell). A setting made in the config always wins.

    DeepSeek V4: the sparse-attention indexer computes its logits in FP32 (``attention_config.indexer_logits_dtype``),
    as the trainer does by default (``trainer.model.dsv4_indexer_logits_dtype``). vLLM's own default on SM100 is BF16,
    whose exact ties at the top-k cutoff are common at long context: vLLM then picks other keys than the trainer, and
    other keys from one run to the next."""
    attention_config = getattr(config.vllm, "attention_config", None) or {}
    if "indexer_logits_dtype" in attention_config or hf_model_type(config) != "deepseek_v4":
        return
    config.vllm.attention_config = {**attention_config, "indexer_logits_dtype": "float32"}
    get_logger().info("DeepSeek V4: the sparse-attention indexer computes its logits in FP32")


def hf_model_type(config: InferenceConfig) -> str | None:
    """The ``model_type`` of the served model's ``config.json``, local or on the Hub; None without one."""
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    extra = config.vllm.model_extra or {}
    hf_config = get_hf_file_to_dict(
        "config.json", extra.get("hf_config_path") or config.vllm.model, extra.get("revision")
    )
    return (hf_config or {}).get("model_type")


def setup_vllm_env(config: InferenceConfig):
    """Set vLLM environment variables based on config. Must be called before importing vLLM."""

    # spawn is more robust in vLLM nightlies and Qwen3-VL (fork can deadlock with multithreaded processes)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    os.environ["PRIME_SAMPLING_SUPPORT_CAPACITY"] = str(config.sampling_support_capacity)

    # vLLM 0.24.0 flipped VLLM_ENFORCE_STRICT_TOOL_CALLING's default to True, which
    # grammar-constrains generation (xgrammar structural tags) for tool_choice
    # "required"/named and strict tools — a sampling distribution the trainer never
    # sees. Keep it off so rollout logprobs stay faithful for importance ratios.
    os.environ.setdefault("VLLM_ENFORCE_STRICT_TOOL_CALLING", "0")

    deep_gemm_enabled = "1" if config.use_deep_gemm else "0"
    os.environ["VLLM_USE_DEEP_GEMM"] = deep_gemm_enabled
    os.environ["VLLM_MOE_USE_DEEP_GEMM"] = deep_gemm_enabled

    if config.vllm.enable_lora:
        os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"

    if config.log.json_logging:
        # Route vLLM's stdlib loggers through a JSON formatter matching
        # trainer / orchestrator. The env var (not in-process dictConfig)
        # is what reaches vLLM's spawned workers.
        from prime_rl.inference.json_logging import build_dict_config, write_logging_config

        config_path = write_logging_config(config.log.level)
        # vLLM raises if VLLM_LOGGING_CONFIG_PATH is set while
        # VLLM_CONFIGURE_LOGGING=0 (its supported way to disable logger
        # setup). Force it on — opting into JSON logging is an explicit
        # request to configure vLLM's logger.
        os.environ["VLLM_CONFIGURE_LOGGING"] = "1"
        os.environ["VLLM_LOGGING_CONFIG_PATH"] = str(config_path)
        logging.config.dictConfig(build_dict_config(config.log.level))
