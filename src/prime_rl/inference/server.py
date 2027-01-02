import logging.config
import os
import uuid

from prime_rl.configs.blocks.ckpt import is_remote_url
from prime_rl.configs.components.engine import EngineConfig, setup_dummy_load
from prime_rl.inference.vllm.shared_ple import SHARED_PLE_KEY_VAR
from prime_rl.utils.ckpt_store import fetch_remote_model_files
from prime_rl.utils.pathing import is_checkpoint_step_dir


def setup_model_source(config: EngineConfig) -> None:
    """A checkpoint step directory as ``model.name`` holds no HF weights: vLLM builds the model from its config.json and
    starts with placeholder weights, which the trainer's startup broadcast replaces.

    A remote step directory (``s3://.../step_<N>``) serves from a local copy of its config.json and tokenizer, under
    the remote name that clients send."""
    model = config.vllm.model
    if not is_checkpoint_step_dir(model):
        return
    if config.vllm.enable_lora:
        raise ValueError(
            f"LoRA sends only the adapter, so inference loads the base weights from model.name, but {model} "
            "is a checkpoint step directory without HF weights: export it with tools/convert_dcp_to_bf16.py and set "
            "model.name to the export"
        )
    setup_dummy_load(config, dummy=True)
    if is_remote_url(model):
        local_dir = str(fetch_remote_model_files(model))
        if getattr(config.vllm, "served_model_name", None) is None:
            config.vllm.served_model_name = [model]
        if config.vllm.tokenizer in (None, model):
            config.vllm.tokenizer = local_dir
        config.vllm.model = local_dir


def setup_vllm_env(config: EngineConfig):
    """Set vLLM environment variables based on config. Must be called before importing vLLM."""

    # spawn is more robust in vLLM nightlies and Qwen3-VL (fork can deadlock with multithreaded processes)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    os.environ["PRIME_SAMPLING_SUPPORT_CAPACITY"] = str(config.sampling_support_capacity)
    # Read by the vLLM plugin (`apply_shared_vllm_patches`) in every vLLM process.
    os.environ["PRIME_ROUTED_EXPERTS_IN_KV_CACHE"] = "1" if config.routed_experts_in_kv_cache else "0"
    os.environ["PRIME_ENGINE_DP_SYNC_SHM"] = "1" if config.engine_dp_sync_shared_memory else "0"
    os.environ["PRIME_FRONTEND_BLOCK_HASHES"] = "1" if config.frontend_block_hashes else "0"
    os.environ["PRIME_FAST_PREFIX_LOOKUP"] = "1" if config.fast_prefix_cache_lookup else "0"
    os.environ["PRIME_FAST_BLOCK_IDS"] = "1" if config.fast_block_ids else "0"
    if config.share_host_ple_table:
        # One key per engine: the rank servers of a server_per_rank engine inherit their launcher's.
        os.environ.setdefault(SHARED_PLE_KEY_VAR, uuid.uuid4().hex)
    else:
        os.environ.pop(SHARED_PLE_KEY_VAR, None)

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
