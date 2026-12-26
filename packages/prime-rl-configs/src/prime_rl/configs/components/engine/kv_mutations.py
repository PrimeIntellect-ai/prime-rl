import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prime_rl.configs.components.engine import EngineSection


def validate_kv_mutations(config: "EngineSection") -> "EngineSection":
    """KV mutations keep each engine's state in one API server and do not track routing table changes."""
    if config.enable_kv_mutations and config.routed_experts_in_kv_cache:
        raise ValueError(
            "inference.enable_kv_mutations is incompatible with routed_experts_in_kv_cache: "
            "KV mutations do not update the routed-expert table."
        )
    if config.enable_kv_mutations and config.vllm.api_server_count != 1:
        if config.vllm.api_server_count != "auto":
            warnings.warn(
                f"inference.enable_kv_mutations requires api_server_count=1 (was {config.vllm.api_server_count}); "
                "setting api_server_count=1.",
                stacklevel=3,
            )
        config.vllm.api_server_count = 1
    return config
