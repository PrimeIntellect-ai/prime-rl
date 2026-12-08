"""Mooncake master entrypoint reading InferenceSection / role-config JSONs (pre-component-config compatibility)."""

from pathlib import Path

from pydantic import ConfigDict, Field

from prime_rl.components.mooncake import run_mooncake_master
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig
from prime_rl.configs.components.mooncake import MooncakeMasterConfig, mooncake_master_config
from prime_rl.configs.entrypoints.inference import InferenceSection
from prime_rl.utils.config import cli


class MooncakeMasterEntrypointConfig(InferenceSection):
    """Config parsed by ``python -m prime_rl.entrypoints.mooncake`` when launched from ``inference*.json``."""

    # Tolerate EngineConfig-only keys (weight_broadcast, pd_kv_transfer, pd_sidecar) alongside InferenceSection.
    model_config = ConfigDict(extra="ignore")

    role_configs: list[Path] = Field(default_factory=list)
    """Optional role configs (e.g. ``inference-prefill.json`` ``inference-decode.json``)."""


def resolve_mooncake_master_config(config: MooncakeMasterEntrypointConfig) -> MooncakeMasterConfig:
    if config.role_configs:
        offloads: dict[str, KVCacheOffloadConfig | None] = {}
        for role_path in config.role_configs:
            role_cfg = MooncakeMasterEntrypointConfig.model_validate_json(role_path.read_text())
            offloads[role_path.stem] = role_cfg.kv_cache_offload
    else:
        offloads = config.kv_cache_offload_by_role
    resolved = mooncake_master_config(offloads)
    if resolved is None:
        raise ValueError("No Mooncake KV cache offload roles are configured.")
    return resolved


def main() -> None:
    run_mooncake_master(resolve_mooncake_master_config(cli(MooncakeMasterEntrypointConfig)))


if __name__ == "__main__":
    main()
