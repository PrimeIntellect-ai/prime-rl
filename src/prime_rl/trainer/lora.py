import hashlib
import importlib.metadata
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from torch.distributed.tensor import DTensor
from transformers.utils import ADAPTER_SAFE_WEIGHTS_NAME

from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.models.layers.lora import (
    LoRAGptOssGroupedExperts,
    LoRAGroupedExperts,
    LoRALinear,
    LoRAModule,
)
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.weights import resolve_fqn, save_state_dict


class LoRAState:
    """Registry of the adapted modules, used for adapter state dicts and parameter resets."""

    def __init__(self):
        self._modules: list[tuple[str, LoRAModule]] = []
        self._adapter_state_dict_converter: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None

    def register_adapter_state_dict_converter(
        self, converter: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
    ) -> None:
        """Register a converter applied to adapter state dicts (e.g. model.convert_adapter_to_hf)."""
        self._adapter_state_dict_converter = converter

    def register_module(self, prefix: str, module: LoRAModule) -> None:
        """Register an adapted module with its FQN prefix (e.g. "model.layers.0.self_attn.q_proj")."""
        self._modules.append((prefix, module))

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Adapter-only state dict, converted for HF compatibility when a converter is registered."""
        state_dict = {}
        for prefix, module in self._modules:
            for name, tensor in module.adapter_state_dict().items():
                state_dict[f"{prefix}.{name}"] = tensor

        if self._adapter_state_dict_converter is not None:
            state_dict = self._adapter_state_dict_converter(state_dict)
        return state_dict

    def merged_weights(self) -> dict[str, torch.Tensor]:
        """Every adapted base weight with its adapter merged in, keyed by FQN. Every rank must call it."""
        return {
            f"{prefix}.{name}": tensor
            for prefix, module in self._modules
            for name, tensor in module.merged_weights().items()
        }

    def reset_adapter_parameters(self) -> None:
        """Reset the adapter to fresh initialization across all registered modules."""
        for _, module in self._modules:
            module.reset_parameters()


_LORA_STATE: LoRAState | None = None


def get_lora_state() -> LoRAState:
    """Returns the LoRAState singleton. Initialized by ``apply_lora_to_model``."""
    if _LORA_STATE is None:
        raise RuntimeError("LoRAState not initialized. Apply LoRA to the model first (`apply_lora_to_model`).")
    return _LORA_STATE


def setup_lora_state() -> LoRAState:
    global _LORA_STATE
    _LORA_STATE = LoRAState()
    return _LORA_STATE


def strip_lora_from_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip LoRA from the state dict."""
    new_state_dict = {}
    for key, value in state_dict.items():
        if "lora_A" in key or "lora_B" in key:
            continue
        new_state_dict[key] = value
    return new_state_dict


def _has_regex_metacharacters(pattern: str) -> bool:
    """Check if a pattern contains regex metacharacters."""
    regex_metachars = {".", "*", "+", "?", "^", "$", "[", "]", "{", "}", "|", "(", ")", "\\"}
    return any(char in pattern for char in regex_metachars)


def _matches_pattern(name: str, pattern: str) -> bool:
    """Check if a name matches a pattern.

    For simple patterns (no regex metacharacters), checks if any component
    in the module path matches the pattern exactly. For regex patterns, uses
    re.search() to match anywhere in the name (mirroring PEFT behavior).

    This handles cases where Linear layers might be nested (e.g.,
    "model.layers.0.q_proj.linear") while still matching standard architectures
    where they're direct children (e.g., "model.layers.0.self_attn.q_proj").
    """
    if _has_regex_metacharacters(pattern):
        return re.search(pattern, name) is not None
    else:
        return pattern in name.split(".")


def _find_target_modules(model: nn.Module, target_patterns: List[str]) -> List[str]:
    """Find all module names that match any of the target patterns.

    Patterns can be simple module names (e.g., "q_proj") or regex patterns
    (e.g., r".*\\.q_proj$"). Simple names match any component in the module path.

    Supports both nn.Linear layers and GroupedExperts (MoE) modules.
    """
    target_modules = []

    for name, module in model.named_modules():
        # Check if module is Linear or a supported expert class
        if not isinstance(module, (nn.Linear, GroupedExperts)):
            continue

        for pattern in target_patterns:
            if _matches_pattern(name, pattern):
                target_modules.append(name)
                break

    return target_modules


def freeze_all_except_lora(model: nn.Module) -> None:
    """Freeze all parameters except the LoRA adapters."""
    for name, param in model.named_parameters():
        param.requires_grad = "lora_A" in name or "lora_B" in name


def apply_lora_to_model(model: nn.Module, config: LoRAConfig) -> None:
    """
    Apply LoRA to target modules in the model and freeze non-LoRA parameters.

    WARNING: This function modifies requires_grad on parameters. If using FSDP2,
    this MUST be called BEFORE setup_fsdp() to avoid dtensor/sharding issues.

    Args:
        model: The model to apply LoRA to
        config: LoRA configuration
    """
    logger = get_logger()
    from prime_rl.trainer.models import PreTrainedModelPrimeRL

    lora_state = setup_lora_state()
    if isinstance(model, PreTrainedModelPrimeRL):
        lora_state.register_adapter_state_dict_converter(type(model).convert_adapter_to_hf)
    uses_gpt_oss_moe_adapter = (
        isinstance(model, PreTrainedModelPrimeRL) and getattr(model.config, "model_type", None) == "gpt_oss"
    )

    from torch.distributed.fsdp import FSDPModule

    if any(isinstance(m, FSDPModule) for m in model.modules()):
        logger.error(
            "Model is already wrapped with FSDP! LoRA must be applied BEFORE FSDP setup to avoid dtensor issues."
        )
        raise RuntimeError("Cannot apply LoRA to FSDP-wrapped model. Apply LoRA before setup_fsdp().")

    logger.debug(f"Applying LoRA to {type(model).__name__} (target_modules={config.target_modules})")
    target_modules = _find_target_modules(model, config.target_modules)
    logger.debug(
        f"Found {len(target_modules)} target modules for LoRA: {target_modules[:10]} ... {target_modules[-10:]}"
    )

    if not target_modules:
        raise ValueError(f"No LoRA target modules found for patterns {config.target_modules}.")

    for module_name in target_modules:
        base_module = model.get_submodule(module_name)
        if isinstance(base_module, nn.Linear):
            wrapper = LoRALinear
        elif uses_gpt_oss_moe_adapter:
            wrapper = LoRAGptOssGroupedExperts
        else:
            wrapper = LoRAGroupedExperts
        lora_module = wrapper(base_module, rank=config.rank, alpha=config.alpha, dropout=config.dropout)
        lora_state.register_module(module_name, lora_module)
        model.set_submodule(module_name, lora_module)

    freeze_all_except_lora(model)

    adapter_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"LoRA enabled: {adapter_params:,} adapter params on {len(target_modules)} modules ({total_params:,} total)"
    )


def has_lora_layers(model: nn.Module) -> bool:
    return any(isinstance(module, LoRAModule) for module in model.modules())


def policy_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The weights inference serves, keyed like ``model.state_dict()``. With LoRA, the adapters are merged into the
    weights they adapt and their keys dropped, so a full-weight transport sends them like a full fine-tune's weights;
    every rank must call it then."""
    state_dict = model.state_dict()
    if not has_lora_layers(model):
        return state_dict
    merged = get_lora_state().merged_weights()
    state_dict = {
        key: merged.pop(resolve_fqn(model, key), value) for key, value in strip_lora_from_state_dict(state_dict).items()
    }
    if merged:
        raise RuntimeError(f"Merged LoRA weights without a state dict entry: {sorted(merged)}")
    return state_dict


def lora_target_modules(model: nn.Module) -> list[str]:
    """The names of the adapted modules' own attributes, e.g. ``q_proj``, as PEFT's ``target_modules`` lists them."""
    return sorted({name.split(".")[-1] for name, module in model.named_modules() if isinstance(module, LoRAModule)})


def save_lora_config(model: nn.Module, save_path, rank: int, alpha: float, dropout: float) -> None:
    """Save the PEFT ``adapter_config.json`` of the model's adapters to ``save_path``."""
    adapter_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": model.config._name_or_path,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "target_modules": lora_target_modules(model),
    }
    (Path(save_path) / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2))


ADAPTER_MANIFEST = "manifest.json"
ADAPTER_FORMAT_VERSION = 1


def gather_adapter_state_dict() -> dict[str, torch.Tensor] | None:
    """The PEFT adapter, whole and on the CPU, on the master; None on the other ranks. Every rank must call it, since
    it gathers sharded adapter tensors."""
    is_master = get_world().is_master
    state_dict = {}
    for key, value in get_lora_state().adapter_state_dict().items():
        if isinstance(value, DTensor):
            value = value.full_tensor()
        if is_master:
            state_dict[key] = value.to("cpu")
    return state_dict if is_master else None


def write_peft_adapter(
    model: nn.Module, state_dict: dict[str, torch.Tensor], directory: Path, config: LoRAConfig
) -> None:
    """Write a PEFT adapter directory: ``adapter_model.safetensors`` and ``adapter_config.json``. Empties
    ``state_dict``."""
    save_state_dict(state_dict, directory, save_sharded=False, adapter=True)
    save_lora_config(model, directory, rank=config.rank, alpha=config.alpha, dropout=config.dropout)


@dataclass
class CheckpointAdapter:
    """What a LoRA run's checkpoint steps record in ``adapter/``: the LoRA settings and the base model's name."""

    lora: LoRAConfig
    base_model: str


def base_model_revision(name: str) -> str | None:
    """The Hub commit of the cached snapshot ``name`` loads from, or None for a local path or a model the cache does
    not hold (a resume does not download the base)."""
    if Path(name).exists():
        return None
    try:
        return Path(snapshot_download(repo_id=name, repo_type="model", local_files_only=True)).name
    except LocalEntryNotFoundError:
        return None


def adapter_layout(model: nn.Module) -> str:
    """``peft`` when PEFT and vLLM load the adapter as is, ``prime-moe-experts`` when it holds grouped expert
    adapters that only prime-rl's vLLM patch reads."""
    experts = (LoRAGroupedExperts, LoRAGptOssGroupedExperts)
    return "prime-moe-experts" if any(isinstance(module, experts) for module in model.modules()) else "peft"


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_checkpoint_adapter(
    directory: Path,
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    adapter: CheckpointAdapter,
    step: int,
    *,
    adapter_only: bool,
) -> None:
    """Write a checkpoint step's ``adapter/``: the PEFT adapter, then ``manifest.json``, which describes it and the
    base model it applies to."""
    dtypes = sorted({str(tensor.dtype).removeprefix("torch.") for tensor in state_dict.values()})
    write_peft_adapter(model, state_dict, directory, adapter.lora)
    manifest = {
        "format_version": ADAPTER_FORMAT_VERSION,
        "adapter_only": adapter_only,
        "base_model": {"name": adapter.base_model, "revision": base_model_revision(adapter.base_model)},
        "rank": adapter.lora.rank,
        "alpha": adapter.lora.alpha,
        "target_modules": lora_target_modules(model),
        "dtype": dtypes[0] if len(dtypes) == 1 else dtypes,
        "adapter_sha256": _sha256(directory / ADAPTER_SAFE_WEIGHTS_NAME),
        "layout": adapter_layout(model),
        "prime_rl_version": importlib.metadata.version("prime-rl"),
        "step": step,
    }
    (directory / ADAPTER_MANIFEST).write_text(json.dumps(manifest, indent=2))
