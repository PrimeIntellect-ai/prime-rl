import functools
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.models.fusions import write_back_loaded_packed_parameters
from prime_rl.trainer.models.layers.lora import (
    LoRAGptOssGroupedExperts,
    LoRAGroupedExperts,
    LoRALinear,
    LoRAModule,
)
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.model_source import base_identity, check_base, portable_name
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


def lora_wrapper_class(model: nn.Module, base_module: nn.Module) -> type[LoRAModule]:
    """The LoRA module class that adapts ``base_module``, a linear layer or grouped experts of ``model``."""
    from prime_rl.trainer.models import PreTrainedModelPrimeRL

    if isinstance(base_module, nn.Linear):
        return LoRALinear
    if isinstance(model, PreTrainedModelPrimeRL) and getattr(model.config, "model_type", None) == "gpt_oss":
        return LoRAGptOssGroupedExperts
    return LoRAGroupedExperts


def _adapter_class(adapter: dict[str, torch.Tensor]) -> type[LoRAModule]:
    """The LoRA module class whose parameters ``adapter`` holds, by their names."""
    if "lora_A" in adapter:
        return LoRALinear
    if "gate_up_lora_A" in adapter:
        return LoRAGptOssGroupedExperts
    return LoRAGroupedExperts


@torch.no_grad()
def merge_adapter(model: nn.Module, adapter: dict[str, torch.Tensor], scaling: float) -> None:
    """Merge a LoRA adapter into the weights of ``model``, in place. ``adapter`` holds the adapter parameters keyed as
    in a checkpoint, e.g. ``model.layers.0.self_attn.q_proj.lora_A``. The merge goes through the model's state dict,
    whose entries name the weights as the checkpoint does, so it reaches the base layers of the model's own LoRA
    modules and the runtime fusions (e.g. ``qkv``) alike."""
    state_dict = model.state_dict()
    by_module: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in adapter.items():
        prefix, _, name = key.rpartition(".")
        by_module.setdefault(prefix, {})[name] = tensor
    for prefix, params in by_module.items():
        weights = {
            name: state_dict[f"{prefix}.{name}"]
            for name in ("weight", "gate_proj", "up_proj", "down_proj")
            if f"{prefix}.{name}" in state_dict
        }
        if not weights:
            raise ValueError(f"The adapter adapts {prefix}, which the model does not have")
        device = next(iter(weights.values())).device
        params = {name: tensor.to(device) for name, tensor in params.items()}
        for name, merged in _adapter_class(params).merge(SimpleNamespace(**weights), params, scaling).items():
            weights[name].copy_(merged)
    write_back_loaded_packed_parameters(model, state_dict)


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
        wrapper = lora_wrapper_class(model, base_module)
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


@functools.cache
def prime_rl_commit() -> str | None:
    """The git commit of the prime-rl checkout this module runs from, or None when it runs from an installed package
    (images copy the source without ``.git``)."""
    repo = Path(__file__).resolve().parents[3]
    if not (repo / ".git").exists() or shutil.which("git") is None:
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def adapter_layout(model: nn.Module) -> str:
    """``peft`` when PEFT and vLLM load the adapter as is, ``prime-moe-experts`` when it holds grouped expert
    adapters that only prime-rl's vLLM patch reads."""
    experts = (LoRAGroupedExperts, LoRAGptOssGroupedExperts)
    return "prime-moe-experts" if any(isinstance(module, experts) for module in model.modules()) else "peft"


def adapter_dtype(model: nn.Module) -> str | list[str]:
    """The dtype the checkpoint stores the model's adapter parameters in, or the sorted list of them if they differ.
    It is informational, so a mix does not fail the save."""
    dtypes = sorted(
        {
            str(param.dtype).removeprefix("torch.")
            for name, param in model.named_parameters()
            if "lora_A" in name or "lora_B" in name
        }
    )
    return dtypes[0] if len(dtypes) == 1 else dtypes


STEP_MANIFEST_FORMAT_VERSION = 1


def step_manifest(model: nn.Module, lora: LoRAConfig | None, model_name: str | None, step: int) -> dict[str, Any]:
    """The ``manifest.json`` of a checkpoint step: a new ``id``, whether the step holds the full weights or a LoRA
    adapter, and for an adapter its LoRA settings and the base it applies to (``model_name``, the configured
    ``model.name``). The adapter weights stay in the trainer checkpoint; ``tools/convert_dcp_to_bf16.py`` exports
    them."""
    manifest = {
        "format_version": STEP_MANIFEST_FORMAT_VERSION,
        "id": uuid.uuid4().hex,
        "kind": "full" if lora is None else "lora",
        "step": step,
        "run_id": os.environ.get("PRL_RUN_ID"),
        "prime_rl_version": importlib.metadata.version("prime-rl"),
        "prime_rl_commit": prime_rl_commit(),
    }
    if lora is not None:
        manifest["base"] = base_identity(portable_name(model_name))
        manifest["lora"] = {
            "rank": lora.rank,
            "alpha": lora.alpha,
            "target_modules": lora_target_modules(model),
            "dtype": adapter_dtype(model),
            "layout": adapter_layout(model),
        }
    return manifest


def check_adapter_init(
    manifest: dict[str, Any], model: nn.Module, lora: LoRAConfig, model_name: str, source: str
) -> None:
    """Raise unless the adapter of the manifest from ``source`` can start this run's adapter: the same base, rank,
    alpha, adapted modules and layout."""
    if manifest["kind"] != "lora":
        raise ValueError(f"{source} holds full weights, not a LoRA adapter: set model.name to it instead")
    check_base(manifest["base"], portable_name(model_name), source)
    expected = {
        "rank": lora.rank,
        "alpha": lora.alpha,
        "target_modules": lora_target_modules(model),
        "layout": adapter_layout(model),
    }
    saved = manifest["lora"]
    changed = [f"{key} {saved[key]!r} there, {value!r} here" for key, value in expected.items() if saved[key] != value]
    if changed:
        raise ValueError(f"The adapter of {source} does not match model.lora: {'; '.join(changed)}")
