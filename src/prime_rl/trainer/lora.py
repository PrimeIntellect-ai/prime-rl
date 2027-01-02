import functools
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError
from torch.distributed.tensor import DTensor

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointSection
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.trainer.models.layers.lora import (
    LoRAGptOssGroupedExperts,
    LoRAGroupedExperts,
    LoRALinear,
    LoRAModule,
)
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.models.layers.sparse_indexer import SparseIndexer
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import has_step_dir_name
from prime_rl.utils.weights import resolve_fqn, safetensors_paths, save_state_dict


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

    Supports both nn.Linear layers and GroupedExperts (MoE) modules. Leaves out sparse-attention indexers, whose
    forward runs under `torch.no_grad()`: an adapter there would never train.
    """
    target_modules = []
    indexer_modules = {
        module for indexer in model.modules() if isinstance(indexer, SparseIndexer) for module in indexer.modules()
    }

    for name, module in model.named_modules():
        # Check if module is Linear or a supported expert class
        if not isinstance(module, (nn.Linear, GroupedExperts)) or module in indexer_modules:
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


def peft_config(model: nn.Module, config: LoRAConfig) -> dict:
    """The PEFT config of the model's adapters."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": model.config._name_or_path,
        "r": config.rank,
        "lora_alpha": config.alpha,
        "lora_dropout": config.dropout,
        "bias": "none",
        "target_modules": lora_target_modules(model),
    }


ADAPTER_MANIFEST = "manifest.json"
ADAPTER_FORMAT_VERSION = 1


def gather_adapter_state_dict() -> dict[str, torch.Tensor] | None:
    """The PEFT adapter, whole, on the master; None on the other ranks. Every rank must call it, since it gathers
    sharded adapter tensors."""
    is_master = get_world().is_master
    state_dict = {}
    for key, value in get_lora_state().adapter_state_dict().items():
        if isinstance(value, DTensor):
            value = value.full_tensor()
        if is_master:
            state_dict[key] = value
    return state_dict if is_master else None


def write_peft_adapter(
    model: nn.Module, state_dict: dict[str, torch.Tensor], directory: Path, config: LoRAConfig
) -> None:
    """Write a PEFT adapter directory: ``adapter_model.safetensors`` and ``adapter_config.json``. Empties
    ``state_dict``."""
    save_state_dict(state_dict, directory, save_sharded=False, adapter=True)
    (directory / "adapter_config.json").write_text(json.dumps(peft_config(model, config), indent=2))


@dataclass(frozen=True)
class CheckpointAdapter:
    """A LoRA run's checkpoint settings: what its steps record in ``adapter/``, and whether they hold the base."""

    lora: LoRAConfig
    base_model: str
    """The configured ``model.name``."""
    adapter_only: bool
    """Leave the frozen base out of the trainer checkpoint."""

    @property
    def base_from_model_name(self) -> bool:
        """Whether the base loads from ``model.name`` (an HF model) rather than from a checkpoint step's trainer
        checkpoint, its only copy of the base."""
        return not has_step_dir_name(self.base_model)


def setup_checkpoint_adapter(
    lora: LoRAConfig | None, ckpt: TrainerCheckpointSection | None, base_model: str
) -> CheckpointAdapter | None:
    """The checkpoint settings of a LoRA run on ``base_model`` (the configured ``model.name``), None for other runs."""
    adapter_only = ckpt is not None and ckpt.adapter_only
    if lora is None:
        if adapter_only:
            raise ValueError("ckpt.adapter_only needs model.lora: only a LoRA run has a frozen base to leave out")
        return None
    adapter = CheckpointAdapter(lora, base_model, adapter_only)
    if not adapter.base_from_model_name:
        for name, value in (("ckpt.adapter_only", adapter_only), ("model.lora.init_from", lora.init_from)):
            if value:
                raise ValueError(
                    f"{name} needs model.name to be an HF model to load the base from, but {base_model} is a "
                    "checkpoint step"
                )
    return adapter


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _hub_revision(name: str) -> str | None:
    """The commit of the cached snapshot of Hub model ``name``, or None when the cache does not hold it."""
    try:
        return Path(snapshot_download(repo_id=name, repo_type="model", local_files_only=True)).name
    except (LocalEntryNotFoundError, HFValidationError):
        return None


@functools.cache
def base_model_identity(name: str) -> dict[str, Any]:
    """How a manifest identifies a base model: a model directory by the SHA-256 of each safetensors file, a Hub model
    by the commit of its cached snapshot, or a checkpoint step by name alone. Cached, since hashing reads the whole
    base."""
    if has_step_dir_name(name):
        return {"name": name, "revision": None, "files": None}
    if Path(name).exists():
        files = {path.name: _sha256(path) for path in safetensors_paths(Path(name))}
        return {"name": name, "revision": None, "files": files}
    return {"name": name, "revision": _hub_revision(name), "files": None}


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


def write_adapter_manifest(directory: Path, model: nn.Module, adapter: CheckpointAdapter, step: int) -> None:
    """Write a checkpoint step's ``adapter/manifest.json``: the adapter's LoRA settings and the base model it applies
    to. The adapter weights stay in the trainer checkpoint; ``tools/convert_dcp_to_bf16.py`` exports them."""
    manifest = {
        "format_version": ADAPTER_FORMAT_VERSION,
        "adapter_only": adapter.adapter_only,
        "base_model": base_model_identity(adapter.base_model),
        "rank": adapter.lora.rank,
        "alpha": adapter.lora.alpha,
        "target_modules": lora_target_modules(model),
        "dtype": adapter_dtype(model),
        "layout": adapter_layout(model),
        "prime_rl_version": importlib.metadata.version("prime-rl"),
        "prime_rl_commit": prime_rl_commit(),
        "run_id": os.environ.get("PRL_RUN_ID"),
        "step": step,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ADAPTER_MANIFEST).write_text(json.dumps(manifest, indent=2))


def check_adapter_base(manifest: dict[str, Any], base_model: str, source: str) -> None:
    """Raise unless ``base_model`` is the base the adapter of the manifest from ``source`` was trained on."""
    saved = manifest["base_model"]
    current = base_model_identity(base_model)
    if (saved["files"] is None) != (current["files"] is None):
        by = {True: "the hashes of its weight files (a local directory)", False: "its Hub commit"}
        raise ValueError(
            f"{source} identifies its base {saved['name']} by {by[saved['files'] is not None]}, but model.name "
            f"({base_model}) by {by[current['files'] is not None]}, so they cannot be compared: spell model.name the "
            "way the run that saved it did"
        )
    if saved["files"] is not None:
        if current["files"] != saved["files"]:
            raise ValueError(
                f"{source} was trained on the base at {saved['name']}, and the weight files of model.name "
                f"({base_model}) differ from it"
            )
    elif saved["revision"] is not None:
        if current["revision"] != saved["revision"]:
            raise ValueError(
                f"{source} was trained on {saved['name']} at commit {saved['revision']}, but model.name is "
                f"{base_model} at {current['revision'] or 'no cached commit'}"
            )
    elif saved["name"] != base_model:
        raise ValueError(f"{source} was trained on {saved['name']}, but model.name is {base_model}")


def check_adapter_init(manifest: dict[str, Any], model: nn.Module, adapter: CheckpointAdapter, source: str) -> None:
    """Raise unless the adapter of the manifest from ``source`` can start this run's adapter: the same base, rank,
    alpha, adapted modules and layout."""
    check_adapter_base(manifest, adapter.base_model, source)
    expected = {
        "rank": adapter.lora.rank,
        "alpha": adapter.lora.alpha,
        "target_modules": lora_target_modules(model),
        "layout": adapter_layout(model),
    }
    changed = [
        f"{key} {manifest[key]!r} there, {value!r} here" for key, value in expected.items() if manifest[key] != value
    ]
    if changed:
        raise ValueError(f"The adapter of {source} does not match model.lora: {'; '.join(changed)}")
