import sys
from collections import defaultdict

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from prime_rl.configs.components.trainer.model import OffloadMode
from prime_rl.configs.components.trainer.optim import (
    MuonConfig,
    OptimizerConfig,
)
from prime_rl.trainer.models.fusions import get_model_packed_parameters
from prime_rl.trainer.models.layers.grouped_linear import GroupedLinear
from prime_rl.trainer.models.layers.lora.base import LoRAModule
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.models.layers.norms import Norm
from prime_rl.trainer.optim.base import OffloadOptimizer as OffloadOptimizer
from prime_rl.trainer.optim.base import OptimizerLike
from prime_rl.trainer.optim.muon import Muon, build_newton_schulz
from prime_rl.trainer.optim.offload import (
    FullCPUOffloadOptimizer,
    GradientOffloadManager,
    _create_cpu_master_weights,
)
from prime_rl.trainer.optim.offload_muon import CPUMasterMuon
from prime_rl.trainer.optim.sign_sgd import SignSGD
from prime_rl.trainer.optim.state_offload import CPUOffloadOptimizer
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.utils.logger import get_logger


def _norm_module_types() -> tuple[type[nn.Module], ...]:
    """Return norm module classes without eagerly importing optional model-family kernels such as ``fla``."""
    fla_modules = sys.modules.get("fla.modules")
    fused_cls = getattr(fla_modules, "FusedRMSNormGated", None)
    if isinstance(fused_cls, type) and issubclass(fused_cls, nn.Module):
        return (Norm, nn.LayerNorm, nn.RMSNorm, fused_cls)
    return (Norm, nn.LayerNorm, nn.RMSNorm)


def setup_optimizer(
    config: OptimizerConfig,
    named_params: list[tuple[str, nn.Parameter]],
    parallel_dims: ParallelDims,
    offload: OffloadMode = "none",
    model: nn.Module | None = None,
    full_offload_dtype_policy: dict[int, tuple[torch.dtype, torch.dtype]] | None = None,
) -> tuple[OptimizerLike, GradientOffloadManager | None]:
    cpu_offload = offload == "optimizer"
    full_offload = offload == "full"
    # Muon's offloaded step redoes clipped updates after backward, so it keeps gradient clipping.
    if full_offload and config.type != "muon" and config.max_norm is not None:
        get_logger().warning("Disabling gradient clipping because CPU optimizer offload updates during backward")
        config.max_norm = None
    optimizer_named_params = named_params
    master_weights = None
    if full_offload:
        if model is None:
            raise ValueError("CPU optimizer offload requires the model")
        if full_offload_dtype_policy is None:
            raise ValueError("CPU optimizer offload requires an explicit per-parameter dtype policy")
        optimizer_named_params, master_weights = _create_cpu_master_weights(
            model, named_params, dtype_policy=full_offload_dtype_policy
        )

    optimizer = _create_optimizer(
        config,
        optimizer_named_params,
        fused_adamw=config.type == "adamw" and not cpu_offload,
        model=model,
        cpu_masters=full_offload,
    )

    if full_offload:
        assert master_weights is not None
        get_logger().info("Using CPU offload for gradients and the optimizer step")
        matrix_partitions = None
        if config.type == "muon":
            muon_params = {
                master_weights[id(param)].model_param
                for group in optimizer.param_groups
                if group["algorithm"] == "muon"
                for param in group["params"]
            }
            matrix_partitions = muon_matrix_partitions(model, muon_params)
        optimizer = FullCPUOffloadOptimizer(
            optimizer,
            master_weights=master_weights,
            grad_budget_bytes=config.offload_grad_budget_mib * 2**20,
            dp_replicate=parallel_dims.dp_replicate,
            matrix_partitions=matrix_partitions,
            defer_momentum=config.type == "muon" and config.offload_defer_momentum,
        )
        return optimizer, optimizer._gradient_manager

    if cpu_offload:
        get_logger().info("Wrapping optimizer with CPUOffloadOptimizer for optimizer state CPU offloading")
        return CPUOffloadOptimizer(optimizer), None

    return optimizer, None


def _scaled_param_groups(
    config: OptimizerConfig,
    named_params: list[tuple[str, nn.Parameter]],
    lr: float,
) -> list:
    """Split trainable params into per-LR groups when ``embed_lr_scale`` or ``lm_head_lr_scale`` differs from 1.0."""
    scaled = {
        key: scale
        for key, scale in (("embed_tokens", config.embed_lr_scale), ("lm_head", config.lm_head_lr_scale))
        if scale != 1.0
    }
    if not scaled:
        return [p for _, p in named_params if p.requires_grad]
    buckets: dict[str, list[nn.Parameter]] = defaultdict(list)
    for n, p in named_params:
        if not p.requires_grad:
            continue
        tag = next((k for k in scaled if p.ndim == 2 and k in n), "default")
        buckets[tag].append(p)
    return [dict(params=buckets["default"], lr=lr)] + [
        dict(params=buckets[k], lr=lr * scale) for k, scale in scaled.items() if buckets[k]
    ]


def _create_optimizer(
    config: OptimizerConfig,
    named_params: list[tuple[str, nn.Parameter]],
    lr: float | None = None,
    fused_adamw: bool = False,
    model: nn.Module | None = None,
    cpu_masters: bool = False,
) -> Optimizer:
    """Create optimizer. If lr is None, uses config.lr. ``cpu_masters``: ``named_params`` are full offload's CPU
    masters."""
    if lr is None:
        lr = config.lr
    # Only hand trainable params to the optimizer. Frozen params (e.g. the DSA sparse
    # indexer, which runs under no_grad) carry no optimizer state, and including them
    # breaks strict checkpoint resume (DCP materializes state for every requires_grad
    # param at load time, mismatching the saved state). Muon filters internally below.
    match config.type:
        case "adamw":
            return AdamW(
                params=_scaled_param_groups(config, named_params, lr),
                lr=lr,
                weight_decay=config.weight_decay,
                betas=(config.betas1, config.betas2),
                eps=config.eps,
                fused=fused_adamw,
            )
        case "muon" | "dimuon":
            return _create_muon_optimizer(config, named_params, model, lr, cpu_masters)
        case "sign_sgd":
            return SignSGD(
                params=_scaled_param_groups(config, named_params, lr),
                lr=lr,
                weight_decay=config.weight_decay,
            )


# DeepSeek-V4.1 Algorithm 1 defaults for Sinkhorn embeddings
SINKHORN_ITERS = 11
SINKHORN_TAU = 1e-3
SINKHORN_NGRAM_LR_SCALE = 5.0

# Vision encoder submodules stay on AdamW (switching an AdamW-pretrained ViT to Muon degrades VLM quality).
_VISION_MODULES = ("visual", "vision_tower", "vision_model")


def _is_vision_param(name: str) -> bool:
    return any(part in _VISION_MODULES for part in name.split("."))


def muon_param_groups(
    config: MuonConfig,
    named_params: list[tuple[str, nn.Parameter]],
    model: nn.Module | None = None,
) -> list[dict]:
    """Partition ``named_params`` into Muon/Dimuon, AdamW (decayed and no-decay), and optional Sinkhorn embedding
    param groups."""
    # Match by name: under full offload, ``named_params`` holds the CPU masters, which carry the model params' names.
    ngram_table_names: set[str] = set()
    norm_param_names: set[str] = set()
    global_shapes: dict[str, tuple[int, ...]] = {}
    if model is not None:
        ngram_table_params = {
            p for module in model.modules() if isinstance(module, NGramTable) for p in module.parameters()
        }
        norm_types = _norm_module_types()
        norm_params = {p for module in model.modules() if isinstance(module, norm_types) for p in module.parameters()}
        for n, p in model.named_parameters():
            global_shapes[n] = tuple(p.shape)
            if p in ngram_table_params:
                ngram_table_names.add(n)
            if p in norm_params:
                norm_param_names.add(n)

    def is_embedding(n: str, p: nn.Parameter) -> bool:
        return p.ndim == 2 and ("lm_head" in n or "embed_tokens" in n or n in ngram_table_names)

    def muon_enabled(n: str, p: nn.Parameter) -> bool:
        shape = global_shapes.get(n, tuple(p.shape))
        if len(shape) < 2:
            return False
        if "lm_head" in n or "embed_tokens" in n or n in ngram_table_names:
            return False
        if _is_vision_param(n):
            return False
        # Expert biases should not go to Muon (and would also raise under EP).
        if "mlp.experts" in n and n.endswith("_bias"):
            return False
        # Depthwise conv1d ([C, 1, k]) and 1-row/1-col gate vectors ([1, D] / [D, 1]) are not 2-D matrices.
        # Use global (unsharded) shape so uneven FSDP2 CPU-offload shards agree across all ranks.
        if len(shape) == 3 and shape[-2] == 1:
            return False
        if len(shape) == 2 and min(shape) == 1:
            return False
        return True

    def decayed(n: str, p: nn.Parameter) -> bool:
        if n.endswith("bias"):
            return False
        if n in norm_param_names:
            return config.decay_norms
        return p.ndim >= 2

    scaled_groups = {
        key: scale
        for key, scale in (("embed_tokens", config.embed_lr_scale), ("lm_head", config.lm_head_lr_scale))
        if scale != 1.0
    }

    def route(n: str, p: nn.Parameter) -> str:
        if p.ndim == 2:
            for key in scaled_groups:
                if key in n:
                    return key
        if config.sinkhorn_embeddings and is_embedding(n, p):
            return "ngram" if n in ngram_table_names else "embeddings"
        if muon_enabled(n, p):
            if "mlp.experts" in n:
                return "experts"
            if "mlp.router" in n:
                return "router"
            return "matrix"
        return "adamw" if decayed(n, p) else "no_decay"

    routed: dict[str, list[nn.Parameter]] = defaultdict(list)
    for n, p in named_params:
        if p.requires_grad:
            routed[route(n, p)].append(p)

    # The groups (and their order) and keys that Muon checkpoints have always had, so checkpoints resume either way.
    # The expert group's mesh name is not read here, and a load keeps the run's own (RUN_PARAM_GROUP_KEYS).
    matrix_algorithm = "dimuon" if config.type == "dimuon" else "muon"
    matrix_group: dict = dict(algorithm=matrix_algorithm)
    groups: dict[str, dict] = {
        "matrix": matrix_group,
        "experts": dict(matrix_group, distributed_mesh_name=None),
        "router": matrix_group,
        "adamw": dict(algorithm="adamw"),
    }
    sinkhorn = dict(algorithm="sinkhorn", weight_decay=0.0, tau=SINKHORN_TAU, iters=SINKHORN_ITERS)
    if config.sinkhorn_embeddings:
        groups |= {
            "embeddings": dict(sinkhorn, lr_scale=1.0),
            "ngram": dict(sinkhorn, lr_scale=SINKHORN_NGRAM_LR_SCALE),
        }
    # Keep no_decay and optional scaled embedding groups last so default group indices never shift on resume.
    groups["no_decay"] = dict(algorithm="adamw", weight_decay=0.0)
    embed_base = sinkhorn if config.sinkhorn_embeddings else dict(algorithm="adamw")
    for key, scale in scaled_groups.items():
        groups[key] = dict(embed_base, lr_scale=scale)
    # The main matrix and AdamW groups always exist, even if empty.
    return [dict(params=routed[k], **g) for k, g in groups.items() if routed[k] or k in ("matrix", "adamw")]


def _create_muon_optimizer(
    config: MuonConfig,
    named_params: list[tuple[str, nn.Parameter]],
    model: nn.Module | None,
    lr: float | None = None,
    cpu_masters: bool = False,
) -> Optimizer:
    param_groups = muon_param_groups(config, named_params, model)

    partitions: dict[nn.Parameter, tuple[int, ...]] = {}
    if model is not None and not cpu_masters:
        matrix_params = {
            p for group in param_groups if group["algorithm"] in ("muon", "dimuon") for p in group["params"]
        }
        partitions = muon_matrix_partitions(model, matrix_params)

    schedule = build_newton_schulz(
        method=config.newton_schulz.method,
        steps=config.newton_schulz.steps,
        refine_steps=config.newton_schulz.refine_steps,
        dtype=config.newton_schulz.dtype,
    )

    # The offloaded step partitions the model parameters (see FullCPUOffloadOptimizer).
    return (CPUMasterMuon if cpu_masters else Muon)(
        param_groups,
        lr=lr if lr is not None else config.lr,
        mu=config.mu,
        betas=(config.betas1, config.betas2),
        weight_decay=config.weight_decay,
        epsilon=config.eps,
        nesterov=config.type != "dimuon",
        update_rms=config.update_rms,
        newton_schulz=schedule,
        bf16_momentum=config.bf16_momentum,
        matrix_partitions=partitions,
    )


def muon_matrix_partitions(
    model: nn.Module,
    params: set[nn.Parameter],
) -> dict[nn.Parameter, tuple[int, ...]]:
    """The row counts of the matrices packed into each of ``params``, by parameter.

    Runtime fusions, ``GroupedLinear`` layers, and per-head attention partitions (Q/K per head, V whole as in
    DeepSeek-V4.1) pack several logical matrices into one physical parameter. Muon/Dimuon orthogonalizes each of
    them separately. Packed biases and frozen parameters are not Muon's.
    """
    partitions: dict[nn.Parameter, tuple[int, ...]] = {}
    for packed_info in get_model_packed_parameters(model):
        sizes = packed_info.spec.muon_matrix_partitions(packed_info.parameter)
        if sizes is not None and packed_info.parameter in params:
            partitions[packed_info.parameter] = tuple(sizes)
    for module in model.modules():
        if isinstance(module, GroupedLinear) and module.weight in params:
            partitions[module.weight] = (module.out_features // module.n_groups,) * module.n_groups
    partitions |= muon_head_partitions(model, params)
    return partitions


def muon_head_partitions(model: nn.Module, muon_params: set[nn.Parameter]) -> dict[nn.Parameter, tuple[int, ...]]:
    """Per-head Muon for prime-rl attention modules (Q/K and output gates per head; V, O, and latent/indexer
    projections whole).

    Every prime-rl attention module implements ``muon_head_partitions()`` and accounts for all of its non-LoRA Muon
    parameters, either partitioning them or mapping them to None (kept whole). Modules without the hook (e.g.
    HuggingFace attention layers), frozen modules, and ``LoRAModule`` adapters are left whole.
    """
    lora_params = {p for module in model.modules() if isinstance(module, LoRAModule) for p in module.parameters()}
    partitions: dict[nn.Parameter, tuple[int, ...]] = {}
    for name, module in model.named_modules():
        if not hasattr(module, "muon_head_partitions"):
            continue
        if not any(p in muon_params and p not in lora_params for p in module.parameters()):
            continue
        module_partitions = module.muon_head_partitions()
        missed = [
            n
            for n, p in module.named_parameters()
            if p in muon_params and p not in lora_params and p not in module_partitions
        ]
        if missed:
            raise ValueError(f"{type(module).__name__} ({name}) does not partition or keep whole: {missed}")
        for param, sizes in module_partitions.items():
            if param in muon_params and sizes is not None:
                partitions[param] = tuple(sizes)
    return partitions
