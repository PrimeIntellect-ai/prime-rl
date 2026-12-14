import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from prime_rl.configs.components.trainer.model import OffloadMode
from prime_rl.configs.components.trainer.optim import OptimizerConfig
from prime_rl.trainer.models.fusions import get_model_packed_parameters
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.optim.base import OffloadOptimizer as OffloadOptimizer
from prime_rl.trainer.optim.base import OptimizerLike
from prime_rl.trainer.optim.muon import Muon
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
            matrix_partitions = _matrix_partitions(model, muon_params)
        optimizer = FullCPUOffloadOptimizer(
            optimizer,
            master_weights=master_weights,
            dp_replicate=parallel_dims.dp_replicate,
            matrix_partitions=matrix_partitions,
        )
        return optimizer, optimizer._gradient_manager

    if cpu_offload:
        get_logger().info("Wrapping optimizer with CPUOffloadOptimizer for optimizer state CPU offloading")
        return CPUOffloadOptimizer(optimizer), None

    return optimizer, None


@torch.no_grad()
def initialize_optimizer_state(optimizer: OptimizerLike) -> None:
    """Create the state the first step would, so that a checkpoint load fills it in place. Without it, DCP creates
    the state with a zero-gradient step, which allocates a gradient for every parameter and compiles Muon's updates.
    Full offload creates its CPU state itself; SignSGD has none."""
    offload = optimizer if isinstance(optimizer, CPUOffloadOptimizer) else None
    if offload is not None:
        optimizer = offload.base_optimizer
    if isinstance(optimizer, Muon):
        optimizer.initialize_state(offload.new_checkpoint_moment if offload else None)
    elif isinstance(optimizer, AdamW):
        for group in optimizer.param_groups:
            # AdamW keeps `step` on the parameter's device only when fused or capturable
            on_param_device = group["fused"] or group["capturable"]
            for param in group["params"]:
                state = optimizer.state[param]
                if state:
                    continue
                state["step"] = torch.zeros((), dtype=torch.float32, device=param.device if on_param_device else "cpu")
                keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if group["amsgrad"] else ("exp_avg", "exp_avg_sq")
                for key in keys:
                    state[key] = offload.new_checkpoint_moment(param, key) if offload else torch.zeros_like(param)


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
    trainable_params = [p for _, p in named_params if p.requires_grad]
    match config.type:
        case "adamw":
            return AdamW(
                params=trainable_params,
                lr=lr,
                weight_decay=config.weight_decay,
                betas=(config.betas1, config.betas2),
                eps=config.eps,
                fused=fused_adamw,
            )
        case "muon":
            return _create_muon_optimizer(config, named_params, model, lr, cpu_masters)
        case "sign_sgd":
            return SignSGD(
                params=trainable_params,
                lr=lr,
                weight_decay=config.weight_decay,
            )


def _create_muon_optimizer(
    config: OptimizerConfig,
    named_params: list[tuple[str, nn.Parameter]],
    model: nn.Module | None,
    lr: float | None = None,
    cpu_masters: bool = False,
) -> Optimizer:
    # By name: under full offload, ``named_params`` holds the CPU masters, which carry the model parameters' names
    ngram_table_names = set()
    if model is not None:
        ngram_table_params = {
            p for module in model.modules() if isinstance(module, NGramTable) for p in module.parameters()
        }
        ngram_table_names = {n for n, p in model.named_parameters() if p in ngram_table_params}

    def muon_enabled(n, p):
        if p.ndim < 2:
            return False
        if "lm_head" in n:
            return False
        if "embed_tokens" in n:
            return False
        if n in ngram_table_names:
            return False
        # Expert biases should not go to Muon (and would also raise under EP).
        if "mlp.experts" in n and n.endswith("_bias"):
            return False
        return True

    muon_params = []
    expert_params = []
    router_params = []
    adamw_params = []
    for n, p in named_params:
        if p.requires_grad and muon_enabled(n, p):
            if "mlp.experts" in n:
                expert_params.append(p)
            elif "mlp.router" in n:
                router_params.append(p)
            else:
                muon_params.append(p)
        elif p.requires_grad:
            adamw_params.append(p)
        else:
            pass

    # The groups (and their order) and keys that Muon checkpoints have always had, so checkpoints resume either way.
    # The expert group's mesh name is not read here, and a load keeps the run's own (RUN_PARAM_GROUP_KEYS).
    param_groups = [dict(params=muon_params, algorithm="muon")]
    if expert_params:
        param_groups.append(dict(params=expert_params, algorithm="muon", distributed_mesh_name=None))
    if router_params:
        param_groups.append(dict(params=router_params, algorithm="muon"))
    param_groups.append(dict(params=adamw_params, algorithm="adamw"))

    partitions = {}
    if model is not None and not cpu_masters:
        muon_params = {p for group in param_groups if group["algorithm"] == "muon" for p in group["params"]}
        partitions = _matrix_partitions(model, muon_params)

    # The offloaded step partitions the model parameters (see FullCPUOffloadOptimizer).
    return (CPUMasterMuon if cpu_masters else Muon)(
        param_groups,
        lr=lr,
        mu=config.mu,
        betas=(config.betas1, config.betas2),
        weight_decay=config.weight_decay,
        epsilon=config.eps,
        nesterov=config.nesterov,
        update_rms=config.update_rms,
        newton_schulz=config.newton_schulz_schedule,
        matrix_partitions=partitions,
    )


def _matrix_partitions(model: nn.Module, params: set[nn.Parameter]) -> dict[nn.Parameter, tuple[int, ...]]:
    """The row counts of the matrices packed into each of ``params``, by parameter.

    Runtime fusions pack several logical matrices into one physical parameter. Muon orthogonalizes each of them
    separately, so a packed parameter trains exactly as the matrices it replaces would. Packed biases and frozen
    parameters are not Muon's."""
    partitions = {}
    for packed_info in get_model_packed_parameters(model):
        sizes = packed_info.spec.muon_matrix_partitions(packed_info.parameter)
        if sizes is not None and packed_info.parameter in params:
            partitions[packed_info.parameter] = tuple(sizes)
    return partitions
