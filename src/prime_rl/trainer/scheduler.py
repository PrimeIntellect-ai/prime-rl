from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

from prime_rl.configs.trainer import SchedulerConfig
from prime_rl.trainer.optim import OffloadOptimizer, OptimizerLike


def _get_base_optimizer(optimizer: OptimizerLike) -> Optimizer:
    """Extract the base optimizer from a potentially wrapped optimizer."""
    if isinstance(optimizer, OffloadOptimizer):
        return optimizer.base_optimizer
    return optimizer


def setup_constant_scheduler(optimizer: Optimizer) -> LRScheduler:
    """Create a constant learning rate scheduler."""
    return ConstantLR(optimizer, factor=1.0)


def setup_linear_scheduler(
    optimizer: Optimizer, max_steps: int | None, warmup_steps: int, decay_steps: int, lr: float, min_lr: float
) -> LRScheduler:
    """Create a linear (WSD) learning rate scheduler."""
    # Create schedulers for each phase
    schedulers, milestones = [], []

    assert warmup_steps > 0 or decay_steps > 0, (
        "Either warmup steps or decay steps must be specified for a linear scheduler"
    )

    # Add warmup (if any)
    min_lr_factor = min_lr / lr if min_lr > 0 else 1e-8
    if warmup_steps > 0:
        warmup_scheduler = LinearLR(optimizer, start_factor=min_lr_factor, end_factor=1.0, total_iters=warmup_steps)
        schedulers.append(warmup_scheduler)
        milestones.append(warmup_steps)

    # Add decay (if any)
    if decay_steps > 0:
        assert max_steps is not None, "max_steps must be specified when specifying decay_steps"
        decay_start_step = max_steps - decay_steps
        assert decay_start_step >= warmup_steps, (
            f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) must not exceed max_steps ({max_steps})"
        )
        constant_steps = decay_start_step - warmup_steps
        constant_scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1.0, total_iters=constant_steps)
        decay_scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=min_lr_factor, total_iters=decay_steps - 1)
        schedulers.append(constant_scheduler)
        schedulers.append(decay_scheduler)
        milestones.append(decay_start_step)

    # Return single scheduler if only one phase, otherwise combine with SequentialLR
    if len(schedulers) == 1:
        return schedulers[0]

    return SequentialLR(optimizer, schedulers, milestones=milestones)


def setup_cosine_scheduler(
    optimizer: Optimizer, max_steps: int | None, warmup_steps: int, lr: float, min_lr: float
) -> LRScheduler:
    """Create a cosine learning rate scheduler."""
    # Create schedulers for each phase
    schedulers, milestones = [], []

    assert max_steps is not None, "max_steps must be specified when specifying decay_steps"

    # Add warmup (if any)
    if warmup_steps > 0:
        min_lr_factor = min_lr / lr if min_lr > 0 else 1e-8
        warmup_scheduler = LinearLR(optimizer, start_factor=min_lr_factor, end_factor=1.0, total_iters=warmup_steps)
        schedulers.append(warmup_scheduler)
        milestones.append(warmup_steps)

    decay_steps = max_steps - warmup_steps
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=min_lr)
    schedulers.append(cosine_scheduler)

    # Return single scheduler if only one phase, otherwise combine with SequentialLR
    if len(schedulers) == 1:
        return schedulers[0]

    return SequentialLR(optimizer, schedulers, milestones=milestones)


def setup_scheduler(
    optimizer: OptimizerLike,
    scheduler_config: SchedulerConfig,
    max_steps: int | None,
    lr: float,
) -> LRScheduler:
    """Create learning rate scheduler based on config.

    Handles CPUOffloadOptimizer by extracting the base optimizer for the scheduler.
    """
    base_optimizer = _get_base_optimizer(optimizer)

    match scheduler_config.type:
        case "constant":
            return setup_constant_scheduler(base_optimizer)
        case "linear":
            return setup_linear_scheduler(
                base_optimizer,
                max_steps=max_steps,
                warmup_steps=scheduler_config.warmup_steps,
                decay_steps=scheduler_config.decay_steps,
                lr=lr,
                min_lr=scheduler_config.min_lr,
            )
        case "cosine":
            return setup_cosine_scheduler(
                base_optimizer,
                max_steps=max_steps,
                warmup_steps=scheduler_config.warmup_steps,
                lr=lr,
                min_lr=scheduler_config.min_lr,
            )
        case _:
            raise ValueError(f"Invalid scheduler type: {scheduler_config.type}")


def apply_resumed_lr_override(
    optimizer: OptimizerLike,
    scheduler: LRScheduler,
    configured_lr: float,
) -> tuple[float, float] | None:
    """Apply ``configured_lr`` when resuming a checkpoint whose saved LR differs.

    ``ckpt_manager.load`` restores both ``optimizer.param_groups[i]["lr"]`` and
    ``scheduler.base_lrs`` / ``scheduler._last_lr`` from the checkpoint, silently
    discarding an LR bump edited into the resume config. When ``configured_lr``
    differs from the loaded base LR, rescale param-group LRs and scheduler base LRs
    proportionally so the new peak LR takes effect while preserving schedule progress
    and any per-group LR ratios.
    """
    base_optimizer = _get_base_optimizer(optimizer)
    base_lrs = getattr(scheduler, "base_lrs", None)
    if base_lrs:
        loaded_base_lr = float(base_lrs[0])
    elif base_optimizer.param_groups:
        loaded_base_lr = float(base_optimizer.param_groups[0].get("initial_lr", base_optimizer.param_groups[0]["lr"]))
    else:
        return None

    target_lr = float(configured_lr)
    if abs(loaded_base_lr - target_lr) <= 1e-12 * max(abs(loaded_base_lr), abs(target_lr), 1.0):
        return None

    scale = target_lr / loaded_base_lr if loaded_base_lr > 0.0 else None

    for group in base_optimizer.param_groups:
        if scale is not None:
            group["lr"] = float(group["lr"]) * scale
            if "initial_lr" in group:
                group["initial_lr"] = float(group["initial_lr"]) * scale
        else:
            group["lr"] = target_lr
            if "initial_lr" in group:
                group["initial_lr"] = target_lr

    def _rescale_scheduler(sched: LRScheduler) -> None:
        if hasattr(sched, "base_lrs") and sched.base_lrs:
            sched.base_lrs = [
                (float(lr) * scale if scale is not None else target_lr) for lr in sched.base_lrs
            ]
        if hasattr(sched, "_last_lr") and sched._last_lr:
            sched._last_lr = [
                (float(lr) * scale if scale is not None else target_lr) for lr in sched._last_lr
            ]
        for child in getattr(sched, "_schedulers", ()) or ():
            _rescale_scheduler(child)

    _rescale_scheduler(scheduler)
    return loaded_base_lr, target_lr
