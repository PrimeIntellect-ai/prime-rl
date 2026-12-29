from functools import cache
from pathlib import Path
from types import ModuleType

import torch
from torch.utils.cpp_extension import load


def _cpu_build_options() -> tuple[str, list[str]]:
    capability = torch.backends.cpu.get_cpu_capability().upper()
    if capability == "AVX512":
        return "avx512", [
            "-DCPU_CAPABILITY=AVX512",
            "-DCPU_CAPABILITY_AVX512",
            "-mavx512f",
            "-mavx512dq",
            "-mavx512vl",
            "-mavx512bw",
            "-mfma",
        ]
    if capability == "AVX2":
        return "avx2", [
            "-DCPU_CAPABILITY=AVX2",
            "-DCPU_CAPABILITY_AVX2",
            "-mavx2",
            "-mfma",
            "-mf16c",
        ]
    return "default", []


@cache
def _extension() -> ModuleType:
    capability, capability_flags = _cpu_build_options()
    return load(
        name=f"prime_rl_cpu_adam_{capability}",
        sources=[str(Path(__file__).with_name("kernel.cpp"))],
        # No FMA contraction, so every inlined copy of a kernel's loop rounds alike and results don't depend on the
        # thread count.
        extra_cflags=["-O3", "-fopenmp", "-ffp-contract=off", *capability_flags],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )


def load_cpu_adamw_kernel() -> None:
    _extension()


def set_num_threads(num_threads: int) -> None:
    """Set the calling thread's intra-op thread count (and torch's process-wide default); later changes to the default
    don't reach the thread."""
    _extension().set_num_threads(num_threads)


@torch.no_grad()
def add_bfloat16_(destination: torch.Tensor, source: torch.Tensor) -> None:
    _extension().add_bfloat16_(destination, source)


@torch.no_grad()
def copy_bfloat16_(destination: torch.Tensor, source: torch.Tensor) -> None:
    _extension().copy_bfloat16_(destination, source)


@torch.no_grad()
def copy_or_add_bfloat16_multi_(
    destinations: list[torch.Tensor],
    sources: list[torch.Tensor],
    add: list[bool],
) -> None:
    _extension().copy_or_add_bfloat16_multi_(destinations, sources, add)


@torch.no_grad()
def adamw_step(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    state_steps: list[torch.Tensor],
    compute_params: list[torch.Tensor] | None = None,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    eps: float,
    gradient_scale: float,
) -> None:
    _extension().adamw_step(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        compute_params or [],
        lr,
        beta1,
        beta2,
        weight_decay,
        eps,
        gradient_scale,
    )


@torch.no_grad()
def squared_norm(tensors: list[torch.Tensor]) -> float:
    """The sum of the squares of FP32 and BF16 CPU tensors, without upcasting copies."""
    return _extension().squared_norm(tensors)


@torch.no_grad()
def muon_accumulate_multi_(
    momentums: list[torch.Tensor | None],
    gradient_sums: list[torch.Tensor],
    grads: list[torch.Tensor],
    first: list[bool],
    mus: list[float],
    *,
    gradient_scale: float,
    update_momentum: bool,
    squared_norms: torch.Tensor | None = None,
    write_updates: list[bool] | None = None,
    nesterov: list[bool] | None = None,
) -> None:
    """``gradient_sum = grad`` for a step's first gradient and ``gradient_sum += grad`` after. With
    ``update_momentum``, also ``momentum = mu * momentum + gradient_scale * grad`` for the first gradient and
    ``momentum += gradient_scale * grad`` after. With ``squared_norms`` (FP64, one per tensor), the squared norm of
    each new sum is added to it. With ``write_updates``, each flagged BF16 gradient is overwritten with the
    Newton-Schulz input of the new momentum and sum, as ``muon_update_input_`` computes it: with ``nesterov``,
    ``mu * momentum + gradient_scale * sum``. A None momentum (an FP8 one) keeps only the sum and its norm."""
    _extension().muon_accumulate_multi_(
        momentums,
        gradient_sums,
        grads,
        first,
        mus,
        gradient_scale,
        update_momentum,
        squared_norms,
        write_updates or [],
        nesterov or [],
    )


@torch.no_grad()
def muon_update_input_(
    momentum: torch.Tensor,
    gradient_sum: torch.Tensor,
    update: torch.Tensor,
    *,
    mu: float,
    momentum_decay: float,
    momentum_correction: float,
    gradient_scale: float,
    nesterov: bool,
) -> None:
    """``momentum = momentum_decay * momentum + momentum_correction * gradient_sum``, then the BF16 ``update`` is
    ``mu * momentum + gradient_scale * gradient_sum`` with Nesterov and ``momentum`` without."""
    _extension().muon_update_input_(
        momentum, gradient_sum, update, mu, momentum_decay, momentum_correction, gradient_scale, nesterov
    )


@torch.no_grad()
def muon_update_input_fp8_(
    values: torch.Tensor,
    scales: torch.Tensor,
    gradient_sum: torch.Tensor,
    update: torch.Tensor | None,
    *,
    cols: int,
    mu: float,
    momentum_decay: float,
    momentum_correction: float,
    gradient_scale: float,
    nesterov: bool,
) -> None:
    """``muon_update_input_`` on an FP8 momentum (``fp8_momentum``: E4M3 ``values`` of rows of ``cols``, one FP32 scale
    per 128 values of a row): ``momentum = momentum_decay * momentum + momentum_correction * gradient_sum``,
    requantized, then the optional BF16 ``update`` is ``mu * momentum + gradient_scale * gradient_sum`` with Nesterov
    and ``momentum`` without."""
    _extension().muon_update_input_fp8_(
        values, scales, gradient_sum, update, cols, mu, momentum_decay, momentum_correction, gradient_scale, nesterov
    )


@torch.no_grad()
def muon_apply_(
    param: torch.Tensor,
    delta: torch.Tensor,
    *,
    decay: float,
    scale: float = 1.0,
    compute: torch.Tensor | None = None,
) -> None:
    """``param = decay * param + scale * delta``; with ``compute`` (which may be ``delta``), also its BF16 copy."""
    _extension().muon_apply_(param, delta, compute, decay, scale)


@torch.no_grad()
def sign_sgd_step(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    compute_params: list[torch.Tensor] | None = None,
    *,
    lr: float,
    weight_decay: float,
) -> None:
    _extension().sign_sgd_step(
        params,
        grads,
        compute_params or [],
        lr,
        weight_decay,
    )
