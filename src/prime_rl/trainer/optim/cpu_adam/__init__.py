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
def accumulate_bfloat16_with_norm_multi_(
    gradient_sums: list[torch.Tensor],
    grads: list[torch.Tensor],
    first: list[bool],
    *,
    squared_norms: torch.Tensor | None = None,
) -> None:
    """``gradient_sum = grad`` for a step's first gradient and ``gradient_sum += grad`` after, rounded to BF16.
    With ``squared_norms`` (FP64, one per tensor), adds the squared norm of each new BF16 sum in the same pass."""
    _extension().accumulate_bfloat16_with_norm_multi_(gradient_sums, grads, first, squared_norms)


@torch.no_grad()
def gather_to_buffer(
    buffer: torch.Tensor,
    tensors: list[torch.Tensor],
    byte_offsets: list[int],
) -> None:
    """Parallel memcpy from contiguous CPU ``tensors`` into a flat uint8 ``buffer`` at ``byte_offsets``."""
    _extension().gather_to_buffer(buffer, tensors, byte_offsets)


@torch.no_grad()
def scatter_from_buffer(
    buffer: torch.Tensor,
    tensors: list[torch.Tensor],
    byte_offsets: list[int],
) -> None:
    """Parallel memcpy from a flat uint8 ``buffer`` at ``byte_offsets`` back into contiguous CPU ``tensors``."""
    _extension().scatter_from_buffer(buffer, tensors, byte_offsets)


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
