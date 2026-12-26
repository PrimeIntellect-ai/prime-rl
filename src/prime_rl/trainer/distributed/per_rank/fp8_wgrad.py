"""K-grouped 1d1d FP8 weight-gradient GEMM for the routed experts (vendored as `csrc/fp8_wgrad_1d1d.cu`), and the
CUDA kernels that write its operands: ``out[e] = A[e] @ B[e].T`` over each expert's padded rows, with ``A`` and ``B``
cast per 128x1 block along the rows (the reduction axis), and a BF16 output written directly. One FFMA per 128 rows
promotes each block's partial sums into an fp32 accumulator, and CTAs claim (expert, tile) pairs from a global counter,
so skewed experts balance.

Operand layout is token-contiguous: ``A`` is ``[M, rows]`` (every expert's padded rows contiguous, row stride
``rows``) with ``[rows / 128, M]`` scales, and ``B`` is ``[N, rows]`` with ``[rows / 128, N]`` scales.
"""

import functools
from pathlib import Path

import torch
from torch import Tensor

_CSRC = Path(__file__).parent / "csrc"
WGRAD_1D1D_BLOCK_M = 256


@functools.cache
def _wgrad_1d1d():
    from torch.utils.cpp_extension import CUDA_HOME, load
    from vllm.third_party import deep_gemm

    return load(
        name="prime_fp8_wgrad_1d1d",
        sources=[str(_CSRC / "fp8_wgrad_1d1d.cu")],
        extra_include_paths=[str(Path(deep_gemm.__file__).parent / "include")],
        extra_cflags=["-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-lineinfo",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        extra_ldflags=[f"-L{CUDA_HOME}/lib64/stubs", "-lcuda"],
    )


def fp8_wgrad_1d1d(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], cu_seqlens: Tensor) -> Tensor:
    """``[E, M, N]`` BF16 ``A[:, s:e] @ B[:, s:e].T`` per expert over its padded rows ``cu_seqlens[e]:cu_seqlens[e+1]``,
    from token-contiguous FP8 operands ``A`` ``[M, rows]`` and ``B`` ``[N, rows]``, both cast per 128x1 block."""
    shape = (cu_seqlens.shape[0] - 1, a[0].shape[0], b[0].shape[0])
    if a[0].shape[1] == 0:
        return torch.zeros(shape, dtype=torch.bfloat16, device=a[0].device)
    out = torch.empty(shape, dtype=torch.bfloat16, device=a[0].device)
    tile_counter = torch.zeros(1, dtype=torch.int32, device=a[0].device)
    _wgrad_1d1d().grouped_gemm_1d1d(a[0], a[1], b[0], b[1], out, cu_seqlens, tile_counter, WGRAD_1D1D_BLOCK_M)
    return out


@functools.cache
def cuda_ops():
    """The CUDA SwiGLU backward and row gather that write the weight gradients' token-contiguous casts
    (`swiglu_backward_t.cu`)."""
    from torch.utils.cpp_extension import load

    return load(
        name="prime_swiglu_backward_t",
        sources=[str(_CSRC / "swiglu_backward_t.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
    )
