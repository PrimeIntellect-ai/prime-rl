"""The NVFP4 expert GEMMs on SM90, which has no FP4 tensor cores: ``x @ weight[e].T`` per expert group on the
operands dequantized exactly into FP16 (E2M1 times E4M3, scaled by 2^-7, has at most 6 significant bits), accumulated
in FP32, with the NVFP4 epilogue fused: the per-token and per-expert scales and, for GEMM1, the SwiGLU apply to the
FP32 result before its single BF16 rounding."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

# Rows per program: each expert group's rows in blocks of BLOCK_M
BLOCK_M = 128
_BLOCK_K = 64


@triton.jit
def _grouped_gemm_kernel(
    a_desc,
    w_desc,
    token_scale_ptr,
    expert_scale_ptr,
    block_start_ptr,
    block_expert_ptr,
    offsets_ptr,
    out_ptr,
    gate_up_ptr,
    n,
    k,
    limit,
    GATED: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Column blocks vary fastest, so the programs of one row block run together and share its rows in L2
    expert = tl.load(block_expert_ptr + tl.program_id(1))
    if expert < 0:
        return
    first_row = tl.load(block_start_ptr + tl.program_id(1))
    rows = first_row + tl.arange(0, BLOCK_M)
    end = tl.load(offsets_ptr + expert)
    first_col = tl.program_id(0) * BLOCK_N
    cols = first_col + tl.arange(0, BLOCK_N)
    weight_row = expert * (2 * n if GATED else n) + first_col
    # Rows past the group belong to the next one and only skip the store; rows past the input load as zero
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if GATED:
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, k, BLOCK_K):
        a = a_desc.load([first_row, start])
        acc = tl.dot(a, w_desc.load([weight_row, start]).T, acc)
        if GATED:
            acc_up = tl.dot(a, w_desc.load([weight_row + n, start]).T, acc_up)

    in_group = rows < end
    # 2^14 undoes the operands' 2^-7 exactly; the decode scales multiply first, as in the reference path
    scale = tl.load(token_scale_ptr + rows, mask=in_group, other=0.0) * tl.load(expert_scale_ptr + expert)
    first = acc * 16384.0 * scale[:, None]
    mask = in_group[:, None]
    out_cols = 2 * n if GATED else n
    if GATED:
        up = acc_up * 16384.0 * scale[:, None]
        gate_up_ptrs = gate_up_ptr + rows[:, None].to(tl.int64) * out_cols + cols[None, :]
        tl.store(gate_up_ptrs, first.to(tl.bfloat16), mask=mask)
        tl.store(gate_up_ptrs + n, up.to(tl.bfloat16), mask=mask)
        gate = first
        if CLAMP:
            gate = tl.minimum(gate, limit)
            up = tl.minimum(tl.maximum(up, -limit), limit)
        # torch's F.silu: x / (1 + exp(-x)) in IEEE FP32
        first = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up
    tl.store(out_ptr + rows[:, None].to(tl.int64) * n + cols[None, :], first.to(tl.bfloat16), mask=mask)


def nvfp4_grouped_gemm(
    a: torch.Tensor,
    token_scales: torch.Tensor,
    weight: torch.Tensor,
    expert_scales: torch.Tensor,
    block_starts: torch.Tensor,
    block_experts: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    gate_up_out: torch.Tensor | None = None,
    limit: float | None = None,
) -> None:
    """``a`` ``[M, K]`` and ``weight`` ``[E, N, K]`` FP16 NVFP4 values times 2^-7 (``dequant_act``'s format), with FP32
    ``token_scales`` ``[M]`` and ``expert_scales`` ``[E]``. Row block ``i`` covers rows ``block_starts[i]`` onward of
    expert ``block_experts[i]`` (-1: none) up to its group's end ``offsets[e]``. Writes the BF16 result of each group's
    rows to ``out``; with ``gate_up_out``, ``weight`` holds gate and up halves: the BF16 gate/up go there and
    ``silu(gate) * up`` (gate clamped to ``max=limit``, up to ``[-limit, limit]`` when ``limit`` is set) to ``out``."""
    num_rows, k = a.shape
    n = out.shape[1]
    gated = gate_up_out is not None
    # GEMM1 holds a gate and an up accumulator
    block_n = 64 if gated else 128
    if k % _BLOCK_K or n % block_n:
        raise ValueError(f"NVFP4 grouped GEMM needs K divisible by {_BLOCK_K} and N by {block_n}, got {k} and {n}")
    if num_rows == 0:
        return
    weight = weight.view(-1, k)
    _grouped_gemm_kernel[(n // block_n, block_experts.numel())](
        TensorDescriptor(a, [num_rows, k], [k, 1], [BLOCK_M, _BLOCK_K]),
        TensorDescriptor(weight, [weight.shape[0], k], [k, 1], [block_n, _BLOCK_K]),
        token_scales,
        expert_scales,
        block_starts,
        block_experts,
        offsets,
        out,
        gate_up_out if gated else out,
        n,
        k,
        limit if limit is not None else 0.0,
        GATED=gated,
        CLAMP=limit is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=_BLOCK_K,
        num_warps=8,
        num_stages=3,
    )
