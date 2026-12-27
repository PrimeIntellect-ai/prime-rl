"""Routed experts with the numerics of vLLM's online ``nvfp4_per_token`` MoE (FlashInfer TRT-LLM kernel).

Forward: the GEMM operands are bit-identical to the engines'. Activations go through FlashInfer's per-token NVFP4
quantizer (the kernel the engines run on the GEMM1 input and, after SwiGLU, on the GEMM2 input), weights through
vLLM's load-time NVFP4 quantizer (one FP32 scale per expert, E4M3 scales per 16 values). The GEMMs run on the FP4
tensor cores (cuBLASLt block-scaled NVFP4, one expert group at a time) on SM100. SM90 has none and multiplies the
operands dequantized exactly into FP16 (E2M1 times E4M3 has at most 6 significant bits) with FP32 accumulation, as the
H200 engines do, so only the accumulation order differs. Either way the per-token and per-expert scales and, after
GEMM1, the activation apply to the FP32 result before the single BF16 rounding, as in the engine's GEMM epilogue.

Backward (``backward``): ``mxfp8`` runs MXFP8 dgrad and wgrad on the forward's NVFP4 operands, requantized to MXFP8
straight from their packed form; ``bf16`` runs BF16 dgrad on the weights the forward computed with and BF16 wgrad on
the BF16 inputs. Both go straight through the quantizers.
"""

import importlib
import os
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from prime_rl.trainer.models.kernels.nvfp4_epilogue import nvfp4_epilogue, swiglu_backward, zero_rows_from
from prime_rl.trainer.models.kernels.nvfp4_grouped_gemm import BLOCK_M, nvfp4_grouped_gemm
from prime_rl.trainer.models.kernels.nvfp4_to_mxfp8 import nvfp4_to_bf16, nvfp4_to_mxfp8_columns
from prime_rl.trainer.models.layers.activations import ClampedSilu, Silu
from prime_rl.trainer.models.layers.expert_compute import to_local
from prime_rl.trainer.models.layers.nvfp4_weights import (
    NVFP4ExpertMaster,
    NVFP4ExpertWeight,
    hopper_kernels,
    quantize_weights,
)

if TYPE_CHECKING:
    from prime_rl.trainer.models.layers.moe import GroupedExperts

# FlashInfer's per-token recipe: per-token decode scale = row amax / (448 * 6).
_PER_TOKEN_GLOBAL_SCALE_INV = 1.0 / (448.0 * 6.0)


def quantize_activations(x: torch.Tensor, four_over_six: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashInfer's per-token NVFP4 quantizer, as ``quantize_nvfp4_per_token_input`` and the TRT-LLM MoE's GEMM2
    requantization run it: packed E2M1 ``[M, K // 2]``, E4M3 block scales ``[M, K // 16]``, FP32 decode scales
    ``[M]``."""
    from flashinfer import SfLayout, nvfp4_quantize
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    packed, block_scales, token_scales = nvfp4_quantize(
        x.contiguous(),
        _PER_TOKEN_GLOBAL_SCALE_INV,
        sfLayout=SfLayout.layout_linear,
        per_token_activation=True,
        nvfp4_4over6=NVFP44Over6Config() if four_over_six else None,
    )
    return packed.view(torch.uint8), block_scales.view(torch.float8_e4m3fn).view(x.shape[0], -1), token_scales.view(-1)


def _blocked(block_scales: torch.Tensor) -> torch.Tensor:
    """``[..., rows, K // 16]`` E4M3 block scales, ``rows`` a multiple of 128 and ``K // 16`` of 4, in cuBLAS's 128x4
    block layout: ``[..., rows // 128 * K // 64, 512]``, one 128x4 tile per row."""
    *batch, rows, cols = block_scales.shape
    tiles = block_scales.view(torch.uint8).view(*batch, rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(*range(len(batch)), -5, -2, -3, -4, -1).reshape(*batch, -1, 512).view(torch.float8_e4m3fn)


def _nvfp4_grouped_mm(x, weight, bounds: list[int], epilogue) -> None:
    """Per expert group, ``x @ weight[e].T`` on NVFP4 operands with an FP32 result, handed to
    ``epilogue(result, expert, start)``, which applies the per-token and per-expert scales and stores it, as the
    engine's GEMM epilogue does."""
    x_packed, x_block_scales, _ = x
    w_packed, w_block_scales, _ = weight
    device = x_packed.device
    counts = [end - start for start, end in zip(bounds[:-1], bounds[1:])]
    # Every group's activation scales padded to whole 128-row tiles, so each group's blocked scales are one slice
    tiles = [-(-count // 128) for count in counts]
    tile_starts = [0]
    for count_tiles in tiles:
        tile_starts.append(tile_starts[-1] + count_tiles)
    shift = torch.tensor([128 * tile - start for tile, start in zip(tile_starts, bounds)], device=device)
    rows = torch.arange(bounds[-1], device=device)
    rows += torch.repeat_interleave(shift[:-1], torch.tensor(counts, device=device), output_size=bounds[-1])
    padded = torch.zeros(128 * tile_starts[-1], x_block_scales.shape[1], dtype=torch.uint8, device=device)
    padded[rows] = x_block_scales[: bounds[-1]].view(torch.uint8)
    x_scales = _blocked(padded)
    w_scales = _blocked(w_block_scales)
    tile_rows = x_block_scales.shape[1] // 4

    # One group's FP32 result at a time
    buffer = torch.empty(max(counts, default=0), w_packed.shape[1], dtype=torch.float32, device=device)
    for expert, (start, count) in enumerate(zip(bounds[:-1], counts)):
        if count:
            first = tile_starts[expert] * tile_rows
            result = buffer[:count]
            torch._scaled_mm(
                x_packed[start : start + count].view(torch.float4_e2m1fn_x2),
                w_packed[expert].view(torch.float4_e2m1fn_x2).T,
                x_scales[first : first + tiles[expert] * tile_rows].flatten(),
                w_scales[expert].flatten(),
                out_dtype=torch.float32,
                out=result,
            )
            epilogue(result, expert, start)


def _nvfp4_gemm(x, weight, bounds: list[int], out, gate_up_out=None, limit=None) -> None:
    """SM100: ``x @ weight[e].T`` per expert group into BF16 ``out``, or with ``gate_up_out`` the BF16 gate/up there and
    their SwiGLU in ``out``."""
    token_scales, expert_scales = x[2], weight[2]
    for buffer in (out, gate_up_out):
        if buffer is not None:
            buffer[bounds[-1] :] = 0

    def epilogue(result, expert, start):
        rows = slice(start, start + len(result))
        gate_up_rows = None if gate_up_out is None else gate_up_out[rows]
        nvfp4_epilogue(result, token_scales[rows], expert_scales, expert, out[rows], gate_up_rows, limit)

    _nvfp4_grouped_mm(x, weight, bounds, epilogue)


def _hopper_routing(offsets: torch.Tensor, num_rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM90's routing, without the host: each expert group's rows in blocks of ``BLOCK_M`` rows, with the first row and
    the expert of each block (-1 past the last), and the groups' ends."""
    num_experts = offsets.numel()
    counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
    blocks_per_expert = (counts + BLOCK_M - 1) // BLOCK_M
    block_ends = torch.cumsum(blocks_per_expert, dim=0, dtype=torch.int32)
    blocks = torch.arange(-(-num_rows // BLOCK_M) + num_experts, device=offsets.device, dtype=torch.int32)
    expert = torch.searchsorted(block_ends, blocks, right=True, out_int32=True)
    in_range = expert < num_experts
    expert = expert.clamp(max=num_experts - 1)
    starts = (offsets - counts)[expert] + (blocks - (block_ends - blocks_per_expert)[expert]) * BLOCK_M
    return starts, torch.where(in_range, expert, -1), offsets


def _hopper_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SM90: `quantize_activations` with the sm90 quantizer (bit-identical, 4/6 its only scaling), its values
    dequantized exactly into FP16 (times 2^-7), and the per-token decode scales."""
    return hopper_kernels().quantize_act_f16(x.contiguous())


def _hopper_gemm(x, weight, routing, out, gate_up_out=None, limit=None) -> None:
    """SM90: `_nvfp4_gemm` on the NVFP4 values dequantized exactly into FP16."""
    w_packed, w_block_scales, expert_scales = weight
    num_experts, n, half_k = w_packed.shape
    w_values = hopper_kernels().dequant_act(
        w_packed.view(torch.uint8).reshape(-1, half_k), w_block_scales.view(torch.uint8).reshape(num_experts * n, -1)
    )
    nvfp4_grouped_gemm(x[0], x[1], w_values.view(num_experts, n, -1), expert_scales, *routing, out, gate_up_out, limit)
    for buffer in (out, gate_up_out):
        if buffer is not None:
            zero_rows_from(buffer, routing[-1][-1:])


def _weight_operands(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The NVFP4 operands of ``weight``: an all-gathered weight's, or quantized here."""
    if isinstance(weight, NVFP4ExpertWeight):
        return weight._packed, weight._block_scales, weight._expert_scales
    return quantize_weights(weight)


def _save(ctx, weight: torch.Tensor, w_quantized: tuple[torch.Tensor, ...], *tensors: torch.Tensor) -> None:
    """Save ``tensors`` and the weight's NVFP4 operands; an all-gathered weight stays on ``ctx`` instead, since FSDP
    gathers it again for the backward."""
    ctx.weight = weight if isinstance(weight, NVFP4ExpertWeight) else None
    ctx.save_for_backward(*tensors, *(() if ctx.weight is not None else w_quantized))


def _saved(ctx, count: int) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """The first ``count`` saved tensors and the weight's NVFP4 operands."""
    saved = ctx.saved_tensors
    return saved[:count], _weight_operands(ctx.weight) if ctx.weight is not None else saved[count:]


def _swiglu_limit(activation) -> float | None:
    """The clamp of a SwiGLU the fused epilogue runs; raises for other activations."""
    if activation is Silu or isinstance(activation, Silu):
        return None
    if isinstance(activation, ClampedSilu):
        return activation.limit
    raise ValueError(f"NVFP4 expert compute supports SiLU-gated experts, got {activation}.")


def _mxfp8_backward(grad_output, x, weight, offsets, mx, need_input: bool, need_weight: bool):
    """MXFP8 dgrad and wgrad of ``x @ weight[e].T`` on the NVFP4 operands, requantized from their packed form."""
    x_packed, x_block_scales, token_scales = x
    w_packed, w_block_scales, expert_scales = weight
    grad_input = grad_weight = None
    if need_input:
        grad_data, grad_scales = mx.quantize_rows(grad_output)
        # The weights as [E, K, N], quantized along N (the dgrad contraction)
        num_experts, n, _ = w_packed.shape
        weight_data, weight_scales = nvfp4_to_mxfp8_columns(
            w_packed, w_block_scales, expert_scales.unsqueeze(-1).expand(num_experts, n)
        )
        grad_input = torch._scaled_grouped_mm(
            grad_data,
            weight_data.transpose(-2, -1),
            mx._rearrange_token_scales(grad_scales, offsets),
            mx.triton_mx_block_rearrange_per_group_3d(weight_scales),
            offs=offsets,
            out_dtype=torch.bfloat16,
        )
    if need_weight:
        grad_data, grad_scales = mx._quantize_dim1(grad_output)
        # The activations as [K, M], quantized along M (the wgrad contraction)
        input_data, input_scales = nvfp4_to_mxfp8_columns(
            x_packed.unsqueeze(0), x_block_scales.unsqueeze(0), token_scales.unsqueeze(0)
        )
        scale_offsets = mx._pow2_groups(offsets // mx.TOKEN_GROUP_ALIGNMENT)
        grad_weight = torch._scaled_grouped_mm(
            grad_data,
            input_data[0].transpose(-2, -1),
            mx.triton_mx_block_rearrange_2d_K_groups(grad_scales, scale_offsets),
            mx.triton_mx_block_rearrange_2d_K_groups(input_scales[0], scale_offsets),
            offs=offsets,
            out_dtype=torch.bfloat16,
        )
    return grad_input, grad_weight


def _bf16_backward(grad_output, x, weight, offsets, need_input: bool, need_weight: bool):
    """BF16 dgrad on the weights the forward computed with (rounded once to BF16) and BF16 wgrad on the BF16 input."""
    grad_input = grad_weight = None
    if need_input:
        grad_input = torch._grouped_mm(grad_output, nvfp4_to_bf16(*weight), offs=offsets)
    if need_weight:
        grad_weight = torch._grouped_mm(grad_output.transpose(0, 1), x, offs=offsets)
    return grad_input, grad_weight


@torch.library.custom_op("prime_rl::nvfp4_sm90_gemm", mutates_args=())
def _sm90_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_block_scales: torch.Tensor,
    w_expert_scales: torch.Tensor,
    offsets: torch.Tensor,
    gated: bool,
    limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM90: ``x @ weight[e].T`` per expert group of the rows grouped at ``offsets``, from the BF16 input and the
    weight's NVFP4 operands. With ``gated``, the SwiGLU of the gate and up halves and the BF16 gate/up (else empty)."""
    n = w_packed.shape[1] // 2 if gated else w_packed.shape[1]
    out = x.new_empty(x.shape[0], n)
    gate_up_out = x.new_empty(x.shape[0], 2 * n) if gated else x.new_empty(0)
    _hopper_gemm(
        _hopper_quantize(x),
        (w_packed, w_block_scales, w_expert_scales),
        _hopper_routing(offsets, x.shape[0]),
        out,
        gate_up_out if gated else None,
        limit,
    )
    return out, gate_up_out


@_sm90_gemm.register_fake
def _sm90_gemm_fake(x, w_packed, w_block_scales, w_expert_scales, offsets, gated, limit):
    n = w_packed.shape[1] // 2 if gated else w_packed.shape[1]
    return x.new_empty(x.shape[0], n), x.new_empty(x.shape[0], 2 * n) if gated else x.new_empty(0)


@torch.library.custom_op("prime_rl::nvfp4_sm90_backward", mutates_args=())
def _sm90_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_block_scales: torch.Tensor,
    w_expert_scales: torch.Tensor,
    offsets: torch.Tensor,
    gate_up_out: torch.Tensor | None,
    limit: float | None,
    need_input: bool,
    need_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_bf16_backward` of `_sm90_gemm`, through the SwiGLU on the BF16 gate/up when given; empty where not needed."""
    grad_output = grad_output.bfloat16().contiguous()
    if gate_up_out is not None:
        grad_output = swiglu_backward(gate_up_out, grad_output, limit)
    weight = (w_packed, w_block_scales, w_expert_scales)
    grad_input, grad_weight = _bf16_backward(grad_output, x, weight, offsets, need_input, need_weight)
    return grad_input if need_input else x.new_empty(0), grad_weight if need_weight else x.new_empty(0)


@_sm90_backward.register_fake
def _sm90_backward_fake(
    grad_output, x, w_packed, w_block_scales, w_expert_scales, offsets, gate_up_out, limit, need_input, need_weight
):
    num_experts, n, half_k = w_packed.shape
    return (
        x.new_empty(x.shape) if need_input else x.new_empty(0),
        x.new_empty(num_experts, n, 2 * half_k) if need_weight else x.new_empty(0),
    )


class _SM90Linear(torch.autograd.Function):
    """SM90: ``x @ weight[e].T`` per expert group, or with ``gated`` its SwiGLU, on custom ops the compiled decoder
    layer runs as they are."""

    @staticmethod
    def forward(ctx, x, weight, offsets, gated, limit):
        w_quantized = _weight_operands(weight)
        out, gate_up_out = torch.ops.prime_rl.nvfp4_sm90_gemm(x, *w_quantized, offsets, gated, limit)
        _save(ctx, weight, w_quantized, x, offsets, *((gate_up_out,) if gated else ()))
        ctx.gated, ctx.limit = gated, limit
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (x, offsets, *gate_up_out), w_quantized = _saved(ctx, 3 if ctx.gated else 2)
        need_input, need_weight = ctx.needs_input_grad[:2]
        grad_input, grad_weight = torch.ops.prime_rl.nvfp4_sm90_backward(
            grad_output, x, *w_quantized, offsets, *(gate_up_out or [None]), ctx.limit, need_input, need_weight
        )
        return grad_input if need_input else None, grad_weight if need_weight else None, None, None, None


class _NVFP4GroupedLinear(torch.autograd.Function):
    """``x @ weight[e].T`` per expert group, BF16 out."""

    @staticmethod
    def forward(ctx, x, weight, offsets, bounds, compute):
        x_quantized = quantize_activations(x, compute.four_over_six)
        w_quantized = _weight_operands(weight)
        out = x.new_empty(x.shape[0], weight.shape[1])
        _nvfp4_gemm(x_quantized, w_quantized, bounds, out)
        saved = compute.backward_input(x, x_quantized)
        _save(ctx, weight, w_quantized, *saved, offsets)
        ctx.compute, ctx.num_input = compute, len(saved)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (*saved, offsets), w_quantized = _saved(ctx, ctx.num_input + 1)
        grad_output = grad_output.bfloat16().contiguous()
        grads = ctx.compute.backward(grad_output, saved, w_quantized, offsets, *ctx.needs_input_grad[:2])
        return *grads, None, None, None


class _NVFP4GatedLinear(torch.autograd.Function):
    """``activation(gate, up)`` of ``x @ gate_up[e].T`` per expert group, BF16 out: the SwiGLU runs on each group's
    FP32 GEMM result, as in the engine's GEMM1 epilogue. The backward takes the SwiGLU's gradient on the BF16 GEMM
    result, which only the forward has to see in FP32."""

    @staticmethod
    def forward(ctx, x, gate_up, offsets, bounds, compute, activation):
        x_quantized = quantize_activations(x, compute.four_over_six)
        w_quantized = _weight_operands(gate_up)
        limit = _swiglu_limit(activation)
        gate_up_out = x.new_empty(x.shape[0], gate_up.shape[1])
        out = x.new_empty(x.shape[0], gate_up.shape[1] // 2)
        _nvfp4_gemm(x_quantized, w_quantized, bounds, out, gate_up_out, limit)
        saved = compute.backward_input(x, x_quantized)
        _save(ctx, gate_up, w_quantized, *saved, offsets, gate_up_out)
        ctx.compute, ctx.num_input, ctx.limit = compute, len(saved), limit
        return out

    @staticmethod
    def backward(ctx, grad_hidden):
        (*saved, offsets, gate_up_out), w_quantized = _saved(ctx, ctx.num_input + 2)
        grad_gate_up = swiglu_backward(gate_up_out, grad_hidden.bfloat16(), ctx.limit)
        grads = ctx.compute.backward(grad_gate_up, saved, w_quantized, offsets, *ctx.needs_input_grad[:2])
        return *grads, None, None, None, None


class NVFP4ExpertCompute:
    """Routed experts as vLLM's online ``nvfp4_per_token`` MoE computes them, with an MXFP8 or a BF16 backward."""

    def __init__(
        self, mxfp8_kernel: ModuleType | None, four_over_six: bool, flashinfer_env: dict[str, str], backward: str
    ) -> None:
        major = torch.cuda.get_device_capability()[0]
        if major == 9:
            if backward != "bf16" or not four_over_six:
                raise ValueError(
                    'NVFP4 expert compute on SM90 needs model.moe.compute.backward = "bf16" and four_over_six = true '
                    "(the sm90 quantizer always picks block scales with 4/6, as the H200 engines do)."
                )
            hopper_kernels()
        elif major == 10:
            # FlashInfer's quantizer reads its division mode from the environment, as on the engines.
            os.environ.update(flashinfer_env)
        else:
            raise RuntimeError(f"NVFP4 expert compute requires an SM90 or SM100 GPU, not SM{major}x.")
        self.sm90 = major == 9
        self.four_over_six = four_over_six
        self.backward_mode = backward
        if backward == "mxfp8":
            # The MXFP8 grouped GEMM's own quantizers and scale layouts.
            self.mxfp8 = importlib.import_module(f"{mxfp8_kernel.__name__}.grouped_gemm")
            self.token_group_alignment = mxfp8_kernel.TOKEN_GROUP_ALIGNMENT
        else:
            # BF16 grouped GEMMs: 16-byte aligned groups
            self.token_group_alignment = 8
        self.quantized_master_cls = NVFP4ExpertMaster

    def backward_input(self, x: torch.Tensor, x_quantized: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """What the backward reads of a GEMM's input: its NVFP4 operands (MXFP8), or the BF16 input itself."""
        return x_quantized if self.backward_mode == "mxfp8" else (x,)

    def backward(self, grad_output, saved, w_quantized, offsets, need_input: bool, need_weight: bool):
        if self.backward_mode == "mxfp8":
            return _mxfp8_backward(grad_output, saved, w_quantized, offsets, self.mxfp8, need_input, need_weight)
        return _bf16_backward(grad_output, saved[0], w_quantized, offsets, need_input, need_weight)

    def validate(self, experts: "GroupedExperts") -> None:
        if experts.gate_proj is None and experts.gate_up_proj is None:
            raise ValueError("NVFP4 expert compute supports gated experts only.")
        if any(bias is not None for bias in (experts.gate_proj_bias, experts.up_proj_bias, experts.down_proj_bias)):
            raise ValueError("NVFP4 expert compute does not support expert biases.")
        _swiglu_limit(experts.activation)
        # Whole 128x4 scale tiles for the weights, whole 64-value tiles for the MXFP8 requantization
        dim = experts.down_proj.shape[-2]
        if dim % 128 or experts.hidden_dim % 64:
            raise ValueError(
                f"NVFP4 expert compute needs hidden size divisible by 128 and expert intermediate size by 64, got "
                f"{dim} and {experts.hidden_dim}."
            )

    def __call__(
        self,
        experts: "GroupedExperts",
        x: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
        host_aligned_rows_per_expert: torch.Tensor | None = None,
    ) -> torch.Tensor:
        offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)
        if experts.gate_up_proj is not None:
            gate_up_proj = to_local(experts.gate_up_proj)
        else:
            # vLLM quantizes gate and up as one w13 weight with one scale per expert.
            gate_up_proj = torch.cat((to_local(experts.gate_proj), to_local(experts.up_proj)), dim=1)
        down_proj = to_local(experts.down_proj).bfloat16()
        if self.sm90:
            limit = _swiglu_limit(experts.activation)
            hidden = _SM90Linear.apply(x.bfloat16(), gate_up_proj.bfloat16(), offsets, True, limit)
            return _SM90Linear.apply(hidden, down_proj, offsets, False, None).type_as(x)
        return self._sm100(x, gate_up_proj, down_proj, offsets, experts.activation)

    # Eager kernels with a host-side group loop: nothing for the compiler to fuse.
    @torch.compiler.disable
    def _sm100(self, x, gate_up_proj, down_proj, offsets, activation) -> torch.Tensor:
        bounds = [0, *offsets.tolist()]
        hidden = _NVFP4GatedLinear.apply(x.bfloat16(), gate_up_proj.bfloat16(), offsets, bounds, self, activation)
        return _NVFP4GroupedLinear.apply(hidden, down_proj, offsets, bounds, self).type_as(x)
