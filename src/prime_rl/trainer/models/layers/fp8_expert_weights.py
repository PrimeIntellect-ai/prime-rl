"""FP8 all-gather of the routed experts' weights under FSDP2.

With ``deepgemm_fp8`` expert compute, FSDP casts each expert weight's shard to 128 x 128-block FP8 once per
all-gather and all-gathers the FP8 blocks with their scales. The grouped GEMMs use them directly, so the forward, the
AC recompute and the backward of one all-gather share one cast of the weight, and the all-gather moves half the bytes. The blocks
are cast from the bf16 rounding of the master weight, as the GEMM casts a bf16 weight: a weight loaded from a bf16
checkpoint has many fp32 master values exactly on FP8 rounding midpoints, which the first small optimizer update would
otherwise flip. The input-gradient GEMM's blocks are their transpose.
"""

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight, transpose_blocks
from prime_rl.trainer.models.kernels.fp8_utils import (
    GROUP_ALIGNMENT,
    grouped_per_block_cast_to_fp8_triton,
    ue8m0_for_device,
)
from prime_rl.trainer.models.layers.fp8_grouped_gemm import _backward, _gemm, _grouped_layout
from prime_rl.trainer.models.layers.quantized_weights import (
    QuantizedMaster,
    QuantizedWeight,
    cached_operand,
    wrap_master,
)


@torch.library.custom_op("prime_rl::grouped_fp8_gemm_prequantized", mutates_args=())
def _prequantized_gemm(
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None,
) -> torch.Tensor:
    grouped_layout, block_to_group, _, starts_tensor, actual_ms_tensor, block_starts_tensor = _grouped_layout(x, offs)
    return _gemm(
        x,
        (weight_data, weight_scale),
        weight_data.size(1),
        grouped_layout,
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
    )


@_prequantized_gemm.register_fake
def _prequantized_gemm_fake(
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight_data.shape[1]))


def _transposed_blocks(weight_data: torch.Tensor, weight_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The input-gradient GEMM's blocks (the transpose of the all-gathered ones), made once per all-gather."""
    key = ("fp8_transposed", weight_data.data_ptr(), weight_data.shape)
    return cached_operand(key, lambda: transpose_blocks(weight_data, weight_scale))


@torch.library.custom_op("prime_rl::grouped_fp8_gemm_prequantized_backward", mutates_args=())
def _prequantized_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups, rows, cols = weight_data.shape
    return _backward(
        grad_output,
        x,
        lambda: _transposed_blocks(weight_data, weight_scale),
        torch.Size((groups, cols, rows)),
        torch.bfloat16,
        offs,
        host_aligned_rows_per_expert,
        needs_grad_x,
        needs_grad_weight,
        True,
    )


@_prequantized_backward.register_fake
def _prequantized_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups, rows, cols = weight_data.shape
    return x.new_empty(x.shape), x.new_empty((groups, rows, cols), dtype=torch.bfloat16).transpose(1, 2)


class Fp8ExpertWeight(QuantizedWeight):
    """An all-gathered expert weight ``[experts, out, in]`` as FP8 128 x 128 blocks and their scales, standing in for
    the bf16 weight (its shape and dtype). ``transposed`` marks the ``[experts, in, out]`` view the grouped GEMM takes."""

    INNER = ("_data", "_scale")


class _PrequantizedGroupedGemm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Fp8ExpertWeight,
        offs: torch.Tensor,
        host_aligned_rows_per_expert: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, offs)
        ctx.weight = weight
        ctx.host_aligned_rows_per_expert = host_aligned_rows_per_expert
        return torch.ops.prime_rl.grouped_fp8_gemm_prequantized(
            x, weight._data, weight._scale, offs, host_aligned_rows_per_expert
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, offs = ctx.saved_tensors
        needs_grad_x, needs_grad_weight, _, _ = ctx.needs_input_grad
        grad_x, grad_weight = torch.ops.prime_rl.grouped_fp8_gemm_prequantized_backward(
            grad_output,
            x,
            ctx.weight._data,
            ctx.weight._scale,
            offs,
            ctx.host_aligned_rows_per_expert,
            needs_grad_x,
            needs_grad_weight,
        )
        return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None, None


def prequantized_grouped_fp8_gemm(
    x: torch.Tensor,
    weight: Fp8ExpertWeight,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None = None,
) -> torch.Tensor:
    """``grouped_fp8_gemm`` on an all-gathered FP8 weight, given as its ``[experts, in, out]`` view."""
    assert weight._transposed
    return _PrequantizedGroupedGemm.apply(x, weight, offs, host_aligned_rows_per_expert)


class Fp8ExpertMaster(QuantizedMaster):
    """An expert weight's local master shard, all-gathered as FP8 blocks into an ``Fp8ExpertWeight``. The blocks are
    cast straight from the master shard on every all-gather (`QuantizedMaster`). With ``interleave_rows`` the blocks
    are those of the rows reordered from gate rows then up rows to alternating 128-row blocks of each
    (`cast_weight`)."""

    def __init__(self, tensor: torch.Tensor, interleave_rows: bool = False):
        super().__init__(tensor)
        self._interleave_rows = interleave_rows

    def _state(self) -> tuple:
        return (self._interleave_rows,)

    def cast(self, shard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ue8m0 = ue8m0_for_device(shard.device)
        if self._interleave_rows:
            assert not ue8m0, "interleaved FP8 expert weights need fp32 scales (SM90)"
            return cast_weight(shard.contiguous(), interleave=True)
        return grouped_per_block_cast_to_fp8_triton(shard, ue8m0, GROUP_ALIGNMENT)

    def _blocks(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cast(self._tensor.to(dtype))

    def gathered(self, operands: tuple[torch.Tensor, ...], dtype: torch.dtype) -> Fp8ExpertWeight:
        return Fp8ExpertWeight(*operands, dtype)


def all_gather_expert_weights_in_fp8(experts: nn.Module, shard_size: int, interleave_gate_up: bool = False) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights as FP8 blocks. Call before ``fully_shard``, which shards them on
    the expert dimension over ``shard_size`` ranks: each rank casts whole experts, so the blocks and their scales
    line up after the all-gather only with equal shards. ``interleave_gate_up`` casts the gate_up weight's rows in the
    gathered experts' interleaved order (`Fp8ExpertMaster`)."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        if interleave_gate_up and (param.shape[1] % GROUP_ALIGNMENT or param.shape[2] % GROUP_ALIGNMENT):
            raise ValueError(
                f'model.moe.compute.backend = "gathered" with deepgemm_fp8 casts whole {GROUP_ALIGNMENT} x '
                f"{GROUP_ALIGNMENT} blocks: the expert weight {name} needs its last two dims to be multiples of "
                f"{GROUP_ALIGNMENT}, got shape {tuple(param.shape)}"
            )
        if interleave_gate_up and name == "gate_up_proj" and param.shape[1] % (2 * GROUP_ALIGNMENT):
            raise ValueError(
                f'model.moe.compute.backend = "gathered" with deepgemm_fp8 pairs each {GROUP_ALIGNMENT}-row block of '
                f"gate rows with the matching up rows: the expert width (half of gate_up_proj's dim 1) needs to be a "
                f"multiple of {GROUP_ALIGNMENT}, got gate_up_proj shape {tuple(param.shape)}"
            )
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % shard_size:
            way_out = (
                'set backend = "grouped", which does not need it'
                if interleave_gate_up
                else "set model.moe.compute.fp8_all_gather = false"
            )
            raise ValueError(
                f"model.moe.compute.fp8_all_gather needs this rank's {local_experts} experts to split evenly over the "
                f"{shard_size} FSDP ranks that shard them; {way_out}"
            )
        interleave_rows = interleave_gate_up and name == "gate_up_proj"
        experts.register_parameter(name, wrap_master(param, lambda t: Fp8ExpertMaster(t, interleave_rows)))
