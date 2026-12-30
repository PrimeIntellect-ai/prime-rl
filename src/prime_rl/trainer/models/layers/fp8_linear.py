from __future__ import annotations

import re
from collections.abc import Callable

import torch
from torch import nn

from prime_rl.trainer.models.kernels.fp8_blocks import transpose_blocks
from prime_rl.trainer.models.kernels.fp8_utils import (
    GRAD_AMAX_FLOOR,
    GROUP_ALIGNMENT,
    ceil_div,
    grouped_per_block_cast_to_fp8_triton,
    per_block_cast_to_fp8_tp_triton,
    per_block_cast_to_fp8_triton,
    per_token_cast_to_fp8_tp_triton,
    per_token_cast_to_fp8_triton,
    ue8m0_for_device,
)
from prime_rl.trainer.models.layers.grouped_linear import GroupedLinear
from prime_rl.trainer.models.layers.quantized_weights import (
    QuantizedMaster,
    QuantizedWeight,
    cached_operand,
    wrap_master,
)
from prime_rl.utils.logger import get_logger


def _fp8_mm(x: torch.Tensor, weight_fp8: tuple[torch.Tensor, torch.Tensor], block_size: int) -> torch.Tensor:
    """``x @ weight.T`` from the weight's FP8 blocks ``weight_fp8``."""
    from vllm.third_party import deep_gemm

    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    x_fp8 = per_token_cast_to_fp8_triton(x_2d, ue8m0_for_device(x.device), block_size)
    out = torch.empty((x_2d.size(0), weight_fp8[0].size(0)), device=x.device, dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt(x_fp8, weight_fp8, out)
    return out.reshape(*x.shape[:-1], out.size(-1))


@torch.library.custom_op("prime_rl::fp8_blockwise_mm", mutates_args=())
def _fp8_blockwise_mm(x: torch.Tensor, weight: torch.Tensor, block_size: int) -> torch.Tensor:
    return _fp8_mm(x, per_block_cast_to_fp8_triton(weight, ue8m0_for_device(x.device), block_size), block_size)


@_fp8_blockwise_mm.register_fake
def _fp8_blockwise_mm_fake(x: torch.Tensor, weight: torch.Tensor, block_size: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16)


def _fp8_mm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_dx_fp8: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    weight_shape: torch.Size,
    weight_dtype: torch.dtype,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input and weight gradients of `_fp8_mm`; ``weight_dx_fp8`` gives the FP8 blocks of the weight's transpose."""
    from vllm.third_party import deep_gemm

    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
    use_ue8m0 = ue8m0_for_device(grad_output.device)
    grad_x = x.new_empty(x.shape)
    grad_weight = x.new_empty(weight_shape, dtype=weight_dtype)

    if needs_grad_x:
        grad_output_fp8 = per_token_cast_to_fp8_triton(grad_output_2d, use_ue8m0, block_size, GRAD_AMAX_FLOOR)
        grad_x_2d = torch.empty_like(x_2d)
        deep_gemm.fp8_gemm_nt(grad_output_fp8, weight_dx_fp8(), grad_x_2d)
        grad_x = grad_x_2d.reshape(x.shape)

    if needs_grad_weight:
        # DeepGEMM's (1, 1, 128) recipe requires the token dimension to be aligned.
        num_tokens = grad_output_2d.size(0)
        padded_tokens = (num_tokens + block_size - 1) // block_size * block_size
        if padded_tokens != num_tokens:
            pad_rows = padded_tokens - num_tokens
            grad_output_2d = torch.nn.functional.pad(grad_output_2d, (0, 0, 0, pad_rows))
            x_2d = torch.nn.functional.pad(x_2d, (0, 0, 0, pad_rows))
        grad_output_t_fp8 = per_token_cast_to_fp8_tp_triton(grad_output_2d, use_ue8m0, block_size, GRAD_AMAX_FLOOR)
        x_t_fp8 = per_token_cast_to_fp8_tp_triton(x_2d, use_ue8m0, block_size)
        grad_weight_fp32 = torch.zeros(weight_shape, device=x.device, dtype=torch.float32)
        deep_gemm.fp8_gemm_nt(
            grad_output_t_fp8,
            x_t_fp8,
            grad_weight_fp32,
            c=grad_weight_fp32,
            recipe=(1, 1, 128),
            compiled_dims="mn",
        )
        grad_weight = grad_weight_fp32.to(weight_dtype)

    return grad_x, grad_weight


@torch.library.custom_op("prime_rl::fp8_blockwise_mm_backward", mutates_args=())
def _fp8_blockwise_mm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fp8_mm_backward(
        grad_output,
        x,
        lambda: per_block_cast_to_fp8_tp_triton(weight, ue8m0_for_device(weight.device), block_size),
        weight.shape,
        weight.dtype,
        block_size,
        needs_grad_x,
        needs_grad_weight,
    )


@_fp8_blockwise_mm_backward.register_fake
def _fp8_blockwise_mm_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _fp8_blockwise_mm_setup_context(ctx, inputs, output) -> None:
    x, weight, block_size = inputs
    ctx.save_for_backward(x, weight)
    ctx.block_size = block_size


def _fp8_blockwise_mm_autograd_backward(ctx, grad_output: torch.Tensor):
    x, weight = ctx.saved_tensors
    needs_grad_x, needs_grad_weight, _ = ctx.needs_input_grad
    grad_x, grad_weight = _fp8_blockwise_mm_backward(
        grad_output,
        x.detach(),
        weight.detach(),
        ctx.block_size,
        needs_grad_x,
        needs_grad_weight,
    )
    return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None


_fp8_blockwise_mm.register_autograd(
    _fp8_blockwise_mm_autograd_backward,
    setup_context=_fp8_blockwise_mm_setup_context,
)


@torch.library.custom_op("prime_rl::fp8_blockwise_bmm", mutates_args=())
def _fp8_blockwise_bmm(x: torch.Tensor, weight: torch.Tensor, n_groups: int, block_size: int) -> torch.Tensor:
    from vllm.third_party import deep_gemm

    in_features = x.shape[-1]
    out_features_per_group = weight.size(0) // n_groups
    x_2d = x.reshape(-1, in_features)
    num_tokens = x_2d.size(0) // n_groups
    use_ue8m0 = ue8m0_for_device(x.device)
    x_fp8, x_sf = per_token_cast_to_fp8_triton(x_2d, use_ue8m0=True, gran_k=block_size)
    weight_fp8, weight_sf = per_block_cast_to_fp8_triton(weight, use_ue8m0, block_size)

    out = torch.empty((num_tokens, n_groups, out_features_per_group), device=x.device, dtype=torch.bfloat16)
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (x_fp8.view(num_tokens, n_groups, in_features), x_sf.view(num_tokens, n_groups, -1)),
        (
            weight_fp8.view(n_groups, out_features_per_group, in_features),
            weight_sf.view(n_groups, -1, weight_sf.size(-1)),
        ),
        out,
        recipe=(1, block_size, block_size),
    )
    return out.reshape(*x.shape[:-1], out_features_per_group)


@_fp8_blockwise_bmm.register_fake
def _fp8_blockwise_bmm_fake(x: torch.Tensor, weight: torch.Tensor, n_groups: int, block_size: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // n_groups), dtype=torch.bfloat16)


def _mn_major_tma_aligned_copy(sf: torch.Tensor) -> torch.Tensor:
    channels, token_blocks = sf.shape
    out = torch.empty_strided(
        (channels, token_blocks), (1, ceil_div(channels, 4) * 4), device=sf.device, dtype=sf.dtype
    )
    return out.copy_(sf)


@torch.library.custom_op("prime_rl::fp8_blockwise_bmm_backward", mutates_args=())
def _fp8_blockwise_bmm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    n_groups: int,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.third_party import deep_gemm

    in_features = x.shape[-1]
    out_features_per_group = weight.size(0) // n_groups
    grad_output_2d = grad_output.reshape(-1, n_groups * out_features_per_group).contiguous()
    num_tokens = grad_output_2d.size(0)
    use_ue8m0 = ue8m0_for_device(grad_output.device)

    if needs_grad_x:
        grad_output_fp8, grad_output_sf = per_token_cast_to_fp8_triton(
            grad_output_2d.view(-1, out_features_per_group), use_ue8m0, block_size, GRAD_AMAX_FLOOR
        )
        weight_t_fp8, weight_t_sf = grouped_per_block_cast_to_fp8_triton(
            weight.view(n_groups, out_features_per_group, in_features).transpose(1, 2), use_ue8m0, block_size
        )
        grad_x = torch.empty((num_tokens, n_groups, in_features), device=x.device, dtype=x.dtype)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (
                grad_output_fp8.view(num_tokens, n_groups, out_features_per_group),
                grad_output_sf.view(num_tokens, n_groups, -1),
            ),
            (weight_t_fp8, weight_t_sf),
            grad_x,
            recipe=(1, block_size, block_size),
        )
        grad_x = grad_x.view(x.shape)
    else:
        grad_x = x.new_empty(x.shape)

    if needs_grad_weight:
        x_2d = x.reshape(num_tokens, n_groups * in_features)
        padded_tokens = (num_tokens + block_size - 1) // block_size * block_size
        if padded_tokens != num_tokens:
            pad_rows = padded_tokens - num_tokens
            grad_output_2d = torch.nn.functional.pad(grad_output_2d, (0, 0, 0, pad_rows))
            x_2d = torch.nn.functional.pad(x_2d, (0, 0, 0, pad_rows))
        grad_output_t_fp8, grad_output_t_sf = per_token_cast_to_fp8_tp_triton(
            grad_output_2d, use_ue8m0, block_size, GRAD_AMAX_FLOOR
        )
        x_t_fp8, x_t_sf = per_token_cast_to_fp8_tp_triton(x_2d, use_ue8m0, block_size)
        grad_weight_fp32 = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        for group in range(n_groups):
            out_rows = slice(group * out_features_per_group, (group + 1) * out_features_per_group)
            in_rows = slice(group * in_features, (group + 1) * in_features)
            deep_gemm.fp8_gemm_nt(
                (grad_output_t_fp8[out_rows], _mn_major_tma_aligned_copy(grad_output_t_sf[out_rows])),
                (x_t_fp8[in_rows], _mn_major_tma_aligned_copy(x_t_sf[in_rows])),
                grad_weight_fp32[out_rows],
                c=grad_weight_fp32[out_rows],
                recipe=(1, 1, 128),
                compiled_dims="mn",
            )
        grad_weight = grad_weight_fp32.to(weight.dtype)
    else:
        grad_weight = weight.new_empty(weight.shape)

    return grad_x, grad_weight


@_fp8_blockwise_bmm_backward.register_fake
def _fp8_blockwise_bmm_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    n_groups: int,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _fp8_blockwise_bmm_setup_context(ctx, inputs, output) -> None:
    x, weight, n_groups, block_size = inputs
    ctx.save_for_backward(x, weight)
    ctx.n_groups = n_groups
    ctx.block_size = block_size


def _fp8_blockwise_bmm_autograd_backward(ctx, grad_output: torch.Tensor):
    x, weight = ctx.saved_tensors
    needs_grad_x, needs_grad_weight, _, _ = ctx.needs_input_grad
    grad_x, grad_weight = _fp8_blockwise_bmm_backward(
        grad_output,
        x.detach(),
        weight.detach(),
        ctx.n_groups,
        ctx.block_size,
        needs_grad_x,
        needs_grad_weight,
    )
    return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None, None


_fp8_blockwise_bmm.register_autograd(
    _fp8_blockwise_bmm_autograd_backward,
    setup_context=_fp8_blockwise_bmm_setup_context,
)


class Fp8LinearWeight(QuantizedWeight):
    """An all-gathered linear weight ``[out, in]`` as FP8 128 x 128 blocks and their scales, standing in for the bf16
    weight (its shape and dtype)."""

    INNER = ("_data", "_scale")


def _transposed_linear_blocks(
    weight_data: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input-gradient GEMM's blocks (the transpose of the all-gathered ones), made once per all-gather."""

    def transpose() -> tuple[torch.Tensor, torch.Tensor]:
        data_t, scale_t = transpose_blocks(weight_data.unsqueeze(0), weight_scale.unsqueeze(0))
        return data_t.squeeze(0), scale_t.squeeze(0)

    return cached_operand(("fp8_linear_transposed", weight_data.data_ptr(), weight_data.shape), transpose)


@torch.library.custom_op("prime_rl::fp8_prequantized_mm", mutates_args=())
def _fp8_prequantized_mm(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    return _fp8_mm(x, (weight_data, weight_scale), block_size)


@_fp8_prequantized_mm.register_fake
def _fp8_prequantized_mm_fake(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_data.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("prime_rl::fp8_prequantized_mm_backward", mutates_args=())
def _fp8_prequantized_mm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fp8_mm_backward(
        grad_output,
        x,
        lambda: _transposed_linear_blocks(weight_data, weight_scale),
        weight_data.shape,
        torch.bfloat16,
        block_size,
        needs_grad_x,
        needs_grad_weight,
    )


@_fp8_prequantized_mm_backward.register_fake
def _fp8_prequantized_mm_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: int,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(weight_data.shape, dtype=torch.bfloat16)


class _PrequantizedLinear(torch.autograd.Function):
    """`_fp8_blockwise_mm` on an all-gathered `Fp8LinearWeight`: the GEMMs read its blocks."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Fp8LinearWeight, block_size: int) -> torch.Tensor:
        ctx.save_for_backward(x)
        # FSDP refills the same buffers when it re-gathers the weight for the backward
        ctx.weight, ctx.block_size = weight, block_size
        return torch.ops.prime_rl.fp8_prequantized_mm(x, weight._data, weight._scale, block_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        needs_grad_x, needs_grad_weight, _ = ctx.needs_input_grad
        grad_x, grad_weight = torch.ops.prime_rl.fp8_prequantized_mm_backward(
            grad_output, x, ctx.weight._data, ctx.weight._scale, ctx.block_size, needs_grad_x, needs_grad_weight
        )
        return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None


class Fp8LinearMaster(QuantizedMaster):
    """A linear weight's local master shard, all-gathered as FP8 blocks into an `Fp8LinearWeight`. The shard holds
    whole 128-row blocks, so its blocks are those of the full weight."""

    def cast(self, shard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if shard.shape[0] % GROUP_ALIGNMENT:
            raise ValueError(f"FP8 all-gather needs whole {GROUP_ALIGNMENT}-row blocks per shard, got {shard.shape[0]}")
        return per_block_cast_to_fp8_triton(shard, ue8m0_for_device(shard.device), GROUP_ALIGNMENT)

    def gathered(self, operands: tuple[torch.Tensor, ...], dtype: torch.dtype) -> Fp8LinearWeight:
        return Fp8LinearWeight(*operands, dtype)


def all_gather_linear_weight_in_fp8(linear: nn.Linear, shard_size: int) -> bool:
    """Make FSDP all-gather ``linear``'s weight as FP8 blocks if its rows split into whole 128-row blocks over the
    ``shard_size`` ranks that shard it. Otherwise leaves the weight on the bf16 all-gather. Call before ``fully_shard``.
    Returns whether it did."""
    if linear.weight.shape[0] % (GROUP_ALIGNMENT * shard_size):
        return False
    linear.weight = wrap_master(linear.weight, Fp8LinearMaster)
    return True


class Float8BlockwiseLinear(nn.Linear):
    """nn.Linear replacement that uses FP8 blockwise matmul via DeepGEMM.

    Requires:
    - SM90 (Hopper) or SM100 (Blackwell) GPU
    - bfloat16 inputs/weights
    - in_features and out_features divisible by 128
    """

    def __init__(self, *args, block_size: int = 128, dtype=torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.weight, Fp8LinearWeight):
            output = _PrequantizedLinear.apply(x, self.weight, self.block_size)
        else:
            output = _fp8_blockwise_mm(x, self.weight, self.block_size)
        return output if self.bias is None else output + self.bias

    @classmethod
    def from_linear(cls, mod: nn.Linear) -> "Float8BlockwiseLinear":
        """Convert an existing nn.Linear to Float8BlockwiseLinear."""
        with torch.device("meta"):
            new_mod = cls(
                mod.in_features,
                mod.out_features,
                bias=mod.bias is not None,
            )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


class Float8BlockwiseGroupedLinear(GroupedLinear):
    """GroupedLinear replacement that runs all groups in one DeepGEMM FP8 einsum, as vLLM serves `wo_a`."""

    def __init__(self, *args, block_size: int = 128, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fp8_blockwise_bmm(x, self.weight, self.n_groups, self.block_size)

    @classmethod
    def from_grouped_linear(cls, mod: GroupedLinear) -> "Float8BlockwiseGroupedLinear":
        """Convert an existing GroupedLinear to Float8BlockwiseGroupedLinear."""
        with torch.device("meta"):
            new_mod = cls(mod.in_features, mod.out_features, mod.n_groups)
        new_mod.weight = mod.weight
        return new_mod


def replace_linear_with_fp8_blockwise_linear(model: nn.Module, ignore_modules: list[str]) -> None:
    """Replace nn.Linear in `model` with Float8BlockwiseLinear (GroupedLinear with
    Float8BlockwiseGroupedLinear), skipping any module whose qualified name matches an ignore
    pattern (substring or regex).

    The default ignore list covers layers that should never be quantized:
    - lm_head
    - MoE routers and gates (router, mlp.gate., shared_expert.output_gate)
    - sparse-MLA scalar projection (weights_proj)
    - GLM-5.1 MTP head (eh_proj)
    - hybrid-Mamba projections (in_proj_a, in_proj_b)

    Independently of the name-based ignore list, we also skip any nn.Linear
    whose in_features or out_features is not a multiple of 128. Float8BlockwiseLinear
    documents that requirement and DeepGEMM's fp8_gemm_nt crashes at runtime
    on unaligned dims — better to keep them in BF16 with a clear log line than
    silently break in the kernel.

    Conv1d, layer norms, and embedding tables are not nn.Linear and are
    skipped automatically by the type check; we don't need to list them.
    """
    logger = get_logger()
    logger.info(f"Replacing linear layers with FP8 blockwise linear layers (ignore={ignore_modules})")
    replaced_modules = []
    skipped_modules = []
    skipped_unaligned: list[str] = []
    named_modules = dict(model.named_modules())
    for name, module in named_modules.items():
        if not isinstance(module, nn.Linear):
            continue
        if any(re.search(pattern, name) for pattern in ignore_modules):
            skipped_modules.append(name)
            continue
        if module.in_features % 128 != 0 or module.out_features % 128 != 0:
            skipped_unaligned.append(f"{name}({module.in_features}->{module.out_features})")
            continue
        parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        if isinstance(module, GroupedLinear):
            fp8_module = Float8BlockwiseGroupedLinear.from_grouped_linear(module)
        else:
            fp8_module = Float8BlockwiseLinear.from_linear(module)
        setattr(parent, attr_name, fp8_module)
        replaced_modules.append(name)

    logger.info(
        f"Replaced {len(replaced_modules)} linear layers with FP8 blockwise linear "
        f"(skipped {len(skipped_modules)} by name, "
        f"{len(skipped_unaligned)} by 128-divisibility); "
        f"first replaced={replaced_modules[:3]}, "
        f"first skipped(name)={skipped_modules[:3]}, "
        f"first skipped(unaligned)={skipped_unaligned[:3]}"
    )
