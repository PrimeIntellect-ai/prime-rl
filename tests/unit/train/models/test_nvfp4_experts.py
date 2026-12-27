import pytest
import torch

from prime_rl.configs.components.trainer.moe import NVFP4MoEComputeConfig


def hopper_nvfp4_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    import prime_kernels

    return prime_kernels.is_available("hopper_nvfp4")


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not hopper_nvfp4_available(), reason="needs prime-kernels' hopper_nvfp4 on SM90"),
]

DIM, HIDDEN = 256, 512
COUNTS = [40, 0, 7, 128, 1, 64, 33, 15]  # tokens per expert, an empty group included


def reference(x: torch.Tensor, weight: torch.Tensor, bounds: list[int]) -> torch.Tensor:
    """``x @ weight[e].T`` per expert group in float64 on the NVFP4 operands the experts multiply, with their per-token
    and per-expert scales."""
    from prime_rl.trainer.models.layers.nvfp4_experts import quantize_activations
    from prime_rl.trainer.models.layers.nvfp4_weights import dequantize, quantize_weights

    packed, block_scales, token_scales = quantize_activations(x, four_over_six=True)
    w_packed, w_block_scales, expert_scales = quantize_weights(weight)
    x_values = dequantize(packed, block_scales, torch.float64) * token_scales.double().unsqueeze(-1)
    w_values = dequantize(w_packed, w_block_scales, torch.float64) * expert_scales.double().view(-1, 1, 1)
    out = x_values.new_zeros(x.shape[0], weight.shape[1])
    for expert, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        out[start:end] = x_values[start:end] @ w_values[expert].T
    return out


def test_sm90_nvfp4_experts_match_float64():
    """On SM90 the NVFP4 GEMMs equal a float64 GEMM of the same NVFP4 operands up to their FP32 accumulation, and the
    BF16 backward equals the straight-through estimator's: dgrad on the weights the forward computed with, wgrad on
    the BF16 input."""
    from prime_rl.trainer.models.layers.activations import Silu
    from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute, _NVFP4GatedLinear, _NVFP4GroupedLinear
    from prime_rl.trainer.models.layers.nvfp4_weights import dequantize, quantize_weights

    torch.manual_seed(0)
    compute = NVFP4ExpertCompute(
        None, four_over_six=True, flashinfer_env=NVFP4MoEComputeConfig().flashinfer_env, backward="bf16"
    )
    counts = torch.tensor(COUNTS, dtype=torch.int32, device="cuda")
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    bounds = [0, *offsets.tolist()]
    tokens, experts = bounds[-1], len(COUNTS)
    x = torch.randn(tokens, DIM, device="cuda", dtype=torch.bfloat16)
    x[:4] *= 30  # tokens with far larger scales than the rest
    gate_up = (torch.randn(experts, 2 * HIDDEN, DIM, device="cuda") * 0.05).bfloat16()
    down = (torch.randn(experts, DIM, HIDDEN, device="cuda") * 0.05).bfloat16()

    # GEMM1 and its SwiGLU on the FP32 result
    hidden = _NVFP4GatedLinear.apply(x, gate_up, offsets, bounds, compute, Silu)
    preact = reference(x, gate_up, bounds)
    gate, up = preact.chunk(2, dim=-1)
    torch.testing.assert_close(hidden, (torch.nn.functional.silu(gate) * up).bfloat16(), rtol=2**-7, atol=1e-6)

    # GEMM2 and its BF16 backward
    h = hidden.detach().requires_grad_()
    w = down.clone().requires_grad_()
    out = _NVFP4GroupedLinear.apply(h, w, offsets, bounds, compute)
    torch.testing.assert_close(out, reference(h.detach(), down, bounds).bfloat16(), rtol=2**-7, atol=1e-6)
    grad = torch.randn_like(out)
    out.backward(grad)
    w_packed, w_block_scales, expert_scales = quantize_weights(down)
    forward_weight = (dequantize(w_packed, w_block_scales, torch.float32) * expert_scales.view(-1, 1, 1)).bfloat16()
    grad_h = torch.zeros(tokens, HIDDEN, dtype=torch.float64, device="cuda")
    grad_w = torch.zeros(experts, DIM, HIDDEN, dtype=torch.float64, device="cuda")
    for expert, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        grad_h[start:end] = grad[start:end].double() @ forward_weight[expert].double()
        grad_w[expert] = grad[start:end].double().T @ h.detach()[start:end].double()
    torch.testing.assert_close(h.grad, grad_h.bfloat16(), rtol=2**-7, atol=1e-6)
    torch.testing.assert_close(w.grad, grad_w.bfloat16(), rtol=2**-7, atol=1e-6)
