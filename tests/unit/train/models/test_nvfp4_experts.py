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
COUNTS = [40, 0, 7, 300, 1, 64, 33, 15]  # tokens per expert, an empty group and a group over two blocks included
TAIL = 24  # rows past the last group, which the experts zero
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequantize(packed: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """NVFP4 values in float64: E2M1 codes packed low nibble first times their E4M3 block scales."""
    table = torch.tensor(E2M1, dtype=torch.float64, device=packed.device)
    values = torch.stack((table[(packed & 0xF).long()], table[(packed >> 4).long()]), dim=-1)
    values = values.view(*block_scales.shape, 16) * block_scales.double().unsqueeze(-1)
    return values.view(*packed.shape[:-1], 2 * packed.shape[-1])


def reference(x: torch.Tensor, weight: torch.Tensor, bounds: list[int]) -> torch.Tensor:
    """``x @ weight[e].T`` per expert group in float64 on the NVFP4 operands the experts multiply, with their per-token
    and per-expert scales; zero past the groups."""
    from prime_rl.trainer.models.layers.nvfp4_weights import hopper_kernels, quantize_weights

    packed, block_scales, token_scales = hopper_kernels().quantize_act(x)
    w_packed, w_block_scales, expert_scales = quantize_weights(weight)
    x_values = dequantize(packed, block_scales.view(torch.float8_e4m3fn)) * token_scales.double().unsqueeze(-1)
    w_values = dequantize(w_packed, w_block_scales) * expert_scales.double().view(-1, 1, 1)
    out = x_values.new_zeros(x.shape[0], weight.shape[1])
    for expert, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        out[start:end] = x_values[start:end] @ w_values[expert].T
    return out


def straight_through(grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, bounds: list[int]):
    """float64 dgrad of ``x @ weight[e].T`` on the weights the forward computed with, rounded once to BF16, and wgrad
    on the BF16 input."""
    from prime_rl.trainer.models.layers.nvfp4_weights import quantize_weights

    w_packed, w_block_scales, expert_scales = quantize_weights(weight)
    forward_weight = (dequantize(w_packed, w_block_scales).float() * expert_scales.view(-1, 1, 1)).bfloat16().double()
    grad_x = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    grad_w = torch.zeros(weight.shape, dtype=torch.float64, device=x.device)
    for expert, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        grad_x[start:end] = grad[start:end] @ forward_weight[expert]
        grad_w[expert] = grad[start:end].T @ x[start:end].double()
    return grad_x, grad_w


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.double() - expected).norm() / expected.norm()).item()


def test_sm90_nvfp4_experts_match_float64():
    """On SM90 the NVFP4 GEMMs equal a float64 GEMM of the same NVFP4 operands up to their FP32 accumulation, and the
    BF16 backward equals the straight-through estimator's: dgrad on the weights the forward computed with, wgrad on
    the BF16 input."""
    from prime_rl.trainer.models.layers.nvfp4_experts import _SM90Linear

    torch.manual_seed(0)
    counts = torch.tensor(COUNTS, dtype=torch.int32, device="cuda")
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    bounds = [0, *offsets.tolist()]
    tokens, experts = bounds[-1] + TAIL, len(COUNTS)
    x = torch.randn(tokens, DIM, device="cuda", dtype=torch.bfloat16)
    x[:4] *= 30  # tokens with far larger scales than the rest
    x[bounds[1] - 3 : bounds[1]] = 0  # padding rows, as the token dispatcher fills each group with
    x[bounds[-1] :] = 0
    gate_up = (torch.randn(experts, 2 * HIDDEN, DIM, device="cuda") * 0.05).bfloat16()
    down = (torch.randn(experts, DIM, HIDDEN, device="cuda") * 0.05).bfloat16()

    # GEMM1 and its SwiGLU on the FP32 result
    x1, w1 = x.clone().requires_grad_(), gate_up.clone().requires_grad_()
    hidden = _SM90Linear.apply(x1, w1, offsets, True, None)
    preact = reference(x, gate_up, bounds)
    gate, up = preact.chunk(2, dim=-1)
    torch.testing.assert_close(hidden, (torch.nn.functional.silu(gate) * up).bfloat16(), rtol=2**-7, atol=1e-6)

    # GEMM1's BF16 backward through the SwiGLU, on its BF16 gate/up
    grad_hidden = torch.randn_like(hidden)
    grad_hidden[bounds[-1] :] = 0
    hidden.backward(grad_hidden)
    sigmoid, g = torch.sigmoid(gate), grad_hidden.double()
    grad_preact = torch.cat((g * up * sigmoid * (1 + gate * (1 - sigmoid)), g * gate * sigmoid), dim=-1)
    grad_x, grad_gate_up = straight_through(grad_preact, x, gate_up, bounds)
    assert relative_error(x1.grad, grad_x) < 2**-8
    assert relative_error(w1.grad, grad_gate_up) < 2**-8

    # GEMM2 and its BF16 backward
    h = hidden.detach().requires_grad_()
    w = down.clone().requires_grad_()
    out = _SM90Linear.apply(h, w, offsets, False, None)
    torch.testing.assert_close(out, reference(h.detach(), down, bounds).bfloat16(), rtol=2**-7, atol=1e-6)
    grad = torch.randn_like(out)
    grad[bounds[-1] :] = 0  # the tail's outputs are dropped
    out.backward(grad)
    grad_h, grad_w = straight_through(grad.double(), h.detach(), down, bounds)
    torch.testing.assert_close(h.grad, grad_h.bfloat16(), rtol=2**-7, atol=1e-6)
    torch.testing.assert_close(w.grad, grad_w.bfloat16(), rtol=2**-7, atol=1e-6)


def test_sm90_nvfp4_experts_compile_without_graph_breaks():
    """The SM90 experts trace into a compiled region whole, with the eager results."""
    from prime_rl.trainer.models.fusions import fuse_gate_up_projections
    from prime_rl.trainer.models.layers.moe import GroupedExperts
    from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute

    torch.manual_seed(0)
    compute = NVFP4ExpertCompute(
        None, four_over_six=True, flashinfer_env=NVFP4MoEComputeConfig().flashinfer_env, backward="bf16"
    )
    experts = GroupedExperts(DIM, HIDDEN, len(COUNTS), compute=compute).cuda()
    experts.init_weights(0.05)
    fuse_gate_up_projections(experts)
    counts = torch.tensor(COUNTS, dtype=torch.int32, device="cuda")
    x = torch.randn(sum(COUNTS), DIM, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(x)

    def run(fn):
        experts.zero_grad(set_to_none=True)
        x_ = x.clone().requires_grad_()
        out = fn(x_, counts)
        out.backward(grad)
        return out, x_.grad, experts.gate_up_proj.grad, experts.down_proj.grad

    for eager, compiled in zip(run(experts), run(torch.compile(experts, fullgraph=True))):
        assert torch.equal(eager, compiled)
