import pytest
import torch

from prime_rl.trainer.distributed.per_rank import gathered_fp8
from prime_rl.trainer.distributed.per_rank.compute import gathered_routes
from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight, transpose_blocks

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
        reason="the FP8 weight-gradient kernels are built for SM90",
    ),
]

EXPERTS, LATENT, WIDTH, TOP_K = 4, 512, 256, 2
ROWS_PER_EXPERT = [300, 0, 129, 640]
FP8_RTOL = 0.1


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.float() - reference.float()).norm() / reference.float().norm()).item()


def fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` cast as `combine_fp8_grads` sends an output gradient."""
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    q_scale = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=x.device)
    index = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).unsqueeze(1)
    gathered_fp8.scatter_quant(x, index, q, q_scale, (q, q_scale, 0, 0, 0), gathered_fp8.GRAD_AMAX_FLOOR)
    return q, q_scale


def make_backward_case(rows_per_expert: list[int], latent: int, width: int, top_k: int) -> dict:
    torch.manual_seed(0)
    experts = len(rows_per_expert)
    num_rows = sum(rows_per_expert)
    tokens = num_rows // top_k + 1
    flat = torch.full((tokens * top_k,), -1, dtype=torch.int32)
    flat[torch.randperm(flat.numel())[:num_rows]] = torch.arange(num_rows, dtype=torch.int32)
    slots = flat.view(tokens, top_k).cuda()
    routes = gathered_routes(slots, torch.tensor(rows_per_expert).cuda(), num_rows)
    p = gathered_fp8.pad_routes(routes, gathered_fp8.padded_rows(torch.tensor(rows_per_expert)))
    x = torch.randn(tokens, latent, device="cuda", dtype=torch.bfloat16)
    w1 = cast_weight(torch.randn(experts, 2 * width, latent, device="cuda") * latent**-0.5, interleave=True)
    w2 = cast_weight(torch.randn(experts, latent, width, device="cuda") * width**-0.5)
    w2_t = transpose_blocks(*w2)
    scores = torch.rand(slots.shape, device="cuda")
    grad_out = torch.randn(tokens, latent, device="cuda", dtype=torch.bfloat16)
    preact, _ = gathered_fp8.gate_up_forward(x, w1, p.token_of_row, p.expert_of_row)
    bounds = gathered_fp8.row_chunks(rows_per_expert, 2)
    args = (fp8_rows(grad_out), preact, w2_t, scores, p.token_of_row, p.slot_of_row, p.expert_of_row)
    grads_t, grad_out_t, grad_scores_t = gathered_fp8.down_dgrad_t(*args, p.cu_seqlens, bounds)
    return {
        "x": x,
        "weights": (w1, w2),
        "scores": scores,
        "routes": routes,
        "grad_out": grad_out,
        "padded": p,
        "fp8": (grads_t, grad_out_t, grad_scores_t),
        "dgrad_args": args,
    }


def float32_weight_grads(backward_case) -> dict[str, torch.Tensor]:
    """Both weight gradients in float32 by autograd, from the case's BF16 tokens and its dequantized FP8 weights."""
    (w1_q, w1_scale), (w2_q, w2_scale) = backward_case["weights"]
    w1 = (w1_q.float() * w1_scale.repeat_interleave(128, 1).repeat_interleave(128, 2)).requires_grad_()
    w2 = (w2_q.float() * w2_scale.repeat_interleave(128, 1).repeat_interleave(128, 2)).requires_grad_()
    routes, scores = backward_case["routes"], backward_case["scores"]
    x, token = backward_case["x"].float(), routes.token_of_row.long()
    bounds = routes.cu_seqlens.tolist()
    rows = []
    for e in range(EXPERTS):
        h = x[token[bounds[e] : bounds[e + 1]]] @ w1[e].T
        gate, up = h.unflatten(1, (-1, 2, 128)).unbind(2)
        rows.append((torch.nn.functional.silu(gate.flatten(1)) * up.flatten(1)) @ w2[e].T)
    weighted = torch.cat(rows) * scores.reshape(-1)[routes.slot_of_row].unsqueeze(1)
    out = weighted.new_zeros(x.shape).index_add_(0, token, weighted)
    out.backward(backward_case["grad_out"].float())
    gate_grad, up_grad = w1.grad.unflatten(1, (-1, 2, 128)).unbind(2)
    return {"gate_up": torch.cat((gate_grad.flatten(1, 2), up_grad.flatten(1, 2)), dim=1), "down": w2.grad}


@pytest.fixture(scope="module")
def backward_case():
    """The FP8-weight-gradient backward of one ragged gathered-expert case (an expert with no rows, experts not
    128-aligned) from an FP8 forward and an FP8 output gradient."""
    return make_backward_case(ROWS_PER_EXPERT, LATENT, WIDTH, TOP_K)


def test_fp8_weight_grads_match_float32(backward_case):
    """Both FP8 weight gradients stay within FP8 rounding of float32 ones on the same weights, in the master weight's
    layout, and an expert with no rows gets exactly zero gradient."""
    x, p = backward_case["x"], backward_case["padded"]
    grads_t, grad_out_t, _ = backward_case["fp8"]
    fp8 = {
        "gate_up": gathered_fp8.gate_up_wgrad_fp8(grads_t.grad_t, x, p.token_of_row, p.expert_of_row, p.cu_seqlens),
        "down": gathered_fp8.down_wgrad_fp8(grad_out_t, grads_t.act_t, p.cu_seqlens),
    }
    empty = ROWS_PER_EXPERT.index(0)
    for name, reference in float32_weight_grads(backward_case).items():
        actual = fp8[name]
        assert actual.shape == reference.shape and actual.dtype == torch.bfloat16
        error = relative_error(actual, reference)
        assert error < FP8_RTOL, f"{name} weight gradient is {error} off the float32 one"
        assert not actual[empty].any(), f"{name} weight gradient of the expert with no rows is not zero"


def test_fp8_weight_grad_backward_skips_empty_chunks_and_ranks(backward_case):
    """Row ranges without rows (more chunks than experts with rows) give the same backward bitwise, and a rank with
    no rows gets zero weight gradients instead of a failed launch, with BF16 or FP8-dispatched tokens."""
    p = backward_case["padded"]
    grads_t, grad_out_t, _ = backward_case["fp8"]
    bounds = gathered_fp8.row_chunks(ROWS_PER_EXPERT, 8)
    assert any(start == end for start, end in zip(bounds, bounds[1:]))
    chunked, chunked_out_t, _ = gathered_fp8.down_dgrad_t(*backward_case["dgrad_args"], p.cu_seqlens, bounds)
    assert torch.equal(bits(chunked.grad_q), bits(grads_t.grad_q))
    assert torch.equal(bits(chunked.grad_t[0]), bits(grads_t.grad_t[0]))
    assert torch.equal(bits(chunked_out_t[0]), bits(grad_out_t[0]))
    no_rows = torch.zeros(EXPERTS + 1, dtype=torch.int32, device="cuda")
    empty_t = gathered_fp8._tokens_t(0, 2 * WIDTH, "cuda")
    empty_x = torch.zeros(0, dtype=torch.int32, device="cuda")
    tokens = backward_case["x"]
    fp8_tokens = (tokens.to(torch.float8_e4m3fn), torch.ones((tokens.shape[0], LATENT // 128), device="cuda"))
    for x in (tokens, fp8_tokens):
        grad_w1 = gathered_fp8.gate_up_wgrad_fp8(empty_t, x, empty_x, empty_x, no_rows)
        assert grad_w1.shape == (EXPERTS, 2 * WIDTH, LATENT) and not grad_w1.any()
