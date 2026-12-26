import itertools
import math

import pytest
import torch

from prime_rl.trainer.distributed.per_rank import gathered_fp8, kernels
from prime_rl.trainer.distributed.per_rank.compute import gathered_routes
from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight, transpose_blocks

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="the FP8 casts use Triton fp8e4nv and DeepGEMM, which need one Hopper (SM90) or newer GPU",
    ),
]

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the FP8 weight-gradient kernels are built for SM90",
)

ACTIVATION_AMAX_FLOOR = 1e-10
GRAD_DEPTHS = [1, 7, 14, 20]
FP8_RTOL = 0.1

LOCAL_EXPERTS, ROUTED_EXPERTS, TOP_K = 4, 8, 4
TOKENS, LATENT, WIDTH = 384, 256, 256


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def bitwise_equal(a, b) -> bool:
    if isinstance(a, tuple):
        return all(bitwise_equal(x, y) for x, y in zip(a, b))
    return torch.equal(bits(a), bits(b))


def nonzero_blocks(data: torch.Tensor) -> torch.Tensor:
    return data.float().view(data.shape[0], -1, 128).ne(0).any(dim=-1)


def assert_scaled(name: str, out, ref, exponent: int) -> None:
    factor = 2.0**-exponent
    if isinstance(out, tuple):
        (data, scale), (ref_data, ref_scale) = out, ref
        assert torch.equal(bits(data), bits(ref_data)), f"{name}: FP8 values changed under a 2^-{exponent} scaling"
        live = nonzero_blocks(ref_data)
        assert torch.equal(scale[live], ref_scale[live] * factor), f"{name}: scales are not 2^-{exponent} times"
    else:
        assert torch.equal(out, ref * factor), f"{name} is not exactly 2^-{exponent} times its unscaled value"


def deterministic(run) -> dict:
    first, second = run(), run()
    for name in first:
        assert bitwise_equal(first[name], second[name]), f"{name} differs between two identical runs"
    return first


def gathered_case():
    generator = torch.Generator().manual_seed(0)
    choice = torch.rand(TOKENS, ROUTED_EXPERTS, generator=generator).argsort(dim=1)[:, :TOP_K]
    choice = choice[(choice < LOCAL_EXPERTS).any(dim=1)]
    flat = choice.reshape(-1)
    is_local = flat < LOCAL_EXPERTS
    num_rows = int(is_local.sum())
    order = torch.argsort(torch.where(is_local, flat, LOCAL_EXPERTS), stable=True)
    row = torch.full_like(flat, -1)
    row[order[:num_rows]] = torch.arange(num_rows)
    slots = row.view(choice.shape).to(torch.int32).cuda()
    rows_per_expert = torch.bincount(flat[is_local], minlength=LOCAL_EXPERTS)
    routes = gathered_routes(slots, rows_per_expert.cuda(), num_rows)
    assert any(rows % 128 for rows in rows_per_expert.tolist())
    torch.manual_seed(0)
    received = slots.shape[0]
    w1 = torch.randn(LOCAL_EXPERTS, 2 * WIDTH, LATENT, device="cuda", dtype=torch.bfloat16) * LATENT**-0.5
    w2 = torch.randn(LOCAL_EXPERTS, LATENT, WIDTH, device="cuda", dtype=torch.bfloat16) * WIDTH**-0.5
    x = torch.randn(received, LATENT, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(slots.shape, device="cuda", dtype=torch.float32)
    grad_out = torch.randn(received, LATENT, device="cuda", dtype=torch.bfloat16)
    return x, w1, w2, scores, routes, rows_per_expert.tolist(), grad_out


def gate_up_dgrad(grad_preact, w1_t, padded):
    grad_rows = gathered_fp8._grouped_fp8(grad_preact, w1_t, w1_t[0].shape[1], padded.expert_of_row)
    return kernels.sum_slots(grad_rows, padded.slots, None, None)[0]


def fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` cast as `combine_fp8_grads` sends an output gradient."""
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    q_scale = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=x.device)
    index = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).unsqueeze(1)
    gathered_fp8.scatter_quant(x, index, q, q_scale, (q, q_scale, 0, 0, 0), gathered_fp8.GRAD_AMAX_FLOOR)
    return q, q_scale


def assert_cast_scaled(name: str, out, ref, exponent: int) -> None:
    (data, scale), (ref_data, ref_scale) = out, ref
    assert torch.equal(bits(data), bits(ref_data)), f"{name}: FP8 values changed under a 2^-{exponent} scaling"
    live = ref_scale > gathered_fp8.GRAD_AMAX_FLOOR / 448
    assert torch.equal(scale[live], ref_scale[live] * 2.0**-exponent), f"{name}: scales are not 2^-{exponent} times"
    assert torch.equal(scale[~live], ref_scale[~live]), f"{name}: all-zero blocks' scales changed"


@requires_sm90
@pytest.mark.parametrize("b", GRAD_DEPTHS)
def test_fp8_weight_grad_backward_scales_exactly_with_the_output_gradient(b):
    """The backward `GatheredFp8Compute` runs, with the output gradient scaled by 2^-b, gives every cast exactly 2^-b times
    its scales with the same FP8 values, the weighted SwiGLU output's cast unchanged, and the input, routing-weight and
    both weight gradients exactly 2^-b times."""
    x, w1, w2, scores, routes, rows_per_expert, grad_out = gathered_case()
    padded = gathered_fp8.pad_routes(routes, gathered_fp8.padded_rows(torch.tensor(rows_per_expert)))
    w1_fp8, w2_fp8 = cast_weight(w1, interleave=True), cast_weight(w2)
    preact, _ = gathered_fp8.gate_up_forward(x, w1_fp8, padded.token_of_row, padded.expert_of_row)
    bounds = gathered_fp8.row_chunks(rows_per_expert, 2)
    w1_t, w2_t = transpose_blocks(*w1_fp8), transpose_blocks(*w2_fp8)

    def backward(grad):
        grad_fp8 = fp8_rows(grad)
        grads, grad_out_t, grad_scores = gathered_fp8.down_dgrad_t(
            grad_fp8,
            preact,
            w2_t,
            scores,
            padded.token_of_row,
            padded.slot_of_row,
            padded.expert_of_row,
            padded.cu_seqlens,
            bounds,
        )
        return {
            "grad_out_fp8": grad_fp8,
            "grad_preact_fp8": (grads.grad_q, grads.grad_scale),
            "grad_preact_t": grads.grad_t,
            "weighted_act_t": grads.act_t,
            "grad_out_t": grad_out_t,
            "grad_scores": grad_scores,
            "grad_x": gate_up_dgrad((grads.grad_q, grads.grad_scale), w1_t, padded),
            "grad_w_gate_up": gathered_fp8.gate_up_wgrad_fp8(
                grads.grad_t, x, padded.token_of_row, padded.expert_of_row, padded.cu_seqlens
            ),
            "grad_w_down": gathered_fp8.down_wgrad_fp8(grad_out_t, grads.act_t, padded.cu_seqlens),
        }

    reference = deterministic(lambda: backward(grad_out))
    scaled = backward(grad_out * 2.0**-b)
    for name, out in scaled.items():
        exponent = 0 if name == "weighted_act_t" else b
        if isinstance(out, tuple):
            assert_cast_scaled(name, out, reference[name], exponent)
        else:
            assert_scaled(name, out, reference[name], exponent)


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.float() - reference.float()).norm() / reference.float().norm()).item()


@requires_sm90
def test_gathered_expert_forward_and_backward_match_float32():
    """The gathered FP8 experts' output and every gradient stay within FP8 rounding (relative error below 0.1) of a
    float32 reference of the same SwiGLU experts, and the padding rows get exactly zero gradient."""
    x, w1, w2, scores, routes, rows_per_expert, grad_out = gathered_case()
    padded = gathered_fp8.pad_routes(routes, gathered_fp8.padded_rows(torch.tensor(rows_per_expert)))
    w1_fp8, w2_fp8 = cast_weight(w1, interleave=True), cast_weight(w2)
    preact, act = gathered_fp8.gate_up_forward(x, w1_fp8, padded.token_of_row, padded.expert_of_row)
    rows = gathered_fp8._grouped_fp8(act, w2_fp8, w2_fp8[0].shape[1], padded.expert_of_row)
    out = kernels.sum_slots(rows, padded.slots, scores, None)[0]
    bounds = gathered_fp8.row_chunks(rows_per_expert, 2)
    grads, grad_out_t, grad_scores = gathered_fp8.down_dgrad_t(
        fp8_rows(grad_out),
        preact,
        transpose_blocks(*w2_fp8),
        scores,
        padded.token_of_row,
        padded.slot_of_row,
        padded.expert_of_row,
        padded.cu_seqlens,
        bounds,
    )
    grad_x = gate_up_dgrad((grads.grad_q, grads.grad_scale), transpose_blocks(*w1_fp8), padded)
    grad_w1 = gathered_fp8.gate_up_wgrad_fp8(
        grads.grad_t, x, padded.token_of_row, padded.expert_of_row, padded.cu_seqlens
    )
    grad_w2 = gathered_fp8.down_wgrad_fp8(grad_out_t, grads.act_t, padded.cu_seqlens)

    x_ref, w1_ref, w2_ref = (t.float().requires_grad_() for t in (x, w1, w2))
    scores_ref = scores.clone().requires_grad_()
    token = routes.token_of_row.long()
    bounds_ref = routes.cu_seqlens.tolist()
    expert_rows = []
    for e in range(LOCAL_EXPERTS):
        rows_e = slice(bounds_ref[e], bounds_ref[e + 1])
        gate, up = (x_ref[token[rows_e]] @ w1_ref[e].T).chunk(2, dim=-1)
        expert_rows.append((torch.nn.functional.silu(gate) * up) @ w2_ref[e].T)
    weighted = torch.cat(expert_rows) * scores_ref.reshape(-1)[routes.slot_of_row].unsqueeze(1)
    out_ref = weighted.new_zeros(x_ref.shape).index_add_(0, token, weighted)
    out_ref.backward(grad_out.float())

    for name, actual, reference in (
        ("output", out, out_ref),
        ("input gradient", grad_x, x_ref.grad),
        ("routing-weight gradient", grad_scores, scores_ref.grad),
        ("gate_up weight gradient", grad_w1, w1_ref.grad),
        ("down weight gradient", grad_w2, w2_ref.grad),
    ):
        error = relative_error(actual, reference)
        assert error < FP8_RTOL, f"{name}: relative error {error} against float32 exceeds {FP8_RTOL}"
    padding = padded.slot_of_row == scores.numel()
    assert padding.any()
    assert not grads.grad_q[padding].view(torch.uint8).any()


def unit_block_amax(rows: int, cols: int) -> torch.Tensor:
    torch.manual_seed(3)
    x = torch.rand(rows, cols, device="cuda") - 0.5
    diagonal = torch.arange(rows, device="cuda")[:, None] % 128 == torch.arange(cols, device="cuda")[None, :] % 128
    return torch.where(diagonal, 1.0, x).bfloat16()


def first_break(floor: float, pow2: bool = False) -> int:
    """The first k at which 2^-k-scaled unit-amax blocks cast inexactly."""
    if pow2:
        floor_scale = 2.0 ** math.ceil(math.log2(floor / 448))
        return next(k for k in itertools.count() if 2.0 ** -(k + 8) < floor_scale)
    return next(k for k in itertools.count() if 2.0**-k < floor)


def gather_quant_t(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(x.shape[0], device="cuda", dtype=torch.int32)
    experts = torch.zeros_like(rows)
    cu_seqlens = torch.tensor([0, x.shape[0]], device="cuda", dtype=torch.int32)
    out = gathered_fp8._tokens_t(x.shape[0], x.shape[1], x.device)
    gathered_fp8.gather_quant_t(x, rows, experts, cu_seqlens, out)
    return out


def gather_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return gathered_fp8.gather_quant(x, torch.arange(x.shape[0], device="cuda", dtype=torch.int32))


ACTIVATION_CASTS = {
    "gather_quant": (gather_quant, ACTIVATION_AMAX_FLOOR, True),
    "scatter_quant output gradient": (fp8_rows, gathered_fp8.GRAD_AMAX_FLOOR, True),
    "gather_quant_t 128x1": (gather_quant_t, gathered_fp8.GRAD_AMAX_FLOOR, False),
}


@pytest.mark.parametrize("cast", ACTIVATION_CASTS)
def test_activation_gradient_cast_breaks_where_the_block_amax_crosses_its_floor(cast):
    """An activation or gradient cast (1 x 128 or 128 x 1 blocks) of a tensor whose every block has amax 1 stays
    bitwise equivariant under 2^-k scaling until its scale drops below its amax floor's (1e-10 for forward casts,
    1e-30 for backward ones), and not past it."""
    if cast.startswith("gather_quant_t") and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("gather_quant_t is built for SM90")
    fn, floor, pow2 = ACTIVATION_CASTS[cast]
    x = unit_block_amax(256, 256)
    data_ref, scale_ref = deterministic(lambda: {"cast": fn(x)})["cast"]
    breaks = first_break(floor, pow2)
    exact = []
    for k in range(1, breaks + 8):
        data, scale = fn(x * 2.0**-k)
        exact.append(torch.equal(bits(data), bits(data_ref)) and torch.equal(scale, scale_ref * 2.0**-k))
    assert exact.index(False) + 1 == breaks
    assert not any(exact[breaks - 1 :])
