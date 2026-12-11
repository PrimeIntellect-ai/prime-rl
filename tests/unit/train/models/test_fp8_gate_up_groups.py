import pytest
import torch
import torch.nn.functional as F

from prime_rl.trainer.distributed.per_rank import gathered_fp8
from prime_rl.trainer.distributed.per_rank.compute import gathered_routes
from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight, transpose_blocks

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
        reason="the gathered FP8 expert kernels are built for SM90",
    ),
]

LATENT = WIDTH = 1536
ROWS_PER_EXPERT = [6000, 0, 129, 9000, 5000, 1, 8000, 12000]
EXPERTS, TOP_K = len(ROWS_PER_EXPERT), 8
UP_OVER_GATE = 2.0**16
FP8_MAX = 448.0
# E4M3 rounds a normal value to within 2^-4 of it, and a value below the normal range to within half the smallest
# subnormal, 2^-10 of the block's scale.
E4M3_RELATIVE, E4M3_SUBNORMAL = 2.0**-4, 2.0**-10
BF16_RELATIVE = 2.0**-9
# FP8 WGMMA accumulates each 128-deep K block in reduced precision before promoting it to fp32.
ACCUMULATION = 2.0**-12
SCALE_RTOL = 2.0**-10
# The routing-weight gradient sums the BF16 GEMM output's independent rounding errors over a row.
DOTS_RTOL = 2.0**-8


def blocks_of(t: torch.Tensor, block: int = 128) -> torch.Tensor:
    return t.unflatten(-1, (t.shape[-1] // block, block))


def dequantize_rows(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 ``[R, C]`` with one scale per 1x128 block ``[R, C / 128]``."""
    return data.double() * scale.double().repeat_interleave(128, 1)


def dequantize_columns(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Token-contiguous FP8 ``[C, R]`` with one scale per 128x1 block ``[R / 128, C]``, as ``[R, C]``."""
    return data.double().T * scale.double().repeat_interleave(128, 0)


def dequantize_blocks(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return data.double() * scale.double().repeat_interleave(128, 1).repeat_interleave(128, 2)


def interleave(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``[..., I]`` gate and up channels as the gathered experts lay them out: 128 gate channels, the same 128 up
    channels, and so on."""
    return torch.stack((blocks_of(gate), blocks_of(up)), dim=-2).flatten(-3)


def deinterleave(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = t.unflatten(-1, (t.shape[-1] // 256, 2, 128))
    return pairs[..., 0, :].flatten(-2), pairs[..., 1, :].flatten(-2)


def row_amax(t: torch.Tensor) -> torch.Tensor:
    return blocks_of(t).abs().amax(-1)


def column_amax(t: torch.Tensor) -> torch.Tensor:
    return t.abs().unflatten(0, (t.shape[0] // 128, 128)).amax(1)


def assert_scales(name: str, scale: torch.Tensor, amax: torch.Tensor, amax_error: torch.Tensor) -> torch.Tensor:
    """Each block's scale is its group's reference amax over 448, up to ``amax_error``, the largest error bound of the
    values the kernel cast in that block. Returns the largest scale the bound allows, for the subnormal bound."""
    excess = (scale.double() * FP8_MAX - amax).abs() - SCALE_RTOL * amax - amax_error
    worst = excess.argmax()
    assert excess.flatten()[worst] <= 0, (
        f"{name}: block {tuple(torch.unravel_index(worst, excess.shape))} has scale {scale.flatten()[worst].item():.6g}, "
        f"its group's amax / 448 is {amax.flatten()[worst].item() / FP8_MAX:.6g}"
    )
    return (amax * (1 + SCALE_RTOL) + amax_error) / FP8_MAX


def assert_within(name: str, actual: torch.Tensor, reference: torch.Tensor, bound: torch.Tensor) -> None:
    excess = (actual - reference).abs() - bound
    worst = excess.argmax()
    assert excess.flatten()[worst] <= 0, (
        f"{name}: element {tuple(torch.unravel_index(worst, excess.shape))} is {actual.flatten()[worst].item():.6g}, "
        f"reference {reference.flatten()[worst].item():.6g}, bound {bound.flatten()[worst].item():.3g}"
    )


def fp8_quantization_bound(reference: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return E4M3_RELATIVE * (1 + 2.0**-5) * reference.abs() + E4M3_SUBNORMAL * scale


def fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` cast per 1x128 block with row-major scales, as the FP8 dispatch and combine gradient send rows."""
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    q_scale = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=x.device)
    index = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).unsqueeze(1)
    gathered_fp8.scatter_quant(x, index, q, q_scale, (q, q_scale, 0, 0, 0), gathered_fp8.GRAD_AMAX_FLOOR)
    return q, q_scale


def per_expert_matmul(rows: torch.Tensor, weights: torch.Tensor, cu_seqlens: list[int]) -> torch.Tensor:
    """``rows[s:e] @ weights[expert].T`` over every expert's padded rows, in float64."""
    out = rows.new_zeros((rows.shape[0], weights.shape[1]))
    for expert, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        out[start:end] = rows[start:end] @ weights[expert].T
    return out


@pytest.fixture(scope="module")
def case():
    """One gathered-expert case at the production expert shape with every persistent CTA running several tiles,
    experts with 0 and 1 rows, and gate_up up rows 2^16 times larger than its gate rows."""
    torch.manual_seed(0)
    num_rows = sum(ROWS_PER_EXPERT)
    tokens = num_rows // TOP_K + 1
    flat = torch.full((tokens * TOP_K,), -1, dtype=torch.int32)
    flat[torch.randperm(flat.numel())[:num_rows]] = torch.arange(num_rows, dtype=torch.int32)
    slots = flat.view(tokens, TOP_K).cuda()
    routes = gathered_routes(slots, torch.tensor(ROWS_PER_EXPERT).cuda(), num_rows)
    padded = gathered_fp8.pad_routes(routes, gathered_fp8.padded_rows(torch.tensor(ROWS_PER_EXPERT)))
    w1 = torch.randn(EXPERTS, 2 * WIDTH, LATENT, device="cuda") * LATENT**-0.5
    w1[:, WIDTH:] *= UP_OVER_GATE
    w2 = torch.randn(EXPERTS, LATENT, WIDTH, device="cuda") * WIDTH**-0.5
    x = torch.randn(tokens, LATENT, device="cuda").bfloat16()
    scores = torch.rand(slots.shape, device="cuda")
    grad_out = torch.randn(tokens, LATENT, device="cuda").bfloat16()
    real = padded.token_of_row >= 0
    token = padded.token_of_row.long().clamp(min=0)

    w1_fp8, w2_fp8 = cast_weight(w1, interleave=True), cast_weight(w2)
    tokens_fp8 = fp8_rows(x)
    x_rows = gathered_fp8.gather_fp8(*tokens_fp8, padded.token_of_row)
    cu_seqlens = padded.cu_seqlens.tolist()
    x_ref = torch.where(real[:, None], dequantize_rows(*tokens_fp8)[token], 0.0)
    w1_ref = dequantize_blocks(*w1_fp8)
    preact_ref = per_expert_matmul(x_ref, w1_ref, cu_seqlens)
    preact_abs = per_expert_matmul(x_ref.abs(), w1_ref.abs(), cu_seqlens)

    forward = gathered_fp8.gate_up_rows(x_rows, w1_fp8, padded.expert_of_row)
    preact = forward[0]
    grad_fp8 = fp8_rows(grad_out)
    w2_t = transpose_blocks(*w2_fp8)
    args = (grad_fp8, preact, w2_t, scores, padded.token_of_row, padded.slot_of_row, padded.expert_of_row)
    backward = gathered_fp8.down_dgrad_t(*args, padded.cu_seqlens, gathered_fp8.row_chunks(ROWS_PER_EXPERT, 2))
    grad_rows_ref = torch.where(real[:, None], dequantize_rows(*grad_fp8)[token], 0.0)
    w2_ref = dequantize_blocks(*w2_fp8)
    grad_act_ref = per_expert_matmul(grad_rows_ref, w2_ref.transpose(1, 2), cu_seqlens)
    grad_act_abs = per_expert_matmul(grad_rows_ref.abs(), w2_ref.abs().transpose(1, 2), cu_seqlens)
    row_scores = torch.cat((scores.reshape(-1).double(), scores.new_zeros(1, dtype=torch.float64)))
    return {
        "w1": w1,
        "w1_fp8": w1_fp8,
        "padded": padded,
        "real": real,
        "scores": scores,
        "preact_ref": preact_ref,
        "preact_abs": preact_abs,
        "forward": forward,
        "preact": preact,
        "backward": backward,
        "grad_act_ref": grad_act_ref,
        "grad_act_abs": grad_act_abs,
        "row_scores": row_scores[padded.slot_of_row],
    }


def test_gate_up_weight_blocks_hold_only_gate_or_only_up_rows(case):
    """`cast_weight` with ``interleave`` lays the gate_up rows out as 128 gate rows then the same 128 up rows, each
    128x128 block scaled by its own rows' amax and within E4M3 rounding of the master, and its transposed blocks
    dequantize to the same weight."""
    w1, (data, scale) = case["w1"].double(), case["w1_fp8"]
    expected = interleave(w1[:, :WIDTH].transpose(1, 2), w1[:, WIDTH:].transpose(1, 2)).transpose(1, 2)
    amax = expected.abs().unflatten(1, (-1, 128)).unflatten(-1, (-1, 128)).amax((2, 4))
    block_scale = assert_scales("gate_up weight", scale, amax, torch.zeros_like(amax))
    dequantized = dequantize_blocks(data, scale)
    bound = fp8_quantization_bound(expected, block_scale.repeat_interleave(128, 1).repeat_interleave(128, 2))
    assert_within("gate_up weight", dequantized, expected, bound)
    assert torch.equal(dequantize_blocks(*transpose_blocks(data, scale)), dequantized.transpose(1, 2))


def test_gate_up_forward_matches_the_dequantized_reference(case):
    """The cached pre-activation (one scale per 128 gate or 128 up channels of a row) and the SwiGLU output (one
    scale per 128 channels) are, element by element, within BF16 and E4M3 rounding of a float64 SwiGLU of the
    dequantized FP8 tokens and weight blocks, with every block scale its own group's amax over 448."""
    (preact, preact_scale), (act, act_scale) = case["forward"]
    ref, ref_abs, real = case["preact_ref"], case["preact_abs"], case["real"]

    error = BF16_RELATIVE * ref[real].abs() + ACCUMULATION * ref_abs[real]
    expected_scale = assert_scales("pre-activation", preact_scale[real], row_amax(ref[real]), row_amax(error))
    bound = fp8_quantization_bound(ref[real], expected_scale.repeat_interleave(128, 1)) + error
    assert_within("pre-activation", dequantize_rows(preact, preact_scale)[real], ref[real], bound)
    assert not preact[~real].view(torch.uint8).any(), "padding rows have a nonzero pre-activation"

    gate, up = deinterleave(ref[real])
    gate_abs, up_abs = deinterleave(ref_abs[real])
    act_ref = F.silu(gate) * up
    gate_error = BF16_RELATIVE * gate.abs() + ACCUMULATION * gate_abs
    up_error = BF16_RELATIVE * up.abs() + ACCUMULATION * up_abs
    error = 1.1 * up.abs() * gate_error + F.silu(gate).abs() * up_error
    expected_scale = assert_scales("SwiGLU output", act_scale[real], row_amax(act_ref), row_amax(error))
    bound = fp8_quantization_bound(act_ref, expected_scale.repeat_interleave(128, 1)) + error
    assert_within("SwiGLU output", dequantize_rows(act, act_scale)[real], act_ref, bound)
    assert not act[~real].view(torch.uint8).any(), "padding rows have a nonzero SwiGLU output"


def test_swiglu_backward_matches_the_dequantized_reference(case):
    """The pre-activation gradient cast per 1x128 block (gate and up groups apart, for the input gradient) and per
    128x1 block (gate rows then up rows, for the weight gradient), the routing-weighted SwiGLU output per 128x1 block
    and the routing weights' gradient are, element by element, within BF16 and E4M3 rounding of a float64 SwiGLU
    backward of the dequantized FP8 output gradient, down weight blocks and cached pre-activation."""
    grads, _, grad_scores = case["backward"]
    real, s = case["real"], case["row_scores"][:, None]
    gate, up = deinterleave(dequantize_rows(*case["preact"]))
    grad_act, grad_act_abs = case["grad_act_ref"], case["grad_act_abs"]
    grad_act_error = BF16_RELATIVE * grad_act.abs() + ACCUMULATION * grad_act_abs
    sigmoid = torch.sigmoid(gate)
    silu = gate * sigmoid
    gate_coefficient = s * up * sigmoid * (1 + gate * (1 - sigmoid))
    dgate, dup = grad_act * gate_coefficient, grad_act * s * silu
    dgate_error = gate_coefficient.abs() * grad_act_error + 2 * BF16_RELATIVE * dgate.abs()
    dup_error = (s * silu).abs() * grad_act_error + 2 * BF16_RELATIVE * dup.abs()

    grad_ref, grad_error = interleave(dgate, dup)[real], interleave(dgate_error, dup_error)[real]
    expected_scale = assert_scales(
        "1x128 pre-activation gradient", grads.grad_scale[real], row_amax(grad_ref), row_amax(grad_error)
    )
    bound = fp8_quantization_bound(grad_ref, expected_scale.repeat_interleave(128, 1)) + grad_error
    assert_within(
        "1x128 pre-activation gradient", dequantize_rows(grads.grad_q, grads.grad_scale)[real], grad_ref, bound
    )
    assert not grads.grad_q[~real].view(torch.uint8).any(), "padding rows have a nonzero pre-activation gradient"

    grad_ref, grad_error = torch.cat((dgate, dup), dim=1), torch.cat((dgate_error, dup_error), dim=1)
    expected_scale = assert_scales(
        "128x1 pre-activation gradient", grads.grad_t[1], column_amax(grad_ref), column_amax(grad_error)
    )
    bound = fp8_quantization_bound(grad_ref, expected_scale.repeat_interleave(128, 0)) + grad_error
    assert_within("128x1 pre-activation gradient", dequantize_columns(*grads.grad_t), grad_ref, bound)

    weighted_act = silu * up * s
    error = 2.0**-16 * weighted_act.abs()
    expected_scale = assert_scales(
        "128x1 weighted SwiGLU output", grads.act_t[1], column_amax(weighted_act), column_amax(error)
    )
    bound = fp8_quantization_bound(weighted_act, expected_scale.repeat_interleave(128, 0)) + error
    assert_within("128x1 weighted SwiGLU output", dequantize_columns(*grads.act_t), weighted_act, bound)

    act = silu * up
    dots = (grad_act * act).sum(1)
    dots_bound = (grad_act_error * act.abs()).sum(1) + 2.0**-16 * (grad_act * act).abs().sum(1)
    padded = case["padded"]
    expected = torch.zeros(case["scores"].numel() + 1, dtype=torch.float64, device="cuda")
    expected[padded.slot_of_row] = dots
    bound = torch.zeros_like(expected)
    bound[padded.slot_of_row] = dots_bound
    assert_within("routing-weight gradient", grad_scores.double().reshape(-1), expected[:-1], bound[:-1])
    error = ((grad_scores.double().reshape(-1) - expected[:-1]).norm() / expected[:-1].norm()).item()
    assert error < DOTS_RTOL, f"routing-weight gradient: relative error {error:.3g} against float64"
