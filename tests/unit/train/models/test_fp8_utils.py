import pytest
import torch

from prime_rl.trainer.models.kernels.fp8_utils import (
    GRAD_AMAX_FLOOR,
    build_grouped_layout,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_rowmajor_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
    per_block_cast_to_fp8_tp_triton,
    per_block_cast_to_fp8_triton,
    per_token_cast_to_fp8_tp_triton,
    per_token_cast_to_fp8_triton,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="block-fp8 cast kernels use Triton fp8e4nv (e4m3), only supported on Hopper (SM90) and newer",
    ),
]


@pytest.mark.parametrize("rows,cols", [(256, 256), (256, 512), (512, 256), (1024, 768), (384, 128)])
def test_block_tp_cast_matches_materialized_transpose(rows, cols):
    """The fused transpose+cast is *bit-identical* to unfused."""
    torch.manual_seed(rows + cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.3

    ref_q, ref_s = per_block_cast_to_fp8_triton(x.transpose(0, 1).contiguous(), False)
    tp_q, tp_s = per_block_cast_to_fp8_tp_triton(x, False)

    assert tp_q.shape == ref_q.shape == (cols, rows)
    assert tp_s.shape == ref_s.shape
    assert tp_q.is_contiguous()
    assert torch.equal(tp_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(tp_s, ref_s)


@pytest.mark.parametrize("rows,cols", [(256, 512), (512, 256), (128, 1024), (1024, 768), (384, 512)])
def test_token_tp_cast_matches_materialized_transpose(rows, cols):
    """The fused transpose+cast is *bit-identical* to unfused."""
    torch.manual_seed(rows + cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.3

    ref_q, ref_s = per_token_cast_to_fp8_triton(x.transpose(0, 1).contiguous(), False)
    tp_q, tp_s = per_token_cast_to_fp8_tp_triton(x, False)

    assert tp_q.shape == ref_q.shape == (cols, rows)
    assert tp_s.shape == ref_s.shape
    assert tp_q.is_contiguous()
    assert torch.equal(tp_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(tp_s, ref_s)


@pytest.mark.parametrize(
    "rows,cols,input_scale",
    [(256, 256, 1.0), (256, 512, 0.3), (512, 256, 0.02), (1024, 768, 0.02), (384, 128, 0.005)],
)
def test_token_cast_matches_vllm_cuda_quant(rows, cols, input_scale):
    """The per-token cast is *bit-identical* to vLLM's production CUDA quantizer."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    torch.manual_seed(rows + cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * input_scale
    assert x.is_contiguous()

    ref_q, ref_s = per_token_group_quant_fp8(x, 128, use_ue8m0=False)
    q, s = per_token_cast_to_fp8_triton(x, False)

    assert q.shape == ref_q.shape == (rows, cols)
    assert s.shape == ref_s.shape == (rows, cols // 128)
    assert torch.equal(s, ref_s)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize("transposed_view", [False, True], ids=["contiguous", "transposed_view"])
@pytest.mark.parametrize(
    "rows,cols,input_scale",
    [(256, 256, 1.0), (256, 512, 0.02), (512, 256, 0.002), (384, 320, 0.02), (256, 384, 0.0005)],
)
def test_block_cast_matches_vllm_online_quant(rows, cols, input_scale, transposed_view):
    """The grouped weight cast is *bit-identical* to the block quantizer vLLM's ``fp8_per_block`` serves with."""
    pytest.importorskip("vllm")
    from vllm.utils.deep_gemm import per_block_cast_to_fp8

    torch.manual_seed(rows + cols)
    groups = 3
    if transposed_view:
        x = (torch.randn(groups, cols, rows, device="cuda", dtype=torch.bfloat16) * input_scale).transpose(1, 2)
    else:
        x = torch.randn(groups, rows, cols, device="cuda", dtype=torch.bfloat16) * input_scale

    q, s = grouped_per_block_cast_to_fp8_triton(x, False)

    for group in range(groups):
        ref_q, ref_s = per_block_cast_to_fp8(x[group].contiguous(), use_ue8m0=False)
        assert s[group].shape == ref_s.shape
        assert torch.equal(s[group], ref_s)
        assert torch.equal(q[group].view(torch.uint8), ref_q.view(torch.uint8))


def _per_channel_cast_reference(x: torch.Tensor, offs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every 128-row block of every group cast per column (scale amax / 448), the values K-major within a group."""
    values, scales = [], []
    start = 0
    for end in offs.tolist():
        blocks = x[start:end].float().view(-1, 128, x.shape[1])
        amax = blocks.abs().amax(dim=1).clamp_min(1e-10)
        # A tensor divisor: CUDA divides by a Python scalar as a multiply by its reciprocal, an ulp off at times.
        scale = amax / torch.full_like(amax, 448.0)
        # The cast multiplies by the correctly rounded reciprocal of the scale (vllm-project/vllm#61343).
        reciprocal = torch.ones_like(scale) / scale
        quantized = (blocks * reciprocal[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        values.append(quantized.reshape(-1, x.shape[1]).T.reshape(-1))
        scales.append(scale)
        start = end
    return torch.cat(values), torch.cat(scales).T


@pytest.mark.parametrize("cols", [640, 1280, 2560, 200], ids=["h", "dy_gate_up", "x_routed_dy_down", "ragged"])
def test_grouped_per_channel_cast_matches_the_reference(cols):
    """The weight gradient's K-major cast of x and grad_output is *bit-identical* to casting each column of each
    128-row block on its own."""
    torch.manual_seed(cols)
    offs = torch.tensor([256, 256, 640, 1024], dtype=torch.int32, device="cuda")  # an empty group
    rows = int(offs[-1])
    _, block_to_group, ks, starts, actual_ms, block_starts = build_grouped_layout(offs, rows)
    x = (torch.randn(rows, cols, device="cuda") * torch.rand(rows, 1, device="cuda") * 3).to(torch.bfloat16)

    q, s = grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
        x, rows, block_to_group, starts, actual_ms, ks, block_starts, False
    )
    ref_q, ref_s = _per_channel_cast_reference(x, offs)

    assert torch.equal(s, ref_s)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


def _floor_casts():
    """The per-token, grouped per-token and grouped per-channel casts of a [256, 256] input in one group, each taking
    an amax floor."""
    offs = torch.tensor([256], device="cuda", dtype=torch.int32)
    _, block_to_group, ks, starts, actual_ms, block_starts = build_grouped_layout(offs, 256)
    return {
        "per_token": lambda t, ue8m0, **floor: per_token_cast_to_fp8_triton(t, ue8m0, **floor),
        "grouped_per_token": lambda t, ue8m0, **floor: grouped_per_token_cast_to_fp8_triton(
            t, 256, block_to_group, starts, actual_ms, block_starts, ue8m0, **floor
        ),
        "grouped_per_channel": lambda t, ue8m0, **floor: grouped_per_channel_cast_to_fp8_rowmajor_triton(
            t, 256, block_to_group, starts, actual_ms, ks, block_starts, ue8m0, **floor
        ),
    }


@pytest.mark.parametrize("cast", ["per_token", "grouped_per_token", "grouped_per_channel"])
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_grad_floor_keeps_tiny_gradients_exact(cast, use_ue8m0):
    """Scaled by 2**-40, every group's amax is below the activation floor (1e-10) but above the gradient floor
    (1e-30): the gradient cast gives the same fp8 bytes with scales exactly 2**-40 times smaller, the activation cast
    does not."""
    torch.manual_seed(0)
    fn = _floor_casts()[cast]
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    q, s = fn(x, use_ue8m0)
    tiny = x * 2.0**-40
    q_grad, s_grad = fn(tiny, use_ue8m0, amax_floor=GRAD_AMAX_FLOOR)
    assert torch.equal(q_grad.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(s_grad, s * 2.0**-40)
    q_act, _ = fn(tiny, use_ue8m0)
    assert not torch.equal(q_act.view(torch.uint8), q.view(torch.uint8))


def test_grouped_token_cast_gives_rows_past_the_groups_a_power_of_two_scale():
    """DeepGEMM's UE8M0 packing on SM100 reads the scale of every row and traps on one that is not a power of two, so
    the rows no group owns need one too. Deterministic mode fills `torch.empty` with NaN, so an unwritten scale shows."""
    offs = torch.tensor([128, 128, 384], device="cuda", dtype=torch.int32)
    rows = 640
    _, block_to_group, _, starts, actual_ms, block_starts = build_grouped_layout(offs, rows)
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
    torch.use_deterministic_algorithms(True)
    try:
        assert torch.empty(8, device="cuda").isnan().all(), "vacuous probe: uninitialized memory is not filled"
        _, scale = grouped_per_token_cast_to_fp8_triton(
            x, rows, block_to_group, starts, actual_ms, block_starts, use_ue8m0=True
        )
    finally:
        torch.use_deterministic_algorithms(False)
    mantissa, _ = torch.frexp(scale)
    assert (mantissa == 0.5).all(), f"rows {(mantissa != 0.5).any(dim=1).nonzero().flatten().tolist()}"


@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_token_and_channel_casts_propagate_nan(use_ue8m0):
    """A NaN makes its group's scale and every value of the group NaN instead of clamping to -448, and leaves the
    other groups unchanged."""
    torch.manual_seed(0)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    nan_x = x.clone()
    nan_x[3, 5] = float("nan")
    offs = torch.tensor([256], device="cuda", dtype=torch.int32)
    _, block_to_group, ks, starts, actual_ms, block_starts = build_grouped_layout(offs, 256)
    # Each cast, and the NaN's group: its values and its scale.
    per_token_group = ((3, slice(0, 128)), (3, 0))
    casts = [
        (lambda t: per_token_cast_to_fp8_triton(t, use_ue8m0), per_token_group),
        (
            lambda t: grouped_per_token_cast_to_fp8_triton(
                t, 256, block_to_group, starts, actual_ms, block_starts, use_ue8m0
            ),
            per_token_group,
        ),
        (
            lambda t: grouped_per_channel_cast_to_fp8_rowmajor_triton(
                t, 256, block_to_group, starts, actual_ms, ks, block_starts, use_ue8m0
            ),
            ((slice(0, 128), 5), (0, 5)),
        ),
    ]
    for cast, (values, scale) in casts:
        q, s = cast(x)
        nan_q, nan_s = cast(nan_x)
        in_group = torch.zeros_like(q, dtype=torch.bool)
        in_group[values] = True
        scale_in_group = torch.zeros_like(s, dtype=torch.bool)
        scale_in_group[scale] = True
        assert nan_s[scale_in_group].isnan().all()
        assert torch.equal(nan_s[~scale_in_group], s[~scale_in_group])
        assert nan_q[in_group].float().isnan().all()
        assert torch.equal(nan_q.view(torch.uint8)[~in_group], q.view(torch.uint8)[~in_group])
