import pytest
import torch
import torch.nn.functional as F

from prime_rl.trainer.models.layers.expert_compute import apply_expert_output_norm, broadcast_expert_bias


def _reference_expert_output_norm(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    eps: float,
    num_tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    normalized = F.rms_norm(output.float(), (output.shape[-1],), eps=eps)
    scale = broadcast_expert_bias(output_norm, num_tokens_per_expert, output.shape[0])
    return (normalized * scale.float()).to(output.dtype)


@pytest.mark.parametrize(
    ("m", "d", "counts", "x_dtype", "w_dtype"),
    [
        (64, 256, [0, 8, 0, 12, 0, 20, 4, 10], torch.bfloat16, torch.float32),
        (50, 31, [0, 13, 0, 27], torch.float32, torch.float32),
        (16, 1, [7, 5], torch.float32, torch.float32),
        (0, 64, [0, 0, 0, 0], torch.bfloat16, torch.float32),
        (16, 32, [], torch.bfloat16, torch.float32),
    ],
)
def test_expert_output_rmsnorm_cpu_matches_reference(m, d, counts, x_dtype, w_dtype):
    torch.manual_seed(0)
    e = len(counts)
    num_tokens = torch.tensor(counts, dtype=torch.int32)
    x0 = torch.randn(m, d, dtype=x_dtype)
    w0 = torch.randn(e, d, dtype=w_dtype) + 1.0
    dy = torch.randn(m, d, dtype=x_dtype)

    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    x_new = x0.clone().requires_grad_(True)
    w_new = w0.clone().requires_grad_(True)

    y_ref = _reference_expert_output_norm(x_ref, w_ref, 1e-12, num_tokens)
    y_new = apply_expert_output_norm(x_new, w_new, 1e-12, num_tokens)
    if m == 0:
        assert y_new.shape == (0, d)
        return

    y_ref.backward(dy)
    y_new.backward(dy)
    tol = 1e-5 if x_dtype == torch.float32 else 2e-2
    assert torch.allclose(y_new, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(x_new.grad, x_ref.grad, atol=tol, rtol=tol)
    if e > 0:
        assert torch.allclose(w_new.grad, w_ref.grad, atol=1e-4, rtol=1e-4)


def test_expert_output_rmsnorm_rejects_mismatched_shapes():
    x = torch.randn(8, 16)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        apply_expert_output_norm(x, torch.ones(2, 16), 1e-12, torch.tensor([4, 2, 2]))
    with pytest.raises(ValueError, match="Incompatible shapes"):
        apply_expert_output_norm(x, torch.ones(2, 8), 1e-12, torch.tensor([4, 4]))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("m", "d", "counts", "x_dtype", "w_dtype"),
    [
        (64, 8192, [0, 8, 0, 12, 0, 0, 20, 0, 4, 0, 0, 0, 10, 0, 0, 0], torch.bfloat16, torch.float32),
        (128, 8192, [8] * 16, torch.bfloat16, torch.bfloat16),
        (37, 9000, [10, 0, 20], torch.float16, torch.float32),
        (50, 31, [0, 13, 0, 27], torch.float32, torch.float32),
        (16, 1, [7, 5], torch.float32, torch.float32),
        (0, 8192, [0] * 16, torch.bfloat16, torch.float32),
        (32, 128, [], torch.bfloat16, torch.float32),
    ],
)
def test_expert_output_rmsnorm_cuda_matches_reference(m, d, counts, x_dtype, w_dtype):
    torch.manual_seed(0)
    e = len(counts)
    num_tokens = torch.tensor(counts, dtype=torch.int32, device="cuda")
    x0 = torch.randn(m, d, device="cuda", dtype=x_dtype)
    w0 = torch.randn(e, d, device="cuda", dtype=w_dtype) + 1.0
    dy = torch.randn(m, d, device="cuda", dtype=x_dtype)

    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    x_new = x0.clone().requires_grad_(True)
    w_new = w0.clone().requires_grad_(True)

    y_ref = _reference_expert_output_norm(x_ref, w_ref, 1e-12, num_tokens)
    y_new = apply_expert_output_norm(x_new, w_new, 1e-12, num_tokens)
    if m == 0:
        assert y_new.shape == (0, d)
        return

    y_ref.backward(dy)
    y_new.backward(dy)
    tol = 1e-5 if x_dtype == torch.float32 else (2e-2 if x_dtype == torch.bfloat16 else 5e-3)
    w_tol = 1e-4 if w_dtype == torch.float32 else 5e-2
    assert torch.allclose(y_new, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(x_new.grad, x_ref.grad, atol=tol, rtol=tol)
    if e > 0:
        assert torch.allclose(w_new.grad, w_ref.grad, atol=w_tol, rtol=w_tol)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_expert_output_rmsnorm_cuda_padding_nan_safe_and_grad_modes():
    x_pad = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    x_pad[40:] = float("nan")
    x_pad.requires_grad_(True)
    w_pad = torch.ones(4, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    counts = torch.tensor([10, 0, 20, 10], device="cuda", dtype=torch.int32)

    y_pad = apply_expert_output_norm(x_pad, w_pad, 1e-12, counts)
    assert torch.isfinite(y_pad).all()
    assert (y_pad[40:] == 0).all()
    y_pad.sum().backward()
    assert torch.isfinite(x_pad.grad).all()
    assert (x_pad.grad[40:] == 0).all()
    assert torch.isfinite(w_pad.grad).all()

    for req_x in (False, True):
        for req_w in (False, True):
            x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=req_x)
            w = torch.randn(4, 128, device="cuda", dtype=torch.float32, requires_grad=req_w)
            y = apply_expert_output_norm(x, w, 1e-12, counts)
            if req_x or req_w:
                y.sum().backward()
                assert (x.grad is not None) == req_x
                assert (w.grad is not None) == req_w


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_expert_output_rmsnorm_cuda_compile_and_checkpoint():
    compiled = torch.compile(apply_expert_output_norm, fullgraph=True, dynamic=True)
    for m in (128, 256):
        x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(8, 512, device="cuda", dtype=torch.float32, requires_grad=True)
        counts = torch.tensor([m // 8] * 8, device="cuda", dtype=torch.int32)
        y = torch.utils.checkpoint.checkpoint(compiled, x, w, 1e-12, counts, use_reentrant=False)
        y.sum().backward()
        assert x.grad is not None and w.grad is not None
