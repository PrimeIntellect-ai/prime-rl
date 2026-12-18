import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_fused_situ_matches_vllm_on_live_expert_rows():
    import vllm._custom_ops  # noqa: F401
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8_packed_for_deepgemm

    from prime_rl.inference.vllm.models.inkling2.ops.situ import _situ_mxfp8

    m, width = 1024, 1152
    rng = torch.Generator(device="cuda").manual_seed(913)
    x = torch.randn(m, width * 2, dtype=torch.bfloat16, device="cuda", generator=rng) * 5
    row = torch.arange(m, device="cuda", dtype=torch.int32)
    live = row % 128 < (row // 128) * 17
    layout = torch.where(live, row // 128, -1)
    x[~live] = torch.nan
    x[-128] = 0
    intermediate = torch.empty_like(x[:, :width], memory_format=torch.contiguous_format)
    torch.ops._C.situ_and_mul(intermediate, x, 4.0, 25.0)
    ref, scales = per_token_group_quant_fp8_packed_for_deepgemm(intermediate, 32, use_ue8m0=True)
    q, packed = torch.empty_like(ref), torch.empty_like(scales)
    _situ_mxfp8[(m // 16, width // 128)](x, q, packed, layout, m, width, 16)
    assert torch.equal(q.view(torch.uint8)[live], ref.view(torch.uint8)[live])
    assert torch.equal(packed[live], scales[live])
