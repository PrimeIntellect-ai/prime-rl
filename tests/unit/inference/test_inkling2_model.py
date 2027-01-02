import pytest
import torch

from prime_rl.inference.vllm.models.inkling2.configs import Inkling2ModelConfig


def test_loop_share_cache_roundtrip():
    assert not Inkling2ModelConfig().loop_share_cache
    config = Inkling2ModelConfig(loop_share_cache=True)
    assert Inkling2ModelConfig.from_dict(config.to_dict()).loop_share_cache


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="Requires NVIDIA CUDA")
def test_attention_reload_preserves_storage(monkeypatch):
    from prime_rl.inference.vllm.models.inkling2 import model

    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(model, "shift_rel_proj", lambda proj, local: proj.clone())
    attn = torch.nn.Module()
    attn.is_local = False
    attn.q_scale = torch.nn.Parameter(torch.empty(2), requires_grad=False)
    attn.r_scale = torch.nn.Parameter(torch.empty(2), requires_grad=False)
    attn.rel_logits_proj = torch.zeros(2)
    model._patch_attention_for_rl(attn)
    attn.process_weights_after_loading()
    shifted = attn.rel_proj_shifted
    for step in (1, 2):
        attn.rel_logits_proj.fill_(step)
        attn.process_weights_after_loading()
        assert attn.rel_proj_shifted is shifted
        torch.testing.assert_close(shifted, attn.rel_logits_proj)
        for scale in (attn.q_scale, attn.r_scale):
            weights = torch.arange(4.0) + step
            scale.weight_loader(param=scale, loaded_weight=weights)
            torch.testing.assert_close(scale, weights[2:])


def test_plugin_registration_does_not_probe_cuda(monkeypatch):
    from prime_rl.inference.vllm.models.inkling2 import plugin

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: pytest.fail("CUDA probe before worker setup"))
    plugin.register()


def test_hopper_far_prefix_parity(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Requires Hopper")
    from vllm.models.inkling2.nvidia import attention
    from vllm.models.inkling2.nvidia.ops import attention_sm90 as sm90

    from prime_rl.inference.vllm.models.inkling2.ops import attention_sm90_opt as opt

    native = sm90.rel_attention
    monkeypatch.setattr(attention, "rel_attention", attention.rel_attention)
    monkeypatch.setattr(sm90, "rel_attention", native)
    opt.install_hopper_attention_opt()
    assert sm90.rel_attention is not native
    assert opt._get_fa3_varlen() is not None
    extent = 128
    q = torch.randn(10, 4, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 8, 128, 1, 128, device="cuda", dtype=q.dtype)
    rel = torch.randn(138, 4, extent + 256, device="cuda", dtype=q.dtype)
    kwargs = dict(
        block_table=torch.arange(8, device="cuda", dtype=torch.int32).view(4, 2),
        cache_seqlens=torch.tensor([extent - 1, extent, extent + 1, 256], device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 3, 6, 10], device="cuda", dtype=torch.int32),
        max_query_len=4,
        softmax_scale=128**-0.5,
        window=0,
        num_splits=1,
        mode=sm90.MODE_OUT_LSE,
    )

    def run(fn):
        out = torch.empty_like(q, dtype=torch.float32)
        lse = torch.empty(4, 10, device="cuda")
        fn(q, k, v, out, lse, rel, **kwargs)
        return out, lse

    reference, ref_lse = run(native)
    actual, lse = run(sm90.rel_attention)
    torch.testing.assert_close(actual, reference, atol=0.005, rtol=0.01)
    torch.testing.assert_close(lse, ref_lse, atol=0.001, rtol=0.001)


def test_combine_layouts_and_sequence_parallelism(monkeypatch):
    from types import SimpleNamespace

    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    from prime_rl.inference.vllm.models.inkling2.ops.moe_opt import patch_agrs_allreduce_combine

    monkeypatch.setenv("INKLING2_ALLREDUCE_COMBINE", "1")
    sizes = [2, 3, 1]
    x = torch.arange(12).reshape(6, 2)
    group = SimpleNamespace(
        world_size=3,
        rank_in_group=1,
        all_reduce=lambda tensor: tensor * 3,
    )
    manager = SimpleNamespace(
        _get_comm_group=lambda sp: group, _get_sizes=lambda n, group: sizes, combine=AgRsAll2AllManager.combine
    )
    original = AgRsAll2AllManager.combine
    patch_agrs_allreduce_combine(manager, ())
    assert AgRsAll2AllManager.combine is original
    expected = x[2:5] * 3
    torch.testing.assert_close(manager.combine(x), expected)
    out = torch.empty_like(expected)
    manager.combine_into_output(x, out)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(manager.combine(x, is_sequence_parallel=True), expected)
    with pytest.raises(ValueError, match="Invalid reduce-scatter sizes"):
        manager.combine(x[:-1])
    with pytest.raises(ValueError, match="Expected reduce-scatter output"):
        manager.combine_into_output(x, out[:-1])

    def reduce_scatter(dst, src):
        assert src.is_contiguous() and dst.is_contiguous()
        dst.copy_(src[2:4] * 3)

    sizes[:] = [2, 2, 2]
    group.device_communicator = SimpleNamespace(
        pynccl_comm=SimpleNamespace(disabled=False, reduce_scatter=reduce_scatter)
    )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.all_reduce_utils.should_nccl_symm_mem_ag_rs", lambda: False
    )
    strided = x[:, ::2]
    expected = strided[2:4] * 3
    torch.testing.assert_close(manager.combine(strided), expected)
    out = torch.empty_like(expected)
    manager.combine_into_output(strided, out)
    torch.testing.assert_close(out, expected)


def test_padding_mask_preserves_real_tokens():
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    from prime_rl.inference.vllm.models.inkling2.ops.moe_opt import _mask_padded_topk_ids_kernel

    ids = torch.arange(5 * 8, device="cuda", dtype=torch.int32).reshape(5, 8)
    slots = torch.tensor([0, 3, -1, 7, -1], device="cuda")
    expected = torch.where(slots[:, None] < 0, -1, ids)
    _mask_padded_topk_ids_kernel[(1,)](ids, slots, 5, TOPK=8, BLOCK=256)
    torch.testing.assert_close(ids, expected)


def test_slot_mapping_skips_strided_views(monkeypatch):
    from types import SimpleNamespace

    from prime_rl.inference.vllm.models.inkling2.ops.moe_opt import _find_full_attn_slot_mapping

    slots = torch.arange(8)
    context = SimpleNamespace(attn_metadata={"full": SimpleNamespace(slot_mapping=slots[::2])})
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: context)
    assert _find_full_attn_slot_mapping(4, ("full",)) is None
    context.attn_metadata["full"].slot_mapping = slots
    assert _find_full_attn_slot_mapping(4, ("full",)) is slots
