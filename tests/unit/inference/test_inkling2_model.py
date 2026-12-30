import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from prime_rl.inference.vllm.models.inkling2.configs import Inkling2ModelConfig


def test_loop_share_cache_roundtrip():
    assert not Inkling2ModelConfig().loop_share_cache
    config = Inkling2ModelConfig(loop_share_cache=True)
    assert Inkling2ModelConfig.from_dict(config.to_dict()).loop_share_cache


@pytest.mark.skipif(not HAS_TRITON, reason="Native Inkling2 imports Triton Gluon")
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
