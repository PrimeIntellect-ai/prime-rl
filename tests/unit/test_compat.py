import pytest
import torch
from torch.nn.attention.flex_attention import flex_attention

import prime_rl._compat  # noqa: F401


@pytest.mark.gpu
def test_flex_score_mod_grad_into_symbolic_size():
    def attention(query, key, value, rel_logits):
        doubled = torch.cat([rel_logits, rel_logits], dim=1)

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + doubled[b, q_idx, h, (q_idx - kv_idx).clamp(0, 7)]

        return flex_attention(query, key, value, score_mod=score_mod)

    def rel_logits_grad(fn):
        torch.manual_seed(0)
        query, key, value = (torch.randn(2, 4, 256, 16, device="cuda") for _ in range(3))
        rel_logits = torch.randn(2, 256, 4, 8, device="cuda", requires_grad=True)
        fn(query, key, value, rel_logits).sum().backward()
        return rel_logits.grad

    compiled = torch.compile(attention, dynamic=True, fullgraph=True)
    torch.testing.assert_close(rel_logits_grad(compiled), rel_logits_grad(attention), atol=2e-3, rtol=2e-3)
