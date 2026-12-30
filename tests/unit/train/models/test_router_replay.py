import pytest
import torch

from prime_rl.trainer.models.layers.moe import NOT_ROUTED, TokenChoiceTopKRouter

ROWS, DIM, EXPERTS, TOP_K = 64, 16, 32, 4


@pytest.fixture
def router() -> TokenChoiceTopKRouter:
    torch.manual_seed(0)
    router = TokenChoiceTopKRouter(
        dim=DIM,
        num_experts=EXPERTS,
        top_k=TOP_K,
        score_func="sqrtsoftplus",
        route_norm=True,
        route_scale=1.5,
        selection_bias=True,
    )
    torch.nn.init.normal_(router.gate.weight)
    torch.nn.init.normal_(router.selection_bias)
    return router


def test_rows_without_routes_take_the_routers_own_experts(router: TokenChoiceTopKRouter):
    x = torch.randn(ROWS, DIM)
    routes = torch.stack([torch.randperm(EXPERTS)[:TOP_K] for _ in range(ROWS)]).int()
    skipped = torch.arange(ROWS) % 3 == 0
    own_scores, own_experts, _, _ = router(x)
    replayed_scores, replayed_experts, _, _ = router(x, routes)
    assert torch.equal(replayed_experts, routes.long())

    partial = torch.where(skipped[:, None], NOT_ROUTED, routes)
    scores, experts, tokens_per_expert, _ = router(x, partial)

    assert torch.equal(experts, torch.where(skipped[:, None], own_experts, replayed_experts))
    assert torch.equal(scores, torch.where(skipped[:, None], own_scores, replayed_scores))
    assert torch.equal(tokens_per_expert, torch.bincount(experts.reshape(-1), minlength=EXPERTS))
