from typing import Literal

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.moe import (
    AuxLossFreeBalanceConfig,
    QuantileBalanceConfig,
    SMEBUBalanceConfig,
)
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.models.layers.moe_balancing import (
    aux_loss_free_bias_update,
    bf16_from_order_keys,
    bf16_order_keys,
    exact_quantile_biases,
    histogram_grid,
    histogram_quantile_biases,
    load_error_injection,
    record_quantile_histogram,
    record_quantile_histogram_fused,
    sequence_balance,
    smebu_bias_update,
)
from prime_rl.trainer.moe_balance import MoEBalancer


class _TinyBlock(nn.Module):
    def __init__(self, mlp: MoE):
        super().__init__()
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class TinyMoEModel(nn.Module):
    def __init__(
        self,
        num_layers: int = 2,
        dim: int = 16,
        num_experts: int = 8,
        top_k: int = 2,
        score_func: Literal["softmax", "sigmoid", "topk_softmax", "sqrtsoftplus"] = "sigmoid",
        selection_bias_per_layer: list[bool] | None = None,
    ):
        super().__init__()
        if selection_bias_per_layer is None:
            selection_bias_per_layer = [True] * num_layers
        layers = nn.ModuleList()
        for has_bias in selection_bias_per_layer:
            args = MoEArgs(
                num_experts=num_experts,
                score_func=score_func,
                route_norm=score_func == "sigmoid",
                route_scale=1.0,
                score_before_experts=False,
                top_k=top_k,
                load_balance_coeff=1e-3 if has_bias else None,
            )
            moe = MoE.from_args(args, dim=dim, hidden_dim=dim * 2, shared_expert=None)
            moe.init_weights(init_std=0.05, buffer_device=torch.device("cpu"))
            layers.append(_TinyBlock(moe))
        self.model = nn.Module()
        self.model.layers = layers

    @property
    def moes(self) -> list[MoE]:
        return [block.mlp for block in self.model.layers]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.model.layers:
            x = block(x)
        return x


def _make_skewed_model(
    seed: int = 0, score_func: Literal["softmax", "sigmoid", "topk_softmax", "sqrtsoftplus"] = "sigmoid"
) -> TinyMoEModel:
    torch.manual_seed(seed)
    model = TinyMoEModel(num_layers=2, dim=16, num_experts=8, top_k=2, score_func=score_func)
    with torch.no_grad():
        for layer in model.moes:
            # Skew the router toward experts 0 and 1 along the positive-mean input direction.
            layer.router.gate.weight[:2].add_(0.4)
            layer.router.gate.weight[2:].sub_(0.15)
    return model


def test_aux_loss_free_bias_update_math():
    bias = torch.tensor([0.1, -0.2, 0.3, -0.2])
    counts = torch.tensor([10.0, 2.0, 6.0, 6.0])  # mean = 6.0 -> sign(mean - counts) = [-1, +1, 0, 0]

    uncentered = aux_loss_free_bias_update(bias, counts, update_rate=0.05, center_bias=False)
    expected_uncentered = torch.tensor([0.05, -0.15, 0.3, -0.2])
    torch.testing.assert_close(uncentered, expected_uncentered)

    centered = aux_loss_free_bias_update(bias, counts, update_rate=0.05, center_bias=True)
    torch.testing.assert_close(centered, expected_uncentered - expected_uncentered.mean())
    torch.testing.assert_close(centered.mean(), torch.tensor(0.0), atol=1e-6, rtol=0.0)


def test_aux_loss_free_zero_counts_is_noop():
    bias = torch.tensor([0.25, -0.25, 0.1, -0.1])
    updated = aux_loss_free_bias_update(bias, torch.zeros(4), update_rate=1e-2, center_bias=True)
    torch.testing.assert_close(updated, bias)


def test_aux_loss_free_reduces_imbalance():
    model = _make_skewed_model(seed=1)
    balancer = MoEBalancer(model, AuxLossFreeBalanceConfig(update_rate=0.01))
    x = torch.randn(2, 64, 16) + 0.5

    with torch.no_grad():
        model(x)
        initial_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
        for layer in model.moes:
            layer.tokens_per_expert.zero_()

    for _ in range(40):
        model(x)
        metrics = balancer.update()
        assert "router/bias/absmax" in metrics
        assert "router/bias/std" in metrics

    with torch.no_grad():
        model(x)
        final_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
    # Uniform target is 128 * 2 / 8 = 32 tokens per expert; skewed starts near 128.
    assert final_max < initial_max * 0.5


def test_smebu_bias_update_matches_paper_equations():
    # Verify Arcee Trinity Large (arXiv 2602.17004) Eqs. 23-28 across two steps.
    bias = torch.zeros(4)
    momentum = torch.zeros(4)
    counts_1 = torch.tensor([16.0, 8.0, 4.0, 4.0])  # mean = 8.0
    counts_2 = torch.tensor([10.0, 8.0, 7.0, 7.0])  # mean = 8.0
    lam, beta, kappa = 5e-4, 0.5, 2.0

    # Step 1 manual formula
    v1 = (8.0 - counts_1) / 8.0
    d1 = lam * torch.tanh(kappa * v1)
    d1 = d1 - d1.mean()
    m1_expected = (1.0 - beta) * d1
    b1_expected = bias + m1_expected

    b1, m1 = smebu_bias_update(bias, momentum, counts_1, update_rate=lam, momentum=beta, scale=kappa)
    torch.testing.assert_close(m1, m1_expected)
    torch.testing.assert_close(b1, b1_expected)
    torch.testing.assert_close(b1.mean(), torch.tensor(0.0), atol=1e-7, rtol=0.0)

    # Step 2 manual formula
    v2 = (8.0 - counts_2) / 8.0
    d2 = lam * torch.tanh(kappa * v2)
    d2 = d2 - d2.mean()
    m2_expected = beta * m1_expected + (1.0 - beta) * d2
    b2_expected = b1_expected + m2_expected

    b2, m2 = smebu_bias_update(b1, m1, counts_2, update_rate=lam, momentum=beta, scale=kappa)
    torch.testing.assert_close(m2, m2_expected)
    torch.testing.assert_close(b2, b2_expected)


def test_smebu_batch_size_invariant_and_zero_guard():
    bias = torch.tensor([0.02, -0.01, 0.0, -0.01])
    momentum = torch.tensor([0.001, -0.001, 0.0, 0.0])
    counts = torch.tensor([12.0, 6.0, 4.0, 2.0])

    b_a, m_a = smebu_bias_update(bias, momentum, counts, update_rate=5e-4, momentum=0.5, scale=2.0)
    b_b, m_b = smebu_bias_update(bias, momentum, counts * 100.0, update_rate=5e-4, momentum=0.5, scale=2.0)
    torch.testing.assert_close(b_a, b_b)
    torch.testing.assert_close(m_a, m_b)

    b_zero, m_zero = smebu_bias_update(bias, momentum, torch.zeros(4), update_rate=5e-4, momentum=0.5, scale=2.0)
    torch.testing.assert_close(b_zero, bias)
    torch.testing.assert_close(m_zero, momentum)


def test_smebu_reduces_imbalance():
    model = _make_skewed_model(seed=2)
    balancer = MoEBalancer(model, SMEBUBalanceConfig(update_rate=0.05, momentum=0.5, scale=2.0))
    x = torch.randn(2, 64, 16) + 0.5

    with torch.no_grad():
        model(x)
        initial_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
        for layer in model.moes:
            layer.tokens_per_expert.zero_()

    for _ in range(30):
        model(x)
        metrics = balancer.update()
        assert "router/smebu/momentum_absmax" in metrics

    with torch.no_grad():
        model(x)
        final_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
    assert final_max < initial_max * 0.5


def test_histogram_quantile_biases_matches_unbinned():
    torch.manual_seed(0)
    tokens, num_experts, top_k, bins = 2048, 8, 2, 1024
    values = torch.rand(tokens, num_experts) * 2.0 - 1.0
    grid = histogram_grid(torch.zeros(num_experts))
    hist = torch.zeros(num_experts, bins, dtype=torch.int32)
    record_quantile_histogram(hist, grid, values)

    estimated = histogram_quantile_biases(hist.long(), grid, top_k)
    exact = torch.quantile(values, top_k / num_experts, dim=0)
    exact = exact - exact.mean()
    torch.testing.assert_close(estimated, exact, atol=4e-3, rtol=0.0)


def test_bf16_order_keys_roundtrip_and_monotonic():
    vals = torch.tensor([-100.0, -1.5, -1e-4, -0.0, 0.0, 1e-4, 1.5, 100.0], dtype=torch.bfloat16)
    keys = bf16_order_keys(vals.float())
    assert torch.all(keys[:-1] <= keys[1:])
    recovered = bf16_from_order_keys(keys)
    torch.testing.assert_close(recovered, vals.float())


def test_exact_quantile_biases_matches_bf16_order_statistic():
    torch.manual_seed(3)
    tokens, num_experts, top_k = 513, 8, 2
    values = torch.randn(tokens, num_experts) * 0.75
    counts = torch.zeros(num_experts, 1 << 16, dtype=torch.int32)
    keys = bf16_order_keys(values)
    index = keys + torch.arange(num_experts) * (1 << 16)
    counts.view(-1).scatter_add_(0, index.view(-1), torch.ones_like(index.view(-1), dtype=torch.int32))

    estimated = exact_quantile_biases([counts], top_k, lambda _: None)[0]
    rank = (tokens * top_k + num_experts - 1) // num_experts
    expected = values.to(torch.bfloat16).float().sort(dim=0).values[rank - 1]
    expected = expected - expected.mean()
    torch.testing.assert_close(estimated, expected, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("estimator", ["histogram", "exact"])
def test_quantile_split_batch_invariance(estimator: Literal["histogram", "exact"]):
    model_whole = _make_skewed_model(seed=4)
    model_split = _make_skewed_model(seed=4)
    cfg = QuantileBalanceConfig(quantile_estimator=estimator, quantile_bins=512, seq_aux_coeff=0.0)
    bal_whole = MoEBalancer(model_whole, cfg)
    bal_split = MoEBalancer(model_split, cfg)

    x = torch.randn(4, 32, 16)
    model_whole(x)
    bal_whole.update()

    for chunk in x.chunk(4, dim=0):
        model_split(chunk)
    bal_split.update()

    for layer_w, layer_s in zip(model_whole.moes, model_split.moes):
        torch.testing.assert_close(layer_w.router.selection_bias, layer_s.router.selection_bias)


@pytest.mark.parametrize("estimator", ["histogram", "exact"])
def test_quantile_balances_skewed_router_in_one_step(estimator: Literal["histogram", "exact"]):
    torch.manual_seed(5)
    model = _make_skewed_model(seed=5)
    cfg = QuantileBalanceConfig(quantile_estimator=estimator, quantile_bins=1024)
    balancer = MoEBalancer(model, cfg)
    x = torch.randn(4, 128, 16) + 0.5

    with torch.no_grad():
        model(x)
        initial_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
        for layer in model.moes:
            layer.tokens_per_expert.zero_()

    # One training forward + QB update
    model(x)
    metrics = balancer.update()
    assert "router/bias/absmax" in metrics
    assert "router/bias/std" in metrics
    assert "loss/seq_balance" in metrics
    if estimator == "histogram":
        assert "router/qb/bin_width" in metrics
        assert "router/qb/edge_share" in metrics

    with torch.no_grad():
        for layer in model.moes:
            layer.tokens_per_expert.zero_()
        model(x)
        final_max = max(layer.tokens_per_expert.max().item() for layer in model.moes)
    # 512 tokens * top_k 2 / 8 experts = 128 target; initial skewed max is ~490.
    assert final_max < initial_max * 0.45


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused histogram kernel")
def test_quantile_fused_kernel_matches_eager():
    torch.manual_seed(6)
    values = torch.randn(512, 16, device="cuda") * 0.5
    grid = histogram_grid(torch.zeros(16, device="cuda"))
    hist_eager = torch.zeros(16, 256, dtype=torch.int32, device="cuda")
    hist_fused = torch.zeros(16, 256, dtype=torch.int32, device="cuda")
    record_quantile_histogram(hist_eager, grid, values)
    record_quantile_histogram_fused(hist_fused, grid, values)
    torch.testing.assert_close(hist_fused, hist_eager)


def test_sequence_balance_balanced_unpadded_and_zero_safe():
    # Perfectly balanced 2 rows of 8 tokens, 4 experts, top_k=2 -> balance == 1.0
    num_experts, top_k = 4, 2
    scores = torch.full((16, num_experts), 0.25)
    selected = torch.arange(32).view(16, top_k) % num_experts
    balance = sequence_balance(scores, selected, num_rows=2)
    assert balance.shape == (2,)
    torch.testing.assert_close(balance, torch.ones(2))

    # Non-divisible length (unpadded SFT with pad_to_seq_len=False) falls back to 1 row cleanly
    scores_odd = torch.full((13, num_experts), 0.25)
    selected_odd = torch.arange(26).view(13, top_k) % num_experts
    balance_odd = sequence_balance(scores_odd, selected_odd, num_rows=4)
    assert balance_odd.shape == (1,)
    assert torch.isfinite(balance_odd).all()

    # All-zero underflowed scores stay finite with finite gradients
    zero_scores = torch.zeros((8, num_experts), requires_grad=True)
    selected_zero = torch.arange(16).view(8, top_k) % num_experts
    loss = sequence_balance(zero_scores, selected_zero, num_rows=2).sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(zero_scores.grad).all()


def test_seq_aux_and_lei_inject_exact_router_gradients():
    torch.manual_seed(7)
    x = torch.randn(2, 16, 16)
    seq_coeff, lei_coeff, lei_bound = 0.05, 0.02, 1.0

    model_injected = TinyMoEModel(num_layers=1, dim=16, num_experts=8, top_k=2, score_func="sigmoid")
    model_ref = TinyMoEModel(num_layers=1, dim=16, num_experts=8, top_k=2, score_func="sigmoid")
    model_ref.load_state_dict(model_injected.state_dict())

    balancer = MoEBalancer(
        model_injected,
        SMEBUBalanceConfig(seq_aux_coeff=seq_coeff, lei_coeff=lei_coeff, lei_bound=lei_bound),
        seq_rows=2,
    )

    out_injected = model_injected(x)
    out_ref = model_ref(x)
    # Forward outputs must be bitwise identical (AuxLossInjection is an identity in forward).
    torch.testing.assert_close(out_injected, out_ref)

    # Compute reference total loss = main_loss + seq_aux_loss + lei_loss explicitly.
    ref_router = model_ref.moes[0].router
    ref_scores = torch.sigmoid(ref_router.gate(x.view(-1, 16)))
    unbiased_top = torch.topk(ref_scores.detach(), k=ref_router.top_k, dim=1, sorted=False).indices
    ref_balance = sequence_balance(ref_scores, unbiased_top, num_rows=2)
    ref_seq_loss = seq_coeff * ref_balance.sum() * (ref_scores.shape[0] / 2)
    ref_lei_loss = lei_coeff * load_error_injection(
        ref_scores, model_ref.moes[0].tokens_per_expert, ref_router.top_k, lei_bound
    )

    out_injected.sum().backward()
    (out_ref.sum() + ref_seq_loss + ref_lei_loss).backward()

    torch.testing.assert_close(
        model_injected.moes[0].router.gate.weight.grad,
        model_ref.moes[0].router.gate.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )
    metrics = balancer.update()
    assert "loss/seq_balance" in metrics
    torch.testing.assert_close(metrics["loss/seq_balance"].float(), ref_balance.detach().mean())


def test_balancer_skips_hash_routers_and_indexes_expert_counts():
    model = TinyMoEModel(num_layers=2, selection_bias_per_layer=[False, True])
    balancer = MoEBalancer(model, AuxLossFreeBalanceConfig(update_rate=0.1, center_bias=False))
    assert len(balancer.entries) == 1
    assert balancer.entries[0][0] == 1

    # Layer 0 has skewed counts (should be ignored); layer 1 has explicit counts we verify.
    expert_counts = torch.tensor(
        [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [16.0, 16.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    balancer.update(expert_counts=expert_counts)
    expected = torch.tensor([-0.1, -0.1, -0.1, -0.1, 0.1, 0.1, 0.1, 0.1])
    torch.testing.assert_close(model.moes[1].router.selection_bias, expected)


def test_balancer_validation_errors():
    no_bias_model = TinyMoEModel(num_layers=2, selection_bias_per_layer=[False, False])
    with pytest.raises(ValueError, match="selection_bias"):
        MoEBalancer(no_bias_model, AuxLossFreeBalanceConfig())

    sqrt_model = TinyMoEModel(num_layers=1, score_func="sqrtsoftplus")
    with pytest.raises(ValueError, match="quantile_estimator = 'exact'"):
        MoEBalancer(sqrt_model, QuantileBalanceConfig(quantile_estimator="histogram"))
    # Exact estimator works for unbounded score functions.
    MoEBalancer(sqrt_model, QuantileBalanceConfig(quantile_estimator="exact"))


def test_balancer_ignores_no_grad_and_preserves_state_dict_keys():
    for cfg in (
        AuxLossFreeBalanceConfig(seq_aux_coeff=1e-4),
        SMEBUBalanceConfig(seq_aux_coeff=1e-4),
        QuantileBalanceConfig(quantile_estimator="histogram", quantile_bins=64, seq_aux_coeff=1e-4),
        QuantileBalanceConfig(quantile_estimator="exact", seq_aux_coeff=1e-4),
    ):
        model = _make_skewed_model(seed=9)
        keys_before = set(model.state_dict().keys())
        balancer = MoEBalancer(model, cfg)
        assert set(model.state_dict().keys()) == keys_before

        # Validation pass under no_grad must not pollute quantile or seq_balance buffers
        x = torch.randn(1, 32, 16)
        initial_biases = [layer.router.selection_bias.clone() for layer in model.moes]
        with torch.no_grad():
            model(x)
            for layer in model.moes:
                layer.tokens_per_expert.zero_()
        balancer.update()
        for layer, init_b in zip(model.moes, initial_biases):
            torch.testing.assert_close(layer.router.selection_bias, init_b)


def test_moe_balance_config_parsing_and_validators():
    sft_alf = SFTTrainerConfig(model={"moe_balance": {"type": "aux_loss_free", "update_rate": 2e-3}})
    assert isinstance(sft_alf.model.moe_balance, AuxLossFreeBalanceConfig)
    assert sft_alf.model.moe_balance.update_rate == 2e-3

    sft_smebu = SFTTrainerConfig(
        model={
            "moe_balance": {"type": "smebu", "update_rate": 5e-4, "momentum": 0.5, "scale": 2.0, "seq_aux_coeff": 1e-4}
        }
    )
    assert isinstance(sft_smebu.model.moe_balance, SMEBUBalanceConfig)
    assert sft_smebu.model.moe_balance.seq_aux_coeff == 1e-4

    sft_qb = SFTTrainerConfig(
        model={"moe_balance": {"type": "quantile", "quantile_estimator": "exact", "lei_coeff": 1e-3}}
    )
    assert isinstance(sft_qb.model.moe_balance, QuantileBalanceConfig)
    assert sft_qb.model.moe_balance.quantile_estimator == "exact"
    assert sft_qb.model.moe_balance.seq_aux_coeff == 1e-4

    # Pure bias updates are allowed with frozen router
    sft_frozen_ok = SFTTrainerConfig(model={"freeze_moe_router": True, "moe_balance": {"type": "smebu"}})
    assert sft_frozen_ok.model.freeze_moe_router is True
    sft_qb_frozen_ok = SFTTrainerConfig(
        model={"freeze_moe_router": True, "moe_balance": {"type": "quantile", "seq_aux_coeff": 0.0}}
    )
    assert sft_qb_frozen_ok.model.freeze_moe_router is True

    # seq_aux_coeff / lei_coeff with frozen router must fail validation
    with pytest.raises(ValidationError, match="unfrozen MoE routers"):
        SFTTrainerConfig(model={"freeze_moe_router": True, "moe_balance": {"type": "smebu", "seq_aux_coeff": 1e-4}})
    with pytest.raises(ValidationError, match="unfrozen MoE routers"):
        SFTTrainerConfig(model={"freeze_moe_router": True, "moe_balance": {"type": "quantile", "lei_coeff": 1e-3}})
    with pytest.raises(ValidationError, match="unfrozen MoE routers"):
        SFTTrainerConfig(model={"freeze_moe_router": True, "moe_balance": {"type": "quantile"}})

    # Token-chunked checkpointing runs each MoE layer per chunk, which only pure bias updates allow
    chunked = {"token_chunk_size": 8192}
    SFTTrainerConfig(model={"ac": chunked, "moe_balance": {"type": "quantile", "seq_aux_coeff": 0.0}})
    for balance in ({"type": "quantile"}, {"type": "smebu", "lei_coeff": 1e-3}):
        with pytest.raises(ValidationError, match="token_chunk_size does not support"):
            SFTTrainerConfig(model={"ac": chunked, "moe_balance": balance})

    # RL rejects model.moe_balance
    with pytest.raises(ValidationError, match="supervised training"):
        TrainerConfig(model={"moe_balance": {"type": "aux_loss_free"}})


def test_smebu_state_dict_and_dcp_checkpoint_roundtrip(tmp_path):
    """SMEBU momentum survives DCP save/load via AppState so resumed training matches uninterrupted training."""
    import torch.distributed.checkpoint as dcp

    from prime_rl.trainer.ckpt import AppState, Progress, SafeFileSystemReader, SafeLoadPlanner

    torch.manual_seed(11)
    cfg = SMEBUBalanceConfig(update_rate=1e-2, momentum=0.9, scale=2.0)

    # Uninterrupted reference run (3 steps)
    model_ref = TinyMoEModel(num_layers=2, num_experts=4, top_k=2)
    opt_ref = torch.optim.SGD(model_ref.parameters(), lr=1e-3)
    balancer_ref = MoEBalancer(model_ref, cfg, seq_rows=1)

    step_counts = [
        torch.tensor([[80.0, 10.0, 5.0, 5.0], [20.0, 60.0, 10.0, 10.0]], dtype=torch.float64),
        torch.tensor([[60.0, 20.0, 15.0, 5.0], [10.0, 50.0, 30.0, 10.0]], dtype=torch.float64),
        torch.tensor([[10.0, 70.0, 10.0, 10.0], [45.0, 15.0, 25.0, 15.0]], dtype=torch.float64),
    ]

    for counts in step_counts[:2]:
        balancer_ref.update(expert_counts=counts)

    # Save DCP checkpoint after step 2
    ckpt_dir = tmp_path / "step_2"
    app_save = AppState(model_ref, [opt_ref], Progress(step=2), moe_balancer=balancer_ref)
    dcp.save({"app": app_save}, checkpoint_id=str(ckpt_dir), no_dist=True)

    # Continue uninterrupted reference for step 3
    balancer_ref.update(expert_counts=step_counts[2])

    # Resume a fresh model + balancer from checkpoint, then run step 3
    model_resumed = TinyMoEModel(num_layers=2, num_experts=4, top_k=2)
    opt_resumed = torch.optim.SGD(model_resumed.parameters(), lr=1e-3)
    balancer_resumed = MoEBalancer(model_resumed, cfg, seq_rows=1)
    reader = SafeFileSystemReader(ckpt_dir)
    saved_keys = set(reader.read_metadata().state_dict_metadata)
    progress_resumed = Progress()
    app_load = AppState(
        model_resumed,
        [opt_resumed],
        progress_resumed,
        saved_keys=saved_keys,
        moe_balancer=balancer_resumed,
    )
    dcp.load({"app": app_load}, storage_reader=reader, planner=SafeLoadPlanner(), no_dist=True)

    assert progress_resumed.step == 2
    balancer_resumed.update(expert_counts=step_counts[2])

    for ref_moe, res_moe in zip(model_ref.moes, model_resumed.moes, strict=True):
        torch.testing.assert_close(res_moe.router.selection_bias, ref_moe.router.selection_bias)
    for ref_m, res_m in zip(balancer_ref._smebu_momentum, balancer_resumed._smebu_momentum, strict=True):
        torch.testing.assert_close(res_m, ref_m)


def test_smebu_resume_from_checkpoint_without_balancer_state(tmp_path):
    """Loading a checkpoint saved without moe_balancer state succeeds and leaves SMEBU momentum at zero."""
    import torch.distributed.checkpoint as dcp

    from prime_rl.trainer.ckpt import AppState, Progress, SafeFileSystemReader, SafeLoadPlanner

    torch.manual_seed(13)
    model_old = TinyMoEModel(num_layers=2, num_experts=4, top_k=2)
    opt_old = torch.optim.SGD(model_old.parameters(), lr=1e-3)
    ckpt_dir = tmp_path / "legacy_ckpt"
    dcp.save({"app": AppState(model_old, [opt_old], Progress(step=5))}, checkpoint_id=str(ckpt_dir), no_dist=True)

    model_new = TinyMoEModel(num_layers=2, num_experts=4, top_k=2)
    opt_new = torch.optim.SGD(model_new.parameters(), lr=1e-3)
    balancer_new = MoEBalancer(model_new, SMEBUBalanceConfig(update_rate=1e-2, momentum=0.9), seq_rows=1)
    reader = SafeFileSystemReader(ckpt_dir)
    saved_keys = set(reader.read_metadata().state_dict_metadata)
    progress_new = Progress()
    app_load = AppState(
        model_new,
        [opt_new],
        progress_new,
        saved_keys=saved_keys,
        moe_balancer=balancer_new,
    )
    dcp.load({"app": app_load}, storage_reader=reader, planner=SafeLoadPlanner(), no_dist=True)

    assert progress_new.step == 5
    for m in balancer_new._smebu_momentum:
        torch.testing.assert_close(m, torch.zeros_like(m))
