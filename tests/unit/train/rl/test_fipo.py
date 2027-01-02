import math
import subprocess
import sys

import pytest
import tomli_w
import torch
from pydantic import TypeAdapter, ValidationError

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.loss import FIPOLossConfig, LossConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.trainer.rl.fipo import compute_discounted_future_kl, compute_fipo_influence, compute_token_kl
from prime_rl.trainer.rl.loss import FIPOLoss, LossInputs, compute_loss, setup_rl_loss_fn
from prime_rl.trainer.utils import filter_rl_trainer_tensor_stats_for_wandb
from prime_rl.utils.config import cli

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(19835)


def _reference_future(values, mask, gamma):
    positions = torch.arange(values.size(-1), dtype=torch.float64)
    distance = positions[None, :] - positions[:, None]
    decay = (gamma ** distance.clamp_min_(0)).triu()
    return (values.double().masked_fill(~mask, 0) @ decay.T).masked_fill(~mask, 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batched", [True, False])
def test_discounted_suffix_matches_matrix(dtype, batched, rng):
    shape = (3, 134) if batched else (134,)
    values = (torch.randn(shape, generator=rng) * 0.1).to(dtype)[..., ::2]
    sparse = (torch.rand(shape, generator=rng) > 0.4)[..., 1::2]
    assert not values.is_contiguous() and not sparse.is_contiguous()
    for mask in (torch.ones_like(sparse), sparse, torch.zeros_like(sparse)):
        reference = _reference_future(values, mask, 0.971)
        for width in (1, 3, 7, 16, 64, 256, 512):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = compute_discounted_future_kl(values, mask, 0.971, width)
            assert actual.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
            torch.testing.assert_close(
                actual.double(), reference, rtol=0, atol=1e-12 if dtype == torch.float64 else 1e-6
            )


def test_long_discounted_suffix(rng):
    values = torch.randn(4096, generator=rng) * 0.01
    mask = torch.rand(4096, generator=rng) > 0.2
    reference = _reference_future(values, mask, 0.999)
    for width in (256, 512):
        actual = compute_discounted_future_kl(values, mask, 0.999, width)
        torch.testing.assert_close(actual.double(), reference, rtol=0, atol=1e-6)


@pytest.mark.parametrize("width", [3, 8])
@pytest.mark.parametrize("mask_dtype", [torch.int64, torch.float32])
def test_tiny_discounts_and_numeric_masks(width, mask_dtype):
    values = torch.tensor([1.0, -2.0, 3.0, 4.0, math.nan, -5.0, 6.0])
    mask = torch.isfinite(values).to(mask_dtype)
    active = values.nan_to_num()
    for gamma in (1e-300, 1e-45, 1e-30, 1e-10):
        assert torch.equal(compute_discounted_future_kl(values, mask, gamma, width), active)
    for gamma in (1e-10, 0.75):
        actual = compute_discounted_future_kl(values.double(), mask, gamma, width)
        torch.testing.assert_close(actual, _reference_future(values, mask.bool(), gamma), rtol=0, atol=1e-14)


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 5), (1,), (3, 1), (23,)])
def test_suffix_endpoints_and_short_inputs(shape, rng):
    values = torch.randn(shape, generator=rng, dtype=torch.float64)
    mask = torch.rand(shape, generator=rng) > 0.2
    active = values.masked_fill(~mask, 0)
    assert torch.equal(compute_discounted_future_kl(values, mask, 0), active)
    suffix = active.flip(-1).cumsum(-1).flip(-1).masked_fill(~mask, 0)
    assert torch.equal(compute_discounted_future_kl(values, mask, 1), suffix)
    if values.numel() == 0 or values.size(-1) == 1:
        assert torch.equal(compute_discounted_future_kl(values, mask, 0.5), active)


@pytest.mark.parametrize("shapes", [((), ()), ((3,), (1, 3)), ((1, 2, 3), (1, 2, 3))])
def test_invalid_shapes(shapes):
    values, mask = torch.ones(shapes[0]), torch.ones(shapes[1], dtype=torch.bool)
    with pytest.raises(ValueError):
        compute_discounted_future_kl(values, mask, 0.9)
    with pytest.raises(ValueError):
        compute_fipo_influence(values, mask, FIPOLossConfig())


def test_invalid_scan_parameters():
    values, mask = torch.ones(1), torch.ones(1, dtype=torch.bool)
    for gamma in (-0.1, 1.01, math.inf, -math.inf, math.nan, True, False):
        with pytest.raises(ValueError, match="gamma"):
            compute_discounted_future_kl(values, mask, gamma)
    for width in (0, -1, 1.5, True, False):
        with pytest.raises(ValueError, match="chunk_size"):
            compute_discounted_future_kl(values, mask, 0.9, width)


@pytest.mark.parametrize("dtype", DTYPES)
def test_token_estimators(dtype):
    x = torch.tensor([-1000, -1, -0.001, 0, 0.001, 1, 1000], dtype=dtype)
    lr = x if dtype == torch.float64 else x.float()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        k1, k2, k3 = (compute_token_kl(x, mode) for mode in ("k1", "k2", "k3"))
    torch.testing.assert_close(k1, lr)
    torch.testing.assert_close(k2, lr.square() / 2)
    neg = (-lr).clamp_max(math.log(torch.finfo(lr.dtype).max) / 2)
    torch.testing.assert_close(k3, neg.expm1() - neg)
    assert k1[0] < 0 < k1[-1]
    for estimator in (k2, k3):
        assert torch.isfinite(estimator).all() and (estimator >= 0).all()
    with pytest.raises(ValueError):
        compute_token_kl(x, "k4")


@pytest.mark.parametrize("mode,magnitude", [("k1", 1e38), ("k1", -1e38), ("k2", 1e20), ("k3", 1e38)])
def test_extreme_finite_suffixes(mode, magnitude):
    x = torch.full((19,), magnitude)
    x[-1] = 0
    mask = torch.ones_like(x, dtype=torch.bool)
    token = compute_token_kl(x, mode)
    assert torch.isfinite(token).all() and token[0] != 0
    for gamma in (0.0, 0.99, 1.0):
        config = FIPOLossConfig(future_kl_mode=mode, gamma=gamma, chunk_size=4)
        influence = compute_fipo_influence(x, mask, config)
        assert torch.isfinite(influence.future_kl).all() and influence.future_kl[-1] == 0
        assert torch.isfinite(influence.influence_weight).all() and influence.influence_weight[-1] == 1
        assert influence.influence_weight[0] == (0.5 if magnitude < 0 else 2.0)


def _inputs(log_ratio, advantages, mask=None, weights=None):
    if mask is None:
        mask = torch.ones_like(log_ratio, dtype=torch.bool)
    return LossInputs(log_ratio, torch.zeros_like(log_ratio), None, advantages, mask, weights)


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_masked_gaps_consume_discount_steps(mode):
    x = torch.tensor([0.0, math.nan, math.inf, -math.inf, 0.5], requires_grad=True)
    valid = torch.isfinite(x)
    config = FIPOLossConfig(gamma=0.5, chunk_size=2, future_kl_mode=mode)
    expected = torch.tensor([0.5**4, 0, 0, 0, 1]) * compute_token_kl(x[-1].detach(), mode)
    influence = compute_fipo_influence(x, valid, config)
    torch.testing.assert_close(influence.future_kl, expected)
    assert not influence.future_kl.requires_grad and not influence.influence_weight.requires_grad
    torch.testing.assert_close(compute_discounted_future_kl(x, valid, 0.5, 2), torch.tensor([0.5**5, 0, 0, 0, 0.5]))
    stream = torch.where(valid, 1.0, x.detach())
    result = FIPOLoss(config).loss(LossInputs(x, stream - 1, None, stream, valid, stream))
    torch.testing.assert_close(result.metrics["fipo/future_kl"], expected[valid])
    result.loss.backward()
    assert torch.isfinite(result.loss) and torch.isfinite(x.grad).all()
    assert (x.grad[~valid] == 0).all()
    assert all(torch.isfinite(value).all() for value in result.metrics.values())


@pytest.mark.parametrize("low,high", [(0.5, 2.0), (None, 2.0), (0.5, None), (None, None), (1.0, 1.0), (2.0, 2.0)])
def test_influence_clipping(low, high):
    raw = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0, math.nan])
    valid = torch.isfinite(raw)
    config = FIPOLossConfig(gamma=0, influence_clip_low=low, influence_clip_high=high)
    influence = compute_fipo_influence(raw.log(), valid, config)
    expected = raw.clamp(low or 0, high or math.inf).masked_fill(~valid, 1)
    changed = valid & (expected != raw)
    torch.testing.assert_close(influence.influence_weight, expected)
    assert torch.equal(influence.influence_clipped, changed)
    result = FIPOLoss(config).loss(_inputs(raw.log(), torch.ones_like(raw), valid))
    torch.testing.assert_close(result.metrics["fipo/influence_clipfrac"], changed[valid].float().mean())


@pytest.mark.parametrize("dtype", DTYPES)
def test_exponent_ceiling_without_weight_clamps(dtype):
    x = torch.tensor([1000, -1000, 0, 1000], dtype=dtype, requires_grad=True)
    config = FIPOLossConfig(gamma=0, max_future_kl=100, influence_clip_low=None, influence_clip_high=None)
    result = FIPOLoss(config).loss(_inputs(x, x.new_tensor([1, 1, 1, -1])))
    result.loss.backward()
    assert result.loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert torch.isfinite(result.loss) and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(value).all() for value in result.metrics.values())
    weight = result.metrics["fipo/influence_weight"]
    assert weight.dtype == result.loss.dtype
    bound = min(100, math.log(torch.finfo(weight.dtype).max) / 2)
    torch.testing.assert_close(weight, weight.new_tensor([bound, -100, 0, bound]).exp(), atol=0, rtol=1e-6)
    expected_grad = min(torch.finfo(dtype).max, math.exp(bound) * config.max_importance_ratio)
    torch.testing.assert_close(x.grad, x.new_tensor([0, 0, -1, expected_grad]))
    assert result.metrics["fipo/influence_clipfrac"] == 0


def test_zero_alpha_matches_ppo_and_gradcheck():
    x = torch.tensor([0.4, -0.5, 0.1, -0.1, 0.5, -0.5], dtype=torch.float64, requires_grad=True)
    adv = x.new_tensor([1, -2, 3, -4, -5, 6])
    loss = FIPOLoss(FIPOLossConfig(alpha=0, eps_low=0.15, eps_high=0.3))

    def objective(log_ratio):
        return loss.loss(_inputs(log_ratio, adv)).loss

    ratio = x.exp()
    expected = -torch.minimum(ratio * adv, ratio.clamp(0.85, 1.3) * adv).sum()
    actual = objective(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
    grad = torch.autograd.grad(actual, x)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, x)[0], rtol=0, atol=1e-7)
    assert torch.autograd.gradcheck(objective, (x,))


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_detached_influence_gradient(mode):
    x = torch.tensor([0.12, 0.7, -0.08, 0.05, -0.4, -0.13], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False, True, True, False, True])
    adv = x.new_tensor([1, 2, -3, -4, 5, 6])
    weights = x.new_tensor([0.25, 1, 0.5, 2, 1, 1.5])
    config = FIPOLossConfig(future_kl_mode=mode, alpha=0.6, gamma=0.8, adv_tau=0.7, chunk_size=2)
    lr = x.detach()
    token = {"k1": lr, "k2": lr.square() / 2, "k3": (-lr).expm1() + lr}[mode]
    influence = (config.alpha * _reference_future(token, mask, config.gamma)).exp()
    scale = (config.adv_tau * influence * adv * weights).masked_fill(~mask, 0)

    # All active ratios are inside the PPO band. Hold influence fixed for finite differences.
    def surrogate(log_ratio):
        return -(log_ratio.exp() * scale).sum()

    assert torch.autograd.gradcheck(surrogate, (x,))
    actual = FIPOLoss(config).loss(_inputs(x, adv, mask, weights))
    torch.testing.assert_close(actual.loss, surrogate(x), rtol=0, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual.loss, x)[0], -lr.exp() * scale, rtol=0, atol=1e-12)


def test_future_advantage_is_detached():
    x = torch.tensor([0.0, 0.1], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    result = FIPOLoss(FIPOLossConfig(gamma=0.5)).loss(_inputs(x, adv))
    result.loss.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([-math.exp(0.05), 0.0]), rtol=0, atol=1e-12)
    assert adv.grad is None


def test_signed_influence_scales_both_advantage_signs():
    ratio = torch.tensor([0.9, 1.1, 0.9, 1.1])
    x = ratio.log().requires_grad_()
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    weights = torch.tensor([0.5, 2.0, 3.0, 1.0])
    result = FIPOLoss(FIPOLossConfig(gamma=0, adv_tau=2)).loss(_inputs(x, adv, weights=weights))
    result.loss.backward()
    expected = -2 * ratio.square() * adv * weights
    torch.testing.assert_close(result.loss, expected.sum())
    torch.testing.assert_close(x.grad, expected)


def test_asymmetric_and_dual_clipping():
    x = torch.tensor([0.6, 0.75, 1.5, 1.6, 4.0, 4.0, 2.0, 0.6], dtype=torch.float64).log().requires_grad_()
    adv = x.new_tensor([-1, -1, 1, 1, 1, -2, -1, 1])
    config = FIPOLossConfig(alpha=0, eps_low=0.25, eps_high=0.5, dual_clip=3)
    result = FIPOLoss(config).loss(_inputs(x, adv))
    result.loss.backward()
    torch.testing.assert_close(result.loss, x.new_tensor(0.75 + 0.75 - 1.5 - 1.5 - 1.5 + 6 + 2 - 0.6))
    torch.testing.assert_close(result.metrics["importance_ratio/accepted"], torch.tensor([0.75, 1.5, 2.0, 0.6]))
    torch.testing.assert_close(x.grad, x.new_tensor([0, 0.75, -1.5, 0, 0, 0, 2, -0.6]))
    assert result.metrics["fipo/ppo_clipfrac"] == 3 / 8
    assert result.metrics["fipo/dual_clipfrac"] == 1 / 8
    assert result.metrics["is_masked"] == 4 / 8


@pytest.mark.parametrize("eps_low", [0.0, 1.5])
def test_ppo_zero_width_and_negative_lower_bound(eps_low):
    x = torch.tensor([0.5, 1.0, 2.0, 0.5, 1.0, 2.0]).log().requires_grad_()
    adv = x.new_tensor([1, 1, 1, -1, -1, -1])
    config = FIPOLossConfig(alpha=0, eps_low=eps_low, eps_high=0)
    result = FIPOLoss(config).loss(_inputs(x, adv))
    result.loss.backward()
    negative_clipped = eps_low == 0
    torch.testing.assert_close(result.loss, x.new_tensor(1.5 if negative_clipped else 1.0))
    torch.testing.assert_close(x.grad, x.new_tensor([-0.5, -1, 0, 0 if negative_clipped else 0.5, 1, 2]))
    assert result.metrics["fipo/ppo_clipfrac"] == (1 + negative_clipped) / 6
    assert result.metrics["is_masked"] == result.metrics["fipo/ppo_clipfrac"]


def test_zero_advantage_scale_never_clips_policy():
    x = torch.tensor([2.0, -2.0, 3.0], requires_grad=True)
    config = FIPOLossConfig(adv_tau=0, dual_clip=2)
    result = FIPOLoss(config).loss(_inputs(x, x.new_tensor([1, -1, -1])))
    result.loss.backward()
    assert result.loss == 0 and torch.equal(x.grad, torch.zeros_like(x))
    for key in ("is_masked", "fipo/ppo_clipfrac", "fipo/dual_clipfrac"):
        assert result.metrics[key] == 0


@pytest.mark.parametrize("cap,dual", [(10, None), (2, 3), (1e4, 1e4 + 1e-5)])
def test_accepted_extreme_ratio_preserves_capped_gradient(cap, dual):
    x = torch.tensor([100.0], requires_grad=True)
    config = FIPOLossConfig(max_importance_ratio=cap, dual_clip=dual, alpha=0)
    result = FIPOLoss(config).loss(_inputs(x, -torch.ones_like(x)))
    result.loss.backward()
    torch.testing.assert_close(result.loss, x.new_tensor(cap))
    torch.testing.assert_close(x.grad, x.new_tensor([cap]))
    assert result.metrics["importance_ratio/accepted/saturated"].all()
    assert result.metrics["log_importance_ratio/accepted"].item() == 100
    assert result.metrics["is_masked"] == 0
    assert result.metrics["fipo/dual_clipfrac"] == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fill", [0.0, math.nan, math.inf])
def test_empty_mask_is_differentiable(fill, dtype):
    x = torch.full((4,), fill, dtype=dtype, requires_grad=True)
    loss = FIPOLoss(FIPOLossConfig())
    empty = loss.loss(_inputs(x, x, torch.zeros_like(x, dtype=torch.bool)))
    full = loss.loss(_inputs(torch.zeros_like(x), torch.ones_like(x)))
    assert empty.loss.item() == 0
    empty.loss.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))
    assert empty.metrics.keys() == full.metrics.keys()
    for key, value in empty.metrics.items():
        assert value.ndim == full.metrics[key].ndim
        assert value.dtype == full.metrics[key].dtype
        assert value.numel() == (1 if value.ndim == 0 else 0)
        assert not value.requires_grad and (value == 0).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_packed_sequences_isolate_suffixes_and_stack_empty_metrics(dtype):
    samples = [
        torch.tensor(values, dtype=dtype, requires_grad=True)
        for values in ([math.nan], [], [0.125, -0.125, 0], [0.125, math.inf, 0.125])
    ]
    masks = [torch.isfinite(x) for x in samples]
    zeros = [torch.zeros_like(x) for x in samples]
    ones = [torch.ones_like(x) for x in samples]
    loss_fn = setup_rl_loss_fn(FIPOLossConfig(gamma=0.5))
    assert isinstance(loss_fn, FIPOLoss)
    args = (samples, zeros, None, ones, masks)
    loss, metrics = compute_loss(*args, None, None, None, loss_fn, 5, 1, 1)
    explicit, weighted = compute_loss(*args, ones, None, None, loss_fn, 5, 1, 1)
    torch.testing.assert_close(loss, explicit)
    expected = loss.new_tensor([0.0625, -0.125, 0, 0.15625, 0.125])
    torch.testing.assert_close(metrics["fipo/future_kl"], expected)
    torch.testing.assert_close(weighted["fipo/future_kl"], expected)
    single = loss_fn.loss(_inputs(samples[2], ones[2])).metrics
    assert metrics.keys() == weighted.keys() == single.keys()
    for key, value in single.items():
        assert metrics[key].dtype == weighted[key].dtype == value.dtype
        assert metrics[key].shape == ((4,) if value.ndim == 0 else (5,))
        assert weighted[key].shape == ((2,) if value.ndim == 0 else (5,))
    assert torch.isfinite(loss)
    loss.backward()
    for x, mask in zip(samples, masks, strict=True):
        assert torch.isfinite(x.grad).all() and (x.grad[~mask] == 0).all()


def test_wandb_filter_preserves_fipo_stats():
    x = torch.tensor([0.1, 0.5, -0.2])
    metrics = FIPOLoss(FIPOLossConfig()).loss(_inputs(x, torch.ones_like(x))).metrics
    reductions = {"mean": torch.mean, "min": torch.min, "max": torch.max, "std": torch.std}
    stats = {
        f"{key}/{stat}": reduce(value.float().repeat(2)).item()
        for key, value in metrics.items()
        for stat, reduce in reductions.items()
    }
    filtered = filter_rl_trainer_tensor_stats_for_wandb(stats)
    removed = {
        f"{key}/{stat}"
        for key in ("is_masked", "masked_mismatch_kl", "unmasked_mismatch_kl")
        for stat in ("min", "std")
    }
    assert filtered == {k: v for k, v in stats.items() if k not in removed}


@pytest.mark.parametrize("overlap", [False, True])
def test_independent_component_streams(overlap):
    x = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    sampler = x.detach() - torch.tensor([0.1, -0.1, 0.1, -0.1])
    ref = x.detach() + 0.5
    rl = torch.tensor([1.0, 0, 2, 0])
    ce = torch.tensor([float(overlap), 0.5, 0, 0])
    kl = torch.tensor([float(overlap), 0, 0, 3.0])
    actual, metrics = compute_loss(
        [x],
        [sampler],
        [ref],
        [torch.ones_like(x)],
        [torch.ones_like(x, dtype=torch.bool)],
        [rl],
        [ce],
        [kl],
        FIPOLoss(FIPOLossConfig(gamma=0.5)),
        3,
        5,
        7,
    )
    ratio = (x - sampler).exp()
    influence = torch.tensor([0.125, 0, 0.1, 0]).exp()
    expected = -(rl * ratio * influence / 3 + ce * x / 5 + kl * ratio * 0.5 / 7).sum()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
    assert {"nll", "ref_kl", "fipo/future_kl"} <= metrics.keys()


def test_fipo_config_roundtrip(tmp_path):
    assert TrainerConfig().loss.type == "ipo"
    defaults = TypeAdapter(LossConfig).validate_python({"type": "fipo"})
    assert isinstance(defaults, FIPOLossConfig)
    assert defaults.model_dump() == {
        "type": "fipo",
        "gamma": 0.99,
        "alpha": 1.0,
        "future_kl_mode": "k1",
        "influence_clip_low": 0.5,
        "influence_clip_high": 2.0,
        "max_future_kl": 20.0,
        "eps_low": 0.2,
        "eps_high": 0.2,
        "dual_clip": None,
        "max_importance_ratio": 1e4,
        "adv_tau": 1.0,
        "chunk_size": 256,
    }
    trainer = TrainerConfig.model_validate({"loss": {"type": "fipo", "gamma": 0.75, "dual_clip": 3}})
    assert TrainerConfig.model_validate_json(trainer.model_dump_json()).loss == trainer.loss
    path = tmp_path / "fipo.toml"
    path.write_text(
        tomli_w.dumps({"trainer": {"loss": trainer.loss.model_dump()}, "orchestrator": {}, "inference": {}})
    )
    config = cli(RLConfig, args=["@", str(path)])
    assert config.trainer_config().loss == trainer.loss
    override = cli(
        RLConfig,
        args=["@", str(path), "--trainer.loss.future-kl-mode", "k3", "--trainer.loss.influence-clip-high", "None"],
    )
    expected = FIPOLossConfig(gamma=0.75, dual_clip=3, future_kl_mode="k3", influence_clip_high=None)
    assert RLConfig.model_validate_json(override.model_dump_json()).trainer_config().loss == expected


def test_invalid_config():
    for name, value in (
        ("gamma", -0.1),
        ("gamma", 1.1),
        ("alpha", -1),
        ("future_kl_mode", "k4"),
        ("influence_clip_low", 0),
        ("influence_clip_high", 0),
        ("max_future_kl", 0),
        ("eps_low", -1),
        ("eps_high", -1),
        ("dual_clip", 1),
        ("max_importance_ratio", 0.99),
        ("adv_tau", -1),
        ("chunk_size", 0),
        ("chunk_size", 1.5),
    ):
        with pytest.raises(ValidationError, match=name):
            FIPOLossConfig(**{name: value})
    with pytest.raises(ValidationError, match="influence_clip_low must not exceed influence_clip_high"):
        FIPOLossConfig(influence_clip_low=2, influence_clip_high=1)
    for name in FIPOLossConfig.model_fields.keys() - {"type", "future_kl_mode", "chunk_size"}:
        for value in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValidationError, match=name):
                FIPOLossConfig(**{name: value})


def test_slim_config_import():
    code = """
import sys
from prime_rl.configs.components.trainer.loss import FIPOLossConfig, LossConfig
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_randomized_surrogate_and_metrics(rng, dtype, mode):
    for dual, weighted in ((None, False), (1.6, True), (None, True), (1.6, False)):
        config = FIPOLossConfig(
            future_kl_mode=mode,
            gamma=0.84,
            alpha=0.4,
            chunk_size=7,
            dual_clip=dual,
            eps_low=0.1,
            eps_high=0.3,
            adv_tau=0.7,
        )
        size = int(torch.randint(20, 80, (), generator=rng))
        x = torch.randn(size, generator=rng).to(dtype).requires_grad_()
        mask = torch.rand(size, generator=rng) > 0.3
        adv = torch.randn(size, generator=rng).to(dtype)
        weights = torch.rand(size, generator=rng).to(dtype) if weighted else None
        result = FIPOLoss(config).loss(_inputs(x, adv, mask, weights))
        result.loss.backward()

        lr = x.detach().double()
        token = {"k1": lr, "k2": lr**2 / 2, "k3": (-lr).exp() - 1 + lr}[mode]
        future = _reference_future(token, mask, config.gamma)[mask]
        raw = (config.alpha * future).clamp(-20, 20).exp()
        influence = raw.clamp(0.5, 2)
        advantage = config.adv_tau * influence * adv[mask].double()
        ratio = lr[mask].exp()
        bounded = torch.where(advantage > 0, ratio.clamp_max(1.3), ratio.clamp_min(0.9))
        ppo_mask = (advantage != 0) & (bounded != ratio)
        dual_mask = (advantage < 0) & (ratio > (dual or math.inf))
        keep = ~(ppo_mask | dual_mask)
        scale = weights[mask].double() if weighted else 1
        expected = -torch.where(dual_mask, dual or math.inf, bounded) * advantage * scale
        torch.testing.assert_close(result.loss.double(), expected.sum(), rtol=2e-6, atol=5e-6)
        assert torch.isfinite(x.grad).all() and (x.grad[~mask] == 0).all()
        torch.testing.assert_close(x.grad[mask], expected.masked_fill(~keep, 0).to(dtype))

        metrics = result.metrics
        assert all(torch.isfinite(v).all() and not v.requires_grad for v in metrics.values())
        for key, indicator in (
            ("is_masked", ~keep),
            ("fipo/ppo_clipfrac", ppo_mask),
            ("fipo/dual_clipfrac", dual_mask),
            ("fipo/influence_clipfrac", raw != influence),
        ):
            assert 0 <= metrics[key] <= 1
            torch.testing.assert_close(metrics[key], indicator.float().mean())
        torch.testing.assert_close(metrics["fipo/future_kl"].double(), future, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(metrics["fipo/influence_weight"].double(), influence, atol=1e-6, rtol=1e-6)
        mismatch = ratio - 1 - lr[mask]
        for key, selected in (("masked_mismatch_kl", ~keep), ("unmasked_mismatch_kl", keep)):
            mean = mismatch[selected].sum() / max(selected.sum().item(), 1)
            torch.testing.assert_close(metrics[key].double(), mean, atol=1e-6, rtol=1e-6)
        for population, ratios in (("all", ratio), ("accepted", ratio[keep])):
            prefix = f"importance_ratio/{population}"
            torch.testing.assert_close(metrics[prefix], ratios.float())
            torch.testing.assert_close(metrics[f"log_{prefix}"], ratios.log().float())
            assert not metrics[f"{prefix}/saturated"].any()
            for threshold in (5, 10, 100, 10000):
                assert torch.equal(metrics[f"{prefix}/above_{threshold}"], ratios > threshold)
