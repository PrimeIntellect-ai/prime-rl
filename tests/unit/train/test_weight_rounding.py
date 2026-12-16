import torch
from torch import nn

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.data import (
    FakeDataConfig,
    PretrainDataConfig,
    SFTDataConfig,
    TokenSourceConfig,
)
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.configs.components.trainer.pretrain import PretrainTrainerConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.optim.cpu_adam import adamw_step, muon_apply_, sign_sgd_step
from prime_rl.trainer.weight_rounding import (
    StochasticWeightRounder,
    WeightRounder,
    parameter_rounding_seed,
    setup_weight_rounder,
    stochastic_round_bf16_into,
)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def test_stochastic_round_unbiased():
    # Values sitting deep inside the BF16 round-to-nearest dead zone (ULP at 1.0 is 2^-7 = 7.8125e-3).
    test_values = [1.0 + 1e-4, -1.0 - 1e-4, 0.5 + 3e-5, -0.25 - 7e-5, 1.0 + 3.9e-3, 1e-40, -1e-40]
    n = 200_000
    for val in test_values:
        src = torch.full((n,), val, dtype=torch.float32)
        dst = torch.empty_like(src, dtype=torch.bfloat16)
        stochastic_round_bf16_into(dst, src, seed=42)
        mean = dst.double().mean().item()
        ulp = abs(
            torch.nextafter(
                torch.tensor(val, dtype=torch.bfloat16), torch.tensor(float("inf"), dtype=torch.bfloat16)
            ).item()
            - torch.tensor(val, dtype=torch.bfloat16).item()
        )
        # Standard error <= 0.5 * ulp / sqrt(n); allow 6 sigma.
        tol = max(6.0 * 0.5 * ulp / (n**0.5), 1e-43)
        assert abs(mean - val) <= tol, f"Biased rounding for {val}: mean={mean}, tol={tol}"


def test_stochastic_round_preserves_all_bf16_grid_values():
    all_bf16_bits = torch.arange(0, 65536, dtype=torch.int32)
    all_bf16 = all_bf16_bits.to(torch.uint16).view(torch.bfloat16)
    fp32 = all_bf16.float()
    dst = torch.empty_like(all_bf16)
    stochastic_round_bf16_into(dst, fp32, seed=1337)

    is_nan = torch.isnan(all_bf16)
    assert torch.equal(dst[~is_nan].view(torch.uint16), all_bf16[~is_nan].view(torch.uint16))
    assert torch.isnan(dst[is_nan]).all()


def test_stochastic_round_chunk_size_invariance():
    torch.manual_seed(0)
    src = torch.randn(1027, dtype=torch.float32)
    dst_full = torch.empty(1027, dtype=torch.bfloat16)
    dst_chunked = torch.empty(1027, dtype=torch.bfloat16)
    stochastic_round_bf16_into(dst_full, src, seed=999, chunk_size=4096)
    stochastic_round_bf16_into(dst_chunked, src, seed=999, chunk_size=37)
    assert torch.equal(dst_full.view(torch.uint16), dst_chunked.view(torch.uint16))


def test_rounder_lossless_restore_edge_cases():
    # Cover +0, -0, positive/negative subnormals, normals, max-finite values that can carry into +/-Inf, +/-Inf, NaNs.
    special_bits = torch.tensor(
        [
            0x0000_0000,  # +0.0
            0x8000_0000 - (1 << 32),  # -0.0
            0x0000_0001,  # smallest positive subnormal
            0x007F_FFFF,  # largest positive subnormal
            0x8000_0001 - (1 << 32),  # smallest negative subnormal
            0x807F_FFFF - (1 << 32),  # largest negative subnormal
            0x3F80_0000,  # 1.0 (on-grid)
            0x3F80_FFFF,  # just below next BF16 above 1.0
            0xBF80_FFFF - (1 << 32),  # negative with high low-16 bits
            0x7F7F_FFFF,  # max positive finite (carries to +Inf when r >= 1)
            0x7F7F_8001,  # near max positive finite
            0xFF7F_FFFF - (1 << 32),  # max negative finite (carries to -Inf when r >= 1)
            0x7F80_0000,  # +Inf
            0xFF80_0000 - (1 << 32),  # -Inf
            0x7FC0_0000,  # quiet NaN
            0x7F80_0001,  # signaling NaN with nonzero low 16 bits only
            0xFFFF_FFFF - (1 << 32),  # negative NaN with all-ones payload
        ],
        dtype=torch.int32,
    )
    torch.manual_seed(7)
    random_vals = torch.randn(500, dtype=torch.float32)
    param = torch.cat([special_bits.view(torch.float32), random_vals])
    original = param.clone()

    # Also test a non-contiguous (transposed) tensor and multi-chunk processing.
    base = torch.randn(19, 23, dtype=torch.float32)
    non_contig = base.t()
    assert not non_contig.is_contiguous()
    non_contig_orig = non_contig.clone()

    rounder = StochasticWeightRounder([(param, 0xDEADBEEF), (non_contig, 0x12345678)], chunk_size=13)
    rounder.apply()

    # Every finite element in rounded storage is an exact BF16 value (low 16 bits zero).
    finite = torch.isfinite(param)
    assert ((param[finite].view(torch.int32) & 0xFFFF) == 0).all()
    assert ((non_contig.contiguous().view(torch.int32) & 0xFFFF) == 0).all()

    rounded_snapshot = param.clone()

    # masters() exposes exact FP32 masters inside, and deterministically restores the exact same rounded copy on exit.
    with rounder.masters():
        assert _bit_equal(param, original)
        assert _bit_equal(non_contig, non_contig_orig)

    assert _bit_equal(param, rounded_snapshot)

    rounder.restore()
    assert _bit_equal(param, original)
    assert _bit_equal(non_contig, non_contig_orig)


def test_setup_weight_rounder_filtering_and_export_parity():
    class TinyModel(PreTrainedModelPrimeRL):
        def __init__(self):
            nn.Module.__init__(self)
            self.proj = nn.Linear(16, 16, bias=False)
            self.norm = nn.LayerNorm(16)
            self.frozen = nn.Linear(16, 16, bias=False)
            self.frozen.weight.requires_grad_(False)

        def fp32_modules(self) -> list[nn.Module]:
            return [self.norm]

    torch.manual_seed(0)
    model = TinyModel()
    norm_orig = model.norm.weight.detach().clone()
    frozen_orig = model.frozen.weight.detach().clone()
    proj_orig = model.proj.weight.detach().clone()

    # Nearest, bfloat16, and full offload all return a no-op WeightRounder.
    assert type(setup_weight_rounder(model, TrainerModelConfig(weight_rounding="nearest"))) is WeightRounder
    assert (
        type(
            setup_weight_rounder(model, TrainerModelConfig(weight_rounding="stochastic", optimization_dtype="bfloat16"))
        )
        is WeightRounder
    )
    assert (
        type(setup_weight_rounder(model, TrainerModelConfig(weight_rounding="stochastic", offload="full")))
        is WeightRounder
    )

    rounder = setup_weight_rounder(model, TrainerModelConfig(weight_rounding="stochastic"))
    assert isinstance(rounder, StochasticWeightRounder)
    rounder.apply()

    # fp32_modules and frozen params are untouched.
    assert _bit_equal(model.norm.weight, norm_orig)
    assert _bit_equal(model.frozen.weight, frozen_orig)

    # Trainable BF16-served weight is now exact BF16, so trainer BF16 cast and export BF16 cast are bit-identical.
    exported_bf16 = model.proj.weight.detach().to(torch.bfloat16)
    assert _bit_equal(exported_bf16.float(), model.proj.weight)

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    trainer_out = torch.nn.functional.linear(x, model.proj.weight.to(torch.bfloat16))
    inference_out = torch.nn.functional.linear(x, exported_bf16)
    assert torch.equal(trainer_out, inference_out)

    rounder.restore()
    assert _bit_equal(model.proj.weight, proj_orig)


def test_sub_ulp_rl_updates_progress_with_stochastic_rounding():
    # Reproduces the core failure mode of arXiv:2610.41073 and arXiv:2612.18291:
    # weights start on the BF16 grid with magnitude ~1.0 (half-ULP = 1/256 ~= 3.9e-3) and receive
    # small RL-scale steps (lr = 1e-4, ~40x smaller than half-ULP).
    torch.manual_seed(0)
    d = 256
    init_w = torch.ones(d, d, dtype=torch.bfloat16).float()
    x = torch.randn(8, d, dtype=torch.bfloat16)
    target = torch.zeros(8, d, dtype=torch.bfloat16)

    def run(use_sr: bool) -> tuple[float, float, float]:
        layer = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            layer.weight.copy_(init_w)
        opt = torch.optim.AdamW(layer.parameters(), lr=1e-4, weight_decay=0.0)
        rounder = (
            StochasticWeightRounder([(layer.weight.data, parameter_rounding_seed("weight", layer.weight))])
            if use_sr
            else WeightRounder()
        )
        rounder.apply()

        def bf16_loss() -> float:
            with torch.no_grad():
                out = torch.nn.functional.linear(x, layer.weight.to(torch.bfloat16))
                return float(((out.float() - target.float()) ** 2).mean().item())

        loss0 = bf16_loss()
        for _ in range(15):
            # Straight-through forward on BF16 cast of current parameter storage.
            w_bf16 = layer.weight + (layer.weight.to(torch.bfloat16).float() - layer.weight).detach()
            out = torch.nn.functional.linear(x.float(), w_bf16)
            loss = ((out - target.float()) ** 2).mean()
            loss.backward()
            with rounder.masters():
                opt.step()
                opt.zero_grad()
        loss_end = bf16_loss()
        moved_frac = float((layer.weight.to(torch.bfloat16) != init_w.to(torch.bfloat16)).float().mean().item())
        return loss0, loss_end, moved_frac

    rn_loss0, rn_loss_end, rn_moved = run(use_sr=False)
    sr_loss0, sr_loss_end, sr_moved = run(use_sr=True)

    # Round-to-nearest silently discards 100% of sub-ULP updates; served weights never move.
    assert rn_moved == 0.0
    assert rn_loss_end == rn_loss0

    # Stochastic rounding moves a non-trivial fraction of weights and strictly reduces served BF16 loss.
    assert sr_moved > 0.05
    assert sr_loss_end < sr_loss0 * 0.99


def test_cpu_adam_kernels_stochastic_rounding_matches_python():
    torch.manual_seed(0)
    shapes = [(37,), (17, 29), (129, 65)]
    seeds = [101, 0xCAFEBABE, 0x80000001]

    # 1. adamw_step
    params = [torch.randn(s, dtype=torch.float32) for s in shapes]
    grads = [torch.randn(s, dtype=torch.bfloat16) for s in shapes]
    exp_avgs = [torch.zeros(s, dtype=torch.float32) for s in shapes]
    exp_avg_sqs = [torch.zeros(s, dtype=torch.float32) for s in shapes]
    steps = [torch.zeros((), dtype=torch.float32) for _ in shapes]
    compute_params = [torch.empty(s, dtype=torch.bfloat16) for s in shapes]

    adamw_step(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        steps,
        compute_params,
        lr=1e-5,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.0,
        eps=1e-8,
        gradient_scale=1.0,
        rounding_seeds=seeds,
    )
    for param, compute, seed in zip(params, compute_params, seeds):
        expected = torch.empty_like(compute)
        stochastic_round_bf16_into(expected, param, seed)
        assert torch.equal(compute.view(torch.uint16), expected.view(torch.uint16))

    # 2. sign_sgd_step
    params = [torch.randn(s, dtype=torch.float32) for s in shapes]
    compute_params = [torch.empty(s, dtype=torch.bfloat16) for s in shapes]
    sign_sgd_step(params, grads, compute_params, lr=1e-5, weight_decay=0.0, rounding_seeds=seeds)
    for param, compute, seed in zip(params, compute_params, seeds):
        expected = torch.empty_like(compute)
        stochastic_round_bf16_into(expected, param, seed)
        assert torch.equal(compute.view(torch.uint16), expected.view(torch.uint16))

    # 3. muon_apply_ (including compute aliasing delta)
    param = torch.randn(519, dtype=torch.float32)
    delta = torch.randn(519, dtype=torch.bfloat16)
    seed = 0x13579BDF
    muon_apply_(param, delta, decay=1.0, scale=-1e-5, compute=delta, rounding_seed=seed)
    expected = torch.empty_like(delta)
    stochastic_round_bf16_into(expected, param, seed)
    assert torch.equal(delta.view(torch.uint16), expected.view(torch.uint16))


def test_weight_rounding_config_defaults():
    rl_cfg = TrainerConfig()
    assert rl_cfg.model.weight_rounding == "stochastic"

    rl_nearest = TrainerConfig(model=TrainerModelConfig(weight_rounding="nearest"))
    assert rl_nearest.model.weight_rounding == "nearest"

    sft_cfg = SFTTrainerConfig(data=SFTDataConfig(fake=FakeDataConfig()))
    assert sft_cfg.model.weight_rounding == "nearest"

    sft_sr = SFTTrainerConfig(
        data=SFTDataConfig(fake=FakeDataConfig()),
        model=TrainerModelConfig(weight_rounding="stochastic"),
    )
    assert sft_sr.model.weight_rounding == "stochastic"

    pretrain_cfg = PretrainTrainerConfig(
        data=PretrainDataConfig(source=[TokenSourceConfig(name="dummy", path="dummy")])
    )
    assert pretrain_cfg.model.weight_rounding == "nearest"
