import copy
import math

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from pydantic import ValidationError
from torch import nn
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.model import LoRAConfig, TrainerModelConfig
from prime_rl.configs.components.trainer.optim import (
    DimuonConfig,
    MuonConfig,
    MuonHeadsConfig,
    NewtonSchulzConfig,
    SinkhornConfig,
)
from prime_rl.configs.components.trainer.pretrain import PretrainDimuonConfig
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.grouped_linear import GroupedLinear
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.trainer.optim import muon_matrix_partitions, muon_param_groups
from prime_rl.trainer.optim.muon import (
    Muon,
    _Matrix,
    _segments,
    _Sharding,
    build_newton_schulz,
    newton_schulz,
    orthogonalize,
    plan_buckets,
)
from prime_rl.trainer.optim.offload_muon import _lr_ratios

DEFAULT = build_newton_schulz()
RECIPES = {
    "default": build_newton_schulz("default", steps=5, refine_steps=0, dtype="bf16"),
    "deepseek_v41": build_newton_schulz("quintic", steps=8, refine_steps=2, dtype="bf16"),
    "polar_express": build_newton_schulz("polar_express", steps=5, refine_steps=0, dtype="bf16"),
    "step3p5": build_newton_schulz("polar_express", steps=6, refine_steps=0, dtype="fp16"),
    "dimuon": build_newton_schulz("polar_express", steps=5, refine_steps=0, dtype="fp16"),
}

# Polar Express (arXiv 2505.16932, Appendix A) before the 1.01 safety factor
REFERENCE_POLAR_EXPRESS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def newton_schulz_fp32(G: torch.Tensor, schedule=DEFAULT) -> torch.Tensor:
    X = G.mT if G.size(-2) > G.size(-1) else G
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * schedule.safety)
    for a, b, c in schedule.coefficients:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if G.size(-2) > G.size(-1) else X


def newton_schulz_plain(G: torch.Tensor, schedule=DEFAULT) -> torch.Tensor:
    """The plain Newton-Schulz (no fused GEMM epilogues): normalized in bf16, iterated in the schedule's dtype."""
    X = G.bfloat16()
    X = X.mT if G.size(-2) > G.size(-1) else X
    X = (X / (X.norm(dim=(-2, -1), keepdim=True) * schedule.safety + 1e-8)).to(schedule.dtype)
    for a, b, c in schedule.coefficients:
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if G.size(-2) > G.size(-1) else X


def test_build_newton_schulz_recipes_and_validation():
    assert len(RECIPES["default"].coefficients) == 5
    assert RECIPES["default"].safety == 1.0 and RECIPES["default"].dtype == torch.bfloat16
    assert len(RECIPES["deepseek_v41"].coefficients) == 10
    assert RECIPES["deepseek_v41"].coefficients[:8] == ((3.4445, -4.7750, 2.0315),) * 8
    assert RECIPES["deepseek_v41"].coefficients[8:] == ((2.0, -1.5, 0.5),) * 2
    assert len(RECIPES["step3p5"].coefficients) == 6 and RECIPES["step3p5"].dtype == torch.float16
    assert RECIPES["step3p5"].safety == 1.01
    # Polar Express repeats its last polynomial past 7 steps
    long_pe = build_newton_schulz("polar_express", steps=9)
    assert len(long_pe.coefficients) == 9
    assert long_pe.coefficients[7] == long_pe.coefficients[8] == (1.875, -1.25, 0.375)

    with pytest.raises(ValueError, match="default"):
        build_newton_schulz("default", steps=6)
    with pytest.raises(ValueError, match="Unknown Newton-Schulz method"):
        build_newton_schulz("bogus")
    with pytest.raises(ValueError, match="Unknown Newton-Schulz dtype"):
        build_newton_schulz("quintic", dtype="fp32")


@pytest.mark.parametrize(
    ("name", "tolerance"),
    [("default", 0.35), ("deepseek_v41", 0.05), ("polar_express", 0.2), ("step3p5", 0.08), ("dimuon", 0.2)],
)
def test_newton_schulz_singular_values(name, tolerance):
    torch.manual_seed(0)
    G = torch.randn(2, 32, 64)
    out = newton_schulz(G, RECIPES[name], 1e-8).float()
    singular_values = torch.linalg.svdvals(out)
    assert (singular_values - 1).abs().max() < tolerance


def test_config_validation():
    # NewtonSchulzConfig rejects non-5 steps with method="default"
    with pytest.raises(ValidationError):
        NewtonSchulzConfig(method="default", steps=6)
    # SinkhornConfig rejects even iters
    with pytest.raises(ValidationError):
        SinkhornConfig(iters=10)
    # DimuonConfig defaults match Tinker
    dimuon = DimuonConfig()
    assert dimuon.type == "dimuon"
    assert dimuon.mu == 0.9 and dimuon.nesterov is False
    assert dimuon.newton_schulz == NewtonSchulzConfig(method="polar_express", steps=5, dtype="fp16")
    assert dimuon.damping == 1e-4 and dimuon.bf16_momentum is False
    assert PretrainDimuonConfig().type == "dimuon"

    # LoRA + optim.heads rejected
    with pytest.raises(ValidationError, match="optim.heads"):
        TrainerConfig(
            model=TrainerModelConfig(lora=LoRAConfig()),
            optim=MuonConfig(heads=MuonHeadsConfig()),
        )
    # Full offload rejects Dimuon, Sinkhorn embeddings, and fp16 Newton-Schulz
    with pytest.raises(ValidationError, match="Dimuon"):
        TrainerConfig(model=TrainerModelConfig(offload="full"), optim=DimuonConfig())
    with pytest.raises(ValidationError, match="Sinkhorn"):
        TrainerConfig(model=TrainerModelConfig(offload="full"), optim=MuonConfig(embeddings=SinkhornConfig()))
    with pytest.raises(ValidationError, match="bf16"):
        TrainerConfig(
            model=TrainerModelConfig(offload="full"),
            optim=MuonConfig(newton_schulz=NewtonSchulzConfig(method="polar_express", steps=6, dtype="fp16")),
        )
    # Full offload accepts bf16 Muon with per-head partitions and DeepSeek-V4.1 quintic schedule
    valid = TrainerConfig(
        model=TrainerModelConfig(offload="full"),
        optim=MuonConfig(
            update_rms=0.18,
            decay_bias_and_scales=False,
            newton_schulz=NewtonSchulzConfig(method="quintic", steps=8, refine_steps=2, dtype="bf16"),
            heads=MuonHeadsConfig(per_block=1, split_values=False),
        ),
    )
    assert valid.optim.type == "muon"


def test_lr_ratios_scale_each_packed_matrix_of_a_row_shard():
    # Packed QKV of 256 + 128 + 128 rows and 64 columns, sharded 200/128/184 along its rows: rank 1 holds rows
    # 200-327, the last 56 rows of q and the first 72 of k
    partitions, columns = (256, 128, 128), 64
    shard = torch.empty(128, columns)
    sharding = _Sharding(dim=0, group=None, rank=1, sizes=(200, 128, 184))
    matrix = _Matrix(shard, partitions, sharding, lr_ratio=0.0)
    q, k = (0.2 * math.sqrt(max(rows, columns)) for rows in partitions[:2])
    assert _lr_ratios(matrix, update_rms=0.2) == [(0, 56 * columns, q), (56 * columns, 128 * columns, k)]
    # One matrix, or equal scales, take one range over the whole shard
    assert _lr_ratios(_Matrix(shard, (128,), None, lr_ratio=0.0), update_rms=0.2) == [
        (0, 128 * columns, 0.2 * math.sqrt(128))
    ]


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(RECIPES))
@pytest.mark.parametrize("shape", [(1, 1024, 3072), (1, 3072, 1024), (8, 768, 2048), (4, 100, 60)])
def test_newton_schulz_is_as_accurate_as_the_plain_iteration(shape, name):
    torch.manual_seed(0)
    schedule = RECIPES[name]
    G = torch.randn(shape, device="cuda")
    reference = newton_schulz_fp32(G, schedule)

    def error(X: torch.Tensor) -> float:
        return ((X.float() - reference).norm() / reference.norm()).item()

    plain = error(newton_schulz_plain(G, schedule))
    assert error(newton_schulz(G, schedule, 1e-8)) <= 1.25 * plain


def test_segments_and_orthogonalize_packed_matrices_each_on_their_own():
    assert _segments((8, 8, 8, 8, 16)) == ((0, (8,), 4), (32, (16,), 1))
    assert _segments((16, 8, 16, 8, 16, 8)) == ((0, (16, 8), 3),)

    torch.manual_seed(0)
    packed = torch.randn(3, 48 + 16 + 16, 32)
    equal = torch.randn(2, 4 * 8, 32)
    mla = torch.randn(2, 3 * (16 + 8), 32)
    qkv_whole_v = torch.randn(2, 4 * 8 + 16, 32)
    specs = [
        (packed, (48, 16, 16)),
        (equal, (8,) * 4),
        (mla, (16, 8) * 3),
        (qkv_whole_v, (8, 8, 8, 8, 16)),
    ]
    outs = orthogonalize([x for x, _ in specs], [p for _, p in specs], DEFAULT, [1e-8] * len(specs))
    for out, (x, parts) in zip(outs, specs):
        expected = torch.cat([newton_schulz(part, DEFAULT, 1e-8) for part in x.split(parts, dim=-2)], dim=-2)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=0)


def test_plan_buckets_keeps_order_and_balances_every_bucket():
    # Layers of a dense model: q, k, v, o, gate, up, down
    costs = [2.0, 0.1, 0.1, 2.0, 4.8, 4.8, 4.8] * 36
    nbytes = [32, 8, 8, 32, 96, 96, 96] * 36
    buckets = plan_buckets(costs, nbytes, world_size=8, bucket_bytes=100)
    assert [i for bucket in buckets for i, _ in bucket] == list(range(len(costs)))
    for bucket in buckets:
        assert sum(nbytes[i] for i, _ in bucket) <= 8 * 100
        loads = [sum(costs[i] for i, owner in bucket if owner == rank) for rank in range(8)]
        assert max(loads) - min(loads) <= max(costs[i] for i, _ in bucket)


def test_muon_param_groups_routing():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.ngram = NGramTable(num_rows=16, head_dim=8, max_ngram_size=3, num_heads=2)
            self.linear = nn.Linear(16, 16, bias=True)
            self.norm = RMSNorm(RMSNormConfig(hidden_size=16))
            self.ln = nn.LayerNorm(16)
            self.scale = nn.Parameter(torch.ones(16))
            self.lm_head = nn.Linear(16, 32, bias=True)

    model = TinyModel()
    named = list(model.named_parameters())

    # Default: all non-matrix params go to decayed AdamW
    default_groups = muon_param_groups(MuonConfig(), named, model)
    assert [(g["algorithm"], len(g["params"])) for g in default_groups] == [("muon", 1), ("adamw", 9)]

    # decay_bias_and_scales=False + Sinkhorn embeddings (DeepSeek-V4.1)
    dsv4 = MuonConfig(
        decay_bias_and_scales=False,
        embeddings=SinkhornConfig(iters=11, tau=1e-3, ngram_lr_scale=5.0),
    )
    groups = muon_param_groups(dsv4, named, model)
    by_tag = {(g["algorithm"], g.get("weight_decay", "default"), g.get("lr_scale")): set(g["params"]) for g in groups}
    assert by_tag[("muon", "default", None)] == {model.linear.weight}
    # Norms stay decayed; biases (linear.bias, ln.bias, lm_head.bias) and non-norm 1-D scale get no decay
    assert by_tag[("adamw", "default", None)] == {model.norm.weight, model.ln.weight}
    assert by_tag[("adamw", 0.0, None)] == {model.linear.bias, model.ln.bias, model.lm_head.bias, model.scale}
    # Embeddings & lm_head.weight go to Sinkhorn (lr_scale=1.0); ngram goes to Sinkhorn (lr_scale=5.0)
    assert by_tag[("sinkhorn", 0.0, 1.0)] == {model.embed_tokens.weight, model.lm_head.weight}
    assert by_tag[("sinkhorn", 0.0, 5.0)] == set(model.ngram.parameters())

    # Name-based matching also works with cloned CPU master tensors (different object identities than model params)
    masters = [(n, nn.Parameter(p.detach().clone())) for n, p in named]
    master_by_name = dict(masters)
    master_groups = muon_param_groups(dsv4, masters, model)
    master_by_tag = {
        (g["algorithm"], g.get("weight_decay", "default"), g.get("lr_scale")): set(g["params"]) for g in master_groups
    }
    assert master_by_tag[("adamw", "default", None)] == {master_by_name["norm.weight"], master_by_name["ln.weight"]}
    assert master_by_tag[("sinkhorn", 0.0, 5.0)] == {p for n, p in masters if n.startswith("ngram.")}

    # Dimuon uses algorithm="dimuon" for matrix groups
    dimuon_groups = muon_param_groups(DimuonConfig(), named, model)
    assert [g["algorithm"] for g in dimuon_groups] == ["dimuon", "adamw"]


def test_muon_matrix_and_head_partitions():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = FlashAttention(
                AttentionConfig(
                    hidden_size=16,
                    head_dim=8,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    is_causal=True,
                    attention_bias=False,
                    use_qk_norm=False,
                    rms_norm_eps=1e-6,
                )
            )
            self.grouped = GroupedLinear(in_features_per_group=8, out_features=24, n_groups=3)

    model = Block()
    params = set(model.parameters())

    # Without heads: only GroupedLinear is partitioned
    assert muon_matrix_partitions(model, params, heads=None) == {model.grouped.weight: (8, 8, 8)}

    # Per-head (split_values=True and split_values=False)
    split_all = muon_matrix_partitions(model, params, MuonHeadsConfig(per_block=1, split_values=True))
    assert split_all == {
        model.grouped.weight: (8, 8, 8),
        model.self_attn.q_proj.weight: (8, 8, 8, 8),
        model.self_attn.k_proj.weight: (8, 8),
        model.self_attn.v_proj.weight: (8, 8),
    }
    no_v = muon_matrix_partitions(model, params, MuonHeadsConfig(per_block=1, split_values=False))
    assert no_v == {
        model.grouped.weight: (8, 8, 8),
        model.self_attn.q_proj.weight: (8, 8, 8, 8),
        model.self_attn.k_proj.weight: (8, 8),
    }
    # per_block=2 groups 2 heads per block
    grouped_heads = muon_matrix_partitions(model, params, MuonHeadsConfig(per_block=2, split_values=True))
    assert grouped_heads[model.self_attn.q_proj.weight] == (16, 16)
    assert grouped_heads[model.self_attn.k_proj.weight] == (16,)

    # Packed qkv_proj refines the 3-way fusion partition into per-head partitions
    fused = copy.deepcopy(model)
    apply_model_fusions(fused, ["qkv"])
    fused_params = set(fused.parameters())
    assert muon_matrix_partitions(fused, fused_params, heads=None)[fused.self_attn.qkv_proj.weight] == (32, 16, 16)
    assert muon_matrix_partitions(fused, fused_params, MuonHeadsConfig(per_block=1, split_values=False))[
        fused.self_attn.qkv_proj.weight
    ] == (8, 8, 8, 8, 8, 8, 16)

    # Unsupported self_attn raises
    class BadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(8, 8, bias=False)

    bad = BadModel()
    with pytest.raises(NotImplementedError, match="optim.heads"):
        muon_matrix_partitions(bad, set(bad.parameters()), MuonHeadsConfig())

    # Qwen3.5 gated attention packs (query, gate) pairs per head in q_proj (and in fused qkv_proj)
    from prime_rl.trainer.models.qwen3_5.attention import Qwen3_5Attention
    from prime_rl.trainer.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    qwen_cfg = Qwen3_5TextConfig(
        hidden_size=16,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_output_gate=True,
        _attn_implementation="flash_attention_2",
    )
    qwen_attn = Qwen3_5Attention(qwen_cfg, "flash_attention_2")
    qwen_params = {p for p in qwen_attn.parameters() if p.ndim >= 2}
    qwen_parts = muon_matrix_partitions(qwen_attn, qwen_params, MuonHeadsConfig(per_block=1, split_values=False))
    assert qwen_parts[qwen_attn.q_proj.weight] == (8,) * 8
    assert qwen_parts[qwen_attn.k_proj.weight] == (8, 8)
    assert qwen_attn.v_proj.weight not in qwen_parts

    qwen_fused = copy.deepcopy(qwen_attn)
    apply_model_fusions(qwen_fused, ["qkv"])
    qwen_fused_params = {p for p in qwen_fused.parameters() if p.ndim >= 2}
    qwen_fused_parts = muon_matrix_partitions(
        qwen_fused, qwen_fused_params, MuonHeadsConfig(per_block=1, split_values=False)
    )
    assert qwen_fused_parts[qwen_fused.qkv_proj.weight] == (8,) * 8 + (8, 8) + (16,)

    # GlmMoeDsaAttention accounts for its sparse indexer parameters even when trainable
    from prime_rl.trainer.models.glm_moe_dsa.sparse_mla_attention import GlmMoeDsaAttention, SparseMlaAttentionArgs

    dsa = GlmMoeDsaAttention(
        SparseMlaAttentionArgs(
            hidden_size=16,
            num_attention_heads=4,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            qk_head_dim=12,
            v_head_dim=6,
            rms_norm_eps=1e-6,
            attention_bias=False,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=4,
            dsa_backend="triton",
        )
    )
    dsa_params = {p for p in dsa.parameters() if p.ndim >= 2}
    dsa_parts = muon_matrix_partitions(dsa, dsa_params, MuonHeadsConfig(per_block=1, split_values=True))
    assert dsa_parts[dsa.q_b_proj.weight] == (12,) * 4
    assert dsa_parts[dsa.kv_b_proj.weight] == (8, 6) * 4
    assert all(p not in dsa_parts for p in dsa.indexer.parameters())


def reference_muon_step(params, grads, states, partitions, lr=0.02, mu=0.95, weight_decay=0.1):
    """Muon with Nesterov momentum and an update RMS of 0.2, one matrix at a time."""
    for name, X in params.items():
        M = states[name]
        M.mul_(mu).add_(grads[name])
        U = (M * mu + grads[name]).bfloat16()
        parts = partitions.get(name, (X.size(-2),))
        updates = []
        for part in U.split(parts, dim=-2):
            O = newton_schulz(part.reshape(-1, *part.shape[-2:]), DEFAULT, 1e-8).reshape(part.shape)
            updates.append(O.float() * lr * 0.2 * math.sqrt(max(part.shape[-2:])))
        X.mul_(1 - lr * weight_decay).sub_(torch.cat(updates, dim=-2))


def reference_sinkhorn(W, grads, lr, momentum, update_rms, tau, epsilon, iters, lr_scale=1.0, nesterov=True):
    """DeepSeek-V4.1 Algorithm 1, written out on the whole matrix in float64."""
    M = torch.zeros_like(W)
    for G in grads:
        M = momentum * M + (1 - momentum) * G
        U = momentum * M + (1 - momentum) * G if nesterov else M
        rho = U.norm(dim=1)
        U = torch.where((rho <= tau * rho.mean()).unsqueeze(1), 0.0, U)
        for k in range(1, iters + 1):
            U = U / (U.norm(dim=1 if k % 2 else 0, keepdim=True) + epsilon)
        W = W - lr * lr_scale * update_rms * math.sqrt(W.shape[1]) * U
    return W


def reference_dimuon(W, grads, lr, beta, update_rms, damping=1e-4, weight_decay=0.0, nesterov=False):
    """Dimuon (github.com/anpaure/dimuon, dimuon.py) on one matrix in float64, with our update norm."""
    M = torch.zeros_like(W)

    def conditioner(energy):
        return (energy / energy.max() + damping) ** -0.25 if energy.max() > 0 else torch.ones_like(energy)

    for G in grads:
        L, C = conditioner(M.square().sum(1))[:, None], conditioner(M.square().sum(0))[None, :]
        M = beta * M + (1 - beta) * G
        U = beta * M + (1 - beta) * G if nesterov else M
        X = L * U * C
        transpose = X.shape[0] > X.shape[1]
        X = X.T if transpose else X
        X = X / (1.01 * X.norm())
        for a, b, c in REFERENCE_POLAR_EXPRESS:
            A = X @ X.T
            X = a / 1.01 * X + (b / 1.01**3 * A + c / 1.01**5 * A @ A) @ X
        D = L * (X.T if transpose else X) * C
        W = (1 - lr * weight_decay) * W - lr * update_rms * math.sqrt(W.numel()) * D / D.norm()
    return W


def test_muon_matches_reference():
    shapes = {"wide": (16, 48), "tall": (40, 24), "qkv": (48, 16), "experts": (3, 32, 16)}
    partitions = {"qkv": (32, 8, 8), "experts": (16, 16)}
    torch.manual_seed(0)
    params = {name: torch.nn.Parameter(torch.randn(shape)) for name, shape in shapes.items()}
    reference = {name: p.detach().clone() for name, p in params.items()}
    states = {name: torch.zeros(shape) for name, shape in shapes.items()}
    optimizer = Muon(
        [dict(params=list(params.values()), algorithm="muon")],
        lr=0.02,
        weight_decay=0.1,
        matrix_partitions={params[name]: parts for name, parts in partitions.items()},
    )
    for _ in range(3):
        grads = {name: torch.randn(shape) for name, shape in shapes.items()}
        for name, p in params.items():
            p.grad = grads[name]
        optimizer.step()
        reference_muon_step(reference, grads, states, partitions)
    for name, p in params.items():
        torch.testing.assert_close(p.detach(), reference[name], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nesterov", [True, False])
def test_sinkhorn_matches_reference(nesterov):
    torch.manual_seed(0)
    W, grads = torch.randn(64, 16), torch.randn(3, 64, 16)
    grads[0, 5] *= 1e-6  # a near-zero row is masked on step 0
    param = nn.Parameter(W.clone())
    optimizer = Muon(
        [dict(params=[param], algorithm="sinkhorn", weight_decay=0.0, lr_scale=2.5, tau=1e-3, iters=11)],
        lr=0.01,
        mu=0.9,
        nesterov=nesterov,
        epsilon=1e-8,
        update_rms=0.18,
    )
    for grad in grads:
        param.grad = grad.clone()
        optimizer.step()
    expected = reference_sinkhorn(
        W.double(), grads.double(), 0.01, 0.9, 0.18, 1e-3, 1e-8, 11, lr_scale=2.5, nesterov=nesterov
    )
    torch.testing.assert_close(param.detach(), expected.float(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("bf16_momentum", [False, True])
@pytest.mark.parametrize("nesterov", [False, True])
def test_dimuon_matches_reference(bf16_momentum, nesterov):
    torch.manual_seed(0)
    W = torch.randn(24, 16)
    grads = torch.randn(3, 24, 16)
    whole = nn.Parameter(W.clone())
    packed = nn.Parameter(W.clone())
    for param, parts in [(whole, None), (packed, {packed: (16, 8)})]:
        optimizer = Muon(
            [dict(params=[param], algorithm="dimuon")],
            lr=0.01,
            mu=0.9,
            nesterov=nesterov,
            weight_decay=0.05,
            epsilon=1e-8,
            update_rms=0.2,
            newton_schulz=RECIPES["dimuon"],
            damping=1e-4,
            bf16_momentum=bf16_momentum,
            matrix_partitions=parts,
        )
        for grad in grads:
            param.grad = grad.clone()
            optimizer.step()
        expected_dtype = torch.bfloat16 if bf16_momentum else torch.float32
        assert optimizer.state[param]["momentum"].dtype == expected_dtype

    for result, row_blocks in [(whole, [slice(None)]), (packed, [slice(0, 16), slice(16, 24)])]:
        for rows in row_blocks:
            expected = reference_dimuon(
                W[rows].double(),
                grads[:, rows].double(),
                0.01,
                0.9,
                0.2,
                damping=1e-4,
                weight_decay=0.05,
                nesterov=nesterov,
            )
            delta, expected_delta = result[rows].detach() - W[rows], expected.float() - W[rows]
            assert (delta - expected_delta).norm() < 0.03 * expected_delta.norm()


def test_dimuon_bf16_momentum_survives_load_state_dict():
    torch.manual_seed(0)
    param = nn.Parameter(torch.randn(16, 12))
    optimizer = Muon(
        [dict(params=[param], algorithm="dimuon")],
        lr=0.01,
        mu=0.9,
        nesterov=False,
        newton_schulz=RECIPES["dimuon"],
        bf16_momentum=True,
    )
    param.grad = torch.randn_like(param)
    optimizer.step()
    assert optimizer.state[param]["momentum"].dtype == torch.bfloat16

    # PyTorch's Optimizer.load_state_dict casts loaded state tensors to param.dtype (fp32);
    # the next step must restore bf16_momentum rather than silently upgrading momentum to fp32.
    saved = copy.deepcopy(optimizer.state_dict())
    resumed_param = nn.Parameter(param.detach().clone())
    resumed = Muon(
        [dict(params=[resumed_param], algorithm="dimuon")],
        lr=0.01,
        mu=0.9,
        nesterov=False,
        newton_schulz=RECIPES["dimuon"],
        bf16_momentum=True,
    )
    resumed.load_state_dict(saved)
    grad = torch.randn_like(param)
    param.grad, resumed_param.grad = grad.clone(), grad.clone()
    optimizer.step()
    resumed.step()
    assert resumed.state[resumed_param]["momentum"].dtype == torch.bfloat16
    assert torch.equal(param.detach(), resumed_param.detach())


@pytest.mark.parametrize("matrix_algorithm", ["muon", "dimuon"])
def test_subset_steps_match_the_full_step(matrix_algorithm):
    """An offloaded step updates one chunk of units at a time, after the trainer has moved on (zero_grad)."""

    def train(chunked: bool) -> list[torch.Tensor]:
        torch.manual_seed(0)
        params = [
            torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (40, 24), (3, 32, 16), (24,), (32, 16)]
        ]
        optimizer = Muon(
            [
                dict(params=params[:3], algorithm=matrix_algorithm),
                dict(params=params[3:4], algorithm="adamw"),
                dict(params=params[4:], algorithm="sinkhorn", weight_decay=0.0, lr_scale=1.0, tau=1e-3, iters=11),
            ],
            lr=0.02,
            newton_schulz=RECIPES["dimuon"] if matrix_algorithm == "dimuon" else DEFAULT,
            matrix_partitions={params[2]: (16, 16)},
            bucket_bytes=2048,
        )
        for step in range(3):
            for p in params:
                p.grad = torch.randn(p.shape)
            if chunked and step > 0:
                subset_step = optimizer.begin_subset_step()
                optimizer.zero_grad()
                for unit in reversed(subset_step.units):
                    subset_step.step_params(unit)
            else:
                optimizer.step()
        assert [group["step"] for group in optimizer.param_groups] == [3, 3, 3]
        return [p.detach() for p in params]

    for reference, chunked in zip(train(False), train(True)):
        assert torch.equal(reference, chunked)


def test_resume_from_state_dict_matches_continuous_training():
    """load_state_dict replaces the param group dicts: the optimizer must keep working on the new ones."""

    def make():
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (3, 32, 16), (24,), (32, 16)]]
        groups = [
            dict(params=params[:2], algorithm="muon"),
            dict(params=params[2:3], algorithm="adamw"),
            dict(params=params[3:], algorithm="sinkhorn", weight_decay=0.0, lr_scale=1.0, tau=1e-3, iters=11),
        ]
        return params, Muon(groups, lr=0.02, matrix_partitions={params[1]: (16, 16)})

    def train(params, optimizer, steps):
        for step in steps:
            torch.manual_seed(step)
            for p in params:
                p.grad = torch.randn(p.shape)
            optimizer.step()

    params, optimizer = make()
    train(params, optimizer, range(2))
    saved = ([p.detach().clone() for p in params], copy.deepcopy(optimizer.state_dict()))
    train(params, optimizer, range(2, 4))

    resumed_params, resumed = make()
    with torch.no_grad():
        for p, value in zip(resumed_params, saved[0]):
            p.copy_(value)
    resumed.load_state_dict(saved[1])
    train(resumed_params, resumed, range(2, 4))
    for p, q in zip(params, resumed_params):
        assert torch.equal(p, q)


@pytest.mark.parametrize("matrix_algorithm", ["muon", "dimuon"])
def test_steps_of_one_param_group_at_a_time_match_the_full_step(matrix_algorithm):
    """Optimizer offload steps one param group at a time, swapping ``param_groups`` for a one-group list."""

    def train(one_group_at_a_time: bool) -> list[torch.Tensor]:
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (3, 32, 16), (8, 16), (24,), (32, 16)]]
        groups = [
            dict(params=params[:1], algorithm=matrix_algorithm),
            dict(params=params[1:2], algorithm=matrix_algorithm),
            dict(params=params[2:3], algorithm=matrix_algorithm),
            dict(params=params[3:4], algorithm="adamw"),
            dict(params=params[4:], algorithm="sinkhorn", weight_decay=0.0, lr_scale=1.0, tau=1e-3, iters=11),
        ]
        optimizer = Muon(
            groups,
            lr=0.02,
            newton_schulz=RECIPES["dimuon"] if matrix_algorithm == "dimuon" else DEFAULT,
            matrix_partitions={params[1]: (16, 16)},
        )
        for _ in range(3):
            for p in params:
                p.grad = torch.randn(p.shape)
            if one_group_at_a_time:
                all_groups = optimizer.param_groups
                for group in all_groups:
                    optimizer.param_groups = [group]
                    optimizer.step()
                optimizer.param_groups = all_groups
            else:
                optimizer.step()
        return [p.detach() for p in params]

    for reference, grouped in zip(train(False), train(True)):
        torch.testing.assert_close(grouped, reference, atol=1e-6, rtol=0)


# On 4 ranks a dim of 5 shards as 2, 2, 1, 0: uneven, and empty on the last rank
SHARDED_PARAMS = {
    "rows": ((5, 8), Shard(0)),  # gathered onto an owner
    "cols": ((6, 5), Shard(1)),  # gathered onto an owner
    "qkv": ((8, 6), Shard(0)),  # packed (4, 2, 2), gathered
    "experts": ((3, 4, 6), Shard(0)),  # whole matrices on each rank (empty on rank 3): orthogonalized locally
    "bias": ((5,), Shard(0)),  # AdamW
    "embed_rows": ((5, 8), Shard(0)),  # Sinkhorn sharded along rows (empty on rank 3)
    "embed_cols": ((6, 5), Shard(1)),  # Sinkhorn sharded along cols (empty on rank 3)
}


class _Params(torch.nn.Module):
    def __init__(self, tensors: dict[str, torch.Tensor]):
        super().__init__()
        for name, tensor in tensors.items():
            self.register_parameter(name, torch.nn.Parameter(tensor))


def _sharded(full: dict[str, torch.Tensor], mesh) -> dict[str, torch.Tensor]:
    if mesh is None:
        return full
    return {name: distribute_tensor(t, mesh, [SHARDED_PARAMS[name][1]]) for name, t in full.items()}


def _make_sharded_optimizer(mesh, matrix_algorithm: str) -> tuple[_Params, Muon]:
    torch.manual_seed(0)
    model = _Params(_sharded({name: torch.randn(shape) for name, (shape, _) in SHARDED_PARAMS.items()}, mesh))
    params = dict(model.named_parameters())
    groups = [
        dict(params=[params[name] for name in ("rows", "cols", "qkv", "experts")], algorithm=matrix_algorithm),
        dict(params=[params["bias"]], algorithm="adamw"),
        dict(
            params=[params["embed_rows"], params["embed_cols"]],
            algorithm="sinkhorn",
            weight_decay=0.0,
            lr_scale=1.0,
            tau=1e-3,
            iters=11,
        ),
    ]
    # Tiny buckets: the gathered matrices move in several buckets
    optimizer = Muon(
        groups,
        lr=0.02,
        mu=0.9 if matrix_algorithm == "dimuon" else 0.95,
        nesterov=matrix_algorithm != "dimuon",
        weight_decay=0.1,
        newton_schulz=RECIPES["dimuon"] if matrix_algorithm == "dimuon" else DEFAULT,
        matrix_partitions={params["qkv"]: (4, 2, 2)},
        bucket_bytes=64,
    )
    return model, optimizer


def _sharded_step(model: _Params, optimizer: Muon, step: int, mesh) -> None:
    torch.manual_seed(100 + step)
    grads = _sharded({name: torch.randn(shape) for name, (shape, _) in SHARDED_PARAMS.items()}, mesh)
    for name, param in model.named_parameters():
        param.grad = grads[name]
    optimizer.step()


def _sharded_worker(rank: int, world_size: int, tmp_dir: str, matrix_algorithm: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/process_group", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        reference, reference_optimizer = _make_sharded_optimizer(None, matrix_algorithm)
        model, optimizer = _make_sharded_optimizer(mesh, matrix_algorithm)
        for step in range(3):
            _sharded_step(reference, reference_optimizer, step, None)
            _sharded_step(model, optimizer, step, mesh)
        for name, param in model.named_parameters():
            # Same arithmetic up to how Newton-Schulz batches the matrices; a misrouted shard is off by ~1e-2
            torch.testing.assert_close(
                param.full_tensor(), reference.get_parameter(name).detach(), atol=5e-4, rtol=0, msg=name
            )

        # The trainer's checkpoint without offload: DCP of the optimizer state dict, loaded into a template that
        # every rank (also one holding empty shards) must build with an entry for every parameter
        dcp.save(get_optimizer_state_dict(model, optimizer), checkpoint_id=f"{tmp_dir}/checkpoint")
        resumed, resumed_optimizer = _make_sharded_optimizer(mesh, matrix_algorithm)
        with torch.no_grad():
            for param, value in zip(resumed.parameters(), model.parameters()):
                param.copy_(value)
        state_dict = get_optimizer_state_dict(resumed, resumed_optimizer)
        dcp.load(state_dict, checkpoint_id=f"{tmp_dir}/checkpoint")
        set_optimizer_state_dict(resumed, resumed_optimizer, state_dict)
        _sharded_step(model, optimizer, 3, mesh)
        _sharded_step(resumed, resumed_optimizer, 3, mesh)
        for (name, param), resumed_param in zip(model.named_parameters(), resumed.parameters()):
            assert torch.equal(param.full_tensor(), resumed_param.full_tensor()), name
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("matrix_algorithm", ["muon", "dimuon"])
def test_sharded_muon_and_dimuon_with_uneven_and_empty_shards_matches_and_resumes(tmp_path, matrix_algorithm):
    """Uneven and empty Shard(0) / Shard(1) shards: matches unsharded Muon/Dimuon/Sinkhorn, and DCP resumes."""
    mp.spawn(_sharded_worker, args=(4, str(tmp_path), matrix_algorithm), nprocs=4, join=True)
