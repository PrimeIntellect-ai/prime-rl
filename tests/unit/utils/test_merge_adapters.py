"""Unit and numerical-invariant tests for tools/merge_adapters.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_TOOL_PATH = Path(__file__).resolve().parents[3] / "tools" / "merge_adapters.py"
_SPEC = importlib.util.spec_from_file_location("merge_adapters", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
merge_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["merge_adapters"] = merge_mod
_SPEC.loader.exec_module(merge_mod)


def _make_spd_blocks(n_blocks: int, k: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((n_blocks, k, k), generator=g, dtype=torch.float64)
    return scale * (a @ a.transpose(-1, -2) + 0.5 * torch.eye(k, dtype=torch.float64))


def _write_peft_dir(
    directory: Path,
    state_dict: dict[str, torch.Tensor],
    *,
    base_model: str = "Qwen/Qwen2.5-7B-Instruct",
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: list[str] | None = None,
    manifest: dict | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(directory / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": target_modules or ["q_proj"],
    }
    (directory / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    if manifest is not None:
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory


def test_block_spd_1000x_hessian_scale_hijack_invariance():
    torch.manual_seed(0)
    d1 = torch.randn(32, 64, dtype=torch.float64) * 0.1
    d2 = torch.randn(32, 64, dtype=torch.float64) * 0.1
    h1 = _make_spd_blocks(2, 32, seed=1, scale=1.0)
    h2 = _make_spd_blocks(2, 32, seed=2, scale=1.0)

    clean = merge_mod.merge_deltas_block_spd([d1, d2], block_hessians=[h1, h2], delta_norm_balance=False)
    hijacked = merge_mod.merge_deltas_block_spd([d1, d2], block_hessians=[1000.0 * h1, h2], delta_norm_balance=False)
    assert (clean - hijacked).abs().max().item() < 1e-12


def test_block_spd_beats_linear_on_disjoint_subspaces_with_bf16_hessians():
    torch.manual_seed(1)
    out_dim, k = 32, 32
    x1 = torch.cat([torch.randn(128, 32), 1e-2 * torch.randn(128, 32)], dim=1).double()
    x2 = torch.cat([1e-2 * torch.randn(128, 32), torch.randn(128, 32)], dim=1).double()
    d1 = torch.cat([torch.randn(out_dim, 32), torch.zeros(out_dim, 32)], dim=1).double() * 0.2
    d2 = torch.cat([torch.zeros(out_dim, 32), torch.randn(out_dim, 32)], dim=1).double() * 0.2

    h1 = merge_mod.compute_block_hessian(x1, block_size=k, dtype=torch.bfloat16)
    h2 = merge_mod.compute_block_hessian(x2, block_size=k, dtype=torch.bfloat16)

    merged_spd = merge_mod.merge_deltas_block_spd([d1, d2], block_hessians=[h1, h2], lam=1.0)
    merged_lin = 0.5 * (d1 + d2)

    err_spd = ((x1 @ (merged_spd - d1).T).pow(2).mean() + (x2 @ (merged_spd - d2).T).pow(2).mean()).item()
    err_lin = ((x1 @ (merged_lin - d1).T).pow(2).mean() + (x2 @ (merged_lin - d2).T).pow(2).mean()).item()
    assert err_spd < 0.05 * err_lin


def test_heterogeneous_10x_lr_delta_norm_balance():
    torch.manual_seed(2)
    d_small = torch.randn(32, 64, dtype=torch.float64) * 0.05
    d_large = torch.randn(32, 64, dtype=torch.float64) * 0.50
    h1 = _make_spd_blocks(2, 32, seed=10)
    h2 = _make_spd_blocks(2, 32, seed=20)

    unbal = merge_mod.merge_deltas_block_spd([d_small, d_large], block_hessians=[h1, h2], delta_norm_balance=False)
    bal = merge_mod.merge_deltas_block_spd([d_small, d_large], block_hessians=[h1, h2], delta_norm_balance=True)

    cos_small_unbal = torch.nn.functional.cosine_similarity(unbal.reshape(1, -1), d_small.reshape(1, -1)).item()
    cos_small_bal = torch.nn.functional.cosine_similarity(bal.reshape(1, -1), d_small.reshape(1, -1)).item()
    assert cos_small_bal > cos_small_unbal + 0.35


def test_vllm_3d_stacked_moe_experts_do_not_cross_mix(tmp_path: Path):
    """LoRAGptOssGroupedExperts packs B as (out, rank * num_experts) with experts fast-varying."""
    torch.manual_seed(3)
    num_experts, rank, in_dim, out_dim = 3, 4, 32, 16
    a1_3d = torch.randn(num_experts, rank, in_dim)
    b1_3d = torch.randn(num_experts, out_dim, rank)
    a2_3d = torch.randn(num_experts, rank, in_dim)
    b2_3d = torch.randn(num_experts, out_dim, rank)

    # Exact packing used by LoRAGptOssGroupedExperts.adapter_state_dict
    p_a1, p_b1 = merge_mod._pack_vllm_3d_moe(a1_3d, b1_3d)
    p_a2, p_b2 = merge_mod._pack_vllm_3d_moe(a2_3d, b2_3d)

    d1 = _write_peft_dir(
        tmp_path / "m1", {"experts.lora_A.weight": p_a1, "experts.lora_B.weight": p_b1}, rank=rank, alpha=rank
    )
    d2 = _write_peft_dir(
        tmp_path / "m2", {"experts.lora_A.weight": p_a2, "experts.lora_B.weight": p_b2}, rank=rank, alpha=rank
    )

    merged_sd, _ = merge_mod.merge_adapters(
        [merge_mod.load_adapter_dir(d1), merge_mod.load_adapter_dir(d2)],
        method="linear",
        rank=rank * 2,
        alpha=rank * 2,
    )
    out_a, out_b = merge_mod._unpack_vllm_3d_moe(
        merged_sd["experts.lora_A.weight"], merged_sd["experts.lora_B.weight"], rank * 2
    )
    for e in range(num_experts):
        expected = 0.5 * (b1_3d[e] @ a1_3d[e] + b2_3d[e] @ a2_3d[e])
        actual = out_b[e] @ out_a[e]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_heterogeneous_ranks_and_zero_adapter_safe(tmp_path: Path):
    torch.manual_seed(4)
    sd1 = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 32),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 4),
    }
    sd2 = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 32),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(16, 8),
    }
    d1 = _write_peft_dir(tmp_path / "r4", sd1, rank=4, alpha=8.0)
    d2 = _write_peft_dir(tmp_path / "r8_zero", sd2, rank=8, alpha=16.0)

    merged_sd, cfg = merge_mod.merge_adapters(
        [merge_mod.load_adapter_dir(d1), merge_mod.load_adapter_dir(d2)],
        method="block_spd",
        rank=8,
        alpha=16.0,
    )
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 16.0
    for tensor in merged_sd.values():
        assert torch.isfinite(tensor).all()


def test_nonfinite_hessian_rejected():
    d = torch.randn(8, 16, dtype=torch.float64)
    bad_h = torch.eye(16, dtype=torch.float64).unsqueeze(0)
    bad_h[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        merge_mod.merge_deltas_block_spd([d, d], block_hessians=[bad_h, bad_h])


def test_manifest_and_key_mismatch_rejected(tmp_path: Path):
    sd_a = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 32),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(32, 4),
    }
    sd_b = {
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(4, 32),
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(32, 4),
    }
    a = _write_peft_dir(
        tmp_path / "a",
        sd_a,
        rank=4,
        alpha=8.0,
        manifest={"base_model": {"name": "m1", "revision": "aaa", "files": None}, "layout": "peft"},
    )
    b = _write_peft_dir(
        tmp_path / "b",
        sd_a,
        rank=4,
        alpha=8.0,
        manifest={"base_model": {"name": "m1", "revision": "bbb", "files": None}, "layout": "peft"},
    )
    with pytest.raises(ValueError, match="Manifest base_model identity mismatch"):
        merge_mod.merge_adapters([merge_mod.load_adapter_dir(a), merge_mod.load_adapter_dir(b)])

    c = _write_peft_dir(tmp_path / "c", sd_b, rank=4, alpha=8.0)
    with pytest.raises(ValueError, match="Adapter key mismatch"):
        merge_mod.merge_adapters([merge_mod.load_adapter_dir(a), merge_mod.load_adapter_dir(c)])


def test_cli_end_to_end_writes_pt_safetensors_metadata(tmp_path: Path):
    torch.manual_seed(7)
    sd = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(32, 4, dtype=torch.bfloat16),
    }
    d1 = _write_peft_dir(tmp_path / "p1", sd, rank=4, alpha=8.0)
    d2 = _write_peft_dir(tmp_path / "p2", {k: v * 0.5 + 0.01 for k, v in sd.items()}, rank=4, alpha=8.0)
    out = tmp_path / "merged"
    merge_mod.main([str(d1), str(d2), "-o", str(out), "--method", "block_spd", "--rank", "4"])

    with safe_open(str(out / "adapter_model.safetensors"), framework="pt") as f:
        assert f.metadata() == {"format": "pt"}
    merged = load_file(str(out / "adapter_model.safetensors"))
    assert set(merged.keys()) == set(sd.keys())
    for k, v in sd.items():
        assert merged[k].shape == v.shape and merged[k].dtype == v.dtype


def test_delta_norm_balance_opt_in_and_m2_geometric_mean():
    torch.manual_seed(5)
    u = torch.randn(16, 32, dtype=torch.float64)
    u = u / torch.linalg.norm(u)
    d_small = 0.05 * u
    d_large = 0.50 * u  # 10x larger, same direction

    # Default (delta_norm_balance=False) preserves true arithmetic mean without amplifying small layers
    default_out = merge_mod.merge_deltas_block_spd([d_small, d_large])
    assert abs(float(torch.linalg.norm(default_out)) - 0.275) < 1e-12

    # Opt-in (delta_norm_balance=True) meets at geometric mean sqrt(0.05 * 0.50), not lower median 0.05
    bal_out = merge_mod.merge_deltas_block_spd([d_small, d_large], delta_norm_balance=True)
    expected_geom = (0.05 * 0.50) ** 0.5
    assert abs(float(torch.linalg.norm(bal_out)) - expected_geom) < 1e-12
