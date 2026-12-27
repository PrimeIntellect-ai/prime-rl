"""CPU distributed unit tests for Inkling 2 Context Parallelism (CP > 1).

Exercises standard non-looped, looped (with R3 router replay), and MVCC KV-mutation
forward + backward passes across multi-rank Gloo process groups, verifying exact
logit and parameter-gradient parity against single-rank (CP=1) execution — including:
  - Left-halo exchange (`cp_prepend_left_halo`) across normal and `S_local < halo` shards
  - Packed multi-document boundaries crossing CP shards
  - Ulysses attention with both standard head sharding (`H_kv >= cp`) and GQA KV-head
    replication (`H_kv < cp`)
  - MVCC cross-shard eviction (`sconv_src_idx`), compacted `position_ids` sharding,
    head-scoped `scale_kv`, and `copy_span_kv` shadow columns
  - Real `flex_attention` / `mvcc_flex_attention` forward parity on CPU (`no_grad`)
    AND full differentiable forward + backward parameter-gradient parity on CPU
"""

from __future__ import annotations

import os
import socket
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.attention.flex_attention import flex_attention as _eager_flex_attention

from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp, MutationProgram, TurnSegment
from prime_rl.trainer.distributed.collectives import cp_prepend_left_halo
from prime_rl.trainer.models.inkling2 import modeling_inkling2
from prime_rl.trainer.models.inkling2 import mvcc as mvcc_mod
from prime_rl.trainer.models.inkling2.configuration_inkling2 import (
    Inkling2Config,
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
)
from prime_rl.trainer.models.inkling2.modeling_inkling2 import (
    Inkling2ForCausalLM,
    Inkling2LoopForCausalLM,
)
from prime_rl.trainer.models.inkling2.mvcc import compile_inkling2_mvcc_plan
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.utils.cp import CPContext, gather_for_cp, shard_for_cp


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _cpu_differentiable_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_mod=None,
    block_mask=None,
    scale: float | None = None,
    enable_gqa: bool = False,
    return_aux=None,
):
    """Exact differentiable CPU reference for `flex_attention` (PyTorch flex_attention has no CPU backward)."""
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    if enable_gqa and H_q != H_kv:
        k_exp = k.repeat_interleave(H_q // H_kv, dim=1)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=1)
    else:
        k_exp, v_exp = k, v
    sc = (D**-0.5) if scale is None else scale
    scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * sc
    b_idx = torch.arange(B, device=q.device)[:, None, None, None]
    h_idx = torch.arange(H_q, device=q.device)[None, :, None, None]
    q_idx = torch.arange(S_q, device=q.device)[None, None, :, None]
    kv_idx = torch.arange(S_kv, device=q.device)[None, None, None, :]
    if score_mod is not None:
        scores = score_mod(scores, b_idx, h_idx, q_idx, kv_idx)
    if block_mask is not None:
        keep = block_mask.mask_mod(b_idx, h_idx, q_idx, kv_idx)
        scores = scores.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_exp.float()).to(q.dtype)
    return out, SimpleNamespace(lse=lse)


def _inject_cp_context(model: nn.Module, cp_group: dist.ProcessGroup, cp_rank: int, cp_size: int) -> None:
    """Mirror `setup_context_parallel`'s CPContext injection without needing a DeviceMesh."""
    cp_ctx = CPContext(cp_group=cp_group, cp_rank=cp_rank, cp_world_size=cp_size)
    for module in model.modules():
        if hasattr(module, "cp_context"):
            assert isinstance(module.cp_context, CPContext)
            module.cp_context = cp_ctx


class _ExactExpertCompute:
    """Per-expert matmuls in the parameter dtype (avoids bf16 rounding in `_grouped_mm` for exact parity tests)."""

    token_group_alignment = 8

    def validate(self, experts) -> None:
        pass

    def __call__(self, experts, x: torch.Tensor, num_tokens_per_expert: torch.Tensor) -> torch.Tensor:
        outputs, start = [], 0
        for expert, count in enumerate(num_tokens_per_expert.tolist()):
            rows = x[start : start + count]
            hidden = experts.activation.apply(rows @ experts.gate_proj[expert].T, rows @ experts.up_proj[expert].T)
            outputs.append(hidden @ experts.down_proj[expert].T)
            start += count
        outputs.append(x.new_zeros(x.shape[0] - start, experts.down_proj.shape[1]))
        return torch.cat(outputs)


def _small_text_config(*, looped: bool = False) -> Inkling2TextConfig | Inkling2LoopTextConfig:
    common = dict(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6 if looped else 4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=6,
        sconv_kernel_size=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        local_layer_ids=[0, 2, 4] if looped else [0, 2],
        final_logit_softcapping=30.0,
        log_scaling_n_floor=4.0,
        log_scaling_alpha=0.1,
        dtype="float32",
    )
    if looped:
        return Inkling2LoopTextConfig(
            **common,
            loop_config={"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8},
        )
    return Inkling2TextConfig(**common)


def _randomize_zero_inits(model: nn.Module, seed: int = 1234) -> None:
    """Populate zero-initialized residual/loop/sconv weights so every path contributes gradients."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, param in model.named_parameters():
            if param.abs().max() == 0:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.1)


def _build_model(looped: bool) -> Inkling2ForCausalLM | Inkling2LoopForCausalLM:
    torch.manual_seed(42)
    cfg = _small_text_config(looped=looped)
    model = Inkling2LoopForCausalLM(cfg) if looped else Inkling2ForCausalLM(cfg)
    inject_prime_lm_head(model)
    model.to(torch.float32)
    _randomize_zero_inits(model, seed=1234)
    for layer in model.model.layers:
        layer.mlp.experts.set_compute(_ExactExpertCompute())
    return model


def _build_mvcc_programs(input_ids: torch.Tensor, seq_lens: list[int]) -> list[MutationProgram]:
    """Build packed multi-turn MutationPrograms that exercise eviction, head-scoped scale, and copy across CP shards."""
    toks = input_ids[0].tolist()
    assert sum(seq_lens) == len(toks)
    assert len(seq_lens) == 2

    # Doc 0 (len 10): 2 turns with eviction + head-scoped scale_kv + copy_span_kv crossing CP shards
    d0 = toks[: seq_lens[0]]
    prog0 = MutationProgram(
        rollout_id="doc0",
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=d0[:5],
                generated_token_ids=[],
                rollout_logprobs=[],
                edits_after_turn=[
                    MutationOp(op="evict_and_compact_tokens", positions=[1, 3], scope="all"),
                    MutationOp(
                        op="scale_kv",
                        positions=[0, 1],
                        k_scale=0.6,
                        v_scale=1.3,
                        heads=[1],
                        scope="all",
                    ),
                    MutationOp(
                        op="copy_span_kv",
                        src_positions=[0],
                        positions=[2],
                        alpha=0.5,
                        heads=[0],
                        scope="full_attn",
                    ),
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=d0[5:],
                generated_token_ids=[],
                rollout_logprobs=[],
                edits_after_turn=[],
            ),
        ],
    )

    # Doc 1 (len 6): 2 turns with eviction crossing shard boundary
    d1 = toks[seq_lens[0] :]
    prog1 = MutationProgram(
        rollout_id="doc1",
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=d1[:3],
                generated_token_ids=[],
                rollout_logprobs=[],
                edits_after_turn=[
                    MutationOp(op="evict_and_compact_tokens", positions=[0], scope="all"),
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=d1[3:],
                generated_token_ids=[],
                rollout_logprobs=[],
                edits_after_turn=[],
            ),
        ],
    )
    return [prog0, prog1]


def _halo_worker(rank: int, world_size: int, port: int, seq_len_local: int, halo_size: int, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cp_group = dist.group.WORLD
        bsz, channels = 2, 5
        s_global = world_size * seq_len_local
        gen = torch.Generator().manual_seed(77)
        x_full = torch.randn(bsz, s_global, channels, generator=gen, dtype=torch.float64)
        w_full = torch.randn(bsz, world_size, halo_size + seq_len_local, channels, generator=gen, dtype=torch.float64)

        x_local = x_full[:, rank * seq_len_local : (rank + 1) * seq_len_local, :].clone().requires_grad_(True)
        ext = cp_prepend_left_halo(x_local, halo_size, cp_group, rank, world_size)
        # Exercise the model's real fast path too. A halo wider than a
        # local CP shard must span multiple ranks without wrapping rows.
        ctx = CPContext(cp_group=cp_group, cp_rank=rank, cp_world_size=world_size)
        before = modeling_inkling2._tokens_before(x_local, halo_size, ctx)
        positions = torch.arange(seq_len_local) + rank * seq_len_local
        for lag in range(halo_size + 1):
            tap = modeling_inkling2._shifted_within_documents(x_local, before, lag, positions)
            expected = ext[:, halo_size - lag : halo_size - lag + seq_len_local]
            torch.testing.assert_close(tap, expected, atol=0.0, rtol=0.0)
        loss = (ext * w_full[:, rank]).sum()
        loss.backward()

        ext_list = [torch.empty_like(ext) for _ in range(world_size)]
        grad_list = [torch.empty_like(x_local.grad) for _ in range(world_size)]
        dist.all_gather(ext_list, ext.detach(), group=cp_group)
        dist.all_gather(grad_list, x_local.grad.detach(), group=cp_group)

        if rank == 0:
            torch.save(
                {
                    "x_full": x_full,
                    "w_full": w_full,
                    "ext_per_rank": torch.stack(ext_list, dim=1),
                    "grad_full": torch.cat(grad_list, dim=1),
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


def _model_cp_worker(
    rank: int,
    world_size: int,
    port: int,
    looped: bool,
    use_mvcc: bool,
    use_r3: bool,
    run_backward: bool,
    seq_lens: list[int],
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    orig_flex = modeling_inkling2.flex_attention
    orig_mvcc_flex = mvcc_mod.mvcc_flex_attention
    if run_backward:
        modeling_inkling2.flex_attention = _cpu_differentiable_flex_attention
        mvcc_mod.mvcc_flex_attention = _cpu_differentiable_flex_attention
    else:
        # PyTorch's Inductor x86 CPU template does not support `OUTPUT_LOGSUMEXP=True`,
        # so exercise PyTorch's official eager `flex_attention` implementation on CPU.
        modeling_inkling2.flex_attention = _eager_flex_attention
        mvcc_mod.mvcc_flex_attention = _eager_flex_attention
    try:
        cp_group = dist.group.WORLD
        model = _build_model(looped=looped)
        _inject_cp_context(model, cp_group, rank, world_size)

        s_global = sum(seq_lens)
        gen = torch.Generator().manual_seed(99)
        input_ids_full = torch.randint(0, model.config.vocab_size, (1, s_global), generator=gen)
        pos_chunks = [torch.arange(sl, dtype=torch.long) for sl in seq_lens]
        position_ids_full = torch.cat(pos_chunks, dim=0).unsqueeze(0)
        seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
        loss_weights_full = torch.randn(1, s_global, model.config.vocab_size, generator=gen, dtype=torch.float32)

        routed_experts_full = None
        if use_r3:
            routed_experts_full = torch.randint(
                0,
                model.config.n_routed_experts,
                (1, s_global, model.config.num_layer_visits, model.config.num_experts_per_tok),
                generator=gen,
                dtype=torch.int32,
            )

        mvcc_plan = None
        if use_mvcc:
            programs = _build_mvcc_programs(input_ids_full, seq_lens)
            mvcc_plan = compile_inkling2_mvcc_plan(
                programs, seq_lens, model.config, unit_block_size=4, device="cpu", cp_rank=rank, cp_size=world_size
            )

        input_ids_local = shard_for_cp(input_ids_full, cp_rank=rank, cp_world_size=world_size)
        position_ids_local = shard_for_cp(position_ids_full, cp_rank=rank, cp_world_size=world_size)
        routed_experts_local = (
            shard_for_cp(routed_experts_full, cp_rank=rank, cp_world_size=world_size)
            if routed_experts_full is not None
            else None
        )

        ctx = torch.enable_grad() if run_backward else torch.no_grad()
        with ctx:
            out = model(
                input_ids=input_ids_local,
                position_ids=position_ids_local,
                seq_lens=seq_lens_t,
                seq_lens_are_pre_shard=True,
                routed_experts=routed_experts_local,
                mvcc_plan=mvcc_plan,
            )
            logits_local = out["logits"]
            logits_full = gather_for_cp(logits_local, cp_group)

            grads: dict[str, torch.Tensor] = {}
            if run_backward:
                loss_weights_local = shard_for_cp(loss_weights_full, cp_rank=rank, cp_world_size=world_size)
                local_loss = (logits_local * loss_weights_local).sum()
                local_loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        g = param.grad.detach().clone()
                        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=cp_group)
                        grads[name] = g

        if rank == 0:
            torch.save({"logits": logits_full.detach(), "grads": grads}, out_path)
    finally:
        modeling_inkling2.flex_attention = orig_flex
        mvcc_mod.mvcc_flex_attention = orig_mvcc_flex
        dist.destroy_process_group()


def _run_cp1_reference(
    *,
    looped: bool,
    use_mvcc: bool,
    use_r3: bool,
    run_backward: bool,
    seq_lens: list[int],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    orig_flex = modeling_inkling2.flex_attention
    orig_mvcc_flex = mvcc_mod.mvcc_flex_attention
    if run_backward:
        modeling_inkling2.flex_attention = _cpu_differentiable_flex_attention
        mvcc_mod.mvcc_flex_attention = _cpu_differentiable_flex_attention
    else:
        # PyTorch's Inductor x86 CPU template does not support `OUTPUT_LOGSUMEXP=True`,
        # so exercise PyTorch's official eager `flex_attention` implementation on CPU.
        modeling_inkling2.flex_attention = _eager_flex_attention
        mvcc_mod.mvcc_flex_attention = _eager_flex_attention
    try:
        model = _build_model(looped=looped)
        s_global = sum(seq_lens)
        gen = torch.Generator().manual_seed(99)
        input_ids_full = torch.randint(0, model.config.vocab_size, (1, s_global), generator=gen)
        pos_chunks = [torch.arange(sl, dtype=torch.long) for sl in seq_lens]
        position_ids_full = torch.cat(pos_chunks, dim=0).unsqueeze(0)
        seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
        loss_weights_full = torch.randn(1, s_global, model.config.vocab_size, generator=gen, dtype=torch.float32)

        routed_experts_full = None
        if use_r3:
            routed_experts_full = torch.randint(
                0,
                model.config.n_routed_experts,
                (1, s_global, model.config.num_layer_visits, model.config.num_experts_per_tok),
                generator=gen,
                dtype=torch.int32,
            )

        mvcc_plan = None
        if use_mvcc:
            programs = _build_mvcc_programs(input_ids_full, seq_lens)
            mvcc_plan = compile_inkling2_mvcc_plan(programs, seq_lens, model.config, unit_block_size=4, device="cpu")

        ctx = torch.enable_grad() if run_backward else torch.no_grad()
        with ctx:
            out = model(
                input_ids=input_ids_full,
                position_ids=position_ids_full,
                seq_lens=seq_lens_t,
                seq_lens_are_pre_shard=False,
                routed_experts=routed_experts_full,
                mvcc_plan=mvcc_plan,
            )
            logits = out["logits"]
            grads: dict[str, torch.Tensor] = {}
            if run_backward:
                (logits * loss_weights_full).sum().backward()
                grads = {
                    name: param.grad.detach().clone()
                    for name, param in model.named_parameters()
                    if param.grad is not None
                }
        return logits.detach(), grads
    finally:
        modeling_inkling2.flex_attention = orig_flex
        mvcc_mod.mvcc_flex_attention = orig_mvcc_flex


def test_inkling2_cp_blocker() -> None:
    mini_cfg = Inkling2LoopConfig(
        text_config=Inkling2LoopTextConfig(
            num_attention_heads=24,
            num_key_value_heads=8,
            swa_num_attention_heads=24,
            swa_num_key_value_heads=8,
        )
    )
    for cp in (1, 2, 4, 8, 24):
        assert Inkling2LoopForCausalLM.cp_blocker(mini_cfg, cp) is None
    for cp in (-1, 0, 3, 5, 6, 12, 16):
        assert Inkling2LoopForCausalLM.cp_blocker(mini_cfg, cp) is not None

    small_cfg = Inkling2Config(
        text_config=Inkling2TextConfig(
            num_attention_heads=48,
            num_key_value_heads=8,
            swa_num_attention_heads=48,
            swa_num_key_value_heads=8,
        )
    )
    for cp in (1, 2, 4, 8, 16, 24, 48):
        assert Inkling2ForCausalLM.cp_blocker(small_cfg, cp) is None
    for cp in (3, 5, 6, 12, 32):
        assert Inkling2ForCausalLM.cp_blocker(small_cfg, cp) is not None

    asym_cfg = Inkling2TextConfig(
        num_attention_heads=8,
        num_key_value_heads=4,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
    )
    assert Inkling2ForCausalLM.cp_blocker(asym_cfg, 2) is None
    assert Inkling2ForCausalLM.cp_blocker(asym_cfg, 4) is None
    assert "sliding-window" in (Inkling2ForCausalLM.cp_blocker(asym_cfg, 8) or "")


@pytest.mark.parametrize(
    ("cp_size", "seq_len_local", "halo_size"),
    [
        (2, 5, 3),  # standard S_local >= halo
        (4, 2, 3),  # S_local < halo (halo spans 2 preceding ranks)
        (4, 1, 3),  # S_local = 1 (halo spans 3 preceding ranks)
    ],
)
def test_cp_prepend_left_halo_forward_and_backward(cp_size: int, seq_len_local: int, halo_size: int) -> None:
    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        mp.start_processes(
            _halo_worker,
            args=(cp_size, port, seq_len_local, halo_size, tmp.name),
            nprocs=cp_size,
            join=True,
            start_method="spawn",
        )
        res = torch.load(tmp.name, weights_only=True)

    x_ref = res["x_full"].clone().requires_grad_(True)
    w_full = res["w_full"]
    padded = torch.nn.functional.pad(x_ref, (0, 0, halo_size, 0))
    ref_ext_list = []
    for r in range(cp_size):
        start = r * seq_len_local
        ref_ext_list.append(padded[:, start : start + halo_size + seq_len_local, :])
    ref_ext = torch.stack(ref_ext_list, dim=1)
    torch.testing.assert_close(res["ext_per_rank"], ref_ext, atol=0.0, rtol=0.0)

    (ref_ext * w_full).sum().backward()
    torch.testing.assert_close(res["grad_full"], x_ref.grad, atol=1e-12, rtol=1e-12)


def _assert_grads_match(grads_cp: dict[str, torch.Tensor], grads_ref: dict[str, torch.Tensor]) -> None:
    assert set(grads_cp.keys()) == set(grads_ref.keys())
    for name, ref_g in grads_ref.items():
        torch.testing.assert_close(
            grads_cp[name], ref_g, atol=1e-4, rtol=1e-4, msg=f"Gradient mismatch on {name}"
        )


@pytest.mark.parametrize("cp_size", [2, 4])
def test_inkling2_non_loop_cp_exact_parity(cp_size: int) -> None:
    """CP=2 (H_kv >= cp) and CP=4 (H_kv < cp KV-head replication) forward + backward vs CP=1."""
    seq_lens = [5, 7, 4]
    logits_ref, grads_ref = _run_cp1_reference(
        looped=False, use_mvcc=False, use_r3=False, run_backward=True, seq_lens=seq_lens
    )

    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        mp.start_processes(
            _model_cp_worker,
            args=(cp_size, port, False, False, False, True, seq_lens, tmp.name),
            nprocs=cp_size,
            join=True,
            start_method="spawn",
        )
        res = torch.load(tmp.name, weights_only=True)

    torch.testing.assert_close(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
    _assert_grads_match(res["grads"], grads_ref)


@pytest.mark.parametrize("cp_size", [2, 4])
def test_inkling2_loop_cp_exact_parity_with_r3(cp_size: int) -> None:
    """Looped Inkling-2 (3 passes, 10 visits) + R3 router replay forward + backward under CP=2 and CP=4."""
    seq_lens = [6, 10]
    logits_ref, grads_ref = _run_cp1_reference(
        looped=True, use_mvcc=False, use_r3=True, run_backward=True, seq_lens=seq_lens
    )

    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        mp.start_processes(
            _model_cp_worker,
            args=(cp_size, port, True, False, True, True, seq_lens, tmp.name),
            nprocs=cp_size,
            join=True,
            start_method="spawn",
        )
        res = torch.load(tmp.name, weights_only=True)

    torch.testing.assert_close(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
    _assert_grads_match(res["grads"], grads_ref)


@pytest.mark.parametrize("cp_size", [2, 4])
def test_inkling2_mvcc_cp_exact_parity(cp_size: int) -> None:
    """Looped Inkling-2 + MVCC (eviction + head-scoped scale_kv + copy_span_kv) + R3 forward + backward under CP=2 & CP=4."""
    seq_lens = [10, 6]
    logits_ref, grads_ref = _run_cp1_reference(
        looped=True, use_mvcc=True, use_r3=True, run_backward=True, seq_lens=seq_lens
    )

    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        mp.start_processes(
            _model_cp_worker,
            args=(cp_size, port, True, True, True, True, seq_lens, tmp.name),
            nprocs=cp_size,
            join=True,
            start_method="spawn",
        )
        res = torch.load(tmp.name, weights_only=True)

    torch.testing.assert_close(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
    _assert_grads_match(res["grads"], grads_ref)


@pytest.mark.parametrize("use_mvcc", [False, True])
def test_inkling2_real_flex_attention_cp_forward_parity(use_mvcc: bool) -> None:
    """Verify real compiled `flex_attention` / `mvcc_flex_attention` forward under CP=2 matches CP=1."""
    seq_lens = [10, 6]
    logits_ref, _ = _run_cp1_reference(
        looped=True, use_mvcc=use_mvcc, use_r3=True, run_backward=False, seq_lens=seq_lens
    )

    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        mp.start_processes(
            _model_cp_worker,
            args=(2, port, True, use_mvcc, True, False, seq_lens, tmp.name),
            nprocs=2,
            join=True,
            start_method="spawn",
        )
        res = torch.load(tmp.name, weights_only=True)

    torch.testing.assert_close(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("tokens", [1, 2, 3])
def test_short_sequences_keep_convolution_shape_and_do_not_wrap(tokens):
    x = torch.arange(1, tokens + 1, dtype=torch.float32).view(1, tokens, 1).requires_grad_()
    before = modeling_inkling2._tokens_before(x, 3, CPContext())
    taps = [modeling_inkling2._shifted_within_documents(x, before, lag, torch.arange(tokens)) for lag in range(4)]
    padded = torch.nn.functional.pad(x, (0, 0, 3, 0))
    for lag, tap in enumerate(taps):
        torch.testing.assert_close(tap, padded[:, 3 - lag : 3 - lag + tokens])
    sum(taps).sum().backward()
    assert x.grad.flatten().tolist() == list(range(tokens, 0, -1))


def _compare_sparse_sconv(rank: int, size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=size)
    try:
        cp = CPContext(dist.group.WORLD, rank, size)
        cfg = Inkling2TextConfig(num_hidden_layers=1, local_layer_ids=[], num_key_value_heads=2)
        n = 256
        gen = torch.Generator().manual_seed(831 + rank)
        x = torch.randn(1, n // size, 16, generator=gen)
        weights = torch.randn(4, *x.shape, generator=gen)
        for edits in [
            [MutationOp("evict_and_compact_tokens", scope="all", positions=[125, 127])],
            [MutationOp("import_span_kv", scope="all", src_positions=[126, 125, 126], append=True)],
            [
                MutationOp("scale_kv", scope="sconv", positions=[121, 126], heads=[1], k_scale=1.71),
                MutationOp("copy_span_kv", scope="sconv", src_positions=[126, 124], positions=[125, 127], alpha=0.38),
                MutationOp("import_span_kv", scope="all", src_positions=[20, 126, 126], append=True),
            ],
        ]:
            prog = MutationProgram("row", segments=[
                TurnSegment(0, list(range(128)), [], [], edits_after_turn=edits),
                TurnSegment(1, list(range(128, n)), [], []),
            ])
            dense = compile_inkling2_mvcc_plan([prog], [n], cfg, device="cpu").sconv_for_visit(0)
            sparse = compile_inkling2_mvcc_plan(
                [prog], [n], cfg, cp_size=size, cp_rank=rank, device="cpu"
            ).sconv_for_visit(0)
            assert isinstance(sparse, mvcc_mod.SConvCPTaps)
            assert 0 < sparse.send_idx.numel() <= 8
            for dtype in (torch.float32, torch.bfloat16):
                def run(source):
                    z = x.clone().requires_grad_()
                    taps = torch.stack(modeling_inkling2._mvcc_sconv_taps(z, source, 4, cp, dtype))
                    (taps * weights).sum().backward()
                    return taps.detach(), z.grad

                actual = run(sparse)
                expected = run(dense)
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cp_size", [2, 4])
def test_sparse_sconv_matches_full_gather_with_repeated_and_remote_reads(cp_size: int) -> None:
    mp.start_processes(
        _compare_sparse_sconv, args=(cp_size, _free_port()), nprocs=cp_size, join=True, start_method="spawn"
    )
