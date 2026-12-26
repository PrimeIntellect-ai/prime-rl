"""Step A Parity Gate: Live vLLM Inkling-2 <-> native PrimeRL Inkling2ForCausalLM MVCC + R3.

Verifies that single-pass MVCC FlexAttention (Shadow Columns + alive_dist relative bias +
alive_pos log-scaling + all-4-stream sconv boundary patch) with R3 router replay inside
PrimeRL's native `Inkling2ForCausalLM` matches live multi-turn `resumable=True` vLLM
Inkling-2 rollouts across EVERY KV-cache mutation primitive:

  1. control_no_edit
  2. scale_kv_all_attn
  3. scale_kv_head_scope_layer_selective
  4. affine_kv
  5. copy_span_kv_blended
  6. evict_blocks (zero-copy block eviction across full_attn + swa_attn + sconv + AuxOutput)
  7. evict_and_compact_tokens (non-block-aligned mid-context compaction across all HMA groups)
  8. packed_multi_doc_mixed (all 7 mutated trajectories packed into ONE single-pass forward!)
  9. mvcc_backward_grad_parity (single-pass MVCC autograd vs reference sequential replay)

Can be executed either directly (`python test_inkling2_kv_mutation_parity.py`) or via pytest.
"""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from transformers import PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.plugins import load_general_plugins

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.inference.vllm.kv_mutations.editor import KVSessionEditor
from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp, MutationProgram, TurnSegment
from prime_rl.inference.vllm.models.inkling2.configs import Inkling2MMConfig
from prime_rl.inference.vllm.worker.weight_transfer import get_weight_model, load_weights_checkpoint_layerwise
from prime_rl.trainer.model import forward, get_model, resolve_auto_attn
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.inkling2.mvcc import build_packed_mvcc_batch, segment_computed_tokens
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype


def make_inkling2_config() -> Inkling2MMConfig:
    """6-layer Inkling-2 model exercising ALL architectural components:
    - Layers 0, 2, 3, 5: sliding-window (`hybrid_sliding`) with static short convs
    - Layers 1, 4: global (`full_attention`) with dynamic short convs, log scaling, 3-query attn_res
    - 3 attention-residual blocks (`n_layers_per_attn_res_block=2`)
    - 16 routed MoE experts (top-4 sigmoid routing with selection bias + softcapped SwiGLU)
    - 4 KV heads (enables non-trivial per-head selective mutations & GQA ratio 2:1)
    """
    return Inkling2MMConfig(
        text_config=dict(
            vocab_size=32768,
            hidden_size=512,
            num_hidden_layers=6,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=64,
            d_rel=16,
            rel_extent=256,
            sliding_window_size=128,
            n_layers_per_attn_res_block=2,
            log_scaling_n_floor=64,
            n_routed_experts=16,
            num_experts_per_tok=4,
            intermediate_size=256,
        ),
        architectures=["Inkling2ForConditionalGeneration"],
    )


@torch.no_grad()
def randomize_and_shape_inkling2(model: torch.nn.Module, seed: int = 42) -> None:
    """Seeded weights with amplified sinks, rel_logits, sconv taps, and attn_res queries
    (matching PrimeRL's `test_vllm_parity.py::shape_inkling2`) so any subtle MVCC bug
    immediately produces large logprob divergence."""
    torch.manual_seed(seed)
    for param in model.parameters():
        if param.ndim < 2:
            param.uniform_(0.5, 1.5)
        else:
            param.normal_(0.0, 0.02)
    for name, buffer in model.named_buffers():
        if name.endswith("router.selection_bias"):
            buffer.normal_(0.0, 0.05)
    for name, param in model.named_parameters():
        if name.endswith("sink_proj.weight"):
            param.normal_(0.0, 0.2)
        elif name.endswith("r_proj.weight"):
            param.normal_(0.0, 0.15)
        elif name.endswith("rel_logits_proj"):
            param.normal_(0.0, 0.25)
        elif name.endswith(("conv1d.weight", "static_weight")):
            param.normal_(0.0, 0.5)
        elif name.startswith("model.attn_res.") and param.ndim == 2:
            param.normal_(0.0, 1.0)


def build_trainer_inkling2(model_dir: Path, seed: int = 42) -> torch.nn.Module:
    config = TrainerModelConfig(name=model_dir.as_posix(), compile=None, ac=None)
    resolve_auto_attn(config)
    model = get_model(config, dtype=torch.float32)
    apply_model_fusions(model, config.fusions.enabled)
    inject_prime_lm_head(model, chunk_size=config.fused_lm_head_token_chunk_size)
    model.to_empty(device="cuda")
    model.tie_weights()
    model.init_buffers_post_meta()
    randomize_and_shape_inkling2(model, seed=seed)
    return model


def broadcast_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer
    params = {
        name: param.detach().to(resolve_wire_dtype(keep_in_fp32, name, torch.bfloat16))
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    state_dict = {name: params.get(name, tensor) for name, tensor in model.state_dict().items()}
    return convert_state_dict_to_hf(model, state_dict)


def _trainer_config_classes() -> dict[str, type[PretrainedConfig]]:
    return {
        model_type: config_class
        for model_type, config_class in CONFIG_MAPPING._extra_content.items()
        if config_class.__module__.startswith("prime_rl.trainer.")
    }


def _load_plugin_configs() -> dict[str, type[PretrainedConfig]]:
    trainer_cfgs = _trainer_config_classes()
    load_general_plugins()
    # Explicitly register our worktree's Inkling-2 plugin + kv_mutations patch even when
    # running inside a venv whose installed dist-info entry points predate this branch.
    from prime_rl.inference.patches import monkey_patch_kv_mutations_rpc
    from prime_rl.inference.vllm.models.inkling2.plugin import register as register_inkling2

    register_inkling2()
    monkey_patch_kv_mutations_rpc()
    plug_cfgs = {
        model_type: config_class
        for model_type, config_class in CONFIG_MAPPING._extra_content.items()
        if config_class.__module__.startswith("prime_rl.inference.")
    }
    CONFIG_MAPPING._extra_content.update(trainer_cfgs)
    return plug_cfgs


@contextmanager
def _stock_configs(plugin_configs: dict[str, type[PretrainedConfig]]) -> Iterator[None]:
    trainer_cfgs = _trainer_config_classes()
    for mt in trainer_cfgs:
        del CONFIG_MAPPING._extra_content[mt]
    CONFIG_MAPPING._extra_content.update(plugin_configs)
    try:
        yield
    finally:
        CONFIG_MAPPING._extra_content.update(trainer_cfgs)


def _worker_load_weights(worker, state_dict: dict[str, torch.Tensor]) -> None:
    model = get_weight_model(worker.model_runner, "model")
    load_weights_checkpoint_layerwise(
        model, iter(state_dict.items()), worker.model_runner.model_config, worker.vllm_config
    )


def _extract_turn_routed_experts(
    turn0_re: np.ndarray | None,
    turn1_re: np.ndarray | None,
    n_comp_t0: int,
    n_comp_t1: int,
) -> torch.Tensor | None:
    """Stitch per-turn vLLM routed_experts arrays `[T, L, K]` to align 1:1 with `input_ids`."""
    if turn0_re is None or turn1_re is None:
        return None
    arr0 = np.asarray(turn0_re)
    arr1 = np.asarray(turn1_re)
    assert arr0.shape[0] >= n_comp_t0, f"turn0 routed_experts len {arr0.shape[0]} < {n_comp_t0}"
    assert arr1.shape[0] >= n_comp_t1, f"turn1 routed_experts len {arr1.shape[0]} < {n_comp_t1}"
    # Turn 0 computed tokens are the first `n_comp_t0` rows; Turn 1 newly computed tokens are the last `n_comp_t1` rows
    re0 = arr0[:n_comp_t0]
    re1 = arr1[-n_comp_t1:]
    stitched = np.concatenate([re0, re1], axis=0)
    return torch.from_numpy(stitched).long().unsqueeze(0)  # [1, S, L, K]


def _run_two_turn_vllm_scenario(
    editor: KVSessionEditor,
    name: str,
    prompt_t0: list[int],
    delta_t1: list[int],
    edits: list[MutationOp],
    *,
    gen_t0: int = 20,
    gen_t1: int = 24,
) -> tuple[MutationProgram, torch.Tensor | None, dict[str, Any]]:
    """Run one live 2-turn resumable vLLM session with inter-turn KV mutations."""
    req_id = f"step_a_{name}"
    free_before = editor.get_free_block_count()

    from vllm.sampling_params import RequestOutputKind

    sp_t0 = SamplingParams(
        temperature=0.0,
        max_tokens=gen_t0,
        logprobs=1,
        detokenize=False,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
    )
    try:
        res0 = editor.start_session(req_id, prompt_token_ids=prompt_t0, sampling_params=sp_t0)
        assert res0.status == "WAITING_FOR_STREAMING_REQ", f"{name}: turn 0 did not park: {res0.status}"

        # Snapshot Turn 0's exact routed experts before any inter-turn KV eviction re-anchors AuxOutput!
        t0_re = res0.routed_experts
        if t0_re is None:
            t0_re = editor.snapshot_routed_experts(req_id, start_pos=0)

        edit_records = []
        for op in edits:
            rec = editor.apply_mutation_op(req_id, op)
            edit_records.append({"op": rec.op, "elapsed_ms": rec.elapsed_ms, "details": rec.details})

        sp_t1 = SamplingParams(
            temperature=0.0,
            max_tokens=gen_t1,
            logprobs=1,
            detokenize=False,
            ignore_eos=True,
            output_kind=RequestOutputKind.DELTA,
        )
        res1 = editor.continue_session(req_id, delta_token_ids=delta_t1, sampling_params=sp_t1, resumable=True)
    finally:
        editor.close_session(req_id)
    free_after = editor.get_free_block_count()

    seg0 = TurnSegment(
        turn_idx=0,
        input_token_ids=list(prompt_t0),
        generated_token_ids=list(res0.generated_token_ids),
        rollout_logprobs=[float(x) for x in res0.generated_logprobs],
        dropped_trailing_token=True,
        edits_after_turn=list(edits),
    )
    seg1 = TurnSegment(
        turn_idx=1,
        input_token_ids=list(delta_t1),
        generated_token_ids=list(res1.generated_token_ids),
        rollout_logprobs=[float(x) for x in res1.generated_logprobs],
        dropped_trailing_token=True,
        edits_after_turn=[],
    )
    prog = MutationProgram(rollout_id=req_id, segments=[seg0, seg1])

    n_comp_t0 = len(segment_computed_tokens(seg0))
    n_comp_t1 = len(segment_computed_tokens(seg1))
    routed = _extract_turn_routed_experts(t0_re, res1.routed_experts, n_comp_t0, n_comp_t1)

    meta = {
        "name": name,
        "t0_computed": n_comp_t0,
        "t1_computed": n_comp_t1,
        "t0_gen_len": len(res0.generated_token_ids),
        "t1_gen_len": len(res1.generated_token_ids),
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": free_before - free_after,
        "edits": edit_records,
        "has_routed_experts": routed is not None,
    }
    return prog, routed, meta


def _compute_logprob_metrics(trainer_lp: torch.Tensor, vllm_lp: torch.Tensor) -> dict[str, float]:
    diff = (trainer_lp.float() - vllm_lp.float()).cpu()
    return {
        "mean_abs_diff": float(diff.abs().mean().item()),
        "max_abs_diff": float(diff.abs().max().item()),
        "mismatch_kl": float((torch.expm1(diff) - diff).mean().item()),
        "n_tokens": int(diff.numel()),
    }


@torch.no_grad()
def _evaluate_program_parity(
    model: torch.nn.Module,
    prog: MutationProgram,
    routed_experts: torch.Tensor | None,
    unit_block_size: int,
) -> dict[str, dict[str, float]]:
    """Compare live vLLM Turn-1 logprobs against:
    (a) Naive flat trainer (no MVCC, no R3)
    (b) MVCC trainer (no R3)
    (c) MVCC + R3 trainer (native PrimeRL Inkling2ForCausalLM + mvcc_plan + routed_experts)
    """
    batch = build_packed_mvcc_batch([prog], model.config, unit_block_size=unit_block_size, device="cuda")
    t1_start, t1_end, t1_gen_start = batch.turn_spans[0][1]
    t1_mask = torch.zeros_like(batch.loss_mask)
    t1_mask[:, t1_gen_start:t1_end] = batch.loss_mask[:, t1_gen_start:t1_end]
    all_mask = batch.loss_mask

    flat_pos = torch.arange(batch.input_ids.shape[1], device="cuda").unsqueeze(0)
    temp = torch.ones_like(batch.input_ids, dtype=torch.float32)

    out_naive = forward(
        model,
        batch.input_ids,
        flat_pos,
        seq_lens=batch.seq_lens,
        labels=batch.labels,
        temperature=temp,
        routed_experts=None,
        mvcc_plan=None,
    )
    out_mvcc = forward(
        model,
        batch.input_ids,
        batch.position_ids,
        seq_lens=batch.seq_lens,
        labels=batch.labels,
        temperature=temp,
        routed_experts=None,
        mvcc_plan=batch.mvcc_plan,
    )
    re_gpu = routed_experts.cuda().int() if routed_experts is not None else None
    out_mvcc_r3 = forward(
        model,
        batch.input_ids,
        batch.position_ids,
        seq_lens=batch.seq_lens,
        labels=batch.labels,
        temperature=temp,
        routed_experts=re_gpu,
        mvcc_plan=batch.mvcc_plan,
    )

    vllm_t1 = batch.rollout_logprobs[t1_mask]
    vllm_all = batch.rollout_logprobs[all_mask]
    return {
        "turn1_naive_flat": _compute_logprob_metrics(out_naive["logprobs"][t1_mask], vllm_t1),
        "turn1_mvcc_no_r3": _compute_logprob_metrics(out_mvcc["logprobs"][t1_mask], vllm_t1),
        "turn1_mvcc_r3": _compute_logprob_metrics(out_mvcc_r3["logprobs"][t1_mask], vllm_t1),
        "all_turns_mvcc_r3": _compute_logprob_metrics(out_mvcc_r3["logprobs"][all_mask], vllm_all),
    }


def _check_mvcc_backward_gradient_parity(model_dir: Path) -> dict[str, Any]:
    """Verify single-pass MVCC autograd gradients against an explicit 2-pass reference
    implementation (materializing Turn 0 KV, applying `scale_kv` + `evict`, and running
    Turn 1 over the explicit mutated KV tensor) in IEEE FP32 on GPU."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return _check_mvcc_backward_gradient_parity_impl(model_dir)
    finally:
        torch.set_float32_matmul_precision(prev_prec)


def _check_mvcc_backward_gradient_parity_impl(model_dir: Path) -> dict[str, Any]:
    # Build two identical FP32 Inkling2 models with identical weights
    m_mvcc = build_trainer_inkling2(model_dir, seed=123)
    m_ref = build_trainer_inkling2(model_dir, seed=123)
    m_ref.load_state_dict(m_mvcc.state_dict())

    # 2-turn sequence with a clean `scale_kv` mutation on positions [4..12) after Turn 0
    rng = torch.Generator().manual_seed(7)
    t0_in = torch.randint(10, 5000, (16,), generator=rng).tolist()
    t0_gen = torch.randint(10, 5000, (9,), generator=rng).tolist()  # 8 computed + 1 trailing
    t1_in = torch.randint(10, 5000, (8,), generator=rng).tolist()
    t1_gen = torch.randint(10, 5000, (9,), generator=rng).tolist()

    scale_op = MutationOp(
        op="scale_kv",
        scope="all_attn",
        positions=list(range(4, 12)),
        k_scale=0.45,
        v_scale=1.75,
    )
    prog = MutationProgram(
        rollout_id="grad_check",
        segments=[
            TurnSegment(0, t0_in, t0_gen, [0.0] * len(t0_gen), True, [scale_op]),
            TurnSegment(1, t1_in, t1_gen, [0.0] * len(t1_gen), True, []),
        ],
    )
    batch = build_packed_mvcc_batch([prog], m_mvcc.config, unit_block_size=64, device="cuda")
    S = batch.input_ids.shape[1]
    t0_len = len(segment_computed_tokens(prog.segments[0]))
    temp = torch.ones_like(batch.input_ids, dtype=torch.float32)

    # Capture fixed routing decisions in FP32 so both MVCC & reference route identically
    routes: list[torch.Tensor] = []
    hooks = []
    for layer in m_mvcc.model.layers:
        def _hook(_mod, _inp, out, _routes=routes):
            _routes.append(out[1].detach())
        hooks.append(layer.mlp.router.register_forward_hook(_hook))
    with torch.no_grad():
        forward(
            m_mvcc,
            batch.input_ids,
            batch.position_ids,
            seq_lens=batch.seq_lens,
            labels=batch.labels,
            temperature=temp,
            mvcc_plan=batch.mvcc_plan,
        )
    for h in hooks:
        h.remove()
    routed_fixed = torch.stack(routes, dim=1).unsqueeze(0).int()  # [1, S, L, K]

    # 0) Pure-FP32 attention-only MVCC backward parity (no BF16 MoE grouped_mm cast!)
    attn_mvcc = m_mvcc.model.layers[0].self_attn
    attn_ref = m_ref.model.layers[0].self_attn
    attn_mvcc.zero_grad(set_to_none=True)
    attn_ref.zero_grad(set_to_none=True)
    x_in_mvcc = m_mvcc.model.embed_norm(m_mvcc.model.embed_tokens(batch.input_ids)).detach().requires_grad_(True)
    x_in_ref = x_in_mvcc.detach().clone().requires_grad_(True)
    cu_seqlens = torch.tensor([0, S], dtype=torch.int32, device="cuda")
    doc_ids = torch.zeros((1, S), dtype=torch.int32, device="cuda")
    pos = torch.arange(S, device="cuda").unsqueeze(0)

    out_a_mvcc = attn_mvcc(
        x_in_mvcc, x_in_mvcc, x_in_mvcc, batch.position_ids, cu_seqlens, doc_ids, None,
        layer_mvcc_plan=batch.mvcc_plan.for_layer(0), sconv_src_idx=batch.mvcc_plan.sconv_src_idx,
    )
    torch.manual_seed(999)
    grad_out = torch.randn_like(out_a_mvcc)
    (out_a_mvcc * grad_out).sum().backward()

    hs_shape = (1, S, -1, attn_ref.head_dim)
    q_r = attn_ref.q_l2_clip(attn_ref.q_proj(x_in_ref).view(hs_shape)).transpose(1, 2)
    k_r = attn_ref.k_l2_clip(attn_ref.k_sconv(attn_ref.k_proj(x_in_ref), cu_seqlens, doc_ids).view(hs_shape)).transpose(1, 2)
    v_r = attn_ref.v_norm(attn_ref.v_sconv(attn_ref.v_proj(x_in_ref), cu_seqlens, doc_ids).view(hs_shape).float()).to(x_in_ref.dtype).transpose(1, 2)
    r_r = attn_ref.rel_l2_clip(attn_ref.r_proj(x_in_ref).view(1, S, attn_ref.num_heads, -1))
    rel_r = torch.matmul(r_r, attn_ref.rel_logits_proj)
    gate_r = attn_ref.g_proj(x_in_ref)
    sinks_r = attn_ref.sink_proj(x_in_ref).transpose(1, 2)
    k_rm = k_r.clone(); v_rm = v_r.clone()
    k_rm[:, :, 4:12, :] = k_r[:, :, 4:12, :] * 0.45
    v_rm[:, :, 4:12, :] = v_r[:, :, 4:12, :] * 1.75
    gqa0 = attn_ref.num_heads // attn_ref.num_kv_heads

    def _da0(qs, kf, vf, qp, rs):
        kf = kf.repeat_interleave(gqa0, dim=1)
        vf = vf.repeat_interleave(gqa0, dim=1)
        sc = torch.matmul(qs.float(), kf.float().transpose(-1, -2)) * attn_ref.scaling
        kp = torch.arange(kf.shape[2], device="cuda")[None, :]
        dist = qp[:, None] - kp
        valid = (dist >= 0) & (dist < attn_ref.sliding_window)
        rb = rs.permute(0, 2, 1, 3).gather(-1, dist.clamp(0, attn_ref.rel_extent - 1).view(1, 1, qp.numel(), -1).expand(1, attn_ref.num_heads, -1, -1))
        sc = sc + rb.float() * ((dist >= 0) & (dist < attn_ref.rel_extent)).float()
        sc = sc.masked_fill(~valid[None, None], float("-inf"))
        lse = torch.logsumexp(sc, dim=-1)
        return torch.matmul(torch.softmax(sc, dim=-1), vf.float()), lse

    o0_r, l0_r = _da0(q_r[:, :, :t0_len], k_r[:, :, :t0_len], v_r[:, :, :t0_len], pos[0, :t0_len], rel_r[:, :t0_len])
    o1_r, l1_r = _da0(q_r[:, :, t0_len:], k_rm, v_rm, pos[0, t0_len:], rel_r[:, t0_len:])
    od_r = torch.cat([o0_r, o1_r], dim=2)
    ld_r = torch.cat([l0_r, l1_r], dim=2)
    ao_r = (od_r * torch.sigmoid(ld_r - sinks_r.float()).unsqueeze(-1)).to(x_in_ref.dtype)
    ao_r = ao_r.transpose(1, 2).reshape(1, S, -1).contiguous()
    ao_r = (ao_r.float() * torch.sigmoid(gate_r.float())).to(x_in_ref.dtype)
    out_a_ref = attn_ref.o_proj(ao_r)
    (out_a_ref * grad_out).sum().backward()

    attn_fwd_diff = float((out_a_mvcc - out_a_ref).abs().max().item())
    attn_x_grad_rel = float(
        (x_in_mvcc.grad - x_in_ref.grad).norm().item() / max(x_in_ref.grad.norm().item(), 1e-8)
    )
    attn_max_param_grad_rel = 0.0
    attn_worst_param = ""
    for (n1, p1), (n2, p2) in zip(attn_mvcc.named_parameters(), attn_ref.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        rel = (p1.grad.float() - p2.grad.float()).norm().item() / max(p2.grad.float().norm().item(), 1e-8)
        if rel > attn_max_param_grad_rel:
            attn_max_param_grad_rel = rel
            attn_worst_param = n1

    # 1) Full 6-layer single-pass MVCC forward + backward (note: MoE grouped_mm runs in BF16)
    m_mvcc.zero_grad(set_to_none=True)
    out_mvcc = forward(
        m_mvcc,
        batch.input_ids,
        batch.position_ids,
        seq_lens=batch.seq_lens,
        labels=batch.labels,
        temperature=temp,
        routed_experts=routed_fixed,
        mvcc_plan=batch.mvcc_plan,
    )
    loss_mvcc = -out_mvcc["logprobs"][batch.loss_mask].mean()
    loss_mvcc.backward()

    # 2) Explicit dense-attention 2-epoch reference forward + backward (independent of FlexAttention!)
    m_ref.zero_grad(set_to_none=True)
    x = m_ref.model.embed_norm(m_ref.model.embed_tokens(batch.input_ids))
    doc_ids = torch.zeros((1, S), dtype=torch.int32, device="cuda")
    cu_seqlens = torch.tensor([0, S], dtype=torch.int32, device="cuda")
    pos = torch.arange(S, device="cuda").unsqueeze(0)
    block_states = x.new_zeros(1, S, 0, m_ref.config.hidden_size)

    for layer_idx, layer in enumerate(m_ref.model.layers):
        attn_q = m_ref.model.attn_res.attn_queries[layer_idx - 1] if layer_idx > 0 else None
        mlp_q = m_ref.model.attn_res.mlp_queries[layer_idx]
        block_residual = x
        if layer.attention_input is not None:
            qh = layer.attention_input(attn_q, block_states, x)
            if layer.is_sliding:
                x_in = qh[..., 0, :]
            else:
                q_h, k_h, v_h = qh.unbind(-2)
        else:
            x_in = x

        attn = layer.self_attn
        if layer.is_sliding:
            ai = layer.input_layernorm(x_in).to(x.dtype)
            q_in = k_in = v_in = ai
        else:
            q_in = layer.q_input_layernorm(q_h).to(x.dtype)
            k_in = layer.k_input_layernorm(k_h).to(x.dtype)
            v_in = layer.v_input_layernorm(v_h).to(x.dtype)

        # Compute Q, K, V, R, gate, sinks exactly as Inkling2Attention
        hs_shape = (1, S, -1, attn.head_dim)
        q_st = attn.q_proj(q_in)
        if attn.is_sliding:
            k_st = attn.k_sconv(attn.k_proj(k_in), cu_seqlens, doc_ids)
            v_st = attn.v_sconv(attn.v_proj(v_in), cu_seqlens, doc_ids)
        else:
            k_st = attn.k_sconv(attn.k_proj(k_in), k_in, cu_seqlens, doc_ids)
            v_st = attn.v_sconv(attn.v_proj(v_in), v_in, cu_seqlens, doc_ids)
        r_st = attn.r_proj(q_in)
        gate = attn.g_proj(q_in)
        sinks = attn.sink_proj(q_in).transpose(1, 2)  # [1, H, S]

        q_st = attn.q_l2_clip(q_st.view(hs_shape))
        k_st = attn.k_l2_clip(k_st.view(hs_shape))
        v_st = attn.v_norm(v_st.view(hs_shape).float()).to(v_st.dtype)
        r_st = attn.rel_l2_clip(r_st.view(1, S, attn.num_heads, -1))
        if not attn.is_sliding:
            tau = 1.0 + attn.log_scaling_alpha * torch.log(
                ((pos + 1).float() / attn.log_scaling_n_floor).clamp(min=1.0)
            )
            tau = tau[..., None, None]
            q_st = (q_st.float() * tau).to(q_st.dtype)
            r_st = (r_st.float() * tau).to(r_st.dtype)
        rel_logits = torch.matmul(r_st, attn.rel_logits_proj)  # [1, S, H, rel_extent]

        q = q_st.transpose(1, 2)  # [1, H, S, D]
        k = k_st.transpose(1, 2)  # [1, Hkv, S, D]
        v = v_st.transpose(1, 2)

        # Explicitly split into Turn 0 (unmutated K/V) and Turn 1 (mutated K/V on [4..12))!
        gqa = attn.num_heads // attn.num_kv_heads
        k_mut = k.clone()
        v_mut = v.clone()
        k_mut[:, :, 4:12, :] = k[:, :, 4:12, :] * 0.45
        v_mut[:, :, 4:12, :] = v[:, :, 4:12, :] * 1.75

        def _dense_attn(q_sub, k_full, v_full, q_positions, rel_sub):
            kf = k_full.repeat_interleave(gqa, dim=1)
            vf = v_full.repeat_interleave(gqa, dim=1)
            scores = torch.matmul(q_sub.float(), kf.float().transpose(-1, -2)) * attn.scaling
            kv_pos = torch.arange(kf.shape[2], device="cuda")[None, :]
            dist = q_positions[:, None] - kv_pos
            valid = dist >= 0
            if attn.sliding_window is not None:
                valid = valid & (dist < attn.sliding_window)
            rel_idx = dist.clamp(0, attn.rel_extent - 1)
            # rel_sub: [1, Q, H, rel_extent] -> [1, H, Q, KV]
            rel_b = rel_sub.permute(0, 2, 1, 3).gather(-1, rel_idx.view(1, 1, q_positions.numel(), -1).expand(1, attn.num_heads, -1, -1))
            scores = scores + rel_b.float() * ((dist >= 0) & (dist < attn.rel_extent)).float()
            scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, vf.float())
            return out, lse

        o0, lse0 = _dense_attn(q[:, :, :t0_len], k[:, :, :t0_len], v[:, :, :t0_len], pos[0, :t0_len], rel_logits[:, :t0_len])
        o1, lse1 = _dense_attn(q[:, :, t0_len:], k_mut, v_mut, pos[0, t0_len:], rel_logits[:, t0_len:])
        out = torch.cat([o0, o1], dim=2)
        lse = torch.cat([lse0, lse1], dim=2)
        attn_out = (out * torch.sigmoid(lse - sinks.float()).unsqueeze(-1)).to(x.dtype)
        attn_out = attn_out.transpose(1, 2).reshape(1, S, -1).contiguous()
        attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
        attn_out = attn.o_proj(attn_out)
        attn_out = layer.post_attention_convolution(attn_out, cu_seqlens, doc_ids)

        if layer.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            residual = attn_out
        else:
            residual = (block_residual.float() + attn_out.float()).to(x.dtype)

        mlp_in = layer.mlp_input(mlp_q, block_states, residual)[..., 0, :]
        mlp_out = layer.mlp(layer.post_attention_layernorm(mlp_in).to(x.dtype), routed_experts=routed_fixed[:, :, layer_idx])
        mlp_out = layer.post_mlp_convolution(mlp_out, cu_seqlens, doc_ids)
        x = (residual.float() + mlp_out.float()).to(x.dtype)

    x = m_ref.model.final_input(m_ref.model.attn_res.output_query, block_states, x)[..., 0, :]
    x = m_ref.model.norm(x).to(x.dtype)
    out_ref = m_ref.lm_head(x, batch.labels, temperature=temp)
    loss_ref = -out_ref["logprobs"][batch.loss_mask].mean()
    loss_ref.backward()

    lp_diff = (out_mvcc["logprobs"][batch.loss_mask] - out_ref["logprobs"][batch.loss_mask]).abs()
    max_rel_grad = 0.0
    max_rel_param = ""
    checked_params = 0
    for (n1, p1), (n2, p2) in zip(m_mvcc.named_parameters(), m_ref.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad presence mismatch on {n1}"
        denom = max(p2.grad.float().norm().item(), 1e-6)
        rel = (p1.grad.float() - p2.grad.float()).norm().item() / denom
        if rel > max_rel_grad:
            max_rel_grad = rel
            max_rel_param = n1
        checked_params += 1

    return {
        "pure_fp32_attn_fwd_max_diff": attn_fwd_diff,
        "pure_fp32_attn_input_grad_rel_err": attn_x_grad_rel,
        "pure_fp32_attn_param_grad_max_rel_err": float(attn_max_param_grad_rel),
        "pure_fp32_attn_worst_param": attn_worst_param,
        "full_6layer_loss_mvcc": float(loss_mvcc.item()),
        "full_6layer_loss_ref": float(loss_ref.item()),
        "full_6layer_loss_abs_diff": float(abs(loss_mvcc.item() - loss_ref.item())),
        "full_6layer_logprob_max_abs_diff": float(lp_diff.max().item()),
        "full_6layer_max_rel_grad_err": float(max_rel_grad),
        "full_6layer_worst_grad_param": max_rel_param,
        "checked_params": checked_params,
    }


def run_step_a_parity(report_path: str | None = None) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    t_start = time.perf_counter()
    plugin_configs = _load_plugin_configs()
    cfg = make_inkling2_config()

    with tempfile.TemporaryDirectory(prefix="step_a_inkling2_") as tmp_str:
        model_dir = Path(tmp_str)
        cfg.save_pretrained(model_dir)

        print("[Step A] 1/4: Building native PrimeRL Inkling2ForCausalLM + broadcasting weights...")
        trainer_model = build_trainer_inkling2(model_dir, seed=42)
        state_dict = broadcast_state_dict(trainer_model)
        # Match FSDP bf16 compute dtype
        for p in trainer_model.parameters():
            p.data = p.data.bfloat16()

        print("[Step A] 2/4: Checking FP32 MVCC forward + backward autograd gradient parity...")
        grad_report = _check_mvcc_backward_gradient_parity(model_dir)
        print(
            f"  [Backward Parity — Pure FP32 Attn] fwd_max={grad_report['pure_fp32_attn_fwd_max_diff']:.2e}, "
            f"dx_rel={grad_report['pure_fp32_attn_input_grad_rel_err']:.2e}, "
            f"dW_max_rel={grad_report['pure_fp32_attn_param_grad_max_rel_err']:.2e} ({grad_report['pure_fp32_attn_worst_param']})"
        )
        print(
            f"  [Backward Parity — Full 6L BF16-MoE] loss_diff={grad_report['full_6layer_loss_abs_diff']:.2e}, "
            f"lp_max={grad_report['full_6layer_logprob_max_abs_diff']:.2e}, "
            f"dW_max_rel={grad_report['full_6layer_max_rel_grad_err']:.2e} ({grad_report['full_6layer_worst_grad_param']}, "
            f"{grad_report['checked_params']} params)"
        )
        assert grad_report["pure_fp32_attn_fwd_max_diff"] < 1e-5, f"Pure FP32 attn fwd diff too high: {grad_report}"
        assert grad_report["pure_fp32_attn_param_grad_max_rel_err"] < 1e-4, f"Pure FP32 attn grad err too high: {grad_report}"
        assert grad_report["full_6layer_max_rel_grad_err"] < 5e-2, f"Full 6L grad err too high: {grad_report}"

        print("[Step A] 3/4: Launching in-process vLLM Inkling2 with enable_return_routed_experts=True...")
        arch = cfg.architectures[0]
        reg_entry = ModelRegistry.models[arch]
        if hasattr(reg_entry, "load_model_cls"):
            ModelRegistry.register_model(arch, reg_entry.load_model_cls())
        gc.freeze()
        with _stock_configs(plugin_configs):
            llm = LLM(
                model=model_dir.as_posix(),
                load_format="dummy",
                skip_tokenizer_init=True,
                tokenizer_mode="hf",
                dtype="bfloat16",
                block_size=64,
                max_model_len=1024,
                gpu_memory_utilization=0.35,
                enforce_eager=True,
                enable_prefix_caching=True,
                enable_return_routed_experts=True,
                max_num_seqs=16,
            )

        try:
            llm.collective_rpc(_worker_load_weights, args=(state_dict,))
            editor = KVSessionEditor(llm.llm_engine)
            anatomy = editor.anatomy.summary_dict()
            unit_bs = math.lcm(*(m.block_size for m in editor.coordinator.single_type_managers))
            print(f"  [Anatomy] groups={len(anatomy['groups'])}, unit_block_size={unit_bs}, layers={anatomy['layer_counts_by_kind']}")

            # Deterministic synthetic token prompts (> 2 blocks = 160 tokens so evict_blocks drops block 1 cleanly!)
            rng = np.random.default_rng(2026)
            prompt_t0 = rng.integers(100, 30000, size=160).tolist()
            delta_t1 = rng.integers(100, 30000, size=16).tolist()

            scenarios: list[tuple[str, list[MutationOp]]] = [
                ("control_no_edit", []),
                (
                    "scale_kv_all_attn",
                    [MutationOp(op="scale_kv", scope="all_attn", positions=list(range(20, 90)), k_scale=0.35, v_scale=1.85)],
                ),
                (
                    "scale_kv_head_scope_layer_selective",
                    [
                        MutationOp(
                            op="scale_kv",
                            scope="full_attn",
                            layer_ids=[1],
                            heads=[0, 2],
                            positions=list(range(15, 85)),
                            k_scale=0.25,
                            v_scale=2.20,
                        )
                    ],
                ),
                (
                    "affine_kv",
                    [
                        MutationOp(
                            op="affine_kv",
                            scope="all_attn",
                            positions=list(range(30, 100)),
                            k_scale=0.60,
                            k_bias=0.15,
                            v_scale=1.40,
                            v_bias=-0.10,
                        )
                    ],
                ),
                (
                    "copy_span_kv_blended",
                    [
                        MutationOp(
                            op="copy_span_kv",
                            scope="all_attn",
                            src_positions=list(range(10, 50)),
                            positions=list(range(80, 120)),
                            alpha=0.75,
                        )
                    ],
                ),
                (
                    "evict_blocks",
                    [MutationOp(op="evict_blocks", scope="all", blocks=[1])],
                ),
                (
                    "evict_and_compact_tokens",
                    [MutationOp(op="evict_and_compact_tokens", scope="all", positions=list(range(25, 105)))],
                ),
            ]

            print(f"[Step A] 4/4: Running {len(scenarios)} live multi-turn vLLM scenarios + native PrimeRL MVCC+R3 parity...")
            programs: list[MutationProgram] = []
            routed_list: list[torch.Tensor] = []
            scenario_results: list[dict[str, Any]] = []

            for idx, (sname, ops) in enumerate(scenarios):
                # Distinct prompt prefix per scenario so prefix cache doesn't mask anything
                p0 = list(prompt_t0)
                p0[0] = 500 + idx
                prog, routed, meta = _run_two_turn_vllm_scenario(editor, sname, p0, delta_t1, ops)
                assert meta["block_leak"] == 0, f"{sname}: KV block leak detected ({meta['block_leak']})"
                assert routed is not None, f"{sname}: missing routed_experts from vLLM"

                parity = _evaluate_program_parity(trainer_model, prog, routed, unit_block_size=unit_bs)
                entry = {**meta, "parity": parity}
                scenario_results.append(entry)
                programs.append(prog)
                routed_list.append(routed)

                p_naive = parity["turn1_naive_flat"]
                p_mvcc = parity["turn1_mvcc_no_r3"]
                p_r3 = parity["turn1_mvcc_r3"]
                print(
                    f"  [{sname:35s}] "
                    f"naive mean|Δ|={p_naive['mean_abs_diff']:.4f} | "
                    f"MVCC mean|Δ|={p_mvcc['mean_abs_diff']:.5f} | "
                    f"MVCC+R3 mean|Δ|={p_r3['mean_abs_diff']:.5f} max|Δ|={p_r3['max_abs_diff']:.5f} KL={p_r3['mismatch_kl']:.2e} | "
                    f"leak={meta['block_leak']}"
                )

            # Packed multi-document verification: pack ALL 7 mutated trajectories into ONE single-pass forward!
            packed_batch = build_packed_mvcc_batch(programs, trainer_model.config, unit_block_size=unit_bs, device="cuda")
            packed_re = torch.cat(routed_list, dim=1).cuda().int()
            with torch.no_grad():
                out_packed = forward(
                    trainer_model,
                    packed_batch.input_ids,
                    packed_batch.position_ids,
                    seq_lens=packed_batch.seq_lens,
                    labels=packed_batch.labels,
                    temperature=torch.ones_like(packed_batch.input_ids, dtype=torch.float32),
                    routed_experts=packed_re,
                    mvcc_plan=packed_batch.mvcc_plan,
                )
            packed_metrics = _compute_logprob_metrics(
                out_packed["logprobs"][packed_batch.loss_mask],
                packed_batch.rollout_logprobs[packed_batch.loss_mask],
            )
            print(
                f"  [PACKED ALL 7 MIXED DOCS (1 pass)] "
                f"MVCC+R3 mean|Δ|={packed_metrics['mean_abs_diff']:.5f} "
                f"max|Δ|={packed_metrics['max_abs_diff']:.5f} "
                f"KL={packed_metrics['mismatch_kl']:.2e} "
                f"meta={packed_batch.mvcc_plan.metadata}"
            )

        finally:
            llm.llm_engine.engine_core.shutdown()
            cleanup_dist_env_and_memory()

    report = {
        "status": "PASSED",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "model_config": cfg.text_config if isinstance(cfg.text_config, dict) else cfg.text_config.to_dict(),
        "anatomy": anatomy,
        "backward_grad_parity": grad_report,
        "scenarios": scenario_results,
        "packed_all_7_docs": {
            "metrics": packed_metrics,
            "plan_metadata": packed_batch.mvcc_plan.metadata,
        },
    }

    # Strict parity gates matching PrimeRL's own `test_vllm_parity.py` Inkling 2 tolerances!
    for entry in scenario_results:
        r3 = entry["parity"]["turn1_mvcc_r3"]
        assert r3["mean_abs_diff"] < 0.015, f"{entry['name']}: MVCC+R3 mean|Δ| too high: {r3}"
        assert r3["max_abs_diff"] < 0.10, f"{entry['name']}: MVCC+R3 max|Δ| too high: {r3}"
        assert r3["mismatch_kl"] < 2e-4, f"{entry['name']}: MVCC+R3 mismatch_kl too high: {r3}"
    assert packed_metrics["mean_abs_diff"] < 0.015, f"Packed batch mean|Δ| too high: {packed_metrics}"
    assert packed_metrics["mismatch_kl"] < 2e-4, f"Packed batch mismatch_kl too high: {packed_metrics}"

    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2))
        print(f"[Step A] Saved report to {report_path}")

    return report


def test_inkling2_kv_mutation_parity():
    report = run_step_a_parity()
    assert report["status"] == "PASSED"


if __name__ == "__main__":
    out_path = os.environ.get(
        "STEP_A_REPORT_PATH",
        "/path/to/workspace/prime-rl-kv-mut/results/step_a_inkling2_parity_report.json",
    )
    run_step_a_parity(report_path=out_path)
    print("\n=== STEP A PARITY GATE: ALL 8 SCENARIOS + BACKWARD AUTOGRAD PASSED ===")
