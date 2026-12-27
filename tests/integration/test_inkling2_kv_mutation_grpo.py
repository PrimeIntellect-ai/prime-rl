"""Step B: Disaggregated 2x H100 Closed-Loop Multi-Turn GRPO on Native PrimeRL Inkling-2.

End-to-end closed-loop RL experiment exercising the FULL native PrimeRL Inkling-2 stack:
  - GPU 0 (Inference Process): PrimeRL vLLM `Inkling2ForConditionalGeneration`
    (`enable_return_routed_experts=True`, `enable_prefix_caching=True`, `block_size=64`),
    running live 2-turn `resumable=True` rollouts with policy-selected GPU KV mutations
    (`evict_blocks`, `evict_and_compact_tokens`, `scale_kv`) + `AuxOutputConnector`
    routed-expert snapshotting & re-anchoring + live weight sync via PrimeRL's
    `load_weights_checkpoint_layerwise` + `reset_prefix_cache()`.
  - GPU 1 (Trainer Process): PrimeRL native `Inkling2ForCausalLM` (`mvcc_plan` Single-Pass
    MVCC FlexAttention + R3 `routed_experts` + `SoftcapLinear` fused LM head + FP32 master
    weights with BF16 compute + AdamW GRPO clipped importance-ratio policy gradient).

Task — "Sliding-Window Memory Rescue (Active KV-Cache Hygiene)":
  - Each prompt spans 160 tokens (3 x 64-token blocks) with `sliding_window_size=128`:
      * Block 0 [0..64):   regime cue + secret class `c in {0..3}` embedded at [16..64)
      * Block 1 [64..128): noisy distractor tokens pushing [16..64) outside SWA on Turn 1!
      * Block 2 [128..160): Turn-0 query delimiter
  - Turn 0: Policy chooses a live KV mutation primitive (via full-vocab unrestricted softmax,
    zero logits processors!):
      * action 0: KEEP (no-op)
      * action 1: `evict_blocks([1])` — pulls [16..64) back inside the 128-token SWA!
      * action 2: `evict_and_compact_tokens([60..120))` — compacts mid-context span!
      * action 3: `scale_kv([16..64), k=1.5, v=1.8)` — amplifies anchor KV in full-attn!
  - Turn 1: Resumes on the live mutated GPU KV cache and predicts the secret class `c`.
  - Reward in [0.0, 2.0]: +1.0 for optimal KV primitive + 1.0 for exact post-mutation class `c`.

STEP_B_ROLLOUT_BATCH_SIZE=24 batches the default 24 episodes by turn. The default of 1
retains the serial control, since changing prefill batch shape can change sampled trajectories.

Logs on every GRPO step:
  - Mean reward, KV-action accuracy, Turn-1 post-mutation answer accuracy
  - Train-vs-rollout logprob parity: Native MVCC+R3 vs Naive flat (no MVCC, no R3)
  - Live weight sync latency, KV mutation latencies, active KV-op distribution, block leaks
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Model & Task Configuration
# ---------------------------------------------------------------------------
VOCAB_SIZE = 128  # Multiple of 128; full unrestricted softmax (zero logits processors!)
NUM_CLASSES = 4   # Secret class c in {0..3}; bucketed as token_id // 32
NUM_ACTIONS = 4   # KV action a in {0..3}; bucketed as token_id // 32
ACTION_NAMES = ("keep", "evict_blocks", "evict_and_compact", "scale_kv")

PROMPT_LEN = 160
GEN_T0_LEN = 4
DELTA_T1_LEN = 12
GEN_T1_LEN = 3

# Reserved cue tokens in [0..127]
REGIME_CUES = {
    0: [101, 102, 103, 104],  # Optimal: action 1 (evict_blocks)
    1: [105, 106, 107, 108],  # Optimal: action 2 (evict_and_compact)
    2: [109, 110, 111, 112],  # Optimal: action 3 (scale_kv)
}
REGIME_OPTIMAL_ACTION = {0: 1, 1: 2, 2: 3}
T0_QUERY_DELIM = [115, 116, 117, 118]
T1_QUERY_DELTA = [120, 121, 122, 123, 124, 125, 126, 127, 120, 121, 122, 123]


def make_step_b_inkling2_config():
    """8-layer Inkling-2 MoE (5 SWA + 3 full-attention, 4 attn-res blocks, 16 experts top-4)."""
    from prime_rl.inference.vllm.models.inkling2.configs import Inkling2MMConfig

    return Inkling2MMConfig(
        text_config=dict(
            vocab_size=VOCAB_SIZE,
            hidden_size=512,
            num_hidden_layers=8,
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


def make_prompt(rng: np.random.Generator, regime: int, secret_cls: int) -> tuple[list[int], dict[str, int]]:
    """Construct a 160-token prompt where secret_cls lives in Block 0 [16..64) and Block 1 is junk."""
    # Background / distractor tokens in [16..95]
    prompt = rng.integers(16, 96, size=PROMPT_LEN).tolist()
    # Positions [0..16): regime cue repeated 4x
    cue = REGIME_CUES[regime]
    for i in range(16):
        prompt[i] = cue[i % len(cue)]
    # Positions [16..64): secret class signature (4 distinct tokens per class in [0..15], filling Block 0)
    base = secret_cls * 4
    for i in range(16, 64):
        prompt[i] = base + (i % 4)
    # Positions [128..160): Turn-0 query framing + regime reminder at end
    for i in range(128, 152):
        prompt[i] = cue[i % len(cue)]
    for i in range(152, 160):
        prompt[i] = T0_QUERY_DELIM[(i - 152) % len(T0_QUERY_DELIM)]
    return prompt, {"regime": regime, "secret_cls": secret_cls, "optimal_action": REGIME_OPTIMAL_ACTION[regime]}


def action_to_mutation_ops(action: int) -> list[dict[str, Any]]:
    """Translate policy Turn-0 action id into live GPU KV-mutation op dicts."""
    if action == 0:
        return []
    if action == 1:
        return [{"op": "evict_blocks", "scope": "all", "blocks": [1]}]
    if action == 2:
        # Non-block-aligned cross-block eviction/compaction spanning Block 0 tail & Block 1
        return [{"op": "evict_and_compact_tokens", "scope": "all", "positions": list(range(60, 120))}]
    if action == 3:
        return [
            {
                "op": "scale_kv",
                "scope": "all_attn",
                "positions": list(range(16, 64)),
                "k_scale": 1.50,
                "v_scale": 1.80,
            }
        ]
    raise ValueError(f"Unknown action {action}")


def score_episode(action: int, pred_cls: int, meta: dict[str, int]) -> tuple[float, float, float]:
    """Return (total_reward, action_correct, answer_correct)."""
    act_ok = 1.0 if action == meta["optimal_action"] else 0.0
    ans_ok = 1.0 if pred_cls == meta["secret_cls"] else 0.0
    return act_ok + ans_ok, act_ok, ans_ok


# ---------------------------------------------------------------------------
# GPU 0: Inference Worker Process (PrimeRL vLLM Inkling-2 + KVSessionEditor)
# ---------------------------------------------------------------------------
def _inference_worker_main(gpu_id: str | int, model_dir_str: str, conn: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from safetensors.torch import load_file
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.plugins import load_general_plugins
    from vllm.sampling_params import RequestOutputKind

    from prime_rl.inference.patches import monkey_patch_kv_mutations_rpc
    from prime_rl.inference.vllm.kv_mutations.editor import KVSessionEditor
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp, MutationProgram, TurnSegment
    from prime_rl.inference.vllm.models.inkling2.plugin import register as register_inkling2
    from prime_rl.inference.vllm.worker.weight_transfer import (
        get_weight_model,
        load_weights_checkpoint_layerwise,
    )

    load_general_plugins()
    register_inkling2()
    monkey_patch_kv_mutations_rpc()

    # Keep vLLM plugin config active
    arch = "Inkling2ForConditionalGeneration"
    reg = ModelRegistry.models[arch]
    if hasattr(reg, "load_model_cls"):
        ModelRegistry.register_model(arch, reg.load_model_cls())

    gc.freeze()
    llm = LLM(
        model=model_dir_str,
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        dtype="bfloat16",
        block_size=64,
        max_model_len=512,
        gpu_memory_utilization=0.45,
        enforce_eager=True,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        max_num_seqs=32,
    )

    def _reload_weights(worker, ckpt_path: str) -> int:
        sd = load_file(ckpt_path, device="cpu")
        model = get_weight_model(worker.model_runner, "model")
        load_weights_checkpoint_layerwise(
            model, iter(sd.items()), worker.model_runner.model_config, worker.vllm_config
        )
        torch.cuda.synchronize()
        return len(sd)

    editor = KVSessionEditor(llm.llm_engine)
    unit_bs = math.lcm(*(m.block_size for m in editor.coordinator.single_type_managers))
    conn.send(
        {
            "status": "ready",
            "anatomy": editor.anatomy.summary_dict(),
            "unit_block_size": unit_bs,
            "free_blocks": editor.get_free_block_count(),
        }
    )

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "shutdown":
                conn.send({"status": "bye"})
                break

            if cmd == "sync_weights":
                t0 = time.perf_counter()
                ckpt_path = payload["ckpt_path"]
                counts = llm.collective_rpc(_reload_weights, args=(ckpt_path,))
                llm.llm_engine.engine_core.reset_prefix_cache()
                conn.send(
                    {
                        "status": "ok",
                        "loaded_tensors": counts[0],
                        "sync_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "free_blocks": editor.get_free_block_count(),
                    }
                )
                continue

            if cmd == "rollout_batch":
                t0 = time.perf_counter()
                step_idx = int(payload["step"])
                temperature = float(payload["temperature"])
                episodes = payload["episodes"]  # list of {req_id, prompt, meta, seed}
                free_before = editor.get_free_block_count()

                results_out = []
                mut_latencies: dict[str, list[float]] = {k: [] for k in ACTION_NAMES}

                def params(ep, turn):
                    return SamplingParams(
                        temperature=temperature, top_p=1.0, max_tokens=GEN_T1_LEN if turn else GEN_T0_LEN,
                        logprobs=1, detokenize=False, ignore_eos=True,
                        seed=int(ep["seed"]) + (100003 if turn else 0), output_kind=RequestOutputKind.DELTA,
                    )

                def run_batch(batch):
                    ids = [ep["req_id"] for ep in batch]
                    turns = []
                    with ExitStack() as stack:
                        for rid, ep in zip(ids, batch, strict=True):
                            stack.callback(editor.close_session, rid)
                            editor.start_session(rid, ep["prompt"], params(ep, 0), run=False)
                        first = editor.step_many_until_parked(ids)
                        for rid, ep in zip(ids, batch, strict=True):
                            res0 = first[rid]
                            assert res0.status == "WAITING_FOR_STREAMING_REQ", f"{rid}: turn 0 status={res0.status}"
                            # Snapshot each turn before eviction re-anchors the AuxOutput buffer.
                            t0_re = res0.routed_experts
                            if t0_re is None:
                                t0_re = editor.snapshot_routed_experts(rid, start_pos=0)
                            assert t0_re is not None, f"{rid}: missing Turn-0 routed_experts"
                            action = int(res0.generated_token_ids[0]) // 32
                            mut_ops = [MutationOp.from_dict(d) for d in action_to_mutation_ops(action)]
                            turns.append((ep, res0, t0_re, action, mut_ops))
                            for op in mut_ops:
                                mrec = editor.apply_mutation_op(rid, op)
                                mut_latencies[ACTION_NAMES[action]].append(float(mrec.elapsed_ms))
                        for rid, ep in zip(ids, batch, strict=True):
                            editor.continue_session(rid, T1_QUERY_DELTA, params(ep, 1), run=False)
                        second = editor.step_many_until_parked(ids)
                    return [(*turn, second[turn[0]["req_id"]]) for turn in turns]

                width = payload["rollout_batch_size"]
                batches = (episodes[i:i + width] for i in range(0, len(episodes), width))
                for ep, res0, t0_re, action, mut_ops, res1 in (item for batch in batches for item in run_batch(batch)):
                    rid = ep["req_id"]
                    prompt_t0 = ep["prompt"]
                    assert res1.routed_experts is not None, f"{rid}: missing Turn-1 routed_experts"
                    t1_re = res1.routed_experts
                    pred_cls = int(res1.generated_token_ids[0]) // (VOCAB_SIZE // NUM_CLASSES)
                    reward, act_ok, ans_ok = score_episode(action, pred_cls, ep["meta"])

                    seg0 = TurnSegment(
                        turn_idx=0,
                        input_token_ids=list(prompt_t0),
                        generated_token_ids=list(res0.generated_token_ids),
                        rollout_logprobs=[float(x) for x in res0.generated_logprobs],
                        dropped_trailing_token=True,
                        edits_after_turn=mut_ops,
                    )
                    seg1 = TurnSegment(
                        turn_idx=1,
                        input_token_ids=list(T1_QUERY_DELTA),
                        generated_token_ids=list(res1.generated_token_ids),
                        rollout_logprobs=[float(x) for x in res1.generated_logprobs],
                        dropped_trailing_token=True,
                        edits_after_turn=[],
                    )
                    prog = MutationProgram(rollout_id=rid, segments=[seg0, seg1])

                    n_comp_t0 = len(prompt_t0) + max(0, len(res0.generated_token_ids) - 1)
                    n_comp_t1 = len(T1_QUERY_DELTA) + max(0, len(res1.generated_token_ids) - 1)
                    stitched_re = np.concatenate(
                        [np.asarray(t0_re)[:n_comp_t0], np.asarray(t1_re)[-n_comp_t1:]], axis=0
                    ).astype(np.int16)

                    results_out.append(
                        {
                            "req_id": rid,
                            "group_id": ep["group_id"],
                            "program_json": prog.to_json(),
                            "routed_experts": stitched_re,
                            "action": action,
                            "pred_cls": pred_cls,
                            "reward": reward,
                            "act_ok": act_ok,
                            "ans_ok": ans_ok,
                            "regime": ep["meta"]["regime"],
                        }
                    )

                free_after = editor.get_free_block_count()
                conn.send(
                    {
                        "status": "ok",
                        "step": step_idx,
                        "results": results_out,
                        "rollout_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "free_blocks_before": free_before,
                        "free_blocks_after": free_after,
                        "block_leak": free_before - free_after,
                        "mut_latencies_ms": {
                            k: (round(float(np.mean(v)), 3) if v else 0.0) for k, v in mut_latencies.items()
                        },
                    }
                )
                continue

            raise ValueError(f"Unknown command {cmd!r}")
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()


# ---------------------------------------------------------------------------
# GPU 1: Trainer Process (Native PrimeRL Inkling2ForCausalLM + MVCC + R3 GRPO)
# ---------------------------------------------------------------------------
def _build_trainer_model(model_dir: Path, seed: int = 101) -> torch.nn.Module:
    from prime_rl.configs.components.trainer.model import TrainerModelConfig
    from prime_rl.trainer.model import get_model, resolve_auto_attn
    from prime_rl.trainer.models.fusions import apply_model_fusions
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head

    config = TrainerModelConfig(name=model_dir.as_posix(), compile=None, ac=None)
    resolve_auto_attn(config)
    model = get_model(config, dtype=torch.float32)
    apply_model_fusions(model, config.fusions.enabled)
    inject_prime_lm_head(model, chunk_size=config.fused_lm_head_token_chunk_size)
    model.to_empty(device="cuda")
    model.tie_weights()
    model.init_buffers_post_meta()

    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim < 2:
                param.fill_(1.0)
            elif name.endswith("sink_proj.weight"):
                param.normal_(0.0, 0.15)
            elif name.endswith("r_proj.weight"):
                param.normal_(0.0, 0.12)
            elif name.endswith("rel_logits_proj"):
                param.normal_(0.0, 0.20)
            elif name.endswith(("conv1d.weight", "static_weight")):
                param.normal_(0.0, 0.35)
            elif name.startswith("model.attn_res.") and param.ndim == 2:
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.02)
        for name, buf in model.named_buffers():
            if name.endswith("router.selection_bias"):
                buf.zero_()
    return model


def _export_hf_safetensors(model: torch.nn.Module, path: Path) -> None:
    """Convert native PrimeRL Inkling2 weights to HF format (BF16 wire dtype) for vLLM reload."""
    from safetensors.torch import save_file

    from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype

    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer
    params = {
        name: param.detach().to(resolve_wire_dtype(keep_in_fp32, name, torch.bfloat16))
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    sd = {name: params.get(name, tensor) for name, tensor in model.state_dict().items()}
    hf_sd = convert_state_dict_to_hf(model, sd)
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in hf_sd.items()}
    save_file(cpu_sd, path.as_posix())


def _smoke_test_http_kv_lab_rpc_route() -> dict[str, Any]:
    """Verify PrimeRL's FastAPI `/kv_lab_rpc` route in `prime_rl.inference.vllm.server`."""
    from prime_rl.inference.vllm.server import router

    paths = [getattr(r, "path", "") for r in router.routes]
    assert "/kv_lab_rpc" in paths, f"/kv_lab_rpc missing from prime_rl server router: {paths}"
    return {"registered_routes": paths, "has_kv_lab_rpc": True}


def _stop_inference_worker(process: mp.Process, conn: Any) -> None:
    """Also clean up when model construction or the initial weight sync fails."""
    if process.is_alive():
        with suppress(EOFError, BrokenPipeError, ConnectionResetError):
            conn.send(("shutdown", {}))
            if conn.poll(10):
                conn.recv()
    conn.close()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)


def run_step_b_grpo(
    *,
    num_steps: int = 64,
    group_size: int = 6,
    rollout_batch_size: int = 1,
    lr: float = 2.5e-4,
    temperature: float = 1.0,
    report_path: str | None = None,
) -> dict[str, Any]:
    if not 1 <= rollout_batch_size <= 32:
        raise ValueError("rollout_batch_size must fit the 32-session inference scheduler")
    t_total = time.perf_counter()
    route_check = _smoke_test_http_kv_lab_rpc_route()
    print(f"[Step B] Verified prime-rl server router has /kv_lab_rpc: {route_check['has_kv_lab_rpc']}")

    # Validate we have 2 GPUs visible
    assert torch.cuda.device_count() >= 2, f"Step B requires 2 GPUs, found {torch.cuda.device_count()}"

    cfg = make_step_b_inkling2_config()

    with tempfile.TemporaryDirectory(prefix="step_b_inkling2_grpo_") as tmp_str, ExitStack() as workers:
        tmp_dir = Path(tmp_str)
        model_dir = tmp_dir / "model"
        model_dir.mkdir()
        cfg.save_pretrained(model_dir)

        # Spawn GPU 0 inference worker BEFORE initializing CUDA in the parent (GPU 1 trainer)!
        # Respect Slurm's assigned CUDA_VISIBLE_DEVICES ordering (e.g., "2,3" -> worker gets "2").
        vis_gpus = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if g.strip()]
        inf_gpu_str = vis_gpus[0]
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        inf_proc = ctx.Process(target=_inference_worker_main, args=(inf_gpu_str, model_dir.as_posix(), child_conn))
        inf_proc.start()
        child_conn.close()  # Receive EOF if the child fails before the ready message.
        workers.callback(_stop_inference_worker, inf_proc, parent_conn)

        # Parent binds exclusively to GPU 1 for native PrimeRL Inkling2ForCausalLM training
        torch.cuda.set_device(1)
        print("[Step B] Building native PrimeRL Inkling2ForCausalLM (8L MoE) on GPU 1...")
        trainer_model = _build_trainer_model(model_dir, seed=101)
        # Keep FP32 master weights in optimizer & train in BF16 compute via autocast/cast (matches FSDP!)
        optimizer = torch.optim.AdamW(trainer_model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=lr * 0.15)

        from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram
        from prime_rl.trainer.model import forward
        from prime_rl.trainer.models.inkling2.mvcc import build_packed_mvcc_batch

        # Wait for GPU 0 vLLM inference worker
        ready_msg = parent_conn.recv()
        assert ready_msg["status"] == "ready"
        unit_bs = int(ready_msg["unit_block_size"])
        print(
            f"[Step B] GPU 0 vLLM Inkling-2 ready! anatomy={ready_msg['anatomy']['layer_counts_by_kind']}, "
            f"unit_bs={unit_bs}, free_blocks={ready_msg['free_blocks']}"
        )

        # Initial weight broadcast GPU 1 -> GPU 0
        ckpt_path = tmp_dir / "weights_live.safetensors"
        _export_hf_safetensors(trainer_model, ckpt_path)
        parent_conn.send(("sync_weights", {"ckpt_path": ckpt_path.as_posix()}))
        sync0 = parent_conn.recv()
        print(f"[Step B] Initial weight sync GPU1->GPU0: {sync0['loaded_tensors']} tensors in {sync0['sync_ms']} ms")

        rng = np.random.default_rng(2026)
        step_logs: list[dict[str, Any]] = []
        total_episodes = 0
        total_leaks = 0
        nan_steps = 0

        try:
            for step in range(num_steps):
                t_step = time.perf_counter()

                # Build 4 stratified prompts per step covering ALL 4 secret classes {0,1,2,3}
                # AND all 3 KV-mutation regimes (evict_blocks, evict_and_compact, scale_kv),
                # each rolled out `group_size` times (24 live multi-turn KV-mutated rollouts/step!).
                episodes_spec = []
                regimes_step = [0, 1, 2, step % 3]
                classes_step = rng.permutation(NUM_CLASSES).tolist()
                for group_idx, (regime, secret_cls) in enumerate(zip(regimes_step, classes_step)):
                    prompt, meta = make_prompt(rng, regime, int(secret_cls))
                    for g in range(group_size):
                        episodes_spec.append(
                            {
                                "req_id": f"s{step:02d}_p{group_idx}_r{regime}_c{secret_cls}_g{g}",
                                "group_id": group_idx,
                                "prompt": prompt,
                                "meta": meta,
                                "seed": int(step * 1000 + group_idx * 100 + g),
                            }
                        )

                # 1) Live multi-turn KV-mutated rollouts on GPU 0
                parent_conn.send(
                    (
                        "rollout_batch",
                        {
                            "step": step, "temperature": temperature, "episodes": episodes_spec,
                            "rollout_batch_size": rollout_batch_size,
                        },
                    )
                )
                roll_resp = parent_conn.recv()
                assert roll_resp["status"] == "ok"
                results = roll_resp["results"]
                total_episodes += len(results)
                total_leaks += int(roll_resp["block_leak"])
                assert roll_resp["block_leak"] == 0, f"Step {step}: KV block leak={roll_resp['block_leak']}"

                # 2) Compute GRPO group-normalized advantages per prompt group
                programs: list[MutationProgram] = []
                routed_list: list[torch.Tensor] = []
                adv_per_doc: list[float] = []
                rewards_all = [r["reward"] for r in results]
                act_acc_all = [r["act_ok"] for r in results]
                ans_acc_all = [r["ans_ok"] for r in results]
                action_counts = {name: 0 for name in ACTION_NAMES}

                by_group: dict[int, list[int]] = {}
                for idx, r in enumerate(results):
                    by_group.setdefault(r["group_id"], []).append(idx)
                    action_counts[ACTION_NAMES[r["action"]]] += 1

                adv_t0_by_idx = [0.0] * len(results)
                adv_t1_by_idx = [0.0] * len(results)
                for gid, idxs in by_group.items():
                    g_act = np.array([results[i]["act_ok"] for i in idxs], dtype=np.float32)
                    g_ans = np.array([results[i]["ans_ok"] for i in idxs], dtype=np.float32)
                    mean_act, std_act = float(g_act.mean()), float(g_act.std())
                    mean_ans, std_ans = float(g_ans.mean()), float(g_ans.std())
                    for i in idxs:
                        # Exact per-turn MT-GRPO causal credit assignment:
                        #   Turn 0: pure KV-mutation selection advantage (zero contamination from Turn-1 noise!)
                        #   Turn 1: pure post-mutation answer advantage (gradients backprop through MVCC mutated KV!)
                        adv_t0_by_idx[i] = float((results[i]["act_ok"] - mean_act) / (std_act + 1e-4)) if std_act > 1e-6 else 0.0
                        adv_t1_by_idx[i] = float((results[i]["ans_ok"] - mean_ans) / (std_ans + 1e-4)) if std_ans > 1e-6 else 0.0

                for idx, r in enumerate(results):
                    programs.append(MutationProgram.from_json(r["program_json"]))
                    routed_list.append(torch.from_numpy(r["routed_experts"]).long())
                    adv_per_doc.append((adv_t0_by_idx[idx], adv_t1_by_idx[idx]))

                # 3) Pack ALL 24 mutated multi-turn trajectories into ONE single-pass MVCC micro-batch!
                #    Run trainer in BF16 compute (cast copy of FP32 master weights, matching FSDP!)
                batch = build_packed_mvcc_batch(
                    programs, trainer_model.config, unit_block_size=unit_bs, device="cuda:1"
                )
                packed_re = torch.cat(routed_list, dim=0).unsqueeze(0).to("cuda:1", dtype=torch.int32)
                temp_tensor = torch.full_like(batch.input_ids, fill_value=temperature, dtype=torch.float32)

                # Build per-token advantage tensor [1, S] (only scored decision tokens get RL gradient;
                # parity is still measured over ALL generated tokens in batch.loss_mask!)
                adv_token = torch.zeros_like(batch.rollout_logprobs)
                decision_mask = torch.zeros_like(batch.loss_mask)
                for doc_idx, (a_t0, a_t1) in enumerate(adv_per_doc):
                    t0_s, t0_e, t0_g = batch.turn_spans[doc_idx][0]
                    t1_s, t1_e, t1_g = batch.turn_spans[doc_idx][1]
                    adv_token[0, t0_g] = 1.5 * a_t0
                    adv_token[0, t1_g] = a_t1
                    decision_mask[0, t0_g] = True
                    decision_mask[0, t1_g] = True

                # Save FP32 master copies and run BF16 forward/backward (exactly like PrimeRL FSDP!)
                master_params = {n: p.data.clone() for n, p in trainer_model.named_parameters()}
                with torch.no_grad():
                    for p in trainer_model.parameters():
                        p.data = p.data.bfloat16()

                # Diagnostic: compare naive flat (no MVCC, no R3) on the same batch (no grad)
                with torch.no_grad():
                    flat_pos = torch.cat([torch.arange(sl, device="cuda:1") for sl in batch.seq_lens.tolist()]).unsqueeze(0)
                    out_naive = forward(
                        trainer_model,
                        batch.input_ids,
                        flat_pos,
                        seq_lens=batch.seq_lens,
                        labels=batch.labels,
                        temperature=temp_tensor,
                        routed_experts=None,
                        mvcc_plan=None,
                    )
                    naive_diff = (out_naive["logprobs"][batch.loss_mask] - batch.rollout_logprobs[batch.loss_mask]).float()
                    naive_mean_abs = float(naive_diff.abs().mean().item())

                # Single-pass MVCC + R3 GRPO forward + backward
                optimizer.zero_grad(set_to_none=True)
                out = forward(
                    trainer_model,
                    batch.input_ids,
                    batch.position_ids,
                    seq_lens=batch.seq_lens,
                    labels=batch.labels,
                    temperature=temp_tensor,
                    routed_experts=packed_re,
                    mvcc_plan=batch.mvcc_plan,
                )
                trainer_lp_all = out["logprobs"][batch.loss_mask].float()
                rollout_lp_all = batch.rollout_logprobs[batch.loss_mask].float()
                log_ratio_all = trainer_lp_all - rollout_lp_all
                mvcc_mean_abs = float(log_ratio_all.abs().mean().item())
                mvcc_max_abs = float(log_ratio_all.abs().max().item())
                mismatch_kl = float((torch.expm1(log_ratio_all) - log_ratio_all).mean().item())

                if mvcc_max_abs > 0.05:
                    full_diff = (out["logprobs"][0].float() - batch.rollout_logprobs[0].float()).abs()
                    full_diff = torch.where(batch.loss_mask[0], full_diff, torch.zeros_like(full_diff))
                    worst_pos = int(full_diff.argmax().item())
                    worst_val = float(full_diff[worst_pos].item())
                    for di, spans in enumerate(batch.turn_spans):
                        for ti, (ts, te, tg) in enumerate(spans):
                            if ts <= worst_pos < te:
                                g0_idx = by_group[results[di]["group_id"]][0]
                                re_p_eq = bool(np.array_equal(results[di]["routed_experts"][:128], results[g0_idx]["routed_experts"][:128]))
                                re_s_eq = bool(np.array_equal(results[di]["routed_experts"][128:160], results[g0_idx]["routed_experts"][128:160]))
                                print(
                                    f"    [parity-outlier] step={step} doc={di} rid={results[di]['req_id']} "
                                    f"act={ACTION_NAMES[results[di]['action']]} turn={ti} rel_gen={worst_pos - tg} "
                                    f"|Δ|={worst_val:.4f} re_eq=({re_p_eq},{re_s_eq})"
                                )

                # GRPO / PPO-clipped importance-ratio policy loss on decision tokens
                trainer_lp = out["logprobs"][decision_mask].float()
                rollout_lp = batch.rollout_logprobs[decision_mask].float()
                adv_masked = adv_token[decision_mask].float()
                log_ratio = trainer_lp - rollout_lp
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
                clipped = torch.clamp(ratio, 0.8, 1.2)
                pg_loss = -torch.minimum(ratio * adv_masked, clipped * adv_masked).mean()
                entropy = out["entropy"][decision_mask].detach().float().mean()
                loss = pg_loss
                loss.backward()

                # Restore FP32 master params & cast BF16 grads -> FP32 for AdamW step
                has_nan = not torch.isfinite(loss).item()
                with torch.no_grad():
                    for n, p in trainer_model.named_parameters():
                        p.data = master_params[n]
                        if p.grad is not None:
                            p.grad = p.grad.float()
                            if not torch.isfinite(p.grad).all():
                                has_nan = True

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainer_model.parameters(), 1.0).item())
                if has_nan or not math.isfinite(grad_norm):
                    nan_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                else:
                    optimizer.step()
                    scheduler.step()

                # 4) Live weight sync GPU 1 -> GPU 0 via PrimeRL conversion + layerwise reload!
                _export_hf_safetensors(trainer_model, ckpt_path)
                parent_conn.send(("sync_weights", {"ckpt_path": ckpt_path.as_posix()}))
                sync_resp = parent_conn.recv()
                assert sync_resp["status"] == "ok"

                step_s = time.perf_counter() - t_step
                log_entry = {
                    "step": step,
                    "mean_reward": round(float(np.mean(rewards_all)), 4),
                    "action_acc": round(float(np.mean(act_acc_all)), 4),
                    "answer_acc": round(float(np.mean(ans_acc_all)), 4),
                    "loss": round(float(loss.item()), 5),
                    "entropy": round(float(entropy.item()), 4),
                    "grad_norm": round(grad_norm, 4),
                    "mvcc_r3_mean_abs_diff": round(mvcc_mean_abs, 6),
                    "mvcc_r3_max_abs_diff": round(mvcc_max_abs, 6),
                    "mvcc_r3_mismatch_kl": float(mismatch_kl),
                    "naive_flat_mean_abs_diff": round(naive_mean_abs, 5),
                    "parity_improvement_x": round(naive_mean_abs / max(mvcc_mean_abs, 1e-8), 1),
                    "action_counts": action_counts,
                    "mut_latencies_ms": roll_resp["mut_latencies_ms"],
                    "rollout_ms": roll_resp["rollout_ms"],
                    "sync_ms": sync_resp["sync_ms"],
                    "step_s": round(step_s, 2),
                    "block_leak": roll_resp["block_leak"],
                    "plan_meta": batch.mvcc_plan.metadata,
                }
                step_logs.append(log_entry)
                print(
                    f"  [Step {step:02d}/{num_steps-1}] "
                    f"rew={log_entry['mean_reward']:.3f}/2.00 | "
                    f"act_acc={log_entry['action_acc']*100:5.1f}% | "
                    f"ans_acc={log_entry['answer_acc']*100:5.1f}% | "
                    f"MVCC+R3 |Δ|={mvcc_mean_abs:.5f} (KL={mismatch_kl:.2e}) vs naive={naive_mean_abs:.4f} ({log_entry['parity_improvement_x']:.0f}x) | "
                    f"acts={action_counts} | "
                    f"sync={sync_resp['sync_ms']:.0f}ms | {step_s:.1f}s"
                )
        finally:
            workers.close()

    # Use a 6-step window (exact 2x period of the 3-regime rotation) for unbiased final metrics
    win = min(6, len(step_logs))
    first_rew = float(np.mean([s["mean_reward"] for s in step_logs[:win]]))
    last_rew = float(np.mean([s["mean_reward"] for s in step_logs[-win:]]))
    first_act = float(np.mean([s["action_acc"] for s in step_logs[:win]]))
    last_act = float(np.mean([s["action_acc"] for s in step_logs[-win:]]))
    first_ans = float(np.mean([s["answer_acc"] for s in step_logs[:win]]))
    last_ans = float(np.mean([s["answer_acc"] for s in step_logs[-win:]]))
    avg_mvcc_diff = float(np.mean([s["mvcc_r3_mean_abs_diff"] for s in step_logs]))
    max_mvcc_diff_step = float(np.max([s["mvcc_r3_mean_abs_diff"] for s in step_logs]))
    avg_naive_diff = float(np.mean([s["naive_flat_mean_abs_diff"] for s in step_logs]))
    avg_kl = float(np.mean([s["mvcc_r3_mismatch_kl"] for s in step_logs]))

    # Report every failed gate and never write a success before evaluating them.
    checks = [
        (total_leaks == 0, f"KV block leak detected: {total_leaks}"),
        (nan_steps == 0, f"NaN gradient steps detected: {nan_steps}"),
        (avg_mvcc_diff < 0.015, f"MVCC+R3 mean|Δ| too high across RL run: {avg_mvcc_diff}"),
        (last_rew > first_rew + 0.8, f"Reward did not climb cleanly: {first_rew:.3f} -> {last_rew:.3f}"),
        (last_act > 0.85, f"KV-action accuracy did not converge: {last_act:.3f}"),
        (last_ans > 0.70, f"Turn-1 post-mutation answer accuracy did not climb: {first_ans:.3f} -> {last_ans:.3f}"),
    ]
    failed_gates = [message for passed, message in checks if not passed]
    summary = {
        "status": "FAILED" if failed_gates else "PASSED",
        "failed_gates": failed_gates,
        "elapsed_s": round(time.perf_counter() - t_total, 2),
        "num_steps": num_steps,
        "episodes_per_step": 4 * group_size,
        "rollout_batch_size": rollout_batch_size,
        "total_mutated_episodes": total_episodes,
        "total_kv_block_leaks": total_leaks,
        "nan_steps": nan_steps,
        "eval_window_steps": win,
        "reward_first_win": round(first_rew, 4),
        "reward_last_win": round(last_rew, 4),
        "reward_gain": round(last_rew - first_rew, 4),
        "action_acc_first_win": round(first_act, 4),
        "action_acc_last_win": round(last_act, 4),
        "answer_acc_first_win": round(first_ans, 4),
        "answer_acc_last_win": round(last_ans, 4),
        "avg_mvcc_r3_mean_abs_diff": round(avg_mvcc_diff, 6),
        "max_step_mvcc_r3_mean_abs_diff": round(max_mvcc_diff_step, 6),
        "avg_mvcc_r3_mismatch_kl": avg_kl,
        "avg_naive_flat_mean_abs_diff": round(avg_naive_diff, 5),
        "avg_parity_improvement_x": round(avg_naive_diff / max(avg_mvcc_diff, 1e-8), 1),
        "http_route_check": route_check,
        "steps": step_logs,
    }

    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(summary, indent=2))
        print(f"[Step B] Saved full GRPO report to {report_path}")

    if failed_gates:
        raise AssertionError(" | ".join(failed_gates))

    print("\n=== STEP B NATIVE INKLING-2 CLOSED-LOOP 2x H100 GRPO SUMMARY ===")
    print(f"  Reward:          {first_rew:.3f} -> {last_rew:.3f} / 2.00 (+{last_rew - first_rew:.3f})")
    print(f"  KV-Action Acc:   {first_act*100:.1f}% -> {last_act*100:.1f}%")
    print(f"  Turn-1 Ans Acc:  {first_ans*100:.1f}% -> {last_ans*100:.1f}%")
    print(f"  MVCC+R3 |Δlogp|: {avg_mvcc_diff:.5f} (KL={avg_kl:.2e}) vs Naive={avg_naive_diff:.4f} ({summary['avg_parity_improvement_x']:.1f}x better!)")
    print(f"  Total Episodes:  {total_episodes} | KV Leaks: {total_leaks} | NaN Steps: {nan_steps}")
    return summary


if __name__ == "__main__":
    out_path = os.environ.get(
        "STEP_B_REPORT_PATH",
        "results/step_b_inkling2_grpo_report.json",
    )
    run_step_b_grpo(
        num_steps=int(os.environ.get("STEP_B_STEPS", "64")),
        group_size=int(os.environ.get("STEP_B_GROUP_SIZE", "6")),
        rollout_batch_size=int(os.environ.get("STEP_B_ROLLOUT_BATCH_SIZE", "1")),
        lr=float(os.environ.get("STEP_B_LR", "2.5e-4")),
        report_path=out_path,
    )
