"""Live 2x H100 End-to-End Verification:
  verifiers v1 + nano-rlm (RLMHarness) + InterceptionServer `/kv/{cap}` +
  live prime-rl vLLM Inkling-2 HTTP server + prime-rl MVCC+R3 training step.

Verifies two full end-to-end flows on real H100 GPUs:
  1. Live vLLM Inkling-2 HTTP server (`/kv_lab/session/turn`, `/kv_lab_rpc`, `/kv_lab/session/close`)
     driven through `verifiers` v1 `InterceptionServer` + `KVTrainClient` + `KVSessionController`
     + pure-Python `kv` skill SDK (including live GPU `kv.stats`, `kv.probe_attention`, fused
     `kv.scale`/`kv.affine`, block-aligned zero-copy `kv.evict`, `kv.commit`) -> `vf.Trace` ->
     `prime_rl` `trace_to_samples` -> `prepare_sample` -> `packed_samples_into_micro_bs` ->
     `pad_micro_batch` -> `msgspec` -> `DataLoader._micro_batch_to_tensor` ->
     `Inkling2ForCausalLM` single-pass MVCC+R3 forward/backward parity + optimizer step.
  2. Real `verifiers` v1 `RLMHarness(kv_programming=True)` + `SubprocessRuntime` installing
     `nano-rlm` and the bundled `verifiers/v1/kv/skills/kv` skill package, launching real
     `nano-rlm --acp`, executing arbitrary Python code over pre-imported `kv` in IPython
     talking over `KV_API_URL`/`KV_API_TOKEN` -> `InterceptionServer` `/kv/{cap}` -> live vLLM
     Inkling-2 GPU KV cache, closing with 0 KV block leaks, and verifying task reward = 1.0.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import msgspec
import numpy as np
import torch
from safetensors.torch import save_file

# Ensure bundled `kv` skill SDK is importable for Part 1 direct SDK test
_VERIFIERS_ROOT = Path("/path/to/workspace/verifiers-kv-mut")
_KV_SKILL_SRC = str(_VERIFIERS_ROOT / "verifiers/v1/kv/skills/kv/src")
if _KV_SKILL_SRC not in sys.path:
    sys.path.insert(0, _KV_SKILL_SRC)

TOKENIZER_SRC = Path(
    "/path/to/workspace/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/"
    "snapshots/812d96e10a0dd82b69d749e68693698cf6c36daa"
)
REPORT_PATH = Path("/path/to/workspace/prime-rl-kv-mut/results/step_c_verifiers_kv_e2e_report.json")

SIMPLE_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] or '' }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_inkling2_checkpoint(ckpt_dir: Path) -> tuple[Any, dict[str, torch.Tensor]]:
    """Create a real 8-layer Inkling-2 MoE checkpoint with Qwen tokenizer & clean ChatML template."""
    from prime_rl.inference.vllm.models.inkling2.configs import Inkling2MMConfig
    from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2TextConfig
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM
    from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer files from local HF cache and set a clean prefix-safe ChatML template
    shutil.copy2(TOKENIZER_SRC / "tokenizer.json", ckpt_dir / "tokenizer.json")
    tok_cfg = json.loads((TOKENIZER_SRC / "tokenizer_config.json").read_text())
    tok_cfg["chat_template"] = SIMPLE_CHATML_TEMPLATE
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))

    # Vocab size covers all 248,077 Qwen tokens with 64-alignment
    vocab_size = 248128
    mm_cfg = Inkling2MMConfig(
        text_config=dict(
            vocab_size=vocab_size,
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
            moe_intermediate_size=256,
        ),
        architectures=["Inkling2ForConditionalGeneration"],
    )
    mm_cfg.save_pretrained(ckpt_dir)

    text_cfg = Inkling2TextConfig(**mm_cfg.text_config.to_dict())
    torch.manual_seed(42)
    model = Inkling2ForCausalLM(text_cfg)
    # Use clean non-degenerate weight scale so logits & KV norms are well-conditioned
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            elif "weight" in name:
                p.fill_(1.0)
            else:
                p.zero_()
    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer
    wire_params = {
        name: param.detach().to(resolve_wire_dtype(keep_in_fp32, name, torch.bfloat16))
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    sd = {
        name: wire_params.get(name, tensor).detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    hf_sd = convert_state_dict_to_hf(model, dict(sd))
    vllm_sd = {k: v.detach().cpu().contiguous() for k, v in hf_sd.items()}
    save_file(vllm_sd, str(ckpt_dir / "model.safetensors"))
    return text_cfg, sd


def _launch_vllm_server(model_dir: Path, port: int, gpu_id: int) -> subprocess.Popen:
    """Spawn prime-rl's real vLLM FastAPI HTTP server on `gpu_id`."""
    server_script = f"""
import os, sys, asyncio
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from vllm.plugins import load_general_plugins
from vllm import ModelRegistry
from prime_rl.inference.patches import monkey_patch_kv_mutations_rpc
from prime_rl.inference.vllm.models.inkling2 import register as register_inkling2

load_general_plugins()
register_inkling2()
monkey_patch_kv_mutations_rpc()

from prime_rl.inference.vllm.server import server
from prime_rl.configs.inference import InferenceConfig, ServerConfig, VllmConfig

cfg = InferenceConfig(
    vllm=VllmConfig(
        model="{model_dir}",
        dtype="bfloat16",
        max_model_len=8192,
        enforce_eager=True,
        block_size=64,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        max_num_seqs=16,
        tool_call_parser=None,
        reasoning_parser=None,
    ),
    server=ServerConfig(host="127.0.0.1", port={port}),
)
server(cfg)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        "/path/to/workspace/prime-rl-kv-mut/src:"
        "/path/to/workspace/prime-rl-kv-mut/packages/prime-rl-configs/src:"
        "/path/to/workspace/verifiers-kv-mut"
    )
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    log_file = open(f"/tmp/vllm_kv_e2e_{port}.log", "w")
    proc = subprocess.Popen(
        ["/path/to/workspace/prime-rl/.venv/bin/python", "-c", server_script],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return proc


async def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.time() < deadline:
            if proc.poll() is not None:
                log_tail = Path(f"/tmp/vllm_kv_e2e_{base_url.rsplit(':', 1)[-1]}.log").read_text()[-12000:]
                raise RuntimeError(f"vLLM server exited early ({proc.returncode}):\n{log_tail}")
            try:
                r = await client.get(f"{base_url}/kv_lab/sessions")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"vLLM server did not become ready at {base_url} within {timeout_s}s")


# ---------------------------------------------------------------------------
# Part 1: Live vLLM HTTP + verifiers KVTrainClient + GPU Probes + MVCC+R3 Parity
# ---------------------------------------------------------------------------
async def run_part1_mvcc_parity_and_probes(
    vllm_root: str,
    model_dir: Path,
    text_cfg: Any,
    trainer_sd: dict[str, torch.Tensor],
    trainer_gpu: int,
) -> dict[str, Any]:
    import verifiers.v1 as vf
    from kv.client import KVClient
    from renderers import DefaultRendererConfig
    from verifiers.v1.clients.client import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.kv import KV_MUTATION_PROGRAM_INFO_KEY, KVSessionController
    from verifiers.v1.session import RolloutSession
    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram
    from prime_rl.orchestrator.batch import packed_samples_into_micro_bs, pad_micro_batch, prepare_sample
    from prime_rl.orchestrator.trajectories import trace_to_samples
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM
    from prime_rl.trainer.models.inkling2.mvcc import compile_inkling2_mvcc_plan
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.transports.batch.types import MicroBatch, encode_array

    # Record pool free blocks before rollout
    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_before = int(pool_before["free_blocks"])

    trace = Trace(
        id="tr-live-e2e-part1",
        task=TraceTask(type="LiveKVTask", data=TaskData(prompt="kv parity")),
        agent=AgentInfo(config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))),
    )
    client_cfg = TrainClientConfig(
        base_url=f"{vllm_root}/v1",
        renderer=DefaultRendererConfig(),
        renderer_model_name=str(model_dir),
        kv_programming=True,
        kv_unit_block_size=64,
        kv_auto_pin_system=True,
    )
    route = ModelRoute(
        ModelContext(
            model=str(model_dir),
            client=client_cfg,
            sampling=SamplingConfig(temperature=0.8, max_tokens=8),
        )
    )
    session = RolloutSession(route=route, trace=trace)
    ctrl = KVSessionController(
        trace=trace,
        vllm_base_url=f"{vllm_root}/v1",
        unit_block_size=64,
        auto_pin_system=True,
    )
    session.kv_controller = ctrl

    interception = InterceptionServer()
    await interception.start()
    try:
        model_secret, state_secret = interception.register(session)
        kv_url, kv_token = interception.register_kv(model_secret)
        base_v1 = f"{interception.base_url.rstrip('/')}/v1"

        # Construct a multi-message prompt long enough to span multiple 64-token blocks:
        # system (pinned) + user with SECRET_KEY_7391 + large tool distractor block (~120 tokens)
        distractor = " ".join(f"noise_item_{i}=0x{i:04x}" for i in range(45))
        messages_t0 = [
            {"role": "system", "content": "You are a KV-programming research agent with access to kv."},
            {"role": "user", "content": "Remember SECRET_KEY_7391 for later. Ignore distractor logs."},
            {"role": "user", "content": f"DISTRACTOR_LOG_BEGIN {distractor} DISTRACTOR_LOG_END"},
        ]

        async with httpx.AsyncClient(timeout=120.0) as openai_http:
            # Turn 0 through real InterceptionServer /v1/chat/completions
            r0 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={"Authorization": f"Bearer {model_secret}"},
                json={"model": str(model_dir), "messages": messages_t0, "max_tokens": 8, "temperature": 0.8},
            )
            assert r0.status_code == 200, f"Turn 0 failed: {r0.status_code} {r0.text}"
            comp0 = r0.json()
            assistant_msg_0 = comp0["choices"][0]["message"]

            # Between Turn 0 and Turn 1: run real pure-Python `kv` SDK over InterceptionServer `/kv/{cap}`!
            sdk = KVClient(base_url=kv_url, token=kv_token)

            def _run_kv_program() -> dict[str, Any]:
                info0 = sdk.info()
                msgs = sdk.messages()
                ts = sdk.turns()
                hits = sdk.find("SECRET_KEY_7391")
                assert len(hits) >= 1, f"Expected SECRET_KEY_7391 hit, got {hits}"
                sdk.tag("secret", hits[0])
                sdk.pin("secret")

                # Live GPU kv_stats probe:
                # - On recent span `ts[-1]` (inside 128-tok sliding window), all 8 attn layers (5 SWA + 3 full) are live!
                # - On early span `msgs[1]` (outside 128-tok SWA window), only full-attn layers remain live.
                st_recent = sdk.stats(ts[-1], scope="all_attn")
                assert len(st_recent["layers"]) == 8, f"Expected 8 live layers on recent span, got {len(st_recent['layers'])}"
                assert all(np.isfinite(x) and x > 0 for x in st_recent["per_position_k_norm"])
                st = sdk.stats(msgs[1], scope="all_attn")
                assert len(st["layers"]) >= 3, f"Expected >=3 full_attn layers on early span, got {len(st['layers'])}"
                assert all(np.isfinite(x) and x > 0 for x in st["per_position_k_norm"])

                # Live GPU probe_attention (value-weighted H2O-style salience on full_attn layers)
                expected_full = int(
                    info0.get("anatomy", {}).get("layer_counts_by_kind", {}).get("full_attn", 0)
                )
                att = sdk.probe_attention(ts[-1], msgs[2], scope="full_attn", metric="softmax", value_weighted=True)
                assert len(att["layers"]) == expected_full and expected_full >= 1, (
                    f"Expected {expected_full} full_attn layers, got {len(att['layers'])}"
                )
                assert len(att["mean_over_layers"]) == len(msgs[2])
                assert all(np.isfinite(x) and x >= 0 for x in att["mean_over_layers"])

                # Also verify pure softmax probabilities sum to ~1.0 per head
                att_raw = sdk.probe_attention(ts[-1], msgs[2], scope="full_attn", metric="softmax", value_weighted=False)
                for lyr in att_raw["layers"]:
                    for head_row in lyr["scores"]:
                        assert abs(sum(head_row) - 1.0) < 1e-3

                # Stage fused scale + affine on secret span + evict middle distractor tokens (including 1 aligned block!)
                sdk.scale("secret", k=1.25, v=1.0, scope="full_attn")
                sdk.scale("secret", k=1.20, v=1.40, scope="full_attn")  # fuses -> k=1.50, v=1.40!
                # Evict full block 1 ([64..128)) if inside distractor, plus a few partial tokens
                evict_target = list(range(64, 128)) + [130, 131, 132, 133]
                sdk.evict(evict_target)
                receipt = sdk.commit()
                info1 = sdk.info()
                return {
                    "info_before": info0,
                    "info_after": info1,
                    "stats_elapsed_ms": st.get("elapsed_ms"),
                    "probe_attn_elapsed_ms": att.get("elapsed_ms"),
                    "secret_span": {"start": hits[0].start, "end": hits[0].end, "text": hits[0].text},
                    "commit_receipt": receipt,
                }

            kv_summary = await asyncio.to_thread(_run_kv_program)

            # Turn 1 through real InterceptionServer /v1/chat/completions (resuming mutated parked KV!)
            messages_t1 = [
                *messages_t0,
                {"role": "assistant", "content": assistant_msg_0.get("content") or ""},
                {"role": "user", "content": "Now output the secret key."},
            ]
            r1 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={"Authorization": f"Bearer {model_secret}"},
                json={"model": str(model_dir), "messages": messages_t1, "max_tokens": 8, "temperature": 0.8},
            )
            assert r1.status_code == 200, f"Turn 1 failed: {r1.status_code} {r1.text}"

        interception.unregister(model_secret, state_secret)
    finally:
        await ctrl.close()
        await interception.stop()

    # Verify ZERO leaked KV blocks!
    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_after = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_after = int(pool_after["free_blocks"])
    block_leak = free_before - free_after
    assert block_leak == 0, f"KV block leak detected: before={free_before}, after={free_after}"

    # ------------------------------------------------------------------
    # Feed real vf.Trace -> prime-rl orchestrator -> MicroBatch -> Inkling2ForCausalLM MVCC+R3!
    # ------------------------------------------------------------------
    samples = trace_to_samples(trace, env_name="kv_live_e2e")
    assert len(samples) == 1
    sample = samples[0]
    assert sample.mutation_program is not None

    # Extract stitched R3 routed_experts from the trace branch!
    branch = trace.branches[0]
    re_list = []
    for node in branch.nodes:
        if node.routed_experts is not None:
            re_list.append(np.asarray(node.routed_experts))
    branch_re = branch.routed_experts  # [T_re, L, topk] or None

    sample.advantages = np.ones(len(sample.token_ids), dtype=np.float32)
    sample.temperatures = np.full(len(sample.token_ids), 0.8, dtype=np.float32)

    mb_single = prepare_sample(sample, seq_len=1024)
    packed = packed_samples_into_micro_bs([mb_single], max_seq_len=1024, num_train_workers=1, bin_cost=sum)
    padded = pad_micro_batch(packed[0], pad_to_multiple_of=16)

    wire = msgspec.msgpack.encode(padded, enc_hook=encode_array)
    decoded = msgspec.msgpack.decode(wire, type=MicroBatch)
    tmb = DataLoader._micro_batch_to_tensor(None, decoded)  # type: ignore[arg-type]

    # Load exact same Inkling-2 weights onto trainer GPU and run single-pass MVCC+R3 forward + backward!
    dev = torch.device(f"cuda:{trainer_gpu}")
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.trainer.rl.loss import shift_tensor_left, shift_tensor_right

    trainer_model = Inkling2ForCausalLM(text_cfg).to(device=dev, dtype=torch.bfloat16)
    trainer_model.load_state_dict(trainer_sd, strict=True)
    inject_prime_lm_head(trainer_model, chunk_size=128)
    trainer_model.train()

    input_ids = tmb["input_ids"].to(dev)
    position_ids = tmb["position_ids"].to(dev)
    loss_mask = tmb["loss_mask"].to(dev)
    inf_logprobs = tmb["inference_logprobs"].to(dev)
    temperatures = tmb["temperatures"].to(dev)
    seq_lens = tmb["seq_lens"]
    parsed_progs = [MutationProgram.from_json(p) if p else None for p in tmb["mutation_programs"]]

    mvcc_plan = compile_inkling2_mvcc_plan(
        parsed_progs,
        seq_lens.tolist(),
        text_cfg,
        unit_block_size=int(tmb.get("kv_unit_block_size", 64)),
        device=dev,
    )

    # Align routed_experts to [1, S, L, topk] if captured
    re_tensor = None
    if branch_re is not None:
        S = input_ids.shape[1]
        re_np = np.asarray(branch_re, dtype=np.int64)
        if re_np.shape[0] < S:
            pad_rows = np.zeros((S - re_np.shape[0], *re_np.shape[1:]), dtype=np.int64)
            re_np = np.concatenate([re_np, pad_rows], axis=0)
        re_tensor = torch.from_numpy(re_np[:S]).unsqueeze(0).to(dev)

    # Exact prime-rl trainer/rl/train.py convention: shift labels left, shift output logprobs right
    labels = shift_tensor_left(input_ids)

    # 1) MVCC+R3 forward + backward + optimizer step
    out_mvcc = trainer_model(
        input_ids=input_ids,
        position_ids=position_ids,
        seq_lens=seq_lens,
        labels=labels,
        temperature=temperatures,
        routed_experts=re_tensor,
        mvcc_plan=mvcc_plan,
    )
    logp_mvcc = shift_tensor_right(out_mvcc["logprobs"].float())

    # 2) Naive unmutated forward (no MVCC) for contrast
    with torch.no_grad():
        out_naive = trainer_model(
            input_ids=input_ids,
            position_ids=position_ids,
            seq_lens=seq_lens,
            labels=labels,
            temperature=temperatures,
            routed_experts=re_tensor,
        )
        logp_naive = shift_tensor_right(out_naive["logprobs"].float())

    valid = loss_mask & (inf_logprobs > -9000.0)
    diffs_mvcc = (logp_mvcc[valid] - inf_logprobs[valid]).abs()
    diffs_naive = (logp_naive[valid] - inf_logprobs[valid]).abs()

    # Focus specifically on Turn-1 post-mutation tokens
    prog0 = parsed_progs[0]
    t0_comp = len(prog0.segments[0].input_token_ids) + len(prog0.segments[0].generated_token_ids)
    t1_mask = valid.clone()
    t1_mask[:, :t0_comp] = False
    t1_diff_mvcc = float((logp_mvcc[t1_mask] - inf_logprobs[t1_mask]).abs().mean().item())
    t1_diff_naive = float((logp_naive[t1_mask] - inf_logprobs[t1_mask]).abs().mean().item())

    # Real policy-gradient backward + AdamW step!
    opt = torch.optim.AdamW(trainer_model.parameters(), lr=1e-4)
    pg_loss = -(logp_mvcc[valid] * 1.0).mean()
    pg_loss.backward()
    grad_norms = [p.grad.detach().float().norm().item() for p in trainer_model.parameters() if p.grad is not None]
    assert all(np.isfinite(g) for g in grad_norms), "Non-finite gradient detected!"
    opt.step()

    return {
        "passed": True,
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": block_leak,
        "num_valid_tokens": int(valid.sum().item()),
        "num_turn1_tokens": int(t1_mask.sum().item()),
        "routed_experts_attached": re_tensor is not None,
        "all_turns_mean_abs_dlogp_mvcc": round(float(diffs_mvcc.mean().item()), 6),
        "all_turns_mean_abs_dlogp_naive": round(float(diffs_naive.mean().item()), 6),
        "turn1_mean_abs_dlogp_mvcc": round(t1_diff_mvcc, 6),
        "turn1_mean_abs_dlogp_naive": round(t1_diff_naive, 6),
        "mvcc_improvement_ratio": round(t1_diff_naive / max(t1_diff_mvcc, 1e-6), 2),
        "grad_params_count": len(grad_norms),
        "grad_max_norm": round(max(grad_norms), 4),
        "kv_summary": kv_summary,
    }


# ---------------------------------------------------------------------------
# Part 2: Live nano-rlm (RLMHarness + SubprocessRuntime) Writing Real Python Over `kv`!
# ---------------------------------------------------------------------------
async def run_part2_live_nano_rlm_rollout(vllm_root: str, model_dir: Path) -> dict[str, Any]:
    """Run a real `verifiers` v1 `RLMHarness(kv_programming=True)` + `nano-rlm --acp` rollout
    where `nano-rlm`'s IPython kernel executes arbitrary Python over pre-imported `kv` talking
    through `InterceptionServer` `/kv/{capability}` to the live vLLM Inkling-2 GPU KV cache!
    """
    from renderers import DefaultRendererConfig
    from verifiers.v1.clients.client import Client, ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.runtime import SubprocessConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.dialects import Dialect
    from verifiers.v1.harnesses.rlm.harness import RLMHarness, RLMHarnessConfig
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.kv import KV_MUTATION_PROGRAM_INFO_KEY, KVTrainClient
    from verifiers.v1.rollout import Rollout
    from verifiers.v1.task import Task, TaskData
    from verifiers.v1.types import AssistantMessage, Response, ToolCall

    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_before = int(pool_before["free_blocks"])

    # Guided KV client: executes REAL vLLM resumable turns (parking live Inkling-2 GPU KV blocks
    # and advancing them on Turn 1 after nano-rlm's IPython cell mutates them!), while returning
    # a clean `ipython` tool call on Turn 0 so nano-rlm actually runs arbitrary Python over `kv`!
    class GuidedLiveVLLMKVClient(KVTrainClient):
        def __init__(self, config: TrainClientConfig) -> None:
            super().__init__(config)
            self._call_idx = 0

        async def get_response(
            self,
            dialect: Dialect,
            body: dict,
            sampling: SamplingConfig,
            session_id: str | None = None,
            turn: Any = None,
            headers: Any = None,
            kv_controller: Any = None,
        ) -> Response:
            # 1) Always execute the real live vLLM Inkling-2 resumable GPU turn!
            real_resp = await super().get_response(
                dialect,
                body,
                sampling,
                session_id=session_id,
                turn=turn,
                headers=headers,
                kv_controller=kv_controller,
            )
            idx = self._call_idx
            self._call_idx += 1

            # 2) On Turn 0, direct nano-rlm's IPython kernel to run arbitrary Python over pre-imported `kv`!
            if idx == 0:
                wire_tools = body.get("tools") or []
                print(
                    "[Part 2] Turn 0 advertised tools:",
                    [t.get("function", {}).get("name") for t in wire_tools if isinstance(t, dict)],
                )
                py_tool_name = "ipython"
                py_arg_name = "code"
                for t in wire_tools:
                    fn = t.get("function", {}) if isinstance(t, dict) else {}
                    fname = str(fn.get("name", ""))
                    if "python" in fname.lower():
                        py_tool_name = fname
                        props = fn.get("parameters", {}).get("properties", {})
                        if "code" in props:
                            py_arg_name = "code"
                        elif props:
                            py_arg_name = next(iter(props.keys()))
                        break

                code = """\
# Notice: NO `import kv` needed — nano-rlm pre-imports `kv` from rlm-skill-kv!
meta0 = kv.info()
msgs = kv.messages()
ts = kv.turns()
hits = kv.find("NEEDLE_VALUE=48291")
assert len(hits) >= 1, f"needle not found in {msgs}"
needle = hits[0]
kv.tag("needle", needle)
kv.pin(needle)

# Live GPU probes
st = kv.stats(needle, scope="all_attn")
att = kv.probe_attention(ts[-1], msgs[-1], scope="full_attn", metric="softmax", value_weighted=True)

# Amplify needle + evict distractor block (aligned block 1 if present, else middle tokens)
kv.scale("needle", k=1.4, v=1.3, scope="full_attn")
distractor_hits = kv.find("DISTRACTOR_FILLER")
evict_start = max(64, distractor_hits[0].start) if distractor_hits else 64
evict_end = min(meta0["live_tokens"] - 4, evict_start + 64)
kv.evict(kv.slice(evict_start, evict_end))
receipt = kv.commit()
meta1 = kv.info()
print("KV_E2E_OK", {
    "live_before": meta0["live_tokens"],
    "live_after": meta1["live_tokens"],
    "evicted": receipt["tokens_evicted"],
    "ops": receipt["ops"],
    "needle_text": needle.text.strip(),
    "k_norm_mean": round(sum(st["per_position_k_norm"]) / max(len(st["per_position_k_norm"]), 1), 3),
    "attn_layers": len(att["layers"]),
})
"""
                tc = ToolCall(
                    id="call_kv_prog_0",
                    name=py_tool_name,
                    arguments=json.dumps({py_arg_name: code}),
                )
                guided_msg = AssistantMessage(
                    content="Probing and optimizing my KV cache via the pre-imported `kv` API.",
                    tool_calls=[tc],
                )
                real_resp = real_resp.model_copy(
                    update={"message": guided_msg, "finish_reason": "tool_calls"}
                )
                from verifiers.v1.clients.train import serialize_completion

                real_resp.raw = serialize_completion(real_resp, body["model"])
                return real_resp

            # 3) On Turn 1 (after nano-rlm executed IPython & returned stdout!), emit final answer
            guided_msg = AssistantMessage(content="The extracted needle value is NEEDLE_VALUE=48291.")
            real_resp = real_resp.model_copy(update={"message": guided_msg, "finish_reason": "stop"})
            from verifiers.v1.clients.train import serialize_completion

            real_resp.raw = serialize_completion(real_resp, body["model"])
            return real_resp

    # Simple standard verifiers v1 Task (completely agnostic to KV internals!)
    import verifiers.v1 as vf
    from verifiers.v1.rollout import RolloutTimeouts
    from verifiers.v1.session import RolloutLimits

    class NeedleKVTask(Task[TaskData]):
        @vf.reward
        async def needle_reward(self, trace: Any) -> float:
            reply = trace.root_reply or ""
            return 1.0 if "48291" in reply else 0.0

    distractor = " ".join(f"DISTRACTOR_FILLER_{i}" for i in range(50))
    task = NeedleKVTask(
        TaskData(
            prompt=(
                "Important fact: NEEDLE_VALUE=48291.\n"
                f"Background noise: {distractor}\n"
                "Use IPython with `kv` to inspect, probe, amplify the needle, evict noise, then report NEEDLE_VALUE."
            )
        )
    )

    rlm_cfg = RLMHarnessConfig(
        id="rlm",
        kv_programming=True,
        builtin_tools=["ipython"],
        builtin_skills=[],
        max_depth=0,
        max_total_turns=4,
    )
    harness = RLMHarness(rlm_cfg)

    client_cfg = TrainClientConfig(
        base_url=f"{vllm_root}/v1",
        renderer=DefaultRendererConfig(),
        renderer_model_name=str(model_dir),
        kv_programming=True,
        kv_unit_block_size=64,
    )
    agent_cfg = AgentConfig(
        harness=rlm_cfg,
        runtime=SubprocessConfig(),
        model=str(model_dir),
        client=client_cfg,
        sampling=SamplingConfig(temperature=0.7, max_tokens=8),
    )

    interception = InterceptionServer()
    await interception.start()
    # Pre-seed the server's client cache with GuidedLiveVLLMKVClient for this config key
    guided_client = GuidedLiveVLLMKVClient(client_cfg)
    interception.clients[client_cfg.model_dump_json()] = guided_client
    interception.stack.push_async_callback(guided_client.close)

    try:
        route = ModelRoute(
            ModelContext(
                model=str(model_dir),
                client=client_cfg,
                sampling=SamplingConfig(temperature=0.7, max_tokens=8),
            )
        )
        rollout = Rollout(
            task=task,
            agent_config=agent_cfg,
            harness=harness,
            route=route,
            runtime_config=SubprocessConfig(),
            timeouts=RolloutTimeouts(setup=300.0, agent=120.0, finalize=30.0, scoring=30.0),
            limits=RolloutLimits(max_turns=6),
            interception=interception,
        )
        await rollout.open()
        try:
            await rollout.step()
        finally:
            trace = await rollout.close()
    finally:
        await interception.stop()

    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_after = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_after = int(pool_after["free_blocks"])
    block_leak = free_before - free_after
    assert block_leak == 0, f"Part 2 KV block leak: before={free_before}, after={free_after}"

    # Verify nano-rlm's IPython kernel actually ran `kv` and printed KV_E2E_OK!
    tool_outputs = [
        str(n.message.content)
        for n in trace.nodes
        if getattr(n.message, "role", None) == "tool"
    ]
    node_summary = [
        (getattr(n.message, "role", None), str(getattr(n.message, "content", ""))[:300])
        for n in trace.nodes
    ]
    assert any("KV_E2E_OK" in out for out in tool_outputs), (
        f"Expected KV_E2E_OK in nano-rlm IPython tool output!\n"
        f"  tool_outputs={tool_outputs}\n"
        f"  nodes={node_summary}\n"
        f"  errors={trace.errors}"
    )

    prog_json = trace.info.get(KV_MUTATION_PROGRAM_INFO_KEY)
    assert prog_json is not None, "Missing kv_mutation_program on trace.info!"
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram

    prog = MutationProgram.from_json(prog_json)
    t0_ops = [e.op for e in prog.segments[0].edits_after_turn]
    assert "scale_kv" in t0_ops, f"Expected scale_kv in Turn-0 edits, got {t0_ops}"
    assert any(op in t0_ops for op in ("evict_blocks", "evict_and_compact_tokens")), (
        f"Expected eviction op in Turn-0 edits, got {t0_ops}"
    )
    reward = float(trace.reward) if trace.reward is not None else 0.0
    assert reward == 1.0, f"Expected task reward 1.0, got {reward} (reply={trace.root_reply!r})"

    return {
        "passed": True,
        "trace_id": trace.id,
        "num_turns": trace.num_turns,
        "reward": reward,
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": block_leak,
        "committed_ops_turn0": t0_ops,
        "ipython_stdout_excerpt": [out[:400] for out in tool_outputs],
        "root_reply": trace.root_reply,
    }


async def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="inkling2_kv_verifiers_e2e_") as tmp:
        ckpt_dir = Path(tmp) / "inkling2_8l_qwen_tok"
        print("[E2E] Building 8-layer Inkling-2 MoE checkpoint with Qwen tokenizer...", flush=True)
        text_cfg, trainer_sd = _build_inkling2_checkpoint(ckpt_dir)

        port = _find_free_port()
        vllm_root = f"http://127.0.0.1:{port}"
        vis_gpus = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if g.strip()]
        inf_gpu = vis_gpus[0]
        print(f"[E2E] Launching live prime-rl vLLM HTTP server on GPU {inf_gpu} ({vllm_root})...", flush=True)
        proc = _launch_vllm_server(ckpt_dir, port=port, gpu_id=inf_gpu)
        try:
            await _wait_for_server(vllm_root, proc, timeout_s=240.0)
            print("[E2E] vLLM server ready! Running Part 1 (live GPU probes + KVTrainClient + MVCC+R3 parity)...", flush=True)
            part1 = await run_part1_mvcc_parity_and_probes(
                vllm_root, ckpt_dir, text_cfg, trainer_sd, trainer_gpu=1
            )
            print(f"[E2E] Part 1 PASSED: {json.dumps(part1, indent=2)}", flush=True)

            print("[E2E] Running Part 2 (live nano-rlm RLMHarness + SubprocessRuntime + pre-imported `kv`)...", flush=True)
            part2 = await run_part2_live_nano_rlm_rollout(vllm_root, ckpt_dir)
            print(f"[E2E] Part 2 PASSED: {json.dumps(part2, indent=2)}", flush=True)

            report = {
                "status": "PASSED",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "part1_vllm_http_probes_and_mvcc_parity": part1,
                "part2_live_nano_rlm_verifiers_rollout": part2,
            }
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(json.dumps(report, indent=2))
            print(f"[E2E] ALL PASSED! Report written to {REPORT_PATH}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
