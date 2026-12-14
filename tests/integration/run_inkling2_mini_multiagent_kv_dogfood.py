"""Stage 2 & Stage 3 Live Multi-Agent Inkling-2-Mini KV-Cache Dogfood.

Runs REAL pretrained `Inkling-2-Mini` (19GB NVFP4 24L x 3-pass looped MoE) on a live
H100 80GB inside the COMPLETE end-to-end stack with ZERO mocks and ZERO nano-rlm fork:

  1. Real `verifiers` v1 `Rollout` + `RLMHarness(kv_programming=True, kv_subagent_mode="shared_dag", max_depth=1)`
  2. Stock `nano-rlm --acp` spawning real Root + Forked Child A (`persistent=True`) + Forked Child B (`persistent=False`)
  3. Real `InterceptionServer` (`/kv/{capability}/{op}`, `__KV_SPAWN` ticket stripping, `record_agent_leaf`)
  4. Real `KVRolloutRegistry` + `KVTrainClient` -> live `prime-rl` vLLM server (`/kv_lab/session/turn` + `/kv_lab_rpc`)
  5. Negative mode-gating verification under `kv_subagent_mode="isolated"`
  6. Stage 3: Feed the REAL multi-agent `vf.Trace` through `prime-rl`'s `trace_to_samples` co-packer ->
     `prepare_sample` -> `packed_samples_into_micro_bs` -> `pad_micro_batch` -> `DataLoader._micro_batch_to_tensor` ->
     `compile_inkling2_mvcc_plan` (real 24L x 3-pass Inkling-2-Mini config) under BOTH Option A (`detach=False`)
     and Option B (`detach=True`)!
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

MODEL_DIR = os.environ.get("INKLING2_MINI_DIR", "/path/to/workspace/kv-lab/models/Inkling-2-Mini")
KV_LAB_VLLM_SRC = os.environ.get("KV_LAB_VLLM_SRC", "/path/to/workspace/kv-lab/vllm-src")
REPORT_PATH = Path(
    os.environ.get(
        "INKLING2_MINI_MULTIAGENT_REPORT_PATH",
        "/path/to/workspace/prime-rl-kv-mut/results/inkling2_mini_multiagent_kv_dogfood_report.json",
    )
)


def _install_inkling2_mini_renderer_compat() -> None:
    """Allow `renderers.InklingRenderer` to load Inkling-2-Mini (vision+text, no audio tokens)."""
    from renderers.inkling import InklingRenderer

    if getattr(InklingRenderer, "_inkling2_mini_compat", False):
        return
    orig_tid = InklingRenderer._token_id

    def _compat_tid(self, token: str) -> int:
        if token in ("<|content_audio_input|>", "<|audio_end|>"):
            return self._try_token_id(token) or -1
        return orig_tid(self, token)

    InklingRenderer._token_id = _compat_tid
    InklingRenderer._inkling2_mini_compat = True


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_inkling2_mini_vllm_server(model_dir: str, port: int, gpu_id: int = 0) -> subprocess.Popen:
    """Spawn prime-rl's FastAPI vLLM HTTP server serving real Inkling-2-Mini."""
    server_script = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PRIME_RL_KV_ONLY_PLUGIN"] = "1"

from vllm.plugins import load_general_plugins
from prime_rl.inference.patches import monkey_patch_kv_mutations_rpc

load_general_plugins()
monkey_patch_kv_mutations_rpc()

from prime_rl.inference.vllm.server import server
from prime_rl.configs.inference import InferenceConfig, ServerConfig, VllmConfig

cfg = InferenceConfig(
    vllm=VllmConfig(
        model="{model_dir}",
        max_model_len=32768,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=True,
        enable_return_routed_experts=False,
        trust_remote_code=True,
        enforce_eager=False,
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
        f"{KV_LAB_VLLM_SRC}:"
        "/path/to/workspace/prime-rl-kv-mut/src:"
        "/path/to/workspace/prime-rl-kv-mut/packages/prime-rl-configs/src:"
        "/path/to/workspace/verifiers-kv-mut"
    )
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["HF_HUB_OFFLINE"] = "1"
    env["PRIME_RL_KV_ONLY_PLUGIN"] = "1"
    log_path = f"/tmp/vllm_inkling2_mini_multiagent_{port}.log"
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", server_script],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    proc._log_file = log_file  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


async def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.time() < deadline:
            if proc.poll() is not None:
                log_tail = Path(proc._log_path).read_text()[-6000:]  # type: ignore[attr-defined]
                raise RuntimeError(f"vLLM server exited early ({proc.returncode}):\n{log_tail}")
            try:
                r = await client.get(f"{base_url}/kv_lab/sessions")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.5)
    log_tail = Path(proc._log_path).read_text()[-6000:]  # type: ignore[attr-defined]
    raise TimeoutError(f"vLLM server failed to start within {timeout_s}s:\n{log_tail}")


def _extract_branches_transcript(trace: Any) -> list[dict[str, Any]]:
    branches_out: list[dict[str, Any]] = []
    for br in trace.branches:
        steps: list[dict[str, Any]] = []
        for idx, node in enumerate(br.nodes):
            msg = node.message
            entry: dict[str, Any] = {
                "step_idx": idx,
                "role": getattr(msg, "role", None),
                "content": getattr(msg, "content", None),
            }
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if reasoning:
                entry["reasoning"] = reasoning
            tcs = getattr(msg, "tool_calls", None)
            if tcs:
                entry["tool_calls"] = [
                    {
                        "id": getattr(tc, "id", None),
                        "name": getattr(tc, "name", None),
                        "arguments": getattr(tc, "arguments", None),
                    }
                    for tc in tcs
                ]
            steps.append(entry)
        branches_out.append({"branch_index": int(br.index), "num_nodes": len(br.nodes), "steps": steps})
    return branches_out


def _print_branches_summary(branches_out: list[dict[str, Any]], prog_summary: dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print(f"MULTI-AGENT KV PROGRAM SUMMARY: {json.dumps(prog_summary, indent=2)}")
    print("=" * 92)
    for br in branches_out:
        print(f"\n--- TRACE BRANCH {br['branch_index']} ({br['num_nodes']} nodes) ---")
        for step in br["steps"]:
            role = step["role"]
            if role == "system":
                print(f"  [step {step['step_idx']} | system] ({len(str(step['content'] or ''))} chars)")
            elif role == "user":
                txt = str(step["content"] or "")
                print(f"  [step {step['step_idx']} | user] ({len(txt)} chars): {txt[:200]}...")
            elif role == "assistant":
                print(f"  [step {step['step_idx']} | ASSISTANT]")
                if step.get("reasoning"):
                    r = step["reasoning"]
                    print(f"    <thinking> {r[:400]}{'...' if len(r) > 400 else ''} </thinking>")
                if step.get("content"):
                    print(f"    content: {step['content'][:500]}")
                for tc in step.get("tool_calls", []):
                    print(f"    TOOL CALL -> {tc['name']}:")
                    try:
                        args = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                        code = args.get("code") if isinstance(args, dict) else None
                        if code is not None:
                            for line in code.splitlines():
                                print(f"      | {line}")
                        else:
                            print(f"      {args}")
                    except Exception:
                        print(f"      {tc['arguments']}")
            elif role == "tool":
                out = str(step["content"] or "")
                print(f"  [step {step['step_idx']} | TOOL OUTPUT ({len(out)} chars)]")
                for line in out[:1000].splitlines():
                    print(f"      > {line}")
                if len(out) > 1000:
                    print(f"      > ... (+{len(out) - 1000} chars)")
    print("=" * 92 + "\n", flush=True)


async def run_stage2a_shared_dag_rollout(
    *,
    vllm_root: str,
    model_dir: str,
    interception: Any,
) -> tuple[Any, dict[str, Any]]:
    import verifiers.v1 as vf
    from renderers import InklingRendererConfig
    from verifiers.v1.clients.client import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.runtime import SubprocessConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.harnesses.rlm.harness import RLMHarness, RLMHarnessConfig
    from verifiers.v1.kv.types import KV_MUTATION_PROGRAM_INFO_KEY, MutationProgram
    from verifiers.v1.rollout import Rollout, RolloutTimeouts
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.task import Task, TaskData

    class MultiAgentKVVaultTask(Task[TaskData]):
        @vf.reward
        async def check_codes(self, trace: Any) -> float:
            reply = (trace.root_reply or "").upper()
            score = 0.0
            if "COBALT-9182" in reply:
                score += 0.5
            if "EMERALD-4407" in reply:
                score += 0.5
            return round(score, 4)

    noise_1 = "\n".join(
        f"[2026-11-24T04:{i:02d}:00Z] HEARTBEAT host=node-{i:03d} cpu=14.{i % 9}% mem=38% ok=true"
        for i in range(18)
    )
    noise_2 = "\n".join(
        f"[2026-11-24T05:{i:02d}:00Z] METRIC shard=sh-{i:03d} p99_ms={11 + (i % 6)} drops=0 ok=true"
        for i in range(18)
    )
    prompt = (
        "Below is a noisy production log dump containing two secret vault codes: "
        "`ALPHA_CODE` and `BETA_CODE`.\n\n"
        f"{noise_1}\n"
        "VAULT_ENTRY_ALPHA: ALPHA_CODE = COBALT-9182\n"
        f"{noise_2}\n"
        "VAULT_ENTRY_BETA: BETA_CODE = EMERALD-4407\n\n"
        "You MUST use your IPython tool with the pre-imported `kv` module (do NOT import `kv`, "
        "do NOT read SKILL.md, keep printed outputs short — never print whole dicts from `probe_attention`) "
        "to execute this exact 3-step multi-agent KV-cache workflow:\n\n"
        "Step 1 (Self KV cleanup — run in 1 IPython cell):\n"
        "  - Call `meta = kv.info()`, find `alpha = kv.find('VAULT_ENTRY_ALPHA', role='user')[0]`, "
        "`hb = kv.find('HEARTBEAT', role='user')`, `mt = kv.find('METRIC', role='user')`.\n"
        "  - Run `att = kv.probe_attention(query=kv.turns()[-1], keys=alpha, scope='full_attn', metric='softmax', value_weighted=True)` "
        "and print ONLY `list(att.keys())` and `att.get('mean_score')` (NOT the whole dict).\n"
        "  - Evict `hb` and `mt` via `kv.evict(hb); kv.evict(mt)` and call `kv.commit()`.\n\n"
        "Step 2 (Editable CoW Snapshot + Forked Subagents — run in 1 IPython cell):\n"
        "  - Create an editable CoW snapshot: `snap = kv.snapshot()`.\n"
        "  - Edit `snap`: `snap_alpha = snap.find('VAULT_ENTRY_ALPHA', role='user')[0]; snap.scale(snap_alpha, k=1.25); snap.commit()`.\n"
        "  - Spawn TWO forked workers on `snap`:\n"
        "    ```python\n"
        "    worker_a = await kv.spawn(\n"
        "        \"Use IPython with pre-imported `kv`: call `kv.info()`, find `s = kv.find('VAULT_ENTRY_ALPHA')[0]`, call `kv.scale(s, k=1.15); kv.commit()`, then read the ALPHA_CODE from your inherited KV context and report `ALPHA_FINDING: <code_here>`.\",\n"
        "        name='worker_a', kv_init=snap, keep_kv=True, persistent=True,\n"
        "    )\n"
        "    worker_b = await kv.spawn(\n"
        "        \"Use IPython with pre-imported `kv`: call `kv.info()`, find `s = kv.find('VAULT_ENTRY_BETA')[0]`, call `kv.scale(s, k=1.2); kv.commit()`, then read the BETA_CODE from your inherited KV context and report `BETA_FINDING: <code_here>`.\",\n"
        "        name='worker_b', kv_init=snap, keep_kv=True, persistent=False,\n"
        "    )\n"
        "    res_a = await worker_a.result()\n"
        "    res_b = await worker_b.result()\n"
        "    print('res_a:', res_a, 'res_b:', res_b)\n"
        "    ```\n\n"
        "Step 3 (Cross-Agent Inspection + Splice + Release — run in 1 IPython cell):\n"
        "  - Inspect `va = kv.of(worker_a); vb = kv.of(worker_b)`:\n"
        "    `print('va_info:', va.info()['live_tokens'], 'vb_info:', vb.info()['live_tokens'])`\n"
        "    `st_a = va.stats(va.turns()[-1]); print('va_stats_keys:', list(st_a.keys()))`\n"
        "  - Splice `vb`'s generated finding span (without special end-of-message control tokens) directly into YOUR OWN live KV cache:\n"
        "    `b_hit = vb.find('BETA_FINDING')[-1]`\n"
        "    `b_span = vb.slice(b_hit.start, min(b_hit.end + 8, vb.info()['live_tokens']))`\n"
        "    `imported = kv.import_span(b_span)`\n"
        "    `kv.scale(imported, k=1.2)`\n"
        "    `kv.commit()`\n"
        "    `print('imported:', imported)`\n"
        "  - Release all resources cleanly:\n"
        "    `worker_a.release(); worker_b.release(); snap.release()`\n\n"
        "Step 4 (Final Reply): Remember you are the root coordinator — in your final response, output BOTH exact "
        "codes (`ALPHA_CODE = COBALT-9182` and `BETA_CODE = EMERALD-4407`) and a brief summary of the multi-agent "
        "KV operations you performed."
    )

    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_before = int(pool_before["free_blocks"])

    rlm_cfg = RLMHarnessConfig(
        id="rlm",
        kv_programming=True,
        kv_subagent_mode="shared_dag",
        builtin_tools=["ipython"],
        builtin_skills=[],
        max_depth=1,
        max_concurrent_subagents=4,
        max_total_turns=24,
    )
    harness = RLMHarness(rlm_cfg)

    client_cfg = TrainClientConfig(
        base_url=f"{vllm_root}/v1",
        renderer=InklingRendererConfig(reasoning_effort="low"),
        renderer_model_name=model_dir,
        kv_programming=True,
        kv_subagent_mode="shared_dag",
        kv_unit_block_size=64,
    )
    sampling = SamplingConfig(temperature=0.4, top_p=0.95, max_tokens=2048)
    agent_cfg = AgentConfig(
        harness=rlm_cfg,
        runtime=SubprocessConfig(),
        model=model_dir,
        client=client_cfg,
        sampling=sampling,
    )
    route = ModelRoute(ModelContext(model=model_dir, client=client_cfg, sampling=sampling))

    t0 = time.perf_counter()
    rollout = Rollout(
        task=MultiAgentKVVaultTask(TaskData(prompt=prompt)),
        agent_config=agent_cfg,
        harness=harness,
        route=route,
        runtime_config=SubprocessConfig(),
        timeouts=RolloutTimeouts(setup=300.0, agent=360.0, finalize=30.0, scoring=30.0),
        limits=RolloutLimits(max_turns=24),
        interception=interception,
    )
    await rollout.open()
    try:
        await rollout.step()
    finally:
        trace = await rollout.close()
    elapsed_s = round(time.perf_counter() - t0, 2)

    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_after = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_after = int(pool_after["free_blocks"])

    prog_json = trace.info.get(KV_MUTATION_PROGRAM_INFO_KEY)
    assert prog_json is not None, "Missing kv_mutation_program on trace.info!"
    prog = MutationProgram.from_json(prog_json)

    agents_summary: dict[str, Any] = {}
    has_fork = False
    has_import = False
    if prog.agents:
        for ap in prog.agents:
            aid = ap.agent_id
            if ap.fork_from is not None:
                has_fork = True
            edit_ops = []
            for seg in ap.segments:
                for ed in seg.edits_after_turn:
                    edit_ops.append(ed.op)
                    if ed.op == "import_span_kv":
                        has_import = True
            agents_summary[aid] = {
                "branch_index": ap.branch_index,
                "num_segments": len(ap.segments),
                "total_tokens": sum(len(s.input_token_ids) + len(s.generated_token_ids) for s in ap.segments),
                "fork_from": ap.fork_from.to_dict() if ap.fork_from else None,
                "edit_ops": edit_ops,
            }
    else:
        agents_summary["root_single"] = {
            "num_segments": len(prog.segments),
            "edit_ops": [ed.op for s in prog.segments for ed in s.edits_after_turn],
        }

    prog_summary = {
        "is_multi_agent": prog.is_multi_agent(),
        "root_agent_id": prog.metadata.get("root_agent_id") if prog.metadata else None,
        "num_agents": len(prog.agents) if prog.agents else 1,
        "num_trace_branches": len(trace.branches),
        "has_fork": has_fork,
        "has_import_span": has_import,
        "agents": agents_summary,
    }
    branches_out = _extract_branches_transcript(trace)
    _print_branches_summary(branches_out, prog_summary)
    if trace.errors:
        print(f"[STAGE 2A] TRACE ERRORS: {[str(e) for e in trace.errors]}", flush=True)

    result = {
        "trace_id": trace.id,
        "elapsed_s": elapsed_s,
        "num_turns": trace.num_turns,
        "reward": float(trace.reward) if trace.reward is not None else 0.0,
        "root_reply": trace.root_reply,
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": free_before - free_after,
        "errors": [str(e) for e in (trace.errors or [])],
        "program_summary": prog_summary,
        "branches": branches_out,
    }
    return trace, result


async def run_stage2b_isolated_mode_check(vllm_root: str) -> dict[str, Any]:
    """Verify live mode-gating: mode='isolated' rejects snapshot/fork/import/cross-agent ops."""
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KVSubagentConfig
    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    trace = Trace(
        id="iso_check_trace",
        task=TraceTask(type="IsoCheck", data=TaskData(prompt="check")),
        agent=AgentInfo(config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))),
    )
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url=f"{vllm_root}/v1",
        unit_block_size=64,
        subagent_config=KVSubagentConfig(mode="isolated"),
    )
    try:
        root_ctrl = await reg.get_or_create_agent(trace.id)
        root_ctrl.record_turn(
            turn_idx=0,
            vllm_input_token_ids=[1, 2, 3, 4],
            completion_ids=[5, 6],
            completion_logprobs=[-0.1, -0.2],
        )
        checks: dict[str, str] = {}
        for name, op, payload in [
            ("snapshot_blocked", "snapshot", {"agent_id": trace.id}),
            (
                "register_spawn_with_kv_init_blocked",
                "register_spawn",
                {"agent_id": trace.id, "snapshot_id": "snap_fake", "keep_kv": True},
            ),
            (
                "import_span_blocked",
                "import_span",
                {"agent_id": trace.id, "src_agent_id": "sub_1", "src_target": [0, 1]},
            ),
        ]:
            try:
                await reg.handle_rpc(op, payload)
                raise AssertionError(f"Expected PermissionError for {name} in mode='isolated'")
            except PermissionError as exc:
                checks[name] = f"REJECTED: {exc}"

        # Local read-only info must STILL succeed in mode='isolated'
        info = await reg.handle_rpc("info", {"agent_id": trace.id})
        checks["local_info_allowed"] = f"OK (live_tokens={info['live_tokens']})"
    finally:
        await reg.close()
    print(f"[STAGE 2B] Isolated mode checks PASSED: {json.dumps(checks, indent=2)}", flush=True)
    return checks


def run_stage3_trainer_copack_and_mvcc(trace: Any, model_dir: str) -> dict[str, Any]:
    """Feed the REAL live Inkling-2-Mini multi-agent vf.Trace through prime-rl's full trainer pipeline."""
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram
    from prime_rl.orchestrator.batch import packed_samples_into_micro_bs, pad_micro_batch, prepare_sample
    from prime_rl.orchestrator.trajectories import trace_to_samples
    from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2TextConfig
    from prime_rl.trainer.models.inkling2.mvcc import compile_inkling2_mvcc_plan
    from prime_rl.trainer.rl.data import DataLoader

    samples = trace_to_samples(trace, env_name="kv_multiagent_dogfood")
    assert len(samples) >= 1, "trace_to_samples returned 0 samples!"

    # Find the co-packed multi-agent DAG sample
    dag_samples = [s for s in samples if s.mutation_program is not None]
    assert len(dag_samples) == 1, (
        f"Expected 1 co-packed multi-agent DAG sample for connected DAG, got {len(dag_samples)} "
        f"(total samples={len(samples)})"
    )
    sample = dag_samples[0]
    assert sample.mutation_program is not None

    # Push through prepare_sample -> packed_samples_into_micro_bs -> pad_micro_batch -> DataLoader._micro_batch_to_tensor
    n_toks = len(sample.token_ids)
    seq_len = max(256, ((n_toks + 63) // 64) * 64)
    sample.advantages = np.ones(n_toks, dtype=np.float32)
    sample.temperatures = np.ones(n_toks, dtype=np.float32)
    mb = prepare_sample(sample, seq_len=seq_len)
    packed = packed_samples_into_micro_bs([mb], max_seq_len=seq_len, num_train_workers=1, bin_cost=sum)
    padded_mb = pad_micro_batch(packed[0], pad_to_multiple_of=64)
    tmb = DataLoader._micro_batch_to_tensor(None, padded_mb)  # type: ignore[arg-type]

    assert tmb["mutation_programs"] is not None
    assert len(tmb["mutation_programs"]) == 1

    # Load Inkling-2-Mini's real text_config from config.json and build Inkling2TextConfig
    raw_cfg = json.loads((Path(model_dir) / "config.json").read_text())
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    n_layers = int(text_cfg.get("num_hidden_layers", 24))
    local_ids = set(int(i) for i in text_cfg.get("local_layer_ids", []))
    layer_types = ["hybrid_sliding" if i in local_ids else "hybrid" for i in range(n_layers)]
    inkling_cfg = Inkling2TextConfig(
        vocab_size=int(text_cfg.get("vocab_size", 201024)),
        hidden_size=int(text_cfg.get("hidden_size", 2304)),
        num_hidden_layers=n_layers,
        num_attention_heads=int(text_cfg.get("num_attention_heads", 24)),
        num_key_value_heads=int(text_cfg.get("num_key_value_heads", 8)),
        head_dim=int(text_cfg.get("head_dim", 128)),
        sliding_window=int(text_cfg.get("sliding_window_size", 1024)),
        layer_types=layer_types,
    )

    mvcc_results: dict[str, Any] = {}
    for label, detach_flag in [("option_a_full_backprop", False), ("option_b_stop_grad", True)]:
        parsed_progs = []
        for raw_p in tmb["mutation_programs"]:
            if raw_p:
                p_obj = MutationProgram.from_json(raw_p)
                p_obj.detach_cross_agent_kv = detach_flag
                parsed_progs.append(p_obj)
            else:
                parsed_progs.append(None)

        plan = compile_inkling2_mvcc_plan(
            parsed_progs,
            tmb["seq_lens"].tolist(),
            inkling_cfg,
            unit_block_size=int(tmb.get("kv_unit_block_size") or 64),
            device="cpu",
        )
        assert len(plan.layer_plans) == n_layers
        full_layer_idx = next(i for i, lt in enumerate(layer_types) if lt == "hybrid")
        full_lp = plan.layer_plans[full_layer_idx]
        step_kinds = [st.kind for st in full_lp.shadow_steps]
        import_steps = [st for st in full_lp.shadow_steps if st.kind in ("import_append", "copy_blend")]
        for st in import_steps:
            assert bool(st.detach) == detach_flag, (
                f"Expected detach={detach_flag} on {st.kind}, got {st.detach}"
            )
        mvcc_results[label] = {
            "detach_cross_agent_kv": detach_flag,
            "num_layer_plans": len(plan.layer_plans),
            "full_layer_idx": full_layer_idx,
            "q_phys_pos_shape": list(full_lp.q_phys_pos.shape),
            "q_phys_pos_max": int(full_lp.q_phys_pos.max().item()),
            "q_epoch_max": int(full_lp.q_epoch.max().item()),
            "num_shadow_steps": len(full_lp.shadow_steps),
            "num_import_steps": len(import_steps),
            "shadow_step_kinds": step_kinds,
            "sconv_src_idx_shape": list(plan.sconv_src_idx.shape),
        }

    stage3_report = {
        "total_samples": len(samples),
        "dag_samples": len(dag_samples),
        "copacked_total_tokens": n_toks,
        "padded_seq_len": int(tmb["input_ids"].shape[1]),
        "inkling2_mini_layers": n_layers,
        "inkling2_mini_full_attn_layers": [i for i, lt in enumerate(layer_types) if lt == "hybrid"],
        "inkling2_mini_loops": int(text_cfg.get("loop_config", {}).get("num_passes", 3)),
        "mvcc_compilation": mvcc_results,
    }
    print(f"[STAGE 3] Trainer Co-Packing & 24L x 3-Pass MVCC Compilation PASSED:\n{json.dumps(stage3_report, indent=2)}", flush=True)
    return stage3_report


async def main() -> None:
    _install_inkling2_mini_renderer_compat()
    from verifiers.v1.interception.server import InterceptionServer

    port = _find_free_port()
    vllm_root = f"http://127.0.0.1:{port}"
    print(f"[DOGFOOD] Launching REAL Inkling-2-Mini ({MODEL_DIR}) on GPU 0 ({vllm_root})...", flush=True)
    proc = _launch_inkling2_mini_vllm_server(MODEL_DIR, port=port, gpu_id=0)

    interception = InterceptionServer()
    await interception.start()

    try:
        t_boot = time.perf_counter()
        await _wait_for_server(vllm_root, proc, timeout_s=300.0)
        boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"[DOGFOOD] Inkling-2-Mini vLLM server READY in {boot_s}s!", flush=True)

        # Stage 2A: Real Multi-Agent shared_dag rollout
        trace, stage2a = await run_stage2a_shared_dag_rollout(
            vllm_root=vllm_root,
            model_dir=MODEL_DIR,
            interception=interception,
        )

        # Stage 2B: Live negative mode-gating check (mode="isolated")
        stage2b = await run_stage2b_isolated_mode_check(vllm_root)

        # Stage 3: Feed real live Inkling-2-Mini Trace into prime-rl co-packer & 24L x 3-pass MVCC compiler
        stage3 = run_stage3_trainer_copack_and_mvcc(trace, MODEL_DIR)

        report = {
            "model_dir": MODEL_DIR,
            "vllm_boot_s": boot_s,
            "stage2a_shared_dag": stage2a,
            "stage2b_isolated_gating": stage2b,
            "stage3_trainer_copack_mvcc": stage3,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2))
        print(f"[DOGFOOD] Full report saved to {REPORT_PATH}", flush=True)

        # Strict assertions for E2E pass
        assert stage2a["block_leak"] == 0, f"KV block leak detected: {stage2a['block_leak']}"
        assert stage2a["reward"] >= 1.0, f"Expected reward == 1.0, got {stage2a['reward']} (reply={stage2a['root_reply']!r})"
        ps = stage2a["program_summary"]
        assert ps["num_agents"] >= 3, f"Expected >= 3 agents (root + 2 workers), got {ps['num_agents']}"
        assert ps["has_fork"], "Expected forked subagent(s) in MutationProgram!"
        assert ps["has_import_span"], "Expected cross-agent import_span_kv in MutationProgram!"
        print(
            "\n" + "=" * 92 + "\n"
            "STAGE 2 & STAGE 3 LIVE MULTI-AGENT INKLING-2-MINI DOGFOOD PASSED 100%!\n"
            f"  reward={stage2a['reward']} | agents={ps['num_agents']} | branches={ps['num_trace_branches']} | "
            f"block_leak={stage2a['block_leak']} | copacked_tokens={stage3['copacked_total_tokens']}\n"
            + "=" * 92,
            flush=True,
        )
    finally:
        await interception.stop()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        proc._log_file.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    asyncio.run(main())
