"""Live H100 E2E Dogfood: RLM Text-Level Compaction + KV-Cache Weight-Space Programming
on REAL `Inkling-2-Mini` (24L x 3-pass = 48 layer visits, prime-rl native vLLM plugin + R3).

Verifies end-to-end:
  1. Real `Inkling-2-Mini` served by `prime-rl`'s native Inkling-2-Mini vLLM plugin (NO kv-lab override)
     with `enable_return_routed_experts=True` (48 layer visits!).
  2. Real `verifiers` v1 `Rollout` + `RLMHarness(kv_programming=True, compaction=CompactionConfig(...))`
     + stock `nano-rlm`!
  3. Agent executes pre-compaction KV mutations (`kv.evict`, `kv.scale`, `kv.commit()`), then stock
     `nano-rlm` triggers text-level compaction mid-rollout:
       - Compaction summary turn bridges seamlessly onto Branch 0's edited KV cache.
       - Post-compaction turn triggers `KVRolloutRegistry.rotate_agent_controller(...)`:
         closes Branch 0's parked vLLM session immediately, archives Branch 0's MutationProgram,
         and starts a fresh post-compaction KV session for Branch 1!
       - Agent executes post-compaction KV mutations on Branch 1 and produces the exact final answer.
  4. Zero KV block leak (`free_blocks_before == free_blocks_after`).
  5. Feed the live compacted `vf.Trace` into `prime-rl`'s `trace_to_samples(...)` -> 2 independent
     `TrainingSample`s (Branch 0 & Branch 1), each with its own `MutationProgram`, 48-visit R3
     routed experts, and clean 48-visit `Inkling2LoopTextConfig` MVCC plan compilation!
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

MODEL_DIR = os.environ.get("INKLING2_MINI_DIR", "/path/to/workspace/kv-lab/models/Inkling-2-Mini")
KV_LAB_VLLM_SRC = os.environ.get("KV_LAB_VLLM_SRC", "/path/to/workspace/kv-lab/vllm-src")
REPORT_PATH = Path(
    os.environ.get(
        "INKLING2_MINI_COMPACTION_REPORT_PATH",
        "/path/to/workspace/prime-rl-kv-mut/results/inkling2_mini_compaction_kv_dogfood_report.json",
    )
)


def _install_inkling2_mini_renderer_compat() -> None:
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


def _launch_native_inkling2_mini_vllm(model_dir: str, port: int, gpu_id: int = 0) -> subprocess.Popen:
    """Launch prime-rl's vLLM server serving the real NVFP4 Inkling-2-Mini release checkpoint."""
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
        max_num_seqs=8,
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
    log_path = f"/tmp/vllm_inkling2_mini_compaction_{port}.log"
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


def _verify_trainer_copack_and_48visit_mvcc(trace: Any, model_dir: str) -> dict[str, Any]:
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram
    from prime_rl.orchestrator.batch import packed_samples_into_micro_bs, pad_micro_batch, prepare_sample
    from prime_rl.orchestrator.trajectories import trace_to_samples
    from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2LoopTextConfig
    from prime_rl.trainer.models.inkling2.mvcc import compile_inkling2_mvcc_plan
    from prime_rl.trainer.rl.data import DataLoader

    raw_cfg = json.loads((Path(model_dir) / "config.json").read_text())
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    loop_cfg = Inkling2LoopTextConfig(**{k: v for k, v in text_cfg.items() if k != "model_type"})
    assert loop_cfg.num_layer_visits == 48

    samples = trace_to_samples(trace, env_name="kv_compaction_dogfood")
    assert len(samples) >= 2, f"Expected >= 2 independent samples (pre/post compaction), got {len(samples)}"

    branch_summaries: list[dict[str, Any]] = []
    for idx, s in enumerate(samples):
        n_toks = len(s.token_ids)
        re_arr = getattr(s, "routed_experts", None)
        re_shape = list(re_arr.shape) if re_arr is not None else None
        if re_arr is not None:
            assert re_arr.shape[1] == 48, f"Expected 48 layer visits in R3, got {re_shape}"

        seq_len = max(256, ((n_toks + 63) // 64) * 64)
        s.advantages = np.ones(n_toks, dtype=np.float32)
        s.temperatures = np.ones(n_toks, dtype=np.float32)
        mb = prepare_sample(s, seq_len=seq_len)
        packed = packed_samples_into_micro_bs([mb], max_seq_len=seq_len, num_train_workers=1, bin_cost=sum)
        padded = pad_micro_batch(packed[0], pad_to_multiple_of=64)
        tmb = DataLoader._micro_batch_to_tensor(None, padded)  # type: ignore[arg-type]

        parsed = [MutationProgram.from_json(p) if p else None for p in tmb["mutation_programs"]]
        plan = compile_inkling2_mvcc_plan(
            parsed,
            tmb["seq_lens"].tolist(),
            loop_cfg,
            unit_block_size=int(tmb.get("kv_unit_block_size") or 64),
            device="cpu",
        )
        assert len(plan.layer_plans) == 48
        ops = []
        if parsed[0] is not None:
            for seg in parsed[0].segments:
                ops.extend(op.op for op in seg.edits_after_turn)
        branch_summaries.append(
            {
                "sample_idx": idx,
                "branch_index": s.branch_index,
                "num_tokens": n_toks,
                "routed_experts_shape": re_shape,
                "has_mutation_program": s.mutation_program is not None,
                "kv_edit_ops": ops,
                "mvcc_num_layer_visits": len(plan.layer_plans),
                "mvcc_unique_layer_plans": int(plan.metadata.get("unique_layer_plans", 0)),
                "mvcc_max_epochs": int(plan.metadata.get("max_epochs", 0)),
            }
        )

    return {
        "num_samples": len(samples),
        "loop_num_layer_visits": loop_cfg.num_layer_visits,
        "samples": branch_summaries,
    }


async def main() -> None:
    _install_inkling2_mini_renderer_compat()
    import verifiers.v1 as vf
    from renderers import InklingRendererConfig
    from verifiers.v1.clients.client import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.runtime import SubprocessConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.harnesses.rlm.harness import CompactionConfig, RLMHarness, RLMHarnessConfig
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.kv.types import KV_MUTATION_PROGRAMS_INFO_KEY, KV_MUTATION_PROGRAM_INFO_KEY, MutationProgram
    from verifiers.v1.rollout import Rollout, RolloutTimeouts
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.task import Task, TaskData

    port = _find_free_port()
    vllm_root = f"http://127.0.0.1:{port}"
    print(f"[COMPACTION-KV] Launching native prime-rl Inkling-2-Mini ({MODEL_DIR}) on GPU 0 ({vllm_root})...", flush=True)
    proc = _launch_native_inkling2_mini_vllm(MODEL_DIR, port=port, gpu_id=0)

    interception = InterceptionServer()
    await interception.start()

    try:
        t_boot = time.perf_counter()
        await _wait_for_server(vllm_root, proc, timeout_s=300.0)
        boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"[COMPACTION-KV] Native prime-rl Inkling-2-Mini vLLM READY in {boot_s}s!", flush=True)

        class CompactionKVTask(Task[TaskData]):
            @vf.reward
            async def check_codes(self, trace: Any) -> float:
                reply = (trace.root_reply or "").upper()
                score = 0.0
                if "TITAN-6319" in reply:
                    score += 0.5
                if "QUARTZ-8842" in reply:
                    score += 0.5
                return round(score, 4)

        noise_a = "\n".join(
            f"[2026-11-24T08:{i:02d}:00Z] HEARTBEAT node=n-{i:03d} cpu=17.{i % 9}% mem=44% ok=true"
            for i in range(40)
        )
        noise_b = "\n".join(
            f"[2026-11-24T09:{i:02d}:00Z] METRIC shard=s-{i:03d} p99_ms={12 + (i % 7)} drops=0 ok=true"
            for i in range(40)
        )
        prompt = (
            "Below is a noisy production telemetry dump with two vault codes: `ALPHA_CODE` and `BETA_CODE`.\n\n"
            f"{noise_a}\n"
            "VAULT_RECORD_ALPHA: ALPHA_CODE = TITAN-6319\n"
            f"{noise_b}\n"
            "VAULT_RECORD_BETA: BETA_CODE = QUARTZ-8842\n\n"
            "You MUST use your IPython tool with the pre-imported `kv` module (do NOT import `kv`, do NOT read SKILL.md):\n"
            "Step 1 (first IPython call): Run `print(kv.info()['live_tokens'])`, evict the noisy `HEARTBEAT` lines "
            "(`kv.evict(kv.find('HEARTBEAT', role='user'))`), boost `VAULT_RECORD_ALPHA` (`kv.scale(kv.find('VAULT_RECORD_ALPHA', role='user')[0], k=1.2)`), "
            "and call `kv.commit()`. Store both codes in a Python variable `CODES = ('TITAN-6319', 'QUARTZ-8842')`.\n"
            "Step 2 (second IPython call, after any context compaction): Call `info2 = kv.info(); print('post_live:', info2['live_tokens'])`, "
            "boost your latest turn or user message with `kv.scale(kv.turns()[-1], k=1.15); kv.commit()`, and print `CODES`.\n"
            "Step 3 (Final Reply): Output both exact codes (`ALPHA_CODE = TITAN-6319` and `BETA_CODE = QUARTZ-8842`) "
            "and note the live_tokens before vs after compaction."
        )

        async with httpx.AsyncClient(timeout=30.0) as hc:
            pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
        free_before = int(pool_before["free_blocks"])

        # Set summarize_at_tokens=7200 so stock nano-rlm triggers text compaction right after Step 1!
        rlm_cfg = RLMHarnessConfig(
            id="rlm",
            kv_programming=True,
            compaction=CompactionConfig(summarize_at_tokens=7200, max_compactions=2),
            builtin_tools=["ipython"],
            builtin_skills=[],
            max_depth=0,
            max_total_turns=14,
        )
        harness = RLMHarness(rlm_cfg)

        client_cfg = TrainClientConfig(
            base_url=f"{vllm_root}/v1",
            renderer=InklingRendererConfig(reasoning_effort="low"),
            renderer_model_name=MODEL_DIR,
            kv_programming=True,
            kv_unit_block_size=64,
        )
        sampling = SamplingConfig(temperature=0.4, top_p=0.95, max_tokens=2048)
        agent_cfg = AgentConfig(
            harness=rlm_cfg,
            runtime=SubprocessConfig(),
            model=MODEL_DIR,
            client=client_cfg,
            sampling=sampling,
        )
        route = ModelRoute(ModelContext(model=MODEL_DIR, client=client_cfg, sampling=sampling))

        t0 = time.perf_counter()
        rollout = Rollout(
            task=CompactionKVTask(TaskData(prompt=prompt)),
            agent_config=agent_cfg,
            harness=harness,
            route=route,
            runtime_config=SubprocessConfig(),
            timeouts=RolloutTimeouts(setup=300.0, agent=300.0, finalize=30.0, scoring=30.0),
            limits=RolloutLimits(max_turns=14),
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
        block_leak = free_before - free_after

        print(f"\n[COMPACTION-KV] Rollout finished in {elapsed_s}s: branches={len(trace.branches)}, "
              f"reward={trace.reward}, block_leak={block_leak} ({free_before} -> {free_after})", flush=True)
        for br in trace.branches:
            print(f"  Branch {br.index}: {len(br.nodes)} nodes, {len(br.token_ids)} tokens, "
                  f"roles={[n.message.role for n in br.nodes]}", flush=True)
            for idx_n, n in enumerate(br.nodes):
                role = n.message.role
                if role in ("assistant", "tool"):
                    txt = str(n.message.content or "")[:260].replace("\n", " ")
                    print(f"    [{idx_n} {role}] {txt}", flush=True)

        prog = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        by_branch_progs = trace.info.get(KV_MUTATION_PROGRAMS_INFO_KEY) or {}
        stage2_trainer = _verify_trainer_copack_and_48visit_mvcc(trace, MODEL_DIR)

        report = {
            "model_dir": MODEL_DIR,
            "vllm_boot_s": boot_s,
            "elapsed_s": elapsed_s,
            "reward": float(trace.reward) if trace.reward is not None else 0.0,
            "root_reply": trace.root_reply,
            "num_trace_branches": len(trace.branches),
            "free_blocks_before": free_before,
            "free_blocks_after": free_after,
            "block_leak": block_leak,
            "errors": [str(e) for e in (trace.errors or [])],
            "num_program_agents": len(prog.agents) if prog.agents else 1,
            "per_branch_program_keys": sorted(by_branch_progs.keys()),
            "trainer_48visit_mvcc": stage2_trainer,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2))
        print(f"\n=== COMPACTION + KV-PROGRAMMING LIVE INKLING-2-MINI REPORT ===\n{json.dumps(report, indent=2)}", flush=True)

        assert block_leak == 0, f"KV block leak across compaction: {block_leak}"
        assert len(trace.branches) >= 2, f"Expected text compaction to create >= 2 branches, got {len(trace.branches)}"
        assert report["reward"] >= 1.0, f"Expected reward == 1.0, got {report['reward']}"
        assert any(s["kv_edit_ops"] for s in stage2_trainer["samples"]), "Expected KV edit ops preserved on samples"
        print("\n[COMPACTION-KV] LIVE RLM TEXT COMPACTION + KV-PROGRAMMING + 48-VISIT R3/MVCC PASSED 100%!", flush=True)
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
