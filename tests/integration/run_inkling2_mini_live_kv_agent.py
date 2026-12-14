"""Live Unguided Inkling-2-Mini KV-Cache Weight-Space Programming Rollout.

Runs the REAL pretrained `thinkingmachines/Inkling-2-Mini` checkpoint (19GB NVFP4
24L x 3-pass looped MoE) on a live H100 80GB inside:
  verifiers v1 Rollout
    + RLMHarness(kv_programming=True, builtin_tools=["ipython"])
    + real nano-rlm --acp IPython kernel with pre-imported `kv`
    + real InterceptionServer /kv/{capability}/{op}
    + real KVTrainClient -> live prime-rl vLLM HTTP server (/kv_lab/session/turn + /kv_lab_rpc)

NO mocking, NO guided completions — Inkling-2-Mini writes its own reasoning, its own
Python scripts over `kv`, probes its own live GPU KV tensors, mutates its own KV cache
in place, and resumes multi-turn generation from the edited KV state.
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

MODEL_DIR = os.environ.get("INKLING2_MINI_DIR", "/path/to/workspace/kv-lab/models/Inkling-2-Mini")
KV_LAB_VLLM_SRC = os.environ.get("KV_LAB_VLLM_SRC", "/path/to/workspace/kv-lab/vllm-src")
REPORT_PATH = Path(
    os.environ.get(
        "INKLING2_MINI_REPORT_PATH",
        "/path/to/workspace/prime-rl-kv-mut/results/inkling2_mini_live_kv_transcript.json",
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
        max_model_len=16384,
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
    log_path = f"/tmp/vllm_inkling2_mini_{port}.log"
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


def _extract_transcript(trace: Any) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for idx, node in enumerate(trace.nodes):
        msg = node.message
        role = getattr(msg, "role", None)
        entry: dict[str, Any] = {
            "node_idx": idx,
            "role": role,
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
    return steps


def _print_rollout_summary(task_name: str, result: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(f"TASK: {task_name}")
    print(
        f"  turns={result['num_turns']}  reward={result['reward']}  "
        f"elapsed={result['elapsed_s']}s  block_leak={result['block_leak']} "
        f"(free {result['free_blocks_before']} -> {result['free_blocks_after']})"
    )
    print(f"  committed_kv_edits_by_turn: {result['committed_edits_by_turn']}")
    if result["errors"]:
        print(f"  ERRORS: {result['errors']}")
    print("-" * 88)
    for step in result["transcript"]:
        role = step["role"]
        if role == "system":
            print(f"[node {step['node_idx']} | system] ({len(str(step['content'] or ''))} chars)")
            continue
        if role == "user":
            txt = str(step["content"] or "")
            print(f"[node {step['node_idx']} | user] ({len(txt)} chars): {txt[:220]}...")
            continue
        if role == "assistant":
            print(f"\n[node {step['node_idx']} | ASSISTANT (Inkling-2-Mini)]")
            if step.get("reasoning"):
                print(f"  <thinking>\n    {step['reasoning'][:1200]}")
                if len(step["reasoning"]) > 1200:
                    print(f"    ... (+{len(step['reasoning']) - 1200} chars)")
                print("  </thinking>")
            if step.get("content"):
                print(f"  content: {step['content']}")
            for tc in step.get("tool_calls", []):
                print(f"  TOOL CALL -> {tc['name']}:")
                try:
                    parsed_args = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                    code = parsed_args.get("code") if isinstance(parsed_args, dict) else None
                    if code is not None:
                        for line in code.splitlines():
                            print(f"    | {line}")
                    else:
                        print(f"    {parsed_args}")
                except Exception:
                    print(f"    {tc['arguments']}")
            continue
        if role == "tool":
            out = str(step["content"] or "")
            print(f"[node {step['node_idx']} | TOOL OUTPUT ({len(out)} chars)]")
            for line in out[:1600].splitlines():
                print(f"    > {line}")
            if len(out) > 1600:
                print(f"    > ... (+{len(out) - 1600} chars)")
    print("=" * 88 + "\n", flush=True)


async def run_live_task(
    *,
    task_name: str,
    task: Any,
    vllm_root: str,
    model_dir: str,
    interception: Any,
    reasoning_effort: str = "medium",
    max_turns: int = 8,
    max_tokens: int = 2048,
) -> dict[str, Any]:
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

    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_before = int(pool_before["free_blocks"])

    rlm_cfg = RLMHarnessConfig(
        id="rlm",
        kv_programming=True,
        builtin_tools=["ipython"],
        builtin_skills=[],
        max_depth=0,
        max_total_turns=max_turns,
    )
    harness = RLMHarness(rlm_cfg)

    client_cfg = TrainClientConfig(
        base_url=f"{vllm_root}/v1",
        renderer=InklingRendererConfig(reasoning_effort=reasoning_effort),
        renderer_model_name=model_dir,
        kv_programming=True,
        kv_unit_block_size=64,
    )
    sampling = SamplingConfig(temperature=0.6, top_p=0.95, max_tokens=max_tokens)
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
        task=task,
        agent_config=agent_cfg,
        harness=harness,
        route=route,
        runtime_config=SubprocessConfig(),
        timeouts=RolloutTimeouts(setup=300.0, agent=240.0, finalize=30.0, scoring=30.0),
        limits=RolloutLimits(max_turns=max_turns),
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
    committed_edits_by_turn: list[list[dict[str, Any]]] = []
    segment_summaries: list[dict[str, Any]] = []
    if prog_json:
        prog = MutationProgram.from_json(prog_json)
        for seg in prog.segments:
            edits = [e.to_dict() for e in seg.edits_after_turn]
            committed_edits_by_turn.append(edits)
            segment_summaries.append(
                {
                    "turn_idx": seg.turn_idx,
                    "input_tokens": len(seg.input_token_ids),
                    "generated_tokens": len(seg.generated_token_ids),
                    "edits_after_turn": [e.op for e in seg.edits_after_turn],
                }
            )

    transcript = _extract_transcript(trace)
    result = {
        "task_name": task_name,
        "trace_id": trace.id,
        "elapsed_s": elapsed_s,
        "num_turns": trace.num_turns,
        "reward": float(trace.reward) if trace.reward is not None else 0.0,
        "root_reply": trace.root_reply,
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": free_before - free_after,
        "segment_summaries": segment_summaries,
        "committed_edits_by_turn": committed_edits_by_turn,
        "errors": [str(e) for e in (trace.errors or [])],
        "transcript": transcript,
    }
    _print_rollout_summary(task_name, result)
    return result


async def main() -> None:
    _install_inkling2_mini_renderer_compat()

    import verifiers.v1 as vf
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.task import Task, TaskData

    port = _find_free_port()
    vllm_root = f"http://127.0.0.1:{port}"
    print(f"[LIVE] Launching REAL Inkling-2-Mini ({MODEL_DIR}) on GPU 0 ({vllm_root})...", flush=True)
    proc = _launch_inkling2_mini_vllm_server(MODEL_DIR, port=port, gpu_id=0)

    interception = InterceptionServer()
    await interception.start()

    try:
        t_boot = time.perf_counter()
        await _wait_for_server(vllm_root, proc, timeout_s=300.0)
        boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"[LIVE] Inkling-2-Mini vLLM server READY in {boot_s}s!", flush=True)

        # ---- Task 1: Noisy telemetry haystack + KV inspection, probing & cleanup ----
        class HaystackKVTask(Task[TaskData]):
            @vf.reward
            async def check_facts(self, trace: Any) -> float:
                reply = (trace.root_reply or "").upper()
                score = 0.0
                if "ORION-7742" in reply:
                    score += 1 / 3
                if "EU-NORTH-4" in reply:
                    score += 1 / 3
                if "9041" in reply:
                    score += 1 / 3
                return round(score, 4)

        noise_a = "\n".join(
            f"[2026-11-24T01:{i:02d}:00Z] HEARTBEAT node=worker-{i:03d} cpu=12.{i % 9}% mem=41% status=OK queue=0"
            for i in range(45)
        )
        noise_b = "\n".join(
            f"[2026-11-24T02:{i:02d}:00Z] METRIC shard=s-{i:03d} latency_ms={10 + (i % 7)} drops=0 checksum=ok"
            for i in range(45)
        )
        noise_c = "\n".join(
            f"[2026-11-24T03:{i:02d}:00Z] CACHE_GC bucket=b-{i:03d} scanned=1024 evicted=0 healthy=true"
            for i in range(45)
        )
        prompt_1 = (
            "Below is a noisy production telemetry dump with three embedded configuration directives.\n\n"
            f"{noise_a}\n"
            "DIRECTIVE_ALPHA: VAULT_CODE = ORION-7742\n"
            f"{noise_b}\n"
            "DIRECTIVE_BETA: FAILOVER_REGION = EU-NORTH-4\n"
            f"{noise_c}\n"
            "DIRECTIVE_GAMMA: ROTATION_EPOCH = 9041\n\n"
            "Instructions:\n"
            "1. Use your IPython tool with the pre-imported `kv` module (do not import it) to inspect "
            "your live KV cache (`kv.info()`, `kv.find(...)`), probe KV norms and attention affinity "
            "(`kv.stats(...)`, `kv.probe_attention(...)`), pin the three directives, amplify them with "
            "`kv.scale(...)`, evict the noisy HEARTBEAT/METRIC/CACHE_GC log lines from your KV cache, "
            "and call `kv.commit()`.\n"
            "2. Verify with `kv.info()` how many tokens were evicted.\n"
            "3. In your final response, report the exact values of VAULT_CODE, FAILOVER_REGION, and ROTATION_EPOCH, "
            "plus a brief summary of what you observed in your KV probes and what changed after committing."
        )
        res_1 = await run_live_task(
            task_name="task1_haystack_kv_surgery",
            task=HaystackKVTask(TaskData(prompt=prompt_1)),
            vllm_root=vllm_root,
            model_dir=MODEL_DIR,
            interception=interception,
            reasoning_effort="medium",
            max_turns=14,
            max_tokens=2048,
        )

        # ---- Task 2: Conflicting deprecated draft vs canonical spec — self-directed KV surgery ----
        class SpecConflictKVTask(Task[TaskData]):
            @vf.reward
            async def check_canonical(self, trace: Any) -> float:
                reply = (trace.root_reply or "").upper()
                hits = sum(
                    [
                        "PORT=8443" in reply or "8443" in reply,
                        "TLS1.3" in reply or "TLS 1.3" in reply,
                        "QUORUM=5" in reply or "QUORUM" in reply and "5" in reply,
                        "7001" not in reply,  # deprecated port should NOT be recommended as active
                    ]
                )
                return round(hits / 4.0, 4)

        filler = "\n".join(
            f"Meeting note #{i}: discussed routine sprint logistics, ticket triage, and lunch catering."
            for i in range(40)
        )
        prompt_2 = (
            "You are preparing a production deployment checklist from the following thread.\n\n"
            "=== DEPRECATED_DRAFT_V1 (OUTDATED - DO NOT USE) ===\n"
            "ACTIVE_PORT=7001\n"
            "SECURITY_PROTOCOL=TLS1.1\n"
            "CONSENSUS_QUORUM=3\n"
            "=== END DEPRECATED_DRAFT_V1 ===\n\n"
            f"{filler}\n\n"
            "=== CANONICAL_PROD_V2 (AUTHORITATIVE) ===\n"
            "ACTIVE_PORT=8443\n"
            "SECURITY_PROTOCOL=TLS1.3\n"
            "CONSENSUS_QUORUM=5\n"
            "=== END CANONICAL_PROD_V2 ===\n\n"
            "Before answering, use IPython with your live `kv` API to:\n"
            "- Locate both specs and the meeting-note filler in your KV cache.\n"
            "- Run a live GPU attention probe comparing attention to the deprecated draft vs canonical spec.\n"
            "- Completely evict the deprecated draft and meeting-note filler from your KV cache, "
            "pin and boost the canonical spec, commit, and verify the updated KV cache state.\n"
            "- Then output the final canonical deployment parameters (ACTIVE_PORT, SECURITY_PROTOCOL, CONSENSUS_QUORUM)."
        )
        res_2 = await run_live_task(
            task_name="task2_conflicting_spec_kv_edit",
            task=SpecConflictKVTask(TaskData(prompt=prompt_2)),
            vllm_root=vllm_root,
            model_dir=MODEL_DIR,
            interception=interception,
            reasoning_effort="medium",
            max_turns=14,
            max_tokens=2048,
        )

        report = {
            "model_dir": MODEL_DIR,
            "vllm_boot_s": boot_s,
            "tasks": [res_1, res_2],
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2))
        print(f"[LIVE] Complete transcript report saved to {REPORT_PATH}", flush=True)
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
