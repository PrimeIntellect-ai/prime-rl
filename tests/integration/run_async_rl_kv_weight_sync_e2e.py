"""Live two-GPU Async RL + KV-Programming Production Glue E2E Verification.

Exercises the exact production prime-rl + verifiers async-RL path:
  1. Launches `prime_rl.inference.vllm.server.server(config.engine_config())`
     on GPU 0 with a 16-visit looped `Inkling2LoopForCausalLM` BF16 checkpoint.
  2. Connects using production `InferenceClient(..., kv_programming=True)` + `AdminPlane` +
     `verifiers` `KVTrainClient` + `KVRolloutRegistry`.
  3. Runs Turn 0 under policy v0, parks session, applies live KV edits (`scale_kv` +
     `evict_and_compact_tokens`), and takes a live CoW snapshot (`clone_session`).
  4. WHILE BOTH THE KV SESSION AND COW SNAPSHOT ARE PARKED ON GPU 0:
     - Perturbs the policy on GPU 1 and exports HF `step_1` weights.
     - Calls `AdminPlane.update_weights(step_1, transport="filesystem", step=1)` -> real
       `/pause(mode="keep", clear_cache=False)` -> `/update_weights` -> `/resume`!
     - Asserts `/pause` does NOT hang and GPU KV blocks stay intact across the weight swap.
  5. Resumes the SAME parked KV session for Turn 1 under policy v1, verifying:
     - `MessageNode[Turn 0].weight_versions` == v0 and `MessageNode[Turn 1].weight_versions` == v1!
     - `prime_rl.env.heads._versions(...)` reads exact per-turn policy versions!
  6. Closes rollout via `KVRolloutRegistry.close()` (asserting 0 leaked KV blocks!), lowers Trace
     via `trace_to_samples` -> `compile_inkling2_mvcc_plan` (16 visits) -> runs finite MVCC+R3
     trainer forward+backward+AdamW step on GPU 1!
"""

from __future__ import annotations

import asyncio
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
import numpy as np
import torch
from safetensors.torch import save_file

REPORT_PATH = Path(os.environ.get("ASYNC_KV_REPORT_PATH", "results/async_rl_kv_weight_sync_e2e_report.json"))
VOCAB_SIZE = 8192


def _save_tokenizer(ckpt_dir: Path, *, extra_words: tuple[str, ...] = ()) -> None:
    """A local tokenizer with ChatML delimiters and round-trippable generated tokens."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
               "<tool_response>", "</tool_response>", "<think>", "</think>", "<unk>"]
    words = special + "system assistant user alpha beta gamma delta".split()
    words.extend(extra_words)
    words += [f"t{i}" for i in range(len(words), VOCAB_SIZE)]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(special)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<|im_end|>", bos_token="<|im_start|>", pad_token="<|endoftext|>",
        unk_token="<unk>", chat_template=SIMPLE_CHATML_TEMPLATE, model_max_length=2048,
    )
    fast.save_pretrained(ckpt_dir)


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


def _save_hf_weights(model: torch.nn.Module, ckpt_dir: Path, mm_cfg: Any) -> None:
    from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mm_cfg.save_pretrained(ckpt_dir)
    if not (ckpt_dir / "tokenizer.json").exists():
        _save_tokenizer(ckpt_dir)

    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer
    sd = {
        name: tensor.detach().to(resolve_wire_dtype(keep_in_fp32, name, torch.bfloat16)).cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    hf_sd = convert_state_dict_to_hf(model, dict(sd))
    vllm_sd = {k: v.detach().cpu().contiguous() for k, v in hf_sd.items()}
    save_file(vllm_sd, str(ckpt_dir / "model.safetensors"))


def _build_looped_inkling2(ckpt_dir: Path) -> tuple[Any, Any, torch.nn.Module]:
    from prime_rl.inference.vllm.models.inkling2.configs import Inkling2LoopMMConfig
    from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2LoopTextConfig
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2LoopForCausalLM

    base_text_cfg: dict[str, Any] = dict(
        vocab_size=VOCAB_SIZE,
        eos_token_id=2,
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
        local_layer_ids=[0, 1, 2, 4, 5, 6],
        loop_config=dict(
            core_start=2, core_end=6, num_passes=3, gate_rank=16, is_varloop=False
        ),
    )
    mm_cfg = Inkling2LoopMMConfig(
        text_config=base_text_cfg,
        architectures=["Inkling2LoopForConditionalGeneration"],
    )
    text_cfg = Inkling2LoopTextConfig(**mm_cfg.text_config.to_dict())
    torch.manual_seed(42)
    model = Inkling2LoopForCausalLM(text_cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            elif "weight" in name:
                p.fill_(1.0)
            elif "middle_cycle_cross_pass_" in name or "attn_res." in name:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
            else:
                p.zero_()
    _save_hf_weights(model, ckpt_dir, mm_cfg)
    return mm_cfg, text_cfg, model


def _launch_prime_rl_server(ckpt_dir: Path, port: int, log_path: Path) -> subprocess.Popen:
    runner_code = f"""
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.components.engine.vllm import ServerConfig, VllmConfig
from prime_rl.inference.vllm.server import server

cfg = InferenceConfig(
    server=ServerConfig(host="127.0.0.1", port={port}, admin_token_var="KV_E2E_LOCAL_ADMIN_TOKEN"),
    enable_kv_mutations=True,
    kv_session_idle_ttl_s=300.0,
    vllm=VllmConfig(
        model={str(ckpt_dir)!r},
        max_model_len=2048,
        gpu_memory_utilization=0.35,
        enforce_eager=True,
        tokenizer_mode="hf",
        block_size=64,
        max_num_seqs=8,
        enable_return_routed_experts=True,
        tool_call_parser=None,
        reasoning_parser=None,
        dtype="bfloat16",
    ),
)
assert cfg.router is None, f"Expected router=None for single-node KV mutations, got {{cfg.router}}"
server(cfg.engine_config("filesystem", require_admin_token=True))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env.pop("VLLM_API_KEY", None)
    env["VLLM_USE_V1"] = "1"
    env["VLLM_NO_USAGE_STATS"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["HF_HUB_OFFLINE"] = "1"
    env.pop("PRIME_RL_KV_ONLY_PLUGIN", None)
    with log_path.open("w") as log_f:
        return subprocess.Popen(
            [sys.executable, "-c", runner_code], env=env, stdout=log_f, stderr=subprocess.STDOUT,
        )


async def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0, trust_env=False) as client:
        while time.perf_counter() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"prime-rl vLLM server exited early with code {proc.returncode}")
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s")


async def _run_e2e() -> dict[str, Any]:
    import msgspec
    from renderers import Qwen3RendererConfig
    from verifiers.v1 import graph
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.dialects import ChatDialect
    from verifiers.v1.dialects.chat import message_to_wire
    from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig
    from verifiers.v1.kv.client import KVTrainClient
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KVSubagentConfig
    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    from prime_rl.configs.blocks.client import PolicyClientConfig
    from prime_rl.env.heads import _versions
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationProgram
    from prime_rl.orchestrator.clients import AdminPlane, InferenceClient
    from prime_rl.orchestrator.trajectories import trace_to_samples
    from prime_rl.trainer.models.inkling2.mvcc import compile_inkling2_mvcc_plan
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.trainer.rl.loss import shift_tensor_left
    from prime_rl.transports.batch.materialize import materialize_bin, pad_micro_batch, prepare_sample
    from prime_rl.transports.batch.types import MicroBatchPlan, SampleBody, SampleRef
    from prime_rl.transports.payload import build_sample
    from prime_rl.transports.payload_hook import encode_sample

    assert torch.cuda.device_count() >= 2, f"Need 2 GPUs, found {torch.cuda.device_count()}"

    os.environ["KV_E2E_LOCAL_ADMIN_TOKEN"] = os.urandom(32).hex()
    torch.cuda.set_device(1)
    tmp = Path(tempfile.mkdtemp(prefix="async_rl_kv_e2e_"))
    ckpt_v0 = tmp / "ckpt_v0"
    ckpt_v1 = tmp / "ckpt_v1"
    log_path = tmp / "vllm_server.log"
    port = _find_free_port()
    root_url = f"http://127.0.0.1:{port}"
    v1_url = f"{root_url}/v1"

    print(f"[ASYNC-KV-E2E] Building 16-visit Inkling2LoopForCausalLM BF16 checkpoint in {ckpt_v0}...")
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    mm_cfg, text_cfg, trainer_model = _build_looped_inkling2(ckpt_v0)
    trainer_device = torch.device("cuda:1")
    trainer_model = trainer_model.to(device=trainer_device, dtype=torch.bfloat16)
    inject_prime_lm_head(trainer_model, chunk_size=None)
    optimizer = torch.optim.AdamW(trainer_model.parameters(), lr=5e-4)

    print(f"[ASYNC-KV-E2E] Launching prime-rl server(enable_kv_mutations=True) on GPU 0 ({root_url})...")
    t_boot = time.perf_counter()
    proc = _launch_prime_rl_server(ckpt_v0, port, log_path)

    try:
        await _wait_for_server(root_url, proc)
        boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"[ASYNC-KV-E2E] Server READY in {boot_s}s!")

        # Use production prime-rl InferenceClient + AdminPlane!
        policy_cfg = PolicyClientConfig(
            base_url=v1_url,
            admin_base_url=[v1_url],
            admin_token_var="KV_E2E_LOCAL_ADMIN_TOKEN",
            api_key_var="KV_E2E_LOCAL_API_KEY",
        )
        inf_client = InferenceClient(
            policy_cfg,
            model_name=str(ckpt_v0),
            train_client_type="renderer",
            renderer_config=Qwen3RendererConfig(thinking_retention="all"),
            kv_programming=True,
        )
        assert inf_client.train_client.kv_programming is True
        assert inf_client.train_client.kv_engine_urls == [v1_url]

        admin = AdminPlane(policy_cfg)
        kv_client = KVTrainClient(inf_client.train_client)
        dialect = ChatDialect()

        async with httpx.AsyncClient(base_url=root_url, timeout=60.0, trust_env=False) as http:
            pool_before = (await http.post("/kv_lab_rpc", json={"op": "pool_stats", "payload": {}})).json()["result"]
            free_before = int(pool_before["free_blocks"])

            # Stamp policy version 0 via real AdminPlane (exercises /pause -> /update_weights -> /resume)
            await admin.update_weights(ckpt_v0, transport="filesystem", step=0)

            trace = Trace(
                id="async-kv-weight-sync-e2e",
                task=TraceTask(
                    type="AsyncKVWeightSyncTask",
                    data=TaskData(prompt="Async RL KV weight sync test"),
                ),
                agent=AgentInfo(
                    config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))
                ),
            )
            reg = KVRolloutRegistry(
                trace=trace,
                vllm_base_url=v1_url,
                subagent_config=KVSubagentConfig(mode="shared_dag"),
            )

            # ---- Turn 0 under policy v0 ----
            sys_msg = {"role": "system", "content": "You are a helpful assistant testing KV programming."}
            user_0 = {
                "role": "user",
                "content": "Noise block: " + ("alpha beta gamma delta " * 25) + " End of noise. Answer briefly.",
            }
            turn0_messages = [sys_msg, user_0]
            body0 = {"model": str(ckpt_v0), "messages": turn0_messages}
            req0 = dialect.parse_request(body0)
            pt0 = graph.prepare_turn(trace, req0.messages, req0.tools, dialect.name)
            resp0 = await kv_client.get_response(
                dialect,
                body0,
                SamplingConfig(temperature=0.0, max_tokens=20),
                turn=pt0,
                kv_controller=reg,
                agent_id="root",
            )
            assert resp0.tokens.routed_experts["encoding"] == "raw"
            assert isinstance(resp0.tokens.routed_experts["data"], bytes)
            node0_id = pt0.commit(resp0)
            node0 = trace.nodes[node0_id]
            reg.record_agent_leaf("root", node0_id)
            wv0 = [(s.version, s.start, s.end) for s in (node0.weight_versions or [])]
            runs0 = _versions(trace)
            print(f"[ASYNC-KV-E2E] Turn 0 complete: {len(resp0.tokens.completion_ids)} tok, weight_versions={wv0}")
            assert wv0 and all(v == "0" for v, _, _ in wv0), f"Expected v0 on Turn 0, got {wv0}"
            assert runs0 == {0: len(resp0.tokens.completion_ids)}

            # ---- Live KV mutations + CoW snapshot while parked ----
            await reg.handle_rpc(
                "stage",
                {
                    "_caller_id": "root",
                    "kind": "scale",
                    "target": [0, 1, 2, 3],
                    "k_scale": 1.35,
                    "v_scale": 0.85,
                    "passes": [1],
                },
            )
            # Evict a middle span of noise tokens
            evict_pos = list(range(30, 55))
            await reg.handle_rpc(
                "stage",
                {
                    "_caller_id": "root",
                    "kind": "evict",
                    "target": evict_pos,
                },
            )
            commit_res = await reg.handle_rpc("commit", {"_caller_id": "root"})
            assert commit_res["committed_ops"] >= 2 and commit_res["tokens_evicted"] == len(evict_pos), commit_res
            snap_res = await reg.handle_rpc("snapshot", {"_caller_id": "root"})
            print(
                f"[ASYNC-KV-E2E] Committed KV edits ({commit_res['committed_ops']} ops) + "
                f"CoW snapshot {snap_res['snapshot_id']!r} while parked!"
            )

            pool_parked_before_sync = (
                await http.post("/kv_lab_rpc", json={"op": "pool_stats", "payload": {}})
            ).json()["result"]

            # ---- Step 1 Trainer weight perturbation on GPU 1 + LIVE mid-rollout AdminPlane.update_weights(v1) ----
            with torch.no_grad():
                for name, p in trainer_model.named_parameters():
                    if "lm_head" in name or "q_proj" in name:
                        p.add_(torch.randn_like(p) * 0.01)
            _save_hf_weights(trainer_model, ckpt_v1, mm_cfg)

            t_sync = time.perf_counter()
            await admin.update_weights(ckpt_v1, transport="filesystem", step=1)
            sync_s = round(time.perf_counter() - t_sync, 2)
            print(f"[ASYNC-KV-E2E] Mid-rollout AdminPlane.update_weights(step=1) finished in {sync_s}s! (no hang!)")
            assert sync_s < 60.0, f"Weight sync took unexpectedly long: {sync_s}s"

            pool_parked_after_sync = (
                await http.post("/kv_lab_rpc", json={"op": "pool_stats", "payload": {}})
            ).json()["result"]
            assert pool_parked_after_sync["free_blocks"] == pool_parked_before_sync["free_blocks"], (
                f"Parked KV blocks changed across update_weights: "
                f"{pool_parked_before_sync} vs {pool_parked_after_sync}"
            )
            assert pool_parked_after_sync["active_snapshots"] == 1

            # ---- Turn 1: Resume SAME parked session under NEW weights v1 ----
            assistant_0 = message_to_wire(node0.message)
            user_1 = {"role": "user", "content": "Now confirm you are still live after the weight sync."}
            turn1_messages = [sys_msg, user_0, assistant_0, user_1]
            body1 = {"model": str(ckpt_v0), "messages": turn1_messages}
            req1 = dialect.parse_request(body1)
            pt1 = graph.prepare_turn(trace, req1.messages, req1.tools, dialect.name)
            assert pt1.prefix_node_ids and int(pt1.prefix_node_ids[-1]) == int(node0_id), (
                f"Expected Turn 1 to extend node0 ({node0_id}), got prefix_node_ids={pt1.prefix_node_ids}"
            )
            # An old JSON endpoint must also resume and patch the last routing row.
            kv_client._get_kv_http(v1_url).headers["Accept"] = "application/json"
            resp1 = await kv_client.get_response(
                dialect,
                body1,
                SamplingConfig(temperature=0.0, max_tokens=20),
                turn=pt1,
                kv_controller=reg,
                agent_id="root",
            )
            assert isinstance(resp1.tokens.routed_experts["data"], str)
            node1_id = pt1.commit(resp1)
            node1 = trace.nodes[node1_id]
            reg.record_agent_leaf("root", node1_id)
            wv1 = [(s.version, s.start, s.end) for s in (node1.weight_versions or [])]
            runs1 = _versions(trace)
            print(f"[ASYNC-KV-E2E] Turn 1 complete: {len(resp1.tokens.completion_ids)} tok, weight_versions={wv1}")
            assert wv1 and all(v == "1" for v, _, _ in wv1), f"Expected v1 on Turn 1, got {wv1}"
            assert runs1 == {0: len(resp0.tokens.completion_ids), 1: len(resp1.tokens.completion_ids)}

            # Verify /kv_lab/sessions sees the active session before close
            active_before_close = (await http.get("/kv_lab/sessions")).json()["result"]
            assert active_before_close["count"] == 1

            # Close rollout cleanly and verify ZERO GPU KV block leaks!
            await reg.close()
            pool_after = (await http.post("/kv_lab_rpc", json={"op": "pool_stats", "payload": {}})).json()["result"]
            free_after = int(pool_after["free_blocks"])
            block_leak = free_before - free_after
            print(
                f"[ASYNC-KV-E2E] Closed rollout: free_blocks {free_before} -> {free_after} "
                f"(block_leak={block_leak}, active_snapshots={pool_after['active_snapshots']})"
            )
            assert block_leak == 0, f"KV block leak detected: {block_leak}"
            assert pool_after["active_snapshots"] == 0

        # ---- Trainer 16-visit MVCC + R3 RL step on GPU 1 from the mixed-version (v0 + v1) Trace ----
        samples = trace_to_samples(trace)
        print(f"[ASYNC-KV-E2E] trace.branches={len(trace.branches)}, trace_to_samples={len(samples)}")
        assert len(samples) == 1, f"Expected 1 sample, got {len(samples)}"
        sample = samples[0]
        assert sample.mutation_program is not None

        body, summary = encode_sample(sample)
        body = msgspec.msgpack.decode(msgspec.msgpack.encode(body), type=SampleBody)
        assert body.routed_experts is not None
        ref = SampleRef(
            url=root_url, id="e2e", num_tokens=summary["num_tokens"], env_name="async_kv_e2e",
            trace_id=trace.id, branch_index=sample.branch.index, temperature=1.0, advantage=1.0,
            kv_unit_block_size=summary.get("kv_unit_block_size"),
        )
        ready = build_sample(body, ref, MicroBatchPlan(samples=[ref], trained_version=1, min_version=0))
        packed = materialize_bin([prepare_sample(ready)])
        padded = pad_micro_batch(packed, padding_size=(-len(packed.input_ids)) % 16)
        micro_batch = DataLoader._micro_batch_to_tensor(None, padded)  # type: ignore[arg-type]

        raw_progs = micro_batch["mutation_programs"]
        parsed_progs = [MutationProgram.from_json(p) if isinstance(p, str) else p for p in raw_progs]
        mvcc_plan = compile_inkling2_mvcc_plan(
            parsed_progs,
            micro_batch["seq_lens"].tolist(),
            text_cfg,
            unit_block_size=int(micro_batch.get("kv_unit_block_size", 64)),
            device=trainer_device,
        )
        assert len(mvcc_plan.layer_plans) == text_cfg.num_layer_visits == 16
        assert any(plan.has_shadow_steps for plan in mvcc_plan.layer_plans)

        input_ids = micro_batch["input_ids"].to(trainer_device)
        position_ids = micro_batch["position_ids"].to(trainer_device)
        labels = shift_tensor_left(input_ids)
        loss_mask = shift_tensor_left(micro_batch["loss_mask"].to(trainer_device))
        assert int(loss_mask.sum()) == sum(runs1.values())
        assert micro_batch["routed_experts"] is not None
        routed_experts = micro_batch["routed_experts"].to(trainer_device).int()
        assert routed_experts.shape == (1, input_ids.shape[1], 16, 4)

        optimizer.zero_grad(set_to_none=True)
        out = trainer_model(
            input_ids=input_ids,
            position_ids=position_ids,
            seq_lens=micro_batch["seq_lens"],
            routed_experts=routed_experts,
            mvcc_plan=mvcc_plan,
        )
        logits = out["logits"].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        token_lps = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask_f = loss_mask.float()
        loss = -(token_lps * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainer_model.parameters(), 1.0).item()
        optimizer.step()
        print(
            f"[ASYNC-KV-E2E] 16-visit MVCC+R3 trainer step succeeded: "
            f"loss={loss.item():.4f}, grad_norm={grad_norm:.4f}, routed_experts={None if routed_experts is None else tuple(routed_experts.shape)}"
        )
        assert np.isfinite(loss.item()) and np.isfinite(grad_norm) and grad_norm > 0.0

        await kv_client.close()
        await inf_client.aclose()
        await admin.aclose()

        report = {
            "server_boot_s": boot_s,
            "mid_rollout_weight_sync_s": sync_s,
            "turn0_weight_versions": wv0,
            "turn1_weight_versions": wv1,
            "turn0_policy_runs": runs0,
            "turn1_policy_runs": runs1,
            "free_blocks_before": free_before,
            "free_blocks_parked_before_sync": int(pool_parked_before_sync["free_blocks"]),
            "free_blocks_parked_after_sync": int(pool_parked_after_sync["free_blocks"]),
            "free_blocks_after_close": free_after,
            "block_leak": block_leak,
            "mvcc_num_layer_visits": len(mvcc_plan.layer_plans),
            "trainer_loss": round(float(loss.item()), 5),
            "trainer_grad_norm": round(float(grad_norm), 5),
            "routed_experts_shape": None if routed_experts is None else list(routed_experts.shape),
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2))
        print("\n=== ASYNC RL KV-PROGRAMMING WEIGHT SYNC E2E REPORT ===")
        print(json.dumps(report, indent=2))
        print("\n[ASYNC-KV-E2E] PASSED")
        return report
    except Exception:
        if log_path.exists():
            print("--- vLLM server log tail ---\n" + log_path.read_text(errors="replace")[-3000:])
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(_run_e2e())
