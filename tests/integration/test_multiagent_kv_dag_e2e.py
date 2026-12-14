"""Live 2x H100 End-to-End Multi-Agent KV-DAG Verification:
  Root + Editable CoW Snapshot + 2 Forked Subagents + Cross-Agent `import_span` Splice
  -> verifiers v1 KVRolloutRegistry + InterceptionServer + KVTrainClient + pure-Python `kv` SDK
  -> live vLLM Inkling-2 MoE server (with R3 routed_experts)
  -> prime-rl co-packing (`trace_to_samples`) + single-pass DAG MVCC+R3 parity
  -> Option A (end-to-end cross-agent gradient > 0) vs Option B (detached cross-agent gradient == 0)
  -> Finite AdamW RL step & 0 leaked KV blocks!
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
import msgspec
import numpy as np
import torch
from safetensors.torch import save_file

_VERIFIERS_ROOT = Path("/path/to/workspace/verifiers-kv-mut")
_KV_SKILL_SRC = str(_VERIFIERS_ROOT / "verifiers/v1/kv/skills/kv/src")
if str(_VERIFIERS_ROOT) not in sys.path:
    sys.path.insert(0, str(_VERIFIERS_ROOT))
if _KV_SKILL_SRC not in sys.path:
    sys.path.insert(0, _KV_SKILL_SRC)

TOKENIZER_SRC = Path(
    "/path/to/workspace/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/"
    "snapshots/812d96e10a0dd82b69d749e68693698cf6c36daa"
)
REPORT_PATH = Path("/path/to/workspace/prime-rl-kv-mut/results/multiagent_kv_dag_e2e_report.json")
LOOPED_REPORT_PATH = Path("/path/to/workspace/prime-rl-kv-mut/results/multiagent_kv_dag_looped_e2e_report.json")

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


def _build_inkling2_checkpoint(ckpt_dir: Path, *, looped: bool = False) -> tuple[Any, dict[str, torch.Tensor]]:
    from prime_rl.inference.vllm.models.inkling2.configs import Inkling2LoopMMConfig, Inkling2MMConfig
    from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2LoopTextConfig, Inkling2TextConfig
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM, Inkling2LoopForCausalLM
    from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TOKENIZER_SRC / "tokenizer.json", ckpt_dir / "tokenizer.json")
    tok_cfg = json.loads((TOKENIZER_SRC / "tokenizer_config.json").read_text())
    tok_cfg["chat_template"] = SIMPLE_CHATML_TEMPLATE
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))

    vocab_size = 248128
    base_text_cfg: dict[str, Any] = dict(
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
    )
    if looped:
        base_text_cfg["local_layer_ids"] = [0, 1, 2, 4, 5, 6]
        base_text_cfg["loop_config"] = dict(
            core_start=2, core_end=6, num_passes=3, gate_rank=16, is_varloop=False
        )
        mm_cfg = Inkling2LoopMMConfig(
            text_config=base_text_cfg,
            architectures=["Inkling2LoopForConditionalGeneration"],
        )
        mm_cfg.save_pretrained(ckpt_dir)
        text_cfg = Inkling2LoopTextConfig(**mm_cfg.text_config.to_dict())
        torch.manual_seed(42)
        model = Inkling2LoopForCausalLM(text_cfg)
    else:
        mm_cfg = Inkling2MMConfig(
            text_config=base_text_cfg,
            architectures=["Inkling2ForConditionalGeneration"],
        )
        mm_cfg.save_pretrained(ckpt_dir)
        text_cfg = Inkling2TextConfig(**mm_cfg.text_config.to_dict())
        torch.manual_seed(42)
        model = Inkling2ForCausalLM(text_cfg)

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
    server_script = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_OFFLINE"] = "1"

from vllm.plugins import load_general_plugins
from prime_rl.inference.patches import monkey_patch_kv_mutations_rpc, monkey_patch_routed_experts_layer_visits

load_general_plugins()
monkey_patch_routed_experts_layer_visits()
monkey_patch_kv_mutations_rpc()

from prime_rl.inference.vllm.server import server
from prime_rl.configs.inference import InferenceConfig, ServerConfig, VllmConfig

cfg = InferenceConfig(
    vllm=VllmConfig(
        model="{model_dir}",
        max_model_len=2048,
        gpu_memory_utilization=0.35,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        enforce_eager=True,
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
        "/path/to/workspace/prime-rl-kv-mut/src:"
        "/path/to/workspace/prime-rl-kv-mut/packages/prime-rl-configs/src:"
        "/path/to/workspace/verifiers-kv-mut:"
        + env.get("PYTHONPATH", "")
    )
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["HF_HUB_OFFLINE"] = "1"
    log_path = f"/tmp/vllm_multiagent_kv_e2e_{port}.log"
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


async def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.time() < deadline:
            if proc.poll() is not None:
                log_tail = Path(proc._log_path).read_text()[-4000:]  # type: ignore[attr-defined]
                raise RuntimeError(f"vLLM server exited early ({proc.returncode}):\n{log_tail}")
            try:
                r = await client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"vLLM server at {base_url} did not become healthy in {timeout_s}s")


async def run_multiagent_e2e(
    vllm_root: str,
    model_dir: Path,
    text_cfg: Any,
    trainer_sd: dict[str, torch.Tensor],
    trainer_gpu: int,
    *,
    looped: bool = False,
) -> dict[str, Any]:
    from kv.client import KVApiError, KVClient
    from renderers import Qwen3RendererConfig
    from verifiers.v1.clients.client import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.kv import KVRolloutRegistry, KVSubagentConfig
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

    # 1. Measure baseline free GPU blocks
    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_before = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_before = int(pool_before["free_blocks"])

    trace = Trace(
        id="tr-multiagent-dag-e2e-001",
        task=TraceTask(type="KVMultiAgentE2E", data=TaskData(prompt="multi-agent kv dag")),
        agent=AgentInfo(
            config=AgentConfig(
                harness=RLMHarnessConfig(id="rlm", kv_programming=True, kv_subagent_mode="shared_dag")
            )
        ),
    )
    client_cfg = TrainClientConfig(
        base_url=f"{vllm_root}/v1",
        renderer=Qwen3RendererConfig(thinking_retention="all"),
        renderer_model_name=str(model_dir),
        kv_programming=True,
        kv_auto_pin_system=True,
        kv_unit_block_size=64,
        kv_subagent_mode="shared_dag",
        kv_max_parked_kv_sessions=8,
        kv_detach_cross_agent_kv=False,
    )
    registry = KVRolloutRegistry(
        trace=trace,
        vllm_base_url=client_cfg.base_url,
        unit_block_size=64,
        auto_pin_system=True,
        subagent_config=KVSubagentConfig(
            mode="shared_dag",
            max_parked_kv_sessions=8,
            detach_cross_agent_kv=False,
        ),
    )

    interception = InterceptionServer()
    await interception.start()
    try:
        route = ModelRoute(
            ModelContext(
                model=str(model_dir),
                client=client_cfg,
                sampling=SamplingConfig(temperature=0.8, max_tokens=8),
            )
        )
        session = RolloutSession(route=route, trace=trace)
        session.kv_controller = registry
        model_secret, state_secret = interception.register(session)
        kv_url, kv_token = interception.register_kv(model_secret)
        base_v1 = f"{interception.base_url.rstrip('/')}/v1"

        root_sdk = KVClient(base_url=kv_url, token=kv_token, caller_id="root")

        noise = " ".join(f"filler_{i:03d}" for i in range(96))
        root_messages_t0 = [
            {"role": "system", "content": "You are a coordinator with KV programming."},
            {
                "role": "user",
                "content": f"Context header: SHARED_FACT_ROOT=OMEGA-77. {noise}. Coordinate workers.",
            },
        ]

        async with httpx.AsyncClient(timeout=120.0) as openai_http:
            # --- STEP 1: Root Turn 0 ---
            r0 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={"Authorization": f"Bearer {model_secret}"},
                json={"model": str(model_dir), "messages": root_messages_t0, "max_tokens": 8, "temperature": 0.8},
            )
            assert r0.status_code == 200, f"Root Turn 0 failed: {r0.status_code} {r0.text}"
            root_msg_0 = r0.json()["choices"][0]["message"]

            # --- STEP 2: Root creates an EDITABLE CoW snapshot & edits it without mutating Root! ---
            def _make_and_edit_snapshot():
                root_len_before = root_sdk.info()["live_tokens"]
                snap = root_sdk.snapshot()
                # Edit snapshot: evict 24 distractor tokens & strongly scale SHARED_FACT_ROOT!
                hits = snap.find("SHARED_FACT_ROOT")
                assert hits, "Expected SHARED_FACT_ROOT in snapshot"
                snap.scale(hits[0], k=1.8, v=1.4, scope="full_attn")
                snap.evict(snap.slice(hits[0].end + 4, hits[0].end + 28))
                rec = snap.commit()
                # Root live length must remain completely untouched!
                assert root_sdk.info()["live_tokens"] == root_len_before
                return snap, rec

            snap, snap_rec = await asyncio.to_thread(_make_and_edit_snapshot)

            # --- STEP 3: Register spawn tickets for Child A & Child B on the edited snapshot ---
            reg_a = await registry.handle_rpc(
                "register_spawn",
                {"_caller_id": "root", "snapshot_id": snap.snapshot_id, "name": "worker_a", "keep_kv": True},
            )
            reg_b = await registry.handle_rpc(
                "register_spawn",
                {"_caller_id": "root", "snapshot_id": snap.snapshot_id, "name": "worker_b", "keep_kv": True},
            )

            # --- STEP 4: Child A Turn 0 (boots onto edited CoW snapshot via __KV_SPAWN ticket!) ---
            child_a_id = "child-a-001"
            child_a_msgs_0 = [
                {"role": "user", "content": reg_a["prefix"] + "Worker A task: analyze PART_A=DELTA-11."},
            ]
            ca0 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={
                    "Authorization": f"Bearer {model_secret}",
                    "X-ACP-Model-Request-ID": "req-ca-0",
                    "X-ACP-Agent-Session-ID": child_a_id,
                },
                json={"model": str(model_dir), "messages": child_a_msgs_0, "max_tokens": 8, "temperature": 0.8},
            )
            assert ca0.status_code == 200, f"Child A Turn 0 failed: {ca0.status_code} {ca0.text}"
            ca_msg_0 = ca0.json()["choices"][0]["message"]

            # Child A mutates its own KV cache (scales PART_A) before Child A Turn 1!
            child_a_sdk = KVClient(base_url=kv_url, token=kv_token, caller_id=child_a_id)

            def _edit_child_a():
                hits = child_a_sdk.find("PART_A")
                assert hits, "Expected PART_A in Child A KV"
                child_a_sdk.scale(hits[0], k=2.0, v=1.5, scope="all_attn")
                return child_a_sdk.commit()

            ca_edit_rec = await asyncio.to_thread(_edit_child_a)

            # Child A Turn 1 (note: messages WITHOUT __KV_SPAWN prefix, matching stripped Turn 0!)
            child_a_msgs_1 = [
                {"role": "user", "content": "Worker A task: analyze PART_A=DELTA-11."},
                ca_msg_0,
                {"role": "user", "content": "Confirm PART_A value."},
            ]
            ca1 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={
                    "Authorization": f"Bearer {model_secret}",
                    "X-ACP-Model-Request-ID": "req-ca-1",
                    "X-ACP-Agent-Session-ID": child_a_id,
                },
                json={"model": str(model_dir), "messages": child_a_msgs_1, "max_tokens": 8, "temperature": 0.8},
            )
            assert ca1.status_code == 200, f"Child A Turn 1 failed: {ca1.status_code} {ca1.text}"

            # --- STEP 5: Child B Turn 0 (also boots onto edited CoW snapshot!) ---
            child_b_id = "child-b-002"
            child_b_msgs_0 = [
                {
                    "role": "user",
                    "content": reg_b["prefix"]
                    + "Worker B discovery: SECRET_CODE_B=ZETA-9942 with extra noise x y z w.",
                },
            ]
            cb0 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={
                    "Authorization": f"Bearer {model_secret}",
                    "X-ACP-Model-Request-ID": "req-cb-0",
                    "X-ACP-Agent-Session-ID": child_b_id,
                },
                json={"model": str(model_dir), "messages": child_b_msgs_0, "max_tokens": 8, "temperature": 0.8},
            )
            assert cb0.status_code == 200, f"Child B Turn 0 failed: {cb0.status_code} {cb0.text}"

            # --- STEP 6: Root inspects kv.of(worker_b), splices SECRET_CODE_B into Root, chains scale()! ---
            def _root_inspect_and_splice():
                wb_view = root_sdk.of("worker_b")
                hits_b = wb_view.find("SECRET_CODE_B")
                assert hits_b, "Expected SECRET_CODE_B in worker_b KV"
                child_span = hits_b[0]
                st_b = wb_view.stats(child_span, scope="full_attn")
                assert len(st_b["per_position_k_norm"]) == child_span.length

                # Ownership safety check: passing child_span directly to root_sdk.scale must fail!
                try:
                    root_sdk.scale(child_span, k=1.5)
                    raise AssertionError("Expected KVApiError for foreign Span")
                except KVApiError:
                    pass

                # Append Child B's finding span directly into Root's KV cache + chain scale()!
                imported = root_sdk.import_span(child_span, dst=None, scope="all_attn")
                if looped:
                    # Pass-specific KV mutations targeting distinct loop passes (pass 1 full_attn, pass 2 swa_attn)!
                    root_sdk.scale(imported, k=2.2, v=1.6, scope="full_attn", passes=[1])
                    root_sdk.scale(imported, k=1.5, v=1.3, scope="swa_attn", passes=[2])
                else:
                    root_sdk.scale(imported, k=2.2, v=1.6, scope="full_attn")
                splice_rec = root_sdk.commit()
                return {
                    "child_span": {"start": child_span.start, "end": child_span.end, "len": child_span.length},
                    "imported_span": {"start": imported.start, "end": imported.end, "len": imported.length},
                    "splice_receipt": splice_rec,
                }

            splice_info = await asyncio.to_thread(_root_inspect_and_splice)

            # --- STEP 7: Root Turn 1 (attends directly over Child B's spliced + scaled KV slots!) ---
            root_messages_t1 = [
                *root_messages_t0,
                root_msg_0,
                {"role": "user", "content": "Synthesize findings from workers."},
            ]
            r1 = await openai_http.post(
                f"{base_v1}/chat/completions",
                headers={"Authorization": f"Bearer {model_secret}"},
                json={"model": str(model_dir), "messages": root_messages_t1, "max_tokens": 8, "temperature": 0.8},
            )
            assert r1.status_code == 200, f"Root Turn 1 failed: {r1.status_code} {r1.text}"

            # Release child KVs and snapshot explicitly before closing registry
            await asyncio.to_thread(lambda: (root_sdk.release("worker_a"), root_sdk.release("worker_b"), snap.release()))

        interception.unregister(model_secret, state_secret)
    finally:
        await registry.close()
        await interception.stop()

    # 2. Verify ZERO leaked GPU KV blocks across root + snapshot + 2 forked children + import_span!
    async with httpx.AsyncClient(timeout=30.0) as hc:
        pool_after = (await hc.get(f"{vllm_root}/kv_lab/sessions")).json()["result"]["pool_stats"]
    free_after = int(pool_after["free_blocks"])
    block_leak = free_before - free_after
    assert block_leak == 0, f"KV block leak detected: before={free_before}, after={free_after}"

    # 3. Feed real multi-agent vf.Trace -> prime-rl co-packer -> Inkling2ForCausalLM single-pass DAG MVCC+R3!
    samples = trace_to_samples(trace, env_name="multiagent_kv_e2e")
    assert len(samples) == 1, f"Expected 1 co-packed DAG sample, got {len(samples)}"
    sample = samples[0]
    assert sample.mutation_program is not None

    # Stitch R3 routed_experts across the co-packed component branches in exact agent order!
    prog_parsed = MutationProgram.from_json(sample.mutation_program)
    by_bidx = {b.index: b for b in trace.branches}
    print("Trace branches summary:", [
        (b.index, len(b.token_ids), [n.message.role for n in b.nodes], [None if n.routed_experts is None else tuple(n.routed_experts.shape) for n in b.nodes])
        for b in trace.branches
    ])
    re_parts = []
    for ag in prog_parsed.agents:
        br = by_bidx[int(ag.branch_index)]
        br_len = len(br.token_ids)
        br_re = br.routed_experts
        assert br_re is not None, f"Missing routed_experts on branch {br.index} ({ag.agent_id})"
        re_np = np.asarray(br_re, dtype=np.int64)
        if re_np.shape[0] < br_len:
            pad_r = np.zeros((br_len - re_np.shape[0], *re_np.shape[1:]), dtype=np.int64)
            re_np = np.concatenate([re_np, pad_r], axis=0)
        re_parts.append(re_np[:br_len])
    copacked_re = np.concatenate(re_parts, axis=0)

    sample.advantages = np.ones(len(sample.token_ids), dtype=np.float32)
    sample.temperatures = np.full(len(sample.token_ids), 0.8, dtype=np.float32)

    mb_single = prepare_sample(sample, seq_len=1024)
    packed = packed_samples_into_micro_bs([mb_single], max_seq_len=1024, num_train_workers=1, bin_cost=sum)
    padded = pad_micro_batch(packed[0], pad_to_multiple_of=16)
    wire = msgspec.msgpack.encode(padded, enc_hook=encode_array)
    decoded = msgspec.msgpack.decode(wire, type=MicroBatch)
    tmb = DataLoader._micro_batch_to_tensor(None, decoded)  # type: ignore[arg-type]

    dev = torch.device(f"cuda:{trainer_gpu}")
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2LoopForCausalLM
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.trainer.rl.loss import shift_tensor_left, shift_tensor_right

    model_cls = Inkling2LoopForCausalLM if looped else Inkling2ForCausalLM
    trainer_model = model_cls(text_cfg).to(device=dev, dtype=torch.bfloat16)
    trainer_model.load_state_dict(trainer_sd, strict=True)
    inject_prime_lm_head(trainer_model, chunk_size=128)
    trainer_model.train()

    input_ids = tmb["input_ids"].to(dev)
    position_ids = tmb["position_ids"].to(dev)
    loss_mask = tmb["loss_mask"].to(dev)
    inf_logprobs = tmb["inference_logprobs"].to(dev)
    temperatures = tmb["temperatures"].to(dev)
    seq_lens = tmb["seq_lens"]

    S = input_ids.shape[1]
    if copacked_re.shape[0] < S:
        pad_r = np.zeros((S - copacked_re.shape[0], *copacked_re.shape[1:]), dtype=np.int64)
        copacked_re = np.concatenate([copacked_re, pad_r], axis=0)
    re_tensor = torch.from_numpy(copacked_re[:S]).unsqueeze(0).to(dev)
    expected_visits = int(getattr(text_cfg, "num_layer_visits", text_cfg.num_hidden_layers))
    assert re_tensor.shape[2] == expected_visits, (
        f"Expected routed_experts dim2={expected_visits} layer visits, got {tuple(re_tensor.shape)}"
    )
    labels = shift_tensor_left(input_ids)

    parsed_progs = [MutationProgram.from_json(p) if p else None for p in tmb["mutation_programs"]]
    mvcc_plan = compile_inkling2_mvcc_plan(
        parsed_progs,
        seq_lens.tolist(),
        text_cfg,
        unit_block_size=int(tmb.get("kv_unit_block_size", 64)),
        device=dev,
    )

    # A) Exact Single-Pass DAG MVCC+R3 logprob parity across ALL 3 agents!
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
    per_agent_parity: dict[str, dict[str, float]] = {}
    offset = 0
    agent_ranges: dict[str, tuple[int, int]] = {}
    for ag in prog_parsed.agents:
        blen = len(by_bidx[int(ag.branch_index)].token_ids)
        agent_ranges[ag.agent_id] = (offset, offset + blen)
        amask = valid.clone()
        amask[:, :offset] = False
        amask[:, offset + blen :] = False
        d_mvcc = (logp_mvcc[amask] - inf_logprobs[amask]).abs()
        d_naive = (logp_naive[amask] - inf_logprobs[amask]).abs()
        per_agent_parity[ag.agent_id] = {
            "num_tokens": int(amask.sum().item()),
            "mvcc_max_abs_diff": float(d_mvcc.max().item()),
            "mvcc_mean_abs_diff": float(d_mvcc.mean().item()),
            "naive_max_abs_diff": float(d_naive.max().item()),
            "naive_mean_abs_diff": float(d_naive.mean().item()),
        }
        offset += blen

    # Also specifically check Root Turn 1 (post-splice tokens!)
    root_seg0_len = len(prog_parsed.agents[0].segments[0].input_token_ids) + len(
        prog_parsed.agents[0].segments[0].generated_token_ids
    )
    r_start, r_end = agent_ranges["root"]
    root_t1_mask = valid.clone()
    root_t1_mask[:, : r_start + root_seg0_len] = False
    root_t1_mask[:, r_end:] = False
    rt1_mvcc_diff = (logp_mvcc[root_t1_mask] - inf_logprobs[root_t1_mask]).abs()
    rt1_naive_diff = (logp_naive[root_t1_mask] - inf_logprobs[root_t1_mask]).abs()

    # B) Option A vs Option B Cross-Agent Gradient Verification!
    # Hook embed_tokens output to measure exact d(Root Turn 1 post-splice loss) / d(Child B token embeddings)!
    cb_start, cb_end = agent_ranges[child_b_id]

    def _measure_child_b_grad_from_root_t1_loss(detach_flag: bool) -> float:
        prog_copy = MutationProgram.from_json(sample.mutation_program)
        prog_copy.detach_cross_agent_kv = detach_flag
        plan_g = compile_inkling2_mvcc_plan(
            [prog_copy],
            seq_lens.tolist(),
            text_cfg,
            unit_block_size=int(tmb.get("kv_unit_block_size", 64)),
            device=dev,
        )
        captured: list[torch.Tensor] = []

        def _hook(_mod, _inp, out):
            out.retain_grad()
            captured.append(out)
            return out

        handle = trainer_model.model.embed_tokens.register_forward_hook(_hook)
        try:
            trainer_model.zero_grad(set_to_none=True)
            out = trainer_model(
                input_ids=input_ids,
                position_ids=position_ids,
                seq_lens=seq_lens,
                labels=labels,
                temperature=temperatures,
                routed_experts=re_tensor,
                mvcc_plan=plan_g,
            )
            lp = shift_tensor_right(out["logprobs"].float())
            loss_rt1 = -lp[root_t1_mask].mean()
            loss_rt1.backward()
            emb_grad = captured[0].grad
            assert emb_grad is not None
            cb_grad = emb_grad[0, cb_start:cb_end].float()
            assert torch.isfinite(cb_grad).all()
            return float(cb_grad.abs().max().item())
        finally:
            handle.remove()

    grad_option_a = _measure_child_b_grad_from_root_t1_loss(detach_flag=False)
    grad_option_b = _measure_child_b_grad_from_root_t1_loss(detach_flag=True)

    # C) Full finite AdamW RL step on the co-packed multi-agent DAG (Option A)!
    trainer_model.zero_grad(set_to_none=True)
    opt = torch.optim.AdamW(trainer_model.parameters(), lr=1e-4)
    out_step = trainer_model(
        input_ids=input_ids,
        position_ids=position_ids,
        seq_lens=seq_lens,
        labels=labels,
        temperature=temperatures,
        routed_experts=re_tensor,
        mvcc_plan=mvcc_plan,
    )
    lp_step = shift_tensor_right(out_step["logprobs"].float())
    rl_loss = -(lp_step[valid]).mean()
    rl_loss.backward()
    loop_grad_stats: dict[str, float] = {}
    if looped:
        ctrl_grads = [
            p.grad.float().norm().item()
            for n, p in trainer_model.named_parameters()
            if ".controllers." in n and p.grad is not None
        ]
        q_grads = [
            p.grad.float().norm().item()
            for n, p in trainer_model.named_parameters()
            if "middle_cycle_cross_pass_" in n and p.grad is not None
        ]
        assert ctrl_grads and max(ctrl_grads) > 0.0, f"Expected non-zero loop controller grads, got {ctrl_grads}"
        assert q_grads and max(q_grads) > 0.0, f"Expected non-zero cross-pass query grads, got {q_grads}"
        loop_grad_stats = {
            "num_controller_params_with_grad": len(ctrl_grads),
            "max_controller_grad_norm": float(max(ctrl_grads)),
            "max_cross_pass_query_grad_norm": float(max(q_grads)),
        }
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainer_model.parameters(), 1.0).item())
    opt.step()
    assert np.isfinite(grad_norm) and grad_norm > 0.0

    # Strict assertions!
    max_tol = 0.12 if looped else 0.08
    for aid, stats in per_agent_parity.items():
        assert stats["mvcc_max_abs_diff"] < max_tol, f"MVCC parity too loose on {aid}: {stats}"
    assert float(rt1_mvcc_diff.max().item()) < max_tol, f"Root Turn 1 post-splice parity failed: {rt1_mvcc_diff}"
    assert grad_option_a > 1e-6, f"Option A cross-agent gradient must be non-zero, got {grad_option_a}"
    assert grad_option_b == 0.0, f"Option B detached cross-agent gradient must be exact 0.0, got {grad_option_b}"

    return {
        "looped": looped,
        "num_layer_visits": expected_visits,
        "mvcc_unique_layer_plans": int(mvcc_plan.metadata.get("unique_layer_plans", 0)),
        "free_blocks_before": free_before,
        "free_blocks_after": free_after,
        "block_leak": block_leak,
        "snapshot_edit_receipt": snap_rec,
        "child_a_edit_receipt": ca_edit_rec,
        "root_splice_info": splice_info,
        "copacked_total_tokens": int(len(sample.token_ids)),
        "per_agent_parity": per_agent_parity,
        "root_turn1_post_splice_parity": {
            "mvcc_max_abs_diff": float(rt1_mvcc_diff.max().item()),
            "mvcc_mean_abs_diff": float(rt1_mvcc_diff.mean().item()),
            "naive_max_abs_diff": float(rt1_naive_diff.max().item()),
            "naive_mean_abs_diff": float(rt1_naive_diff.mean().item()),
        },
        "cross_agent_grad_check": {
            "option_a_detach_false_child_b_emb_max_grad": grad_option_a,
            "option_b_detach_true_child_b_emb_max_grad": grad_option_b,
        },
        "rl_step": {
            "loss": float(rl_loss.item()),
            "grad_norm": grad_norm,
            **loop_grad_stats,
        },
    }


async def _main() -> None:
    looped = ("--looped" in sys.argv) or (os.environ.get("INKLING2_LOOP_E2E", "0") == "1")
    report_path = LOOPED_REPORT_PATH if looped else REPORT_PATH
    assert torch.cuda.device_count() >= 2, f"Need >= 2 GPUs, found {torch.cuda.device_count()}"
    vllm_gpu = 0
    trainer_gpu = 1
    port = _find_free_port()
    vllm_root = f"http://127.0.0.1:{port}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="multiagent_kv_e2e_"))
    model_dir = tmp_dir / ("inkling2_loop_8lx3p" if looped else "inkling2_8l")
    proc: subprocess.Popen | None = None
    try:
        label = "8L x 3-pass Looped Inkling-2-Mini (16 visits)" if looped else "8-layer Inkling-2 MoE"
        print(f"[1/3] Building {label} checkpoint at {model_dir}...")
        text_cfg, trainer_sd = _build_inkling2_checkpoint(model_dir, looped=looped)
        print(f"[2/3] Launching live vLLM {label} HTTP server on GPU {vllm_gpu} port {port}...")
        proc = _launch_vllm_server(model_dir, port, gpu_id=vllm_gpu)
        await _wait_for_server(vllm_root, proc)
        print(f"[3/3] Running live 3-agent KV-DAG rollout ({label}) + single-pass MVCC+R3 parity + Option A/B grad checks...")
        report = await run_multiagent_e2e(vllm_root, model_dir, text_cfg, trainer_sd, trainer_gpu, looped=looped)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
        print(f"\n=== MULTI-AGENT KV-DAG E2E ({label}) PASSED 100% ===")
        print(json.dumps(report, indent=2))
    except Exception:
        if proc is not None and hasattr(proc, "_log_path") and Path(proc._log_path).exists():
            print("\n=== vLLM SERVER LOG TAIL ===")
            print(Path(proc._log_path).read_text()[-6000:])
        raise
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            if hasattr(proc, "_log_file"):
                proc._log_file.close()  # type: ignore[attr-defined]
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(_main())
