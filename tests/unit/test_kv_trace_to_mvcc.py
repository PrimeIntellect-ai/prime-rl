"""CPU unit tests for verifiers v1 Trace -> prime-rl TrainingSample -> MicroBatch -> TensorMicroBatch KV plumbing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import msgspec
import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig
from verifiers.v1.task import TaskData
from verifiers.v1.trace import AgentInfo, TraceTask
from verifiers.v1.types import AssistantMessage, Response, TurnTokens, UserMessage

from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    MutationOp,
    MutationProgram,
    TurnSegment,
)
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.transports.batch.materialize import materialize_bin, pad_micro_batch, prepare_sample
from prime_rl.transports.batch.types import (
    KV_MUTATION_PROGRAM_INFO_KEY,
    KV_UNIT_BLOCK_SIZE_INFO_KEY,
    MicroBatchPlan,
    SampleBody,
    SampleRef,
)
from prime_rl.transports.payload import build_sample
from prime_rl.transports.payload_hook import encode_sample


def _load_compiler_modules():
    # Load the CPU compiler without importing the GPU model registry.
    directory = Path(__file__).resolve().parents[2] / "src/prime_rl/trainer/models/inkling2"
    modules = []
    config_name = "prime_rl.trainer.models.inkling2.configuration_inkling2"
    previous_config = sys.modules.get(config_name)
    try:
        for name in ("configuration_inkling2", "mvcc"):
            spec = importlib.util.spec_from_file_location(f"_kv_test_{name}", directory / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            modules.append(module)
            if name == "configuration_inkling2":
                sys.modules[config_name] = module
    finally:
        if previous_config is None:
            sys.modules.pop(config_name, None)
        else:
            sys.modules[config_name] = previous_config
    return modules


_config, _mvcc = _load_compiler_modules()
Inkling2TextConfig = _config.Inkling2TextConfig
compile_inkling2_mvcc_plan = _mvcc.compile_inkling2_mvcc_plan


def _training_sample(sample, num_tokens=None):
    body, summary = encode_sample(sample)
    body = msgspec.msgpack.decode(msgspec.msgpack.encode(body), type=SampleBody)
    assert body.mutation_program == sample.mutation_program
    assert len(np.frombuffer(body.versions, np.int32)) == len(sample.token_ids)
    assert sum(summary["token_layout"]) == int(np.count_nonzero(sample.mask))
    ref = SampleRef(
        url="http://127.0.0.1",
        id="sample",
        num_tokens=num_tokens if num_tokens is not None else summary["num_tokens"],
        env_name="kv_env",
        trace_id="trace",
        branch_index=sample.branch.index,
        temperature=1.0,
        advantage=1.0,
        kv_unit_block_size=summary.get("kv_unit_block_size"),
    )
    ref = msgspec.msgpack.decode(msgspec.msgpack.encode(ref), type=SampleRef)
    return build_sample(body, ref, MicroBatchPlan(samples=[ref], trained_version=0, min_version=0))


def _build_two_turn_trace_with_mutation_program() -> vf.Trace:
    trace = vf.Trace(
        id="trace-mvcc-001",
        task=TraceTask(type="KVTask", data=TaskData(prompt="solve")),
        agent=AgentInfo(config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))),
    )
    # Turn 0: 16 prompt tokens + 4 generated tokens
    p0 = np.arange(10, 26, dtype=np.int32)
    g0 = np.array([100, 101, 102, 103], dtype=np.int32)
    lp0 = np.array([-0.1, -0.2, -0.3, -0.4], dtype=np.float32)

    # Turn 1: bridged prompt = p0 + g0 + delta1(6 tokens), + 4 generated tokens
    d1 = np.arange(30, 36, dtype=np.int32)
    p1 = np.concatenate([p0, g0, d1])
    g1 = np.array([200, 201, 202, 203], dtype=np.int32)
    lp1 = np.array([-0.5, -0.6, -0.7, -0.8], dtype=np.float32)

    t0 = vf.graph.prepare_turn(trace, [UserMessage(content="turn0")], None, "chat_completions")
    t0.commit(
        Response(
            id="r0",
            created=0,
            model="inkling2",
            message=AssistantMessage(content="act0"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=p0,
                completion_ids=g0,
                completion_logprobs=lp0,
                message_spans=[(0, len(p0))],
            ),
        )
    )

    t1 = vf.graph.prepare_turn(
        trace,
        [UserMessage(content="turn0"), AssistantMessage(content="act0"), UserMessage(content="turn1")],
        None,
        "chat_completions",
    )
    t1.commit(
        Response(
            id="r1",
            created=0,
            model="inkling2",
            message=AssistantMessage(content="ans1"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=p1,
                completion_ids=g1,
                completion_logprobs=lp1,
                bridged=True,
                message_spans=[(0, len(p0)), (len(p0), len(p0) + len(g0)), (len(p0) + len(g0), len(p1))],
            ),
        )
    )

    # Authoritative MutationProgram matching Turn 0 (dropped trailing g0[-1]=103) + Turn 1 ([103] + d1 + g1)
    prog = MutationProgram(
        rollout_id=trace.id,
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=p0.tolist(),
                generated_token_ids=g0.tolist(),
                rollout_logprobs=lp0.tolist(),
                dropped_trailing_token=True,
                edits_after_turn=[
                    MutationOp(op="scale_kv", scope="full_attn", positions=[2, 3, 4], k_scale=1.5, v_scale=1.2),
                    MutationOp(op="evict_and_compact_tokens", positions=[8, 9, 10, 11]),
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[int(g0[-1]), *d1.tolist()],
                generated_token_ids=g1.tolist(),
                rollout_logprobs=lp1.tolist(),
                dropped_trailing_token=False,
                edits_after_turn=[],
            ),
        ],
    )
    trace.info[KV_MUTATION_PROGRAM_INFO_KEY] = prog.to_json()
    trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] = 8
    return trace


def test_trace_to_tensor_micro_batch_and_mvcc_compile_with_padding():
    trace = _build_two_turn_trace_with_mutation_program()
    samples = trace_to_samples(trace)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.mutation_program is not None
    assert sample.kv_unit_block_size == 8
    assert len(sample.token_ids) == 16 + 4 + 6 + 4  # 30 tokens

    # Keep and fetch the body by reference, applying the sink's credit.
    training_sample = _training_sample(sample)
    mb_single = prepare_sample(training_sample)
    assert mb_single.mutation_programs == [sample.mutation_program]
    assert mb_single.kv_unit_block_size == 8
    truncated = _training_sample(sample, num_tokens=24)
    truncated_program = MutationProgram.from_json(truncated.mutation_program)
    assert sum(len(_mvcc.segment_computed_tokens(segment)) for segment in truncated_program.segments) == 24

    # Pack into micro-batches + pad to multiple of 16 (adds 2 padding tokens: 30 -> 32)
    packed = materialize_bin([mb_single])
    padded = pad_micro_batch(packed, padding_size=2)
    assert len(padded.input_ids) == 32
    assert padded.padding == 2
    assert padded.mutation_programs == [sample.mutation_program]

    # Micro batches stay rank-local; only their bodies cross the wire.
    decoded = padded
    assert decoded.mutation_programs == [sample.mutation_program]
    assert decoded.kv_unit_block_size == 8

    # Convert to TensorMicroBatch via DataLoader._micro_batch_to_tensor
    tmb = DataLoader._micro_batch_to_tensor(None, decoded)  # type: ignore[arg-type]
    assert tmb["mutation_programs"] == [sample.mutation_program]
    assert tmb["kv_unit_block_size"] == 8

    # Compile Inkling2MVCCPlan on CPU with padded seq_lens=[32]!
    cfg = Inkling2TextConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        local_layer_ids=[0, 2],
        n_layers_per_attn_res_block=2,
        sliding_window_size=16,
    )
    parsed_progs = [MutationProgram.from_json(p) if p else None for p in tmb["mutation_programs"]]
    plan = compile_inkling2_mvcc_plan(
        parsed_progs,
        tmb["seq_lens"].tolist(),
        cfg,
        unit_block_size=int(tmb["kv_unit_block_size"]),
        device="cpu",
    )
    assert len(plan.layer_plans) == 4
    assert plan.layer_plans[0].q_phys_pos.shape == (1, 32)
    assert plan.layer_plans[0].q_epoch.shape == (1, 32)
    assert int(plan.layer_plans[0].q_epoch.max().item()) == 1
    assert plan.sconv_src_idx.shape[-1] == 32


def test_multiagent_dag_copacking_and_mvcc_compile_both_options():
    from prime_rl.inference.vllm.kv_mutations.mutation_program import (
        AgentTraceProgram,
        ForkSpec,
    )

    def _make_multiagent_trace(detach: bool, shared_edge: bool) -> vf.Trace:
        trace = vf.Trace(
            id=f"trace-dag-{detach}-{shared_edge}",
            task=TraceTask(type="KVMultiTask", data=TaskData(prompt="solve")),
            agent=AgentInfo(config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))),
        )
        # Branch 0: Root Turn 0 (p0=16, g0=4) + Turn 1 (d1=6, g1=4) -> total 30 tokens
        p0 = np.arange(10, 26, dtype=np.int32)
        g0 = np.array([100, 101, 102, 103], dtype=np.int32)
        lp0 = np.array([-0.1, -0.2, -0.3, -0.4], dtype=np.float32)
        d1 = np.arange(30, 36, dtype=np.int32)
        p1 = np.concatenate([p0, g0, d1])
        g1 = np.array([200, 201, 202, 203], dtype=np.int32)
        lp1 = np.array([-0.5, -0.6, -0.7, -0.8], dtype=np.float32)

        t0 = vf.graph.prepare_turn(trace, [UserMessage(content="root0")], None, "chat_completions")
        t0.commit(
            Response(
                id="r0",
                created=0,
                model="inkling2",
                message=AssistantMessage(content="spawn"),
                finish_reason="stop",
                tokens=TurnTokens(prompt_ids=p0, completion_ids=g0, completion_logprobs=lp0, message_spans=[(0, len(p0))]),
            )
        )
        t1 = vf.graph.prepare_turn(
            trace,
            [UserMessage(content="root0"), AssistantMessage(content="spawn"), UserMessage(content="root1")],
            None,
            "chat_completions",
        )
        t1.commit(
            Response(
                id="r1",
                created=0,
                model="inkling2",
                message=AssistantMessage(content="final"),
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=p1,
                    completion_ids=g1,
                    completion_logprobs=lp1,
                    bridged=True,
                    message_spans=[(0, len(p0)), (len(p0), len(p0) + len(g0)), (len(p0) + len(g0), len(p1))],
                ),
            )
        )

        # Branch 1: Child Turn 0 (cp0=8, cg0=4) -> total 12 tokens
        cp0 = np.arange(50, 58, dtype=np.int32)
        cg0 = np.array([300, 301, 302, 303], dtype=np.int32)
        clp0 = np.array([-0.2, -0.3, -0.4, -0.5], dtype=np.float32)
        ct0 = vf.graph.prepare_turn(trace, [UserMessage(content="child0")], None, "chat_completions")
        ct0.commit(
            Response(
                id="c0",
                created=0,
                model="inkling2",
                message=AssistantMessage(content="found"),
                finish_reason="stop",
                tokens=TurnTokens(prompt_ids=cp0, completion_ids=cg0, completion_logprobs=clp0, message_spans=[(0, len(cp0))]),
            )
        )

        if shared_edge:
            # Causal DAG: Root Turn 0 -> Editable Snapshot Fork -> Child Turn 0 -> Root imports Child span -> Root Turn 1!
            prog = MutationProgram(
                rollout_id=trace.id,
                detach_cross_agent_kv=detach,
                agents=[
                    AgentTraceProgram(
                        agent_id="root",
                        branch_index=0,
                        segments=[
                            TurnSegment(
                                turn_idx=0,
                                input_token_ids=p0.tolist(),
                                generated_token_ids=g0.tolist(),
                                rollout_logprobs=lp0.tolist(),
                                dropped_trailing_token=True,
                                edits_after_turn=[
                                    MutationOp(
                                        op="import_span_kv",
                                        scope="all_attn",
                                        src_agent_id="child-1",
                                        src_turn_idx=0,
                                        src_edit_idx=0,
                                        src_positions=[15, 16, 17, 18],
                                        positions=[19, 20, 21, 22],
                                        append=True,
                                        alpha=1.0,
                                    ),
                                    MutationOp(
                                        op="scale_kv",
                                        scope="full_attn",
                                        positions=[19, 20, 21, 22],
                                        k_scale=1.5,
                                        v_scale=1.2,
                                    ),
                                ],
                            ),
                            TurnSegment(
                                turn_idx=1,
                                input_token_ids=[int(g0[-1]), *d1.tolist()],
                                generated_token_ids=g1.tolist(),
                                rollout_logprobs=lp1.tolist(),
                                dropped_trailing_token=False,
                            ),
                        ],
                    ),
                    AgentTraceProgram(
                        agent_id="child-1",
                        branch_index=1,
                            fork_from=ForkSpec(
                                parent_agent_id="root",
                                parent_turn_idx=0,
                                parent_edit_idx=0,
                                snapshot_id="snap:0",
                            fork_edits=[
                                MutationOp(op="evict_and_compact_tokens", positions=[4, 5, 6, 7]),
                                MutationOp(op="scale_kv", scope="full_attn", positions=[0, 1], k_scale=1.25, v_scale=1.0),
                            ],
                        ),
                        segments=[
                            TurnSegment(
                                turn_idx=0,
                                input_token_ids=cp0.tolist(),
                                generated_token_ids=cg0.tolist(),
                                rollout_logprobs=clp0.tolist(),
                                dropped_trailing_token=False,
                            )
                        ],
                    ),
                ],
            )
        else:
            # Isolated mode: 2 agents with NO cross-agent edges -> must stay 2 separate TrainingSamples!
            prog = MutationProgram(
                rollout_id=trace.id,
                agents=[
                    AgentTraceProgram(
                        agent_id="root",
                        branch_index=0,
                        segments=[
                            TurnSegment(turn_idx=0, input_token_ids=p0.tolist(), generated_token_ids=g0.tolist(), rollout_logprobs=lp0.tolist(), dropped_trailing_token=True),
                            TurnSegment(turn_idx=1, input_token_ids=[int(g0[-1]), *d1.tolist()], generated_token_ids=g1.tolist(), rollout_logprobs=lp1.tolist(), dropped_trailing_token=False),
                        ],
                    ),
                    AgentTraceProgram(
                        agent_id="child-1",
                        branch_index=1,
                        segments=[
                            TurnSegment(turn_idx=0, input_token_ids=cp0.tolist(), generated_token_ids=cg0.tolist(), rollout_logprobs=clp0.tolist(), dropped_trailing_token=False),
                        ],
                    ),
                ],
            )
        trace.info[KV_MUTATION_PROGRAM_INFO_KEY] = prog.to_json()
        trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] = 8
        return trace

    cfg = Inkling2TextConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        local_layer_ids=[0, 2],
        n_layers_per_attn_res_block=2,
        sliding_window_size=16,
    )

    # 1. Isolated multi-agent trace -> stays 2 independent TrainingSamples!
    iso_samples = trace_to_samples(_make_multiagent_trace(detach=False, shared_edge=False))
    assert len(iso_samples) == 2

    # 2. Shared-DAG multi-agent trace -> co-packed into 1 TrainingSample (30 + 12 = 42 tokens)
    for detach in (False, True):
        dag_samples = trace_to_samples(_make_multiagent_trace(detach=detach, shared_edge=True))
        assert len(dag_samples) == 1
        s = dag_samples[0]
        assert len(s.token_ids) == 42
        assert s.mutation_program is not None
        # Root's second turn reads from the child at [30, 42). Cutting that
        # checkpoint cannot silently turn the dependent root suffix into plain RL.
        _, summary = encode_sample(s)
        assert summary["unsafe_kv_cuts"] == [(19, 42)]
        partial = _training_sample(s, num_tokens=40)
        assert len(partial.token_ids) == 40
        assert not partial.mask[19:].any()
        assert not partial.advantages[19:].any()
        truncated = MutationProgram.from_json(partial.mutation_program)
        assert _mvcc.program_total_computed_tokens(truncated) == 19
        assert not truncated.agents[0].segments[-1].edits_after_turn
        _mvcc._build_dag_event_schedule(truncated, 0, 40)

        mb = prepare_sample(_training_sample(s))
        packed = materialize_bin([mb])
        padded = pad_micro_batch(packed, padding_size=6)  # 42 -> 48
        tmb = DataLoader._micro_batch_to_tensor(None, padded)  # type: ignore[arg-type]

        parsed = [MutationProgram.from_json(p) if p else None for p in tmb["mutation_programs"]]
        plan = compile_inkling2_mvcc_plan(
            parsed,
            tmb["seq_lens"].tolist(),
            cfg,
            unit_block_size=8,
            device="cpu",
        )
        assert plan.layer_plans[0].q_phys_pos.shape == (1, 48)
        # Child Turn 0 (packed at [30..42)) inherits 15 tokens (19 - 4 evicted) -> phys_pos starts at 15!
        assert int(plan.layer_plans[0].q_phys_pos[0, 30].item()) == 15
        # Root Turn 1 starts at packed index 19 (re-fed trailing token g0[-1]): 19 + 4 imported = phys_pos 23!
        assert int(plan.layer_plans[0].q_phys_pos[0, 19].item()) == 23
        assert int(plan.layer_plans[0].q_phys_pos[0, 20].item()) == 24
        # Verify detach flag propagates into ShadowSteps
        full_layer_plan = plan.layer_plans[1]  # layer 1 is "hybrid" (full_attn)
        assert any(step.kind == "import_append" and step.detach == detach for step in full_layer_plan.shadow_steps)


def test_looped_inkling2_mvcc_per_visit_and_pass_filtering():
    """Verify `compile_inkling2_mvcc_plan` compiles per-visit `(layer_idx, pass_idx)` plans for `Inkling2LoopTextConfig`
    and applies `passes=[1]` edits ONLY to pass-1 visits while sharing cached plans for untouched visits."""
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp, MutationProgram, TurnSegment
    Inkling2LoopTextConfig = _config.Inkling2LoopTextConfig

    loop_cfg = Inkling2LoopTextConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=32,
        swa_head_dim=32,
        local_layer_ids=[0, 1, 2, 4, 5, 6],
        n_layers_per_attn_res_block=2,
        sliding_window_size=64,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=16,
    )
    assert loop_cfg.num_layer_visits == 16

    # 2-turn rollout with a pass-1-only scale_kv on full_attn layers
    prog = MutationProgram(
        rollout_id="loop_pass_filter_01",
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(10, 22)),
                generated_token_ids=[100, 101, 102, 103],
                rollout_logprobs=[-0.1] * 4,
                dropped_trailing_token=True,
                edits_after_turn=[
                    MutationOp(
                        op="scale_kv",
                        scope="full_attn",
                        positions=[0, 1, 2, 3],
                        passes=[1],
                        k_scale=2.0,
                        v_scale=1.5,
                    )
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[103, 30, 31, 32],
                generated_token_ids=[200, 201, 202, 203],
                rollout_logprobs=[-0.2] * 4,
            ),
        ],
    )
    # Computed tokens: Turn 0 = 12 + 3 = 15; Turn 1 = 4 + 3 = 7 => total 22
    plan = compile_inkling2_mvcc_plan([prog], [22], loop_cfg, unit_block_size=8, device="cpu")
    assert len(plan.layer_plans) == 16

    # Layer 3 is full_attn inside core [2..6): visits are (3, 7, 11) for passes (0, 1, 2)!
    v_p0, v_p1, v_p2 = loop_cfg.layer_visit_ids(3)
    assert (v_p0, v_p1, v_p2) == (3, 7, 11)
    assert len(plan.for_visit(v_p0).shadow_steps) == 0
    assert len(plan.for_visit(v_p1).shadow_steps) == 1
    assert plan.for_visit(v_p1).shadow_steps[0].kind == "affine"
    assert len(plan.for_visit(v_p2).shadow_steps) == 0

    # Layer 7 is full_attn in coda (pass 0 only -> visit 15): NOT touched by passes=[1]
    (v_coda,) = loop_cfg.layer_visit_ids(7)
    assert v_coda == 15
    assert len(plan.for_visit(v_coda).shadow_steps) == 0
    assert plan.for_visit(v_coda) is plan.for_visit(v_p0)


def test_mvcc_honors_program_metadata_unit_block_size_and_warns_on_noop_evict_blocks(caplog):
    """Per-document `prog.metadata['unit_block_size']` overrides a mismatched caller default (e.g. 64 vs 16),
    and out-of-range `evict_blocks` emits a loud warning instead of silently dropping 0 tokens."""
    import logging

    cfg = Inkling2TextConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        local_layer_ids=[0],
        n_layers_per_attn_res_block=2,
        sliding_window_size=32,
    )
    # Turn 0: 48 input + 4 generated (dropped trailing -> 51 computed tokens)
    # Evict block 1 (tokens [16..32) under unit_block_size=16) + 2 remainder tokens [16, 17] -> 51 - 18 = 33 live
    prog = MutationProgram(
        rollout_id="ubs_override_01",
        metadata={"unit_block_size": 16},
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(48)),
                generated_token_ids=[100, 101, 102, 103],
                rollout_logprobs=[-0.1] * 4,
                dropped_trailing_token=True,
                edits_after_turn=[
                    MutationOp(op="evict_blocks", blocks=[1]),
                    MutationOp(op="evict_and_compact_tokens", positions=[16, 17]),
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[103, 200, 201],
                generated_token_ids=[202, 203],
                rollout_logprobs=[-0.2, -0.2],
            ),
        ],
    )
    # Caller passes wrong default unit_block_size=64, but prog.metadata["unit_block_size"]=16 must win!
    plan = compile_inkling2_mvcc_plan([prog], [55], cfg, unit_block_size=64, device="cpu")
    # Turn 1 starts at global index 51; physical position must be 51 - 16 - 2 = 33 (NOT 51 - 0 - 2 = 49!)
    assert int(plan.layer_plans[0].q_phys_pos[0, 51].item()) == 33
    assert int(plan.layer_plans[1].q_phys_pos[0, 51].item()) == 33

    # Verify out-of-range evict_blocks warns loudly
    bad_prog = MutationProgram(
        rollout_id="ubs_noop_warn_01",
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(32)),
                generated_token_ids=[100, 101],
                rollout_logprobs=[-0.1, -0.1],
                dropped_trailing_token=True,
                edits_after_turn=[MutationOp(op="evict_blocks", blocks=[10])],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[101, 200],
                generated_token_ids=[201, 202],
                rollout_logprobs=[-0.2, -0.2],
            ),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="prime_rl.trainer.models.inkling2.mvcc"):
        compile_inkling2_mvcc_plan([bad_prog], [36], cfg, unit_block_size=64, device="cpu")
    assert any("dropped 0 positions" in rec.message for rec in caplog.records)


def _dense_mvcc_flex_attention(query, key, value, score_mod, block_mask, scale, enable_gqa, return_lse=False, return_aux=None):
    """Exact CPU reference for `mvcc_flex_attention` supporting `KV_LEN >= Q_LEN`."""
    from types import SimpleNamespace

    import torch

    batch, heads, q_len, _ = query.shape
    kv_len = key.shape[2]
    if enable_gqa:
        key = key.repeat_interleave(heads // key.shape[1], dim=1)
        value = value.repeat_interleave(heads // value.shape[1], dim=1)
    b = torch.arange(batch, device=query.device)[:, None, None, None]
    h = torch.arange(heads, device=query.device)[None, :, None, None]
    q_idx = torch.arange(q_len, device=query.device)[None, None, :, None]
    kv_idx = torch.arange(kv_len, device=query.device)[None, None, None, :]
    scores = score_mod(query @ key.transpose(-1, -2) * scale, b, h, q_idx, kv_idx)
    scores = scores.masked_fill(~block_mask.mask_mod(b, h, q_idx, kv_idx), float("-inf"))
    out = scores.softmax(-1) @ value
    lse = scores.logsumexp(-1)
    if return_aux is not None:
        return out, SimpleNamespace(lse=lse)
    return out, lse


def test_mvcc_bucketing_numerical_identity_and_warmup_wiring(monkeypatch):
    """Verify epoch + shadow-KV bucketing matches unbucketed MVCC bit-for-bit in forward+backward,
    and that `warmup.synthetic_micro_batch` attaches valid MVCC programs when `config.kv_programming=True`."""
    pytest.importorskip("triton", reason="Model forward requires the GPU kernel dependencies")
    import torch

    from prime_rl.configs.components.trainer import TrainerConfig
    from prime_rl.trainer.models.inkling2 import mvcc as mvcc_mod
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM
    from prime_rl.trainer.rl.warmup import synthetic_micro_batch

    monkeypatch.setattr(mvcc_mod, "mvcc_flex_attention", _dense_mvcc_flex_attention)
    torch.manual_seed(7)
    cfg = Inkling2TextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        local_layer_ids=[0],
        sliding_window_size=32,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
    )
    model = Inkling2ForCausalLM(cfg).eval()

    # Multi-turn program with both eviction and shadow-column scale_kv on full_attn layer 1
    prog = MutationProgram(
        rollout_id="bucket_parity_01",
        metadata={"unit_block_size": 8},
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(10, 34)),
                generated_token_ids=[100, 101, 102, 103],
                rollout_logprobs=[-0.1] * 4,
                dropped_trailing_token=True,
                edits_after_turn=[
                    MutationOp(op="scale_kv", scope="full_attn", positions=[2, 3, 4, 5], k_scale=1.6, v_scale=0.8),
                    MutationOp(op="evict_and_compact_tokens", positions=[12, 13, 14, 15]),
                ],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[103, 40, 41, 42, 43],
                generated_token_ids=[110, 111, 112, 113],
                rollout_logprobs=[-0.2] * 4,
                dropped_trailing_token=True,
                edits_after_turn=[
                    MutationOp(op="evict_and_compact_tokens", positions=[20, 21]),
                ],
            ),
            TurnSegment(
                turn_idx=2,
                input_token_ids=[113, 50, 51, 52],
                generated_token_ids=[120, 121],
                rollout_logprobs=[-0.3] * 2,
                dropped_trailing_token=False,
            ),
        ],
    )
    # Computed tokens: (24+3) + (5+3) + (4+2) = 41; pad to 48
    seq_len = 48
    input_ids = torch.randint(0, 256, (1, seq_len))
    seq_lens = torch.tensor([seq_len], dtype=torch.long)

    plan_raw = compile_inkling2_mvcc_plan([prog], [seq_len], cfg, unit_block_size=8, device="cpu", pad_to_buckets=False)
    plan_bkt = compile_inkling2_mvcc_plan([prog], [seq_len], cfg, unit_block_size=8, device="cpu", pad_to_buckets=True)

    MVCC_MIN_EPOCH_BUCKET = _mvcc.MVCC_MIN_EPOCH_BUCKET

    # Verify bucketed shapes: epochs -> MVCC_MIN_EPOCH_BUCKET (64); layer 0 (sliding, no shadow) -> seq_len; layer 1 (full, +4 shadow) -> seq_len + 512
    assert plan_bkt.layer_plans[0].kv_phys_pos.shape == (1, MVCC_MIN_EPOCH_BUCKET, seq_len)
    assert plan_bkt.layer_plans[0].has_shadow_steps is False
    assert plan_bkt.layer_plans[1].kv_phys_pos.shape == (1, MVCC_MIN_EPOCH_BUCKET, seq_len + 512)
    assert plan_bkt.layer_plans[1].has_shadow_steps is True
    assert plan_bkt.layer_plans[1].raw_kv_len == seq_len + 4

    with torch.no_grad():
        out_raw = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=plan_raw).last_hidden_state
        out_bkt = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=plan_bkt).last_hidden_state
    assert torch.allclose(out_raw, out_bkt, atol=1e-5, rtol=1e-5), (
        f"Bucketed MVCC diverged from unbucketed: max_diff={(out_raw - out_bkt).abs().max().item()}"
    )

    # Verify warmup synthetic_micro_batch attaches valid MVCC mutation_programs when kv_programming=True
    t_cfg = TrainerConfig(kv_programming=True)
    gen = torch.Generator().manual_seed(0)
    mb = synthetic_micro_batch([24, 24], model, t_cfg, gen)
    assert mb.get("mutation_programs") is not None
    assert len(mb["mutation_programs"]) == 2
    assert mb.get("kv_unit_block_size") == 16
    w_progs = [MutationProgram.from_json(p) for p in mb["mutation_programs"]]
    w_plan = compile_inkling2_mvcc_plan(w_progs, mb["seq_lens"].tolist(), cfg, unit_block_size=16, device="cpu")
    assert w_plan.layer_plans[0].kv_phys_pos.shape == (1, MVCC_MIN_EPOCH_BUCKET, 48)
    assert w_plan.layer_plans[0].has_shadow_steps is False
    # Warmup preserves last 3 tokens so sconv stays sequential (O(1) CP halo path)
    assert w_plan.sconv_is_identity is True
    assert w_plan.effective_sconv_src_idx is None
    # Eviction-only batch shares kv_phys_pos across full_attn and swa_attn
    assert w_plan.layer_plans[0].kv_phys_pos is w_plan.layer_plans[1].kv_phys_pos
    assert w_plan.metadata["unique_kv_layouts"] == 1


def test_mvcc_torch_compile_zero_recompiles_across_varying_epochs_and_shadow_ops(monkeypatch):
    """Verify compiled CheckpointWrapper(Inkling2DecoderLayer) incurs ZERO Dynamo recompiles
    across varying turn/epoch counts (1..12) and varying shadow_steps parameters."""
    pytest.importorskip("triton", reason="Model forward requires the GPU kernel dependencies")
    import torch
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper

    from prime_rl.trainer.models.inkling2 import mvcc as mvcc_mod
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM

    monkeypatch.setattr(mvcc_mod, "mvcc_flex_attention", _dense_mvcc_flex_attention)
    torch._dynamo.reset()
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    torch.manual_seed(11)
    cfg = Inkling2TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        local_layer_ids=[0],
        sliding_window_size=32,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
    )
    model = Inkling2ForCausalLM(cfg).eval()
    # Mirror apply_ac + apply_compile on every decoder layer (CPU backend="eager" tests Dynamo guards/recompiles fast)
    for i in range(len(model.model.layers)):
        wrapped = checkpoint_wrapper(model.model.layers[i], checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        wrapped.compile(fullgraph=False, backend="eager")
        model.model.layers[i] = wrapped

    seq_len = 64
    input_ids = torch.randint(0, 128, (1, seq_len))
    seq_lens = torch.tensor([seq_len], dtype=torch.long)

    def _make_evict_prog(num_turns: int) -> MutationProgram:
        segs = []
        per_t = seq_len // num_turns
        rem = seq_len - per_t * num_turns
        for t in range(num_turns):
            n = per_t + (rem if t == num_turns - 1 else 0)
            edits = (
                [MutationOp(op="evict_and_compact_tokens", positions=[0, 1])]
                if t < num_turns - 1 and n >= 5
                else []
            )
            segs.append(
                TurnSegment(
                    turn_idx=t,
                    input_token_ids=[t + 1] * n,
                    generated_token_ids=[],
                    rollout_logprobs=[],
                    dropped_trailing_token=False,
                    edits_after_turn=edits,
                )
            )
        return MutationProgram(rollout_id=f"ev-{num_turns}", metadata={"unit_block_size": 16}, segments=segs)

    # 1. Warmup pure-eviction MVCC graph (E=2 -> bucket 16, S_kv=64)
    p_warm = compile_inkling2_mvcc_plan([_make_evict_prog(2)], [seq_len], cfg, unit_block_size=16, device="cpu")
    with torch.no_grad():
        _ = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=p_warm)

    frames_after_warmup = torch._dynamo.utils.counters["frames"]["total"]
    # Run varying turn counts (1, 3, 5, 8, 12) -> ALL must hit the exact cached Dynamo graph (0 recompiles!)
    for n_turns in (1, 3, 5, 8, 12):
        plan = compile_inkling2_mvcc_plan([_make_evict_prog(n_turns)], [seq_len], cfg, unit_block_size=16, device="cpu")
        with torch.no_grad():
            _ = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=plan)
    assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_warmup, (
        f"Unexpected Dynamo recompiles across varying pure-eviction turn counts: "
        f"{torch._dynamo.utils.counters['frames']['total']} vs {frames_after_warmup}"
    )

    # 2. Warmup shadow-edit MVCC graph once (has_shadow_steps=True, S_kv=64+512), then vary scale/heads/op count -> 0 recompiles!
    def _make_shadow_prog(edits: list[MutationOp]) -> MutationProgram:
        return MutationProgram(
            rollout_id="sh",
            metadata={"unit_block_size": 16},
            segments=[
                TurnSegment(turn_idx=0, input_token_ids=[1] * 32, generated_token_ids=[], rollout_logprobs=[], edits_after_turn=edits),
                TurnSegment(turn_idx=1, input_token_ids=[2] * 32, generated_token_ids=[], rollout_logprobs=[]),
            ],
        )

    p_sh0 = compile_inkling2_mvcc_plan(
        [_make_shadow_prog([MutationOp(op="scale_kv", scope="full_attn", positions=[0, 1, 2], k_scale=1.2, v_scale=0.9)])],
        [seq_len],
        cfg,
        unit_block_size=16,
        device="cpu",
    )
    with torch.no_grad():
        _ = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=p_sh0)
    frames_after_shadow_warmup = torch._dynamo.utils.counters["frames"]["total"]

    diverse_shadow_edits = [
        [MutationOp(op="scale_kv", scope="full_attn", positions=[4, 5, 6, 7, 8], k_scale=2.5, v_scale=1.1, heads=[0])],
        [
            MutationOp(op="scale_kv", scope="full_attn", positions=[1, 2], k_scale=0.5, v_scale=1.5),
            MutationOp(op="copy_span_kv", scope="full_attn", src_positions=[10, 11], positions=[20, 21], alpha=0.7),
        ],
    ]
    for edits in diverse_shadow_edits:
        plan = compile_inkling2_mvcc_plan([_make_shadow_prog(edits)], [seq_len], cfg, unit_block_size=16, device="cpu")
        with torch.no_grad():
            _ = model.model(input_ids=input_ids, seq_lens=seq_lens, mvcc_plan=plan)
    assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_shadow_warmup, (
        f"Unexpected Dynamo recompiles across diverse shadow_steps: "
        f"{torch._dynamo.utils.counters['frames']['total']} vs {frames_after_shadow_warmup}"
    )


def test_trace_to_samples_guards_mismatched_and_multiagent_fallback_programs():
    """Verify orchestrator `trace_to_samples` catches mismatched token counts, never attaches a
    multi-agent DAG onto a single branch, and drops incomplete DAG components cleanly."""
    from prime_rl.inference.vllm.kv_mutations.mutation_program import (
        AgentTraceProgram,
        ForkSpec,
    )

    # 1. Single-branch trace whose MutationProgram has more computed tokens than branch.token_ids
    trace_bad = _build_two_turn_trace_with_mutation_program()
    bad_prog = MutationProgram(
        rollout_id=trace_bad.id,
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(100)),
                generated_token_ids=list(range(20)),
                rollout_logprobs=[-0.1] * 20,
                dropped_trailing_token=False,
            )
        ],
    )
    trace_bad.info[KV_MUTATION_PROGRAM_INFO_KEY] = bad_prog.to_json()
    assert trace_to_samples(trace_bad) == []

    # 2. Single-branch trace where default program is multi-agent and by_branch misses "0"
    trace_multi_fallback = _build_two_turn_trace_with_mutation_program()
    b0_len = len(trace_multi_fallback.branches[0].token_ids)
    multi_prog = MutationProgram(
        rollout_id=trace_multi_fallback.id,
        agents=[
            AgentTraceProgram(
                agent_id="root",
                branch_index=None,  # wiped!
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=list(range(b0_len)),
                        generated_token_ids=[],
                        rollout_logprobs=[],
                        dropped_trailing_token=False,
                    )
                ],
            ),
            AgentTraceProgram(
                agent_id="child",
                branch_index=None,
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[1, 2, 3, 4],
                        generated_token_ids=[5, 6],
                        rollout_logprobs=[-0.1, -0.2],
                        dropped_trailing_token=False,
                    )
                ],
            ),
        ],
    )
    trace_multi_fallback.info[KV_MUTATION_PROGRAM_INFO_KEY] = multi_prog.to_json()
    trace_multi_fallback.info.pop("kv_mutation_programs", None)
    assert trace_to_samples(trace_multi_fallback) == []

    # 3. Multi-branch trace with a cross-agent fork whose parent is missing a branch mapping
    trace_incomplete = _build_two_turn_trace_with_mutation_program()
    cp0 = np.arange(50, 58, dtype=np.int32)
    cg0 = np.array([300, 301], dtype=np.int32)
    ct0 = vf.graph.prepare_turn(trace_incomplete, [UserMessage(content="child0")], None, "chat_completions")
    ct0.commit(
        Response(
            id="c0",
            created=0,
            model="inkling2",
            message=AssistantMessage(content="found"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=cp0,
                completion_ids=cg0,
                completion_logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            ),
        )
    )
    incomplete_dag = MutationProgram(
        rollout_id=trace_incomplete.id,
        agents=[
            AgentTraceProgram(
                agent_id="ghost_parent",
                branch_index=99,  # non-existent branch!
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[999, 998, 997],
                        generated_token_ids=[996],
                        rollout_logprobs=[-0.1],
                        dropped_trailing_token=False,
                    )
                ],
            ),
            AgentTraceProgram(
                agent_id="child",
                branch_index=1,
                fork_from=ForkSpec(parent_agent_id="ghost_parent", parent_turn_idx=0, parent_edit_idx=0),
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=cp0.tolist(),
                        generated_token_ids=cg0.tolist(),
                        rollout_logprobs=[-0.1, -0.2],
                        dropped_trailing_token=False,
                    )
                ],
            ),
        ],
    )
    trace_incomplete.info[KV_MUTATION_PROGRAM_INFO_KEY] = incomplete_dag.to_json()
    assert trace_to_samples(trace_incomplete) == []


def test_mvcc_rejects_ambiguous_event_keys():
    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram, ForkSpec

    turn = TurnSegment(0, [1], [], [])
    parent = AgentTraceProgram("a", segments=[turn])
    duplicate = MutationProgram("duplicate", segments=[turn, turn])
    with pytest.raises(ValueError, match="Duplicate turn"):
        _mvcc._build_dag_event_schedule(duplicate, 0, 2)
    with pytest.raises(ValueError, match="Duplicate agent"):
        _mvcc._build_dag_event_schedule(MutationProgram("dup", agents=[parent, parent]), 0, 2)
    child = AgentTraceProgram("b", fork_from=ForkSpec("a", 0, parent_edit_idx=1), segments=[turn])
    with pytest.raises(ValueError, match="Invalid edit count"):
        _mvcc._build_dag_event_schedule(MutationProgram("bad", agents=[parent, child]), 0, 2)
    with pytest.raises(ValueError, match="one program per document"):
        compile_inkling2_mvcc_plan([None], [1, 1], Inkling2TextConfig(), device="cpu")


@pytest.mark.parametrize("window", [1, 37, 128, 257, 1024])
def test_sparse_mvcc_tiles_match_dense_flex_attention(window):
    """Cover a tile split across epochs, an unaligned document boundary and scattered shadow keys."""
    import torch
    from torch.nn.attention.flex_attention import create_block_mask

    edits = [
        MutationOp(op="evict_blocks", blocks=[2, 8]),
        MutationOp(op="evict_and_compact_tokens", positions=[0, 3, 140]),
        MutationOp(op="scale_kv", positions=list(range(36, 206, 2)), k_scale=1.5),
        MutationOp(op="copy_span_kv", positions=[70, 18, 10], src_positions=[2, 5, 73]),
    ]
    program = MutationProgram(
        rollout_id="sparse",
        metadata={"unit_block_size": 16},
        segments=[
            TurnSegment(0, [1] * 298, [], [], edits_after_turn=edits),
            TurnSegment(1, [1] * 63, [], []),
            TurnSegment(2, [1] * 197, [], []),
        ],
    )
    config = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0], sliding_window_size=window)
    plan = compile_inkling2_mvcc_plan([program, None], [558, 280], config, device="cpu", pad_to_buckets=False)
    for layer in plan.layer_plans:
        mask = layer.block_mask
        dense = create_block_mask(mask.mask_mod, 1, None, 838, layer.total_kv_len, device="cpu")
        # Full blocks bypass mask_mod altogether, so equality of the union alone is insufficient.
        for direction in ("kv", "q"):
            for prefix in ("", "full_"):
                for field in ("num_blocks", "indices"):
                    key = f"{prefix}{direction}_{field}"
                    assert torch.equal(getattr(mask, key), getattr(dense, key)), key


def test_shadow_edits_round_like_live_bf16_cache_and_bound_gradients():
    import torch

    # The three coefficients give different BF16 values if multiply and add
    # are promoted to FP32 together, or if the forward scale is clipped.
    x = torch.linspace(-3.0, 3.0, 64, dtype=torch.bfloat16).reshape(1, 1, 8, 8).requires_grad_()
    positions = torch.arange(4)
    steps = [
        _mvcc.ShadowStep("affine", src_indices=positions, k_scale=3.7, k_bias=0.52, v_scale=-4.1, v_bias=-0.32),
        _mvcc.ShadowStep("copy_blend", src_indices=positions, dst_indices=positions + 4, alpha=0.37),
    ]
    k, v = _mvcc._materialize_shadow_kv_eager(x, x, steps, 16)
    assert torch.equal(k[:, :, 8:12], x[:, :, :4] * 3.7 + 0.52)
    assert torch.equal(v[:, :, 8:12], x[:, :, :4] * -4.1 - 0.32)
    assert torch.equal(k[:, :, 12:], 0.63 * x[:, :, 4:] + 0.37 * x[:, :, :4])
    (k[:, :, 8:12] - v[:, :, 8:12]).sum().backward()
    assert torch.all(x.grad[:, :, :4] == 4)
    assert torch.all(x.grad[:, :, 4:] == 0)


@pytest.mark.parametrize("detach", [False, True])
def test_shadow_sparse_backward_matches_native_history(detach):
    """Repeated reads, overlapping copy, local CP heads, null imports and a gradient barrier."""
    import torch

    torch.manual_seed(321)
    x = torch.randn((2, 11, 2, 4), dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    src = torch.tensor([3, 2, 5, 9])
    mask = torch.tensor([True, False]).view(1, 2, 1, 1)
    steps = [
        _mvcc.ShadowStep("affine", src_indices=src, k_scale=1.75, k_bias=-0.1, heads=(2,), unique_indices=True),
        _mvcc.ShadowStep("copy_blend", src_indices=src + 5, dst_indices=src, alpha=0.31, unique_indices=True),
        _mvcc.ShadowStep("zero", zero_count=1),
        _mvcc.ShadowStep("import_append", src_indices=torch.tensor([17, 17, 17, -1]), detach=detach, heads=(2,)),
    ]

    base = x.index_select(2, src)
    expected = torch.cat([x, torch.where(mask, base * 1.75 - 0.1, base)], dim=2)
    copied = 0.69 * expected.index_select(2, src) + 0.31 * expected.index_select(2, src + 5)
    expected = torch.cat([expected, copied, torch.zeros_like(x[:, :, :1])], dim=2)
    imported = expected.index_select(2, torch.tensor([17, 17, 17]))
    imported = torch.where(mask, imported.detach() if detach else imported, 0.0)
    expected = torch.cat([expected, imported, torch.zeros_like(x[:, :, :3])], dim=2)
    actual, _ = _mvcc._materialize_shadow_kv_eager(x, x, steps, expected.shape[2], (2, 3))
    grad = torch.randn_like(expected)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(expected, x, grad)[0])


def test_wire_format_matches_verifiers_and_snapshots_edit_arrays():
    from verifiers.v1.kv.types import MutationProgram as VerifierProgram

    op = MutationOp("copy_span_kv", src_positions=[1], positions=[0], heads=[1], alpha=0.375)
    segment = TurnSegment(0, [1, 4], [5, 6], [-0.123456789, -float("inf")], edits_after_turn=[op])
    program = MutationProgram("cache", segments=[segment])
    wire = program.to_json()
    for cls in (MutationProgram, VerifierProgram):
        decoded = cls.from_json(wire)
        copy = decoded.segments[0].to_dict()
        copy["input_token_ids"][0] = 22
        copy["edits_after_turn"][0]["positions"][0] = 33
        assert decoded.to_json() == wire
    segment.rollout_logprobs[-1] = -1e-8
    assert MutationProgram.from_json(program.to_json()) == program


def test_trace_rejects_equal_length_wrong_tokens_and_future_checkpoints():
    from prime_rl.orchestrator.trajectories import _validate_mutation_program_for_sample

    trace = _build_two_turn_trace_with_mutation_program()
    key = KV_MUTATION_PROGRAM_INFO_KEY
    prog = MutationProgram.from_json(trace.info[key])
    prog.segments[1].generated_token_ids[0] += 1
    trace.info[key] = prog.to_json()
    assert trace_to_samples(trace) == []

    read = MutationOp("import_span_kv", src_positions=[0], src_agent_id="r", src_turn_idx=0, append=True)
    prog = MutationProgram("self", [TurnSegment(0, [10], [], [], edits_after_turn=[read])], metadata={"agent_id": "r"})
    for invalid in (None, -1, 1, 2):
        read.src_edit_idx = invalid
        assert not _validate_mutation_program_for_sample(prog, 1)[0]
        with pytest.raises(ValueError, match="Cycle|Invalid edit count"):
            _mvcc._build_dag_event_schedule(prog, 0, 1)
    read.src_edit_idx = 0
    assert _validate_mutation_program_for_sample(prog, 1) == (True, "")
    assert _mvcc._build_dag_event_schedule(prog, 0, 1)[0] == [("turn", "r", 0), ("edit", "r", 0, 0)]


def test_trace_decodes_single_branch_default_program_once(monkeypatch):
    trace = _build_two_turn_trace_with_mutation_program()
    decode = MutationProgram.from_json
    decoded = []

    def count(payload):
        decoded.append(payload)
        return decode(payload)

    monkeypatch.setattr(MutationProgram, "from_json", count)
    assert len(trace_to_samples(trace)) == 1
    assert len(decoded) == 1


@pytest.mark.parametrize("pad", [0, 67])
@pytest.mark.parametrize("parked", [False, True])
def test_fork_checkpoint_excludes_padding_and_uncached_final_sample(pad, parked):
    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram, ForkSpec

    # Reverse declaration order makes the producer the final (padded) turn.
    # Its final token is a real training target but was never decoded into parked KV.
    source = TurnSegment(0, [10] * 5, [11, 12], [-0.1, -0.1], dropped_trailing_token=False)
    child = TurnSegment(0, [13, 14], [], [])
    program = MutationProgram(
        "padded",
        agents=[
            AgentTraceProgram("child", fork_from=ForkSpec("root", 0), segments=[child]),
            AgentTraceProgram("root", segments=[source]),
        ],
        metadata={"parked_excludes_last_sample": parked},
    )
    config = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0])
    plan = compile_inkling2_mvcc_plan([program], [9 + pad], config, device="cpu")
    n = 7 - int(parked)
    assert plan.position_ids[0, :2].tolist() == [n, n + 1]
    assert plan.sconv_src_idx[1, 0, 0].item() == 2 + n - 1
    for layer in plan.layer_plans:
        assert layer.kv_phys_pos[0, 0, 2 : 2 + n].tolist() == list(range(n))
        assert (layer.kv_phys_pos[0, 0, 2 + n :] == -1).all()
        assert layer.kv_phys_pos[0, 1, 8].item() == 6


def test_dag_prefix_preserves_transitive_edit_checkpoints():
    from prime_rl.inference.vllm.kv_mutations.mutation_program import (
        AgentTraceProgram,
        ForkSpec,
        safe_kv_cut,
    )

    # b forks from c after c's edit. a consumes b. d is independent.
    read = MutationOp("import_span_kv", src_agent_id="b", src_turn_idx=0, src_edit_idx=0, src_positions=[0])
    write = MutationOp("scale_kv", positions=[0], k_scale=0.5)
    prog = MutationProgram(
        "prefix",
        agents=[
            AgentTraceProgram("a", segments=[TurnSegment(0, [1, 2], [], [], edits_after_turn=[read]),
                                            TurnSegment(1, [3], [], [])]),
            AgentTraceProgram("b", fork_from=ForkSpec("c", 0, 1), segments=[TurnSegment(0, [4, 5], [], [])]),
            AgentTraceProgram("c", segments=[TurnSegment(0, [6, 7], [], [], edits_after_turn=[write])]),
            AgentTraceProgram("d", segments=[TurnSegment(0, [8, 9], [], [])]),
        ],
    )
    expected = [0, 1, 2, 2, 2, 2, 2, 2, 8, 9]
    for n, size in enumerate(expected):
        assert safe_kv_cut(n, prog.unsafe_cuts()) == size
        cut = prog.truncate(n)
        assert _mvcc.program_total_computed_tokens(cut) == size
        if size:
            _mvcc._build_dag_event_schedule(cut, 0, size, allow_padding=False)
    assert prog.truncate(9).to_json() == prog.to_json()


def test_sliding_residency_filters_both_ends_and_revives_zeros():
    import torch

    # Source 0 is retired. Destination 1 is also retired. Only 5 -> 10
    # remains valid in sliding layers, while full attention copies all pairs.
    ops = [
        MutationOp("copy_span_kv", src_positions=[0, 4, 5], positions=[8, 1, 10], swa_starts=[4, 4, 4]),
        MutationOp("evict_blocks", scope="all", blocks=[1], swa_starts=[4, 4, 0]),
        MutationOp("affine_kv", scope="swa_attn", positions=[1], k_bias=0.25),
    ]
    program = MutationProgram("window", segments=[
        TurnSegment(0, list(range(11)), [], [], edits_after_turn=ops),
        TurnSegment(1, [80, 81], [], []),
    ])
    config = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0], sliding_window_size=8)
    program = MutationProgram.from_json(program.to_json())
    plan = compile_inkling2_mvcc_plan([program], [13], config, unit_block_size=4, device="cpu", pad_to_buckets=False)
    for layer in plan.layer_plans:
        x = torch.arange(1, 14, dtype=torch.float32).view(1, 1, 13, 1).requires_grad_()
        k, _ = layer.materialize_kv(x, x)
        order = layer.kv_phys_pos[0, 1]
        visible = k.flatten()[order[:, None].eq(torch.arange(7)).int().argmax(dim=0)]
        if layer.is_sliding:
            assert visible.tolist() == [0.0, 0.25, 0.0, 0.0, 9.0, 10.0, 6.0]
            visible.sum().backward()
            assert x.grad.flatten().nonzero().flatten().tolist() == [5, 8, 9]
        else:
            assert visible.tolist() == [1.0, 5.0, 3.0, 4.0, 1.0, 10.0, 6.0]


@pytest.mark.parametrize("hidden_shards", [1, 2])
def test_convolution_value_replay_preserves_rank_local_head_selection_and_gradients(hidden_shards):
    import torch

    op = MutationOp(
        "affine_kv", scope="sconv", layer_ids=[1], heads=[1], positions=[7],
        k_scale=0.5, k_bias=2.0, v_scale=-1.0, v_bias=-8.0,
        sconv_starts=[4, 4, 4], sconv_tp_layout=[2, hidden_shards],
    )
    program = MutationProgram("sconv", segments=[
        TurnSegment(0, list(range(8)), [], [], edits_after_turn=[op]),
        TurnSegment(1, [8, 9], [], []),
    ])
    config = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0], num_key_value_heads=4, swa_num_key_value_heads=4)
    plan = compile_inkling2_mvcc_plan([program], [10], config, device="cpu")
    assert all(not layer.has_shadow_steps for layer in plan.layer_plans)
    for hidden in (False, True):
        x = torch.arange(80, dtype=torch.bfloat16).view(1, 10, 8).requires_grad_()
        replay = plan.sconv_for_visit(1)
        edited = replay.materialize(x, hidden_stream=hidden)
        tap = edited[:, replay.src_idx[1, 0, 8]]
        mask = torch.tensor([False, False, True, True] if hidden and hidden_shards == 1 else [False, True] * 2)
        mask = mask.repeat_interleave(2)
        assert torch.equal(tap, torch.where(mask, x[:, 7] * 0.5 + 2.0, x[:, 7]))
        tap.sum().backward()
        assert torch.equal(x.grad[0, 7], torch.where(mask, 0.5, 1.0))
        assert x.grad.count_nonzero() == 8


def test_convolution_fork_stops_parent_gradient_on_detached_replay():
    import torch

    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram, ForkSpec

    program = MutationProgram(
        "detached", detach_cross_agent_kv=True, agents=[
            AgentTraceProgram("a", segments=[TurnSegment(0, [1, 2, 3], [], [])]),
            AgentTraceProgram("b", fork_from=ForkSpec("a", 0), segments=[TurnSegment(0, [4], [], [])]),
        ],
    )
    config = Inkling2TextConfig(num_hidden_layers=1, local_layer_ids=[], num_key_value_heads=2)
    plan = compile_inkling2_mvcc_plan([program], [4], config, device="cpu")
    replay = plan.sconv_for_visit(0)
    x = torch.arange(32, dtype=torch.float32).view(1, 4, 8).requires_grad_()
    values = replay.materialize(x)
    boundary = values[:, replay.src_idx[:2, 0, 3]]
    assert torch.equal(boundary, x[:, [3, 2]])
    boundary.sum().backward()
    assert not x.grad[:, :3].any()
    assert x.grad[0, 3].eq(1).all()


def test_per_visit_renorm_shares_geometry_but_preserves_coefficients_and_gradients():
    import torch

    ops = []
    for positions in ([20], [2, 6, 9], [2, 6, 9]):
        for i in range(4):
            ops.append(MutationOp(
                "affine_kv", positions=positions, heads=[i % 2], layer_ids=[i],
                k_scale=i + 2, v_scale=-(i + 1), k_bias=0.5 * i, v_bias=2.0, swa_starts=[4, 4, 4],
            ))
    prog = MutationProgram("renorm", segments=[
        TurnSegment(0, list(range(12)), [], [], edits_after_turn=ops),
        TurnSegment(1, [14, 15], [], []),
    ])
    cfg = Inkling2TextConfig(num_hidden_layers=4, local_layer_ids=[0, 1], sliding_window_size=8)
    plan = compile_inkling2_mvcc_plan([prog], [14], cfg, device="cpu", pad_to_buckets=False)
    assert plan.metadata["unique_kv_layouts"] == 2
    for i, layer in enumerate(plan.layer_plans):
        peer = plan.layer_plans[i ^ 1]
        assert layer.kv_phys_pos is peer.kv_phys_pos
        assert layer.block_mask is peer.block_mask
        assert layer.shadow_steps[0].src_indices is peer.shadow_steps[0].src_indices
        assert len(layer.shadow_steps) == 2
        pos = [6, 9] if i < 2 else [2, 6, 9]
        x = torch.arange(1, 29, dtype=torch.float32).view(1, 2, 14, 1).requires_grad_()
        k, v = layer.materialize_kv(x, x)
        n = len(pos)
        for values, scale, bias in ((k, i + 2, 0.5 * i), (v, -(i + 1), 2.0)):
            assert torch.equal(values[:, 1 - i % 2, -n:], x[:, 1 - i % 2, pos])
            want = (x[:, i % 2, pos] * scale + bias) * scale + bias
            assert torch.equal(values[:, i % 2, -n:], want)
        (k[:, :, -n:] + v[:, :, -n:]).sum().backward()
        expected = torch.zeros_like(x)
        expected[:, i % 2, pos] = min(i + 2, 2) ** 2 + min(i + 1, 2) ** 2  # gain limit per edit
        expected[:, 1 - i % 2, pos] = 2
        assert torch.equal(x.grad, expected)


def test_matching_positions_do_not_share_geometry_across_turns_or_distinct_window_starts():
    cfg = Inkling2TextConfig(num_hidden_layers=3, local_layer_ids=[0, 1, 2], sliding_window_size=8)
    ops = [
        MutationOp("scale_kv", positions=[2, 7], layer_ids=[i], swa_starts=[0, 4 * i, 0]) for i in range(2)
    ]
    prog = MutationProgram("barrier", segments=[
        TurnSegment(0, list(range(12)), [], [], edits_after_turn=ops),
        TurnSegment(1, [13], [], [], edits_after_turn=[MutationOp("scale_kv", positions=[2, 7], layer_ids=[2])]),
        TurnSegment(2, [14], [], []),
    ])
    plan = compile_inkling2_mvcc_plan([prog], [14], cfg, device="cpu", pad_to_buckets=False)
    assert plan.metadata["unique_kv_layouts"] == 3
    early, partial, late = plan.layer_plans
    assert partial.shadow_steps[0].src_indices.tolist() == [7]
    assert early.kv_phys_pos[0, 1, 2] < 0
    assert late.kv_phys_pos[0, 1, 2] == 2


@pytest.mark.parametrize("checkpoint", [False, True])
def test_cross_agent_stop_gradient_preserves_import_from_self(checkpoint):
    import torch

    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram

    source = dict(src_agent_id="solo", src_turn_idx=0, src_edit_idx=0) if checkpoint else {}
    op = MutationOp("import_span_kv", scope="all", append=True, src_positions=[5, 6], **source)
    prog = MutationProgram("own", detach_cross_agent_kv=True, agents=[
        AgentTraceProgram("solo", segments=[
            TurnSegment(0, list(range(8)), [], [], edits_after_turn=[op]),
            TurnSegment(1, [9, 10], [], []),
        ])
    ])
    cfg = Inkling2TextConfig(num_hidden_layers=1, local_layer_ids=[], num_key_value_heads=2)
    plan = compile_inkling2_mvcc_plan([prog], [10], cfg, device="cpu", pad_to_buckets=False)
    x = torch.randn((1, 2, 10, 4), requires_grad=True)
    k, _ = plan.for_visit(0).materialize_kv(x, x)
    assert torch.equal(k[:, :, 10:], x[:, :, 5:7])
    k[:, :, 10:].sum().backward()
    assert x.grad[:, :, 5:7].eq(1).all()
    assert x.grad.count_nonzero() == 16
    replay = plan.sconv_for_visit(0)
    if isinstance(replay, _mvcc.SConvReplay):
        assert not any(step.detach for step in replay.steps)


def test_convolution_keeps_only_transitive_fork_values_needed_by_future_taps():
    import torch

    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram, ForkSpec

    cfg = Inkling2TextConfig(num_hidden_layers=1, local_layer_ids=[], num_key_value_heads=2)
    prog = MutationProgram("trim", detach_cross_agent_kv=True, agents=[
        AgentTraceProgram("parent", segments=[TurnSegment(0, list(range(1024)), [], [])]),
        AgentTraceProgram("child", fork_from=ForkSpec("parent", 0, fork_edits=[
            MutationOp("affine_kv", scope="sconv", positions=[1017, 1018, 1020], k_scale=0.5, k_bias=4.0),
            MutationOp("copy_span_kv", scope="sconv", src_positions=[1020], positions=[1023]),
        ]), segments=[TurnSegment(0, [6, 7], [], [])]),
    ])
    plan = compile_inkling2_mvcc_plan([prog], [1026], cfg, device="cpu")
    replay = plan.sconv_for_visit(0)
    assert replay.total < 1026 + 10
    x = torch.arange(1026 * 4, dtype=torch.float32).view(1, 1026, 4).requires_grad_()
    tap = replay.materialize(x)[:, replay.src_idx[:, 0, 1024]]
    assert torch.equal(tap[:, 1], 0.5 * x[:, 1020] + 4.0)
    assert torch.equal(tap[:, 2:], x[:, [1022, 1021]])
    tap.sum().backward()
    assert x.grad.count_nonzero() == 4
    assert x.grad[:, 1024].eq(1).all()


def test_unobserved_convolution_edits_use_the_normal_local_halo():
    cfg = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0])
    prog = MutationProgram("trim", segments=[
        TurnSegment(0, list(range(32)), [], [], edits_after_turn=[
            MutationOp("scale_kv", scope="sconv", positions=[27], k_scale=0.5),
            MutationOp("scale_kv", scope="sconv", positions=[31], k_scale=0.25, layer_ids=[1]),
        ]),
        TurnSegment(1, [33, 34], [], []),
    ])
    plan = compile_inkling2_mvcc_plan([prog], [34], cfg, device="cpu")
    assert plan.sconv_for_visit(0) is None
    assert plan.sconv_for_visit(1).total == 35


@pytest.mark.parametrize("extent", [1, 7, 16, 32])
@pytest.mark.parametrize("recent", [True, False])
def test_relative_bias_and_window_mask_match_physical_distances_after_edits(extent, recent):
    import torch

    ops = [
        MutationOp("evict_and_compact_tokens", positions=[2, 3, 4, 5, 6, 7, 8]),
        MutationOp("affine_kv", positions=[70 if recent else 1], k_bias=0.25),
    ]
    prog = MutationProgram("bias", segments=[
        TurnSegment(0, list(range(78)), [], [], edits_after_turn=ops),
        TurnSegment(1, list(range(16)), [], []),
    ])
    cfg = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0], sliding_window_size=extent, rel_extent=extent)
    plan = compile_inkling2_mvcc_plan([None, prog, None], [5, 94, 8], cfg, device="cpu")
    for layer in plan.layer_plans:
        assert bool(layer.sequential_extent) == (not recent or extent == 1)
        q = torch.arange(107)[:, None]
        k = torch.arange(layer.total_kv_len)[None, :]
        phys_k = layer.kv_phys_pos[0, layer.q_epoch[0, q].long(), k]
        distance = layer.q_phys_pos[0, q] - phys_k
        qdoc = (q >= 5).int() + (q >= 99).int()
        kdoc = torch.where(k < 107, (k >= 5).int() + (k >= 99).int(), 1)
        visible = (qdoc == kdoc) & (phys_k >= 0) & (distance >= 0)
        if layer.is_sliding:
            visible &= distance < extent
        assert torch.equal(layer.block_mask.mask_mod(0, 0, q, k), visible)
        rel = torch.randn(1, 107, 1, extent, requires_grad=True)
        dot = torch.randn(107, layer.total_kv_len)
        actual = layer.make_score_mod(rel, extent)(dot, 0, 0, q, k)[visible]
        expected = (dot + rel[0, q, 0, distance.clamp(0, extent - 1).long()] * (distance < extent))[visible]
        assert torch.equal(actual, expected)
        assert torch.equal(torch.autograd.grad(actual.sum(), rel)[0], torch.autograd.grad(expected.sum(), rel)[0])


def test_packed_program_preserves_agent_layout_stop_labels_and_all_sampled_logprobs():
    from prime_rl.inference.vllm.kv_mutations.mutation_program import AgentTraceProgram, ForkSpec

    parent = AgentTraceProgram("p", segments=[
        TurnSegment(0, [1, 2], [3, 4], [-1.0, -2.0]),
        TurnSegment(1, [5], [6], [-3.0], False),
    ])
    child = AgentTraceProgram("c", fork_from=ForkSpec("p", 0), segments=[
        TurnSegment(0, [7, 8], [9, 10], [-4.0, -5.0]),
    ])
    programs = [
        MutationProgram("dag", agents=[parent, child]),
        MutationProgram("single", [TurnSegment(0, [11, 12], [], [])]),
    ]
    cfg = Inkling2TextConfig(num_hidden_layers=2, local_layer_ids=[0], rel_extent=4)
    batch = _mvcc.build_packed_mvcc_batch(programs, cfg, device="cpu")
    assert batch.input_ids.tolist() == [[1, 2, 3, 5, 6, 7, 8, 9, 11, 12]]
    assert batch.position_ids.tolist() == [[0, 1, 2, 3, 4, 3, 4, 5, 0, 1]]
    assert batch.seq_lens.tolist() == [8, 2]
    assert batch.turn_spans == [[(0, 3, 1), (3, 5, 3), (5, 8, 6)], [(8, 10, 9)]]
    assert batch.labels[batch.loss_mask].tolist() == [3, 4, 6, 9, 10]
    assert batch.labels[0, 4] == 0
    assert batch.rollout_logprobs[batch.loss_mask].tolist() == [-1, -2, -3, -4, -5]


@pytest.mark.parametrize("lp", [[], [1, 2], [None], [float("nan")], [float("-inf")]])
def test_packed_batch_rejects_missing_or_invalid_targets(lp):
    cfg = Inkling2TextConfig(num_hidden_layers=1)
    with pytest.raises(ValueError, match="logprobs"):
        _mvcc.build_packed_mvcc_batch([MutationProgram("bad", [TurnSegment(0, [4], [5], lp)])], cfg, device="cpu")
    with pytest.raises(ValueError, match="context"):
        _mvcc.build_packed_mvcc_batch([MutationProgram("no-prompt", [TurnSegment(0, [], [1, 2], [0., 0.])])],
                                     cfg, device="cpu")
    with pytest.raises(ValueError, match="computed"):
        _mvcc.build_packed_mvcc_batch([MutationProgram("no-turns")], cfg, device="cpu")


@pytest.mark.parametrize("kind", ["copy_span_kv", "import_span_kv"])
def test_vectorized_spans_filter_pairs_and_accumulate_repeated_source_gradients(kind):
    import torch

    # Missing sources/destinations must never shift pairs. A non-representable
    # index must not wrap into a valid source, and the final destination is unpaired.
    op = MutationOp(kind, src_positions=[1, 2**90, 3, 1, -1], positions=[0, 1, 8, 3, 2, 4], alpha=1.0)
    prog = MutationProgram("pairs", segments=[
        TurnSegment(0, [1] * 5, [], [], edits_after_turn=[op]),
        TurnSegment(1, [1], [], []),
    ])
    config = Inkling2TextConfig(num_hidden_layers=1, local_layer_ids=[])
    layer = compile_inkling2_mvcc_plan([prog], [6], config, device="cpu", pad_to_buckets=False).layer_plans[0]
    x = torch.arange(1, 7, dtype=torch.float32).view(1, 1, 6, 1).requires_grad_()
    keys, _ = layer.materialize_kv(x, x)
    order = layer.kv_phys_pos[0, 1]
    visible = keys.flatten()[order[:, None].eq(torch.arange(6)).int().argmax(dim=0)]
    assert visible.tolist() == [2, 2, 3, 2, 5, 6]
    visible.sum().backward()
    assert x.grad.flatten().tolist() == [0, 3, 1, 0, 1, 1]
