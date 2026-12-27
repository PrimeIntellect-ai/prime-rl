"""Unit tests for async-RL KV-programming bookkeeping and prime-rl launcher/config glue."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import verifiers.v1 as vf
from renderers import AutoRendererConfig

from prime_rl.configs.blocks.client import PolicyClientConfig
from prime_rl.configs.components.engine.deployment import DisaggregatedInferenceDeploymentConfig
from prime_rl.configs.components.engine.vllm import VllmConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.orchestrator.sources import TrainConfig, TrainSourceConfig
from prime_rl.configs.components.router import VllmRouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.env.heads import _versions
from prime_rl.inference.vllm.kv_mutations.session_manager import (
    KVStreamingSessionManager,
    _ManagedKVSession,
    _slice_turn_weight_versions,
)
from prime_rl.orchestrator.clients import InferenceClient, setup_client


def test_slice_turn_weight_versions_single_multi_and_midturn_swap() -> None:
    # Turn 0: 5 tokens under v0
    spans_t0 = [SimpleNamespace(version="0", start=0, end=5)]
    assert _slice_turn_weight_versions(spans_t0, turn_start=0, num_turn_tokens=5) == [
        {"version": "0", "start": 0, "end": 5}
    ]

    # Turn 1: 7 more tokens (cumulative [5, 12)), weight swapped from v0 -> v1 after 3 tokens of Turn 1
    spans_t1 = [
        SimpleNamespace(version="0", start=0, end=8),
        SimpleNamespace(version="1", start=8, end=12),
    ]
    assert _slice_turn_weight_versions(spans_t1, turn_start=5, num_turn_tokens=7) == [
        {"version": "0", "start": 0, "end": 3},
        {"version": "1", "start": 3, "end": 7},
    ]

    # Turn 2: 4 more tokens (cumulative [12, 16)), all under v2 (dict form)
    spans_t2 = [
        {"version": "0", "start": 0, "end": 8},
        {"version": "1", "start": 8, "end": 12},
        {"version": "2", "start": 12, "end": 16},
    ]
    assert _slice_turn_weight_versions(spans_t2, turn_start=12, num_turn_tokens=4) == [
        {"version": "2", "start": 0, "end": 4}
    ]

    # Empty / None cases
    assert _slice_turn_weight_versions(None, 0, 5) is None
    assert _slice_turn_weight_versions(spans_t0, 0, 0) is None


@pytest.mark.asyncio
async def test_session_manager_idle_ttl_sweeper_and_close_all() -> None:
    aborted: list[str] = []

    class _FakeEngineCore:
        async def call_utility_async(self, name: str, op: str, payload: dict[str, Any]):
            return {"free_blocks": 100}

    class _FakeEngineClient:
        engine_core = _FakeEngineCore()

        async def abort(self, req_id: str) -> None:
            aborted.append(req_id)

    async def _dummy_gen():
        if False:
            yield None

    mgr = KVStreamingSessionManager(_FakeEngineClient(), idle_ttl_s=30.0)
    now = time.time()

    s_stale = _ManagedKVSession(
        session_id="stale_sess",
        input_queue=asyncio.Queue(),
        output_gen=_dummy_gen(),
        last_active_at=now - 60.0,
        internal_req_id="stale-1",
    )
    s_fresh = _ManagedKVSession(
        session_id="fresh_sess",
        input_queue=asyncio.Queue(),
        output_gen=_dummy_gen(),
        last_active_at=now - 5.0,
        internal_req_id="fresh-1",
    )
    s_busy = _ManagedKVSession(
        session_id="busy_sess",
        input_queue=asyncio.Queue(),
        output_gen=_dummy_gen(),
        last_active_at=now - 120.0,
        internal_req_id="busy-1",
    )
    await s_busy.lock.acquire()
    mgr.sessions = {
        "stale_sess": s_stale,
        "fresh_sess": s_fresh,
        "busy_sess": s_busy,
    }

    swept = await mgr.sweep_idle_sessions(now=now)
    assert swept == ["stale_sess"]
    assert "stale_sess" not in mgr.sessions
    assert "fresh_sess" in mgr.sessions
    assert "busy_sess" in mgr.sessions

    # Release busy lock and close all remaining sessions cleanly
    s_busy.lock.release()
    closed_count = await mgr.close_all_sessions()
    assert closed_count == 2
    assert mgr.sessions == {}


def test_inference_config_kv_mutations_validation_and_namespace() -> None:
    cfg = InferenceConfig(
        enable_kv_mutations=True,
        kv_session_idle_ttl_s=120.0,
        vllm=VllmConfig(model="Qwen/Qwen3-0.6B", api_server_count=4),
    )
    assert cfg.vllm.api_server_count == 1
    assert cfg.router is None  # single_node defaults to bare engine when router unset
    ns = cfg.engine_config().to_namespace()
    assert ns.enable_kv_mutations is True
    assert ns.kv_session_idle_ttl_s == 120.0

    # Explicit router on single_node is respected
    cfg_routed = InferenceConfig(
        enable_kv_mutations=True,
        router=VllmRouterConfig(),
        vllm=VllmConfig(model="Qwen/Qwen3-0.6B"),
    )
    assert cfg_routed.router is not None

    with pytest.raises(ValueError, match="routed_experts_in_kv_cache"):
        InferenceConfig(enable_kv_mutations=True, routed_experts_in_kv_cache=True)

    # Disaggregated P/D is rejected
    with pytest.raises(ValueError, match="disaggregated"):
        InferenceConfig(
            enable_kv_mutations=True,
            deployment=DisaggregatedInferenceDeploymentConfig(),
            vllm=VllmConfig(model="Qwen/Qwen3-0.6B"),
        )


def test_orchestrator_and_rl_config_auto_setup_kv_programming() -> None:
    env_cfg = vf.SingleAgentEnvConfig(
        id="single-agent",
        agent=vf.AgentConfig(harness={"id": "rlm", "kv_programming": True}),
    )
    orch = OrchestratorConfig(
        renderer=AutoRendererConfig(),
        train=TrainConfig(source=[TrainSourceConfig(env=env_cfg)]),
    )
    assert orch.kv_programming is True

    # RLConfig propagates orchestrator.kv_programming -> inference.enable_kv_mutations + router=None
    rl_cfg = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": orch,
            "inference": InferenceConfig(vllm=VllmConfig(model="Qwen/Qwen3-0.6B", api_server_count=2)),
        }
    )
    assert rl_cfg.orchestrator.kv_programming is True
    assert rl_cfg.inference is not None
    assert rl_cfg.inference.enable_kv_mutations is True
    assert rl_cfg.inference.vllm.api_server_count == 1
    assert rl_cfg.inference.router is None
    assert rl_cfg.orchestrator.model.client.admin_base_url is None


def test_setup_client_forwards_kv_programming_and_engine_urls() -> None:
    policy_cfg = PolicyClientConfig(
        base_url="http://router:8000/v1",
        admin_base_url=["http://engine0:8100/v1", "http://engine1:8101/v1"],
    )
    tc = setup_client(
        policy_cfg,
        client_type="renderer",
        renderer_config=AutoRendererConfig(),
        renderer_model_name="test-model",
        kv_programming=True,
    )
    assert isinstance(tc, vf.TrainClientConfig)
    assert tc.kv_programming is True
    assert tc.kv_engine_urls == ["http://engine0:8100/v1", "http://engine1:8101/v1"]

    ic = InferenceClient(
        policy_cfg,
        model_name="test-model",
        train_client_type="renderer",
        renderer_config=AutoRendererConfig(),
        kv_programming=True,
    )
    assert isinstance(ic.train_client, vf.TrainClientConfig)
    assert ic.train_client.kv_programming is True
    assert ic.train_client.kv_engine_urls == ["http://engine0:8100/v1", "http://engine1:8101/v1"]


def test_trace_versions_consumes_kv_weight_versions() -> None:
    from verifiers.v1.types import AssistantMessage, WeightVersionSpan

    node = vf.MessageNode(
        message=AssistantMessage(content="hi"),
        token_ids=np.array([10, 11, 20, 21, 22, 23, 24], dtype=np.int64),
        mask=np.array([False, False, True, True, True, True, True], dtype=np.bool_),
        weight_versions=[
            WeightVersionSpan(version="3", start=0, end=2),
            WeightVersionSpan(version="4", start=2, end=5),
        ],
    )
    counts = _versions(SimpleNamespace(nodes=[node]))
    assert counts == {3: 2, 4: 3}


def _make_real_aux_connector(block_size: int = 16):
    from threading import Lock

    from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
    from vllm.distributed.aux_output_connector.store import BackgroundBlockObjectStore, BlockObjectStore
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    from prime_rl.inference.patches import monkey_patch_aux_output_resumable_kv

    monkey_patch_aux_output_resumable_kv()

    conn = object.__new__(AuxOutputWorkerConnector)
    conn._capturer = None
    conn._vllm_config = None
    shape_per_token = (2, 2)
    dtype = np.dtype(np.int32)
    block_nbytes = block_size * int(np.prod(shape_per_token)) * dtype.itemsize
    conn._store = BackgroundBlockObjectStore(
        BlockObjectStore(max_bytes=128 * block_nbytes, object_nbytes=block_nbytes),
        max_pending_batches=32,
    )
    conn._buffer = RoutedExpertsBuffer(
        dtype=dtype,
        shape_per_token=shape_per_token,
        block_size=block_size,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_concurrent_batches=2,
    )
    conn._requests = {}
    conn._generation = 0
    conn._step_metadata = None
    conn._pending_outputs = []
    conn._lock = Lock()
    conn._max_concurrent_batches = 2
    return conn


def _run_aux_step(
    conn,
    *,
    req_id: str,
    emit_start: int,
    token_start: int,
    rows: np.ndarray,
    new_hashes: list[bytes] | None = None,
    sampled: int = 1,
):
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata, PackedBlockHashes
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput

    block_hashes = {}
    if new_hashes:
        block_hashes[req_id] = PackedBlockHashes(b"".join(new_hashes), len(new_hashes[0]))
    meta = AuxOutputConnectorMetadata(
        generation=0,
        requests={req_id: emit_start},
        block_hashes=block_hashes,
        finished_requests=(),
    )
    conn.begin_step(meta)
    pending = PendingAuxOutput(
        connector=conn,
        request_ids=[req_id],
        token_starts=np.array([token_start], dtype=np.int64),
        query_start_loc=np.array([0, len(rows)], dtype=np.int64),
        routed_experts_gpu=None,  # type: ignore[arg-type]
        routed_experts=rows,
        num_sampled=np.array([sampled], dtype=np.int64),
        num_rejected=np.array([0], dtype=np.int64),
    )
    with conn._lock:
        conn._pending_outputs.append(pending)
        conn._requests[req_id].pending_outputs += 1
    return conn.process_output(pending)


def test_aux_output_async_resumable_rollback_and_kv_eviction() -> None:
    pytest.importorskip("vllm")
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import (
        worker_reanchor_aux_output,
        worker_snapshot_routed_experts,
    )

    conn = _make_real_aux_connector(block_size=16)
    fake_worker = SimpleNamespace(model_runner=SimpleNamespace(aux_output_connector=conn))
    req_id = "kv_sess_1"
    try:
        # Turn 0: 37 tokens [0..37) -> 2 full blocks (0..16, 16..32) + 5 tail tokens [32..37)
        turn0 = np.arange(37 * 4, dtype=np.int32).reshape(37, 2, 2)
        h0 = [f"blk_{i:04d}".encode().ljust(32, b"\x00") for i in range(2)]
        out0 = _run_aux_step(conn, req_id=req_id, emit_start=0, token_start=0, rows=turn0, new_hashes=h0)
        assert req_id in out0 and np.array_equal(out0[req_id].rows, turn0)

        # Simulate vLLM async_scheduling speculative step past stop token: token_start=37 -> cursor=38
        stale = np.full((1, 2, 2), 999999, dtype=np.int32)
        _run_aux_step(conn, req_id=req_id, emit_start=37, token_start=37, rows=stale)
        assert conn._requests[req_id].capture_cursor == 38

        # Snapshot clamped to end_pos=37 must exclude stale row 37!
        snap = worker_snapshot_routed_experts(fake_worker, req_id, start_pos=0, end_pos=37)
        assert snap is not None and snap.shape == (37, 2, 2)
        assert np.array_equal(snap, turn0)

        # Turn 1 resumes at safe_frontier=37 (< capture_cursor=38) WITHOUT eviction!
        turn1 = np.arange(1000, 1000 + 20 * 4, dtype=np.int32).reshape(20, 2, 2)
        h1 = [f"blk_{i:04d}".encode().ljust(32, b"\x00") for i in range(2, 3)]  # block 2 ([32..48))
        out1 = _run_aux_step(conn, req_id=req_id, emit_start=0, token_start=37, rows=turn1, new_hashes=h1)
        assert req_id in out1
        assert out1[req_id].token_start == 37
        assert np.array_equal(out1[req_id].rows, turn1)
        assert conn._requests[req_id].capture_cursor == 57

        # Verify block 2 in store preserved real Turn 0 tail [32..37) + Turn 1 [37..48) (NO stale 999999!)
        snap_all = worker_snapshot_routed_experts(fake_worker, req_id, start_pos=32, end_pos=57)
        assert snap_all is not None
        assert np.array_equal(snap_all[:5], turn0[32:37])
        assert np.array_equal(snap_all[5:], turn1)

        # Now evict from 57 down to non-block-aligned 21 (1 full block + 5 local offset)!
        new_hashes = [f"mut_{i:04d}".encode().ljust(32, b"\x00") for i in range(1)]
        res = worker_reanchor_aux_output(fake_worker, req_id, 21, clear_keys=False, new_block_hashes=new_hashes)
        assert res["found"] is True and res["new_cursor"] == 21
        assert len(conn._requests[req_id].aux_output_keys) == 1

        # Turn 2 chunked prefill [21..45) -> [21..30) sampled=0, then [30..45) sampled=1
        turn2_a = np.arange(2000, 2000 + 9 * 4, dtype=np.int32).reshape(9, 2, 2)
        turn2_b = np.arange(3000, 3000 + 15 * 4, dtype=np.int32).reshape(15, 2, 2)
        h2 = [f"mut_blk_{i:04d}".encode().ljust(32, b"\x00") for i in range(1, 2)]  # block 1 ([16..32))
        out2a = _run_aux_step(conn, req_id=req_id, emit_start=0, token_start=21, rows=turn2_a, new_hashes=h2, sampled=0)
        assert req_id not in out2a
        out2b = _run_aux_step(conn, req_id=req_id, emit_start=0, token_start=30, rows=turn2_b, sampled=1)
        assert req_id in out2b
        assert out2b[req_id].token_start == 21
        assert np.array_equal(out2b[req_id].rows, np.concatenate([turn2_a, turn2_b], axis=0))

        # Clean finish & teardown must release all retained keys with zero KeyError / leaks!
        conn.begin_step(
            AuxOutputConnectorMetadata(
                generation=0,
                requests={},
                block_hashes={},
                finished_requests=(req_id,),
            )
        )
        assert req_id not in conn._requests
    finally:
        conn.close()


def test_mutation_program_truncate_in_prepare_sample() -> None:
    """Truncating a TrainingSample to seq_len must also truncate its MutationProgram."""
    import numpy as np

    from prime_rl.inference.vllm.kv_mutations.mutation_program import (
        MutationOp,
        MutationProgram,
        TurnSegment,
    )
    pytest.importorskip("triton")
    from prime_rl.trainer.models.inkling2.mvcc import program_total_computed_tokens
    from prime_rl.transports.batch.materialize import prepare_sample
    from prime_rl.transports.batch.types import MicroBatchPlan, SampleBody, SampleRef
    from prime_rl.transports.payload import build_sample

    # Turn 0: 10 + (4-1) = 13 computed tokens, followed by an eviction edit
    # Turn 1: 6 + (5-1) = 10 computed tokens, followed by a scale edit
    # Turn 2: 4 + 3 = 7 computed tokens (drop=False)
    # Total computed tokens = 30
    prog = MutationProgram(
        rollout_id="trunc-test",
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(10)),
                generated_token_ids=[100, 101, 102, 103],
                rollout_logprobs=[-0.1, -0.2, -0.3, -0.4],
                dropped_trailing_token=True,
                edits_after_turn=[MutationOp(op="evict_and_compact_tokens", positions=[2, 3])],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=list(range(20, 26)),
                generated_token_ids=[200, 201, 202, 203, 204],
                rollout_logprobs=[-0.1] * 5,
                dropped_trailing_token=True,
                edits_after_turn=[MutationOp(op="scale_kv", positions=[0, 1], k_scale=1.5, v_scale=1.5)],
            ),
            TurnSegment(
                turn_idx=2,
                input_token_ids=[30, 31, 32, 33],
                generated_token_ids=[300, 301, 302],
                rollout_logprobs=[-0.1] * 3,
                dropped_trailing_token=False,
                edits_after_turn=[],
            ),
        ],
    )
    assert program_total_computed_tokens(prog) == 30

    # Cut mid-turn-1 (at 20 tokens): Turn 0 + its edit survive; Turn 1 is trimmed to 7 tokens and its edit dropped
    p20 = prog.truncate(20)
    assert program_total_computed_tokens(p20) == 20
    assert len(p20.segments) == 2
    assert len(p20.segments[0].edits_after_turn) == 1
    assert len(p20.segments[1].edits_after_turn) == 0

    # Cut exactly on turn-0 boundary (13 tokens): Turn 0 survives, its trailing edit is dropped
    p13 = prog.truncate(13)
    assert program_total_computed_tokens(p13) == 13
    assert len(p13.segments) == 1
    assert len(p13.segments[0].edits_after_turn) == 0

    # Cut mid-prompt of turn 0 (5 tokens)
    p5 = prog.truncate(5)
    assert program_total_computed_tokens(p5) == 5
    assert len(p5.segments) == 1
    assert p5.segments[0].generated_token_ids == []

    # Payload reconstruction truncates the program before micro-batch materialization.
    body = SampleBody(
        token_ids=np.arange(30, dtype=np.int32).tobytes(),
        mask=np.ones(30, dtype=np.bool_).tobytes(),
        sampled=np.ones(30, dtype=np.bool_).tobytes(),
        logprobs=np.zeros(30, dtype=np.float32).tobytes(),
        versions=np.zeros(30, dtype=np.int32).tobytes(),
        advantages=np.ones(30, dtype=np.float32).tobytes(),
        mutation_program=prog.to_json(),
    )
    ref = SampleRef(
        url="http://env-worker", id="sample", num_tokens=20, env_name="kv_smoke",
        trace_id="trace", branch_index=0, temperature=1.0,
    )
    plan = MicroBatchPlan(samples=[ref], trained_version=0, min_version=0)
    mb = prepare_sample(build_sample(body, ref, plan))
    assert len(mb.input_ids) == 20
    assert mb.mutation_programs is not None and len(mb.mutation_programs) == 1
    mb_prog = MutationProgram.from_json(mb.mutation_programs[0])
    assert program_total_computed_tokens(mb_prog) == 20
    assert len(mb_prog.segments[0].edits_after_turn) == 1
    assert len(mb_prog.segments[1].edits_after_turn) == 0




def test_scoped_route_history_release_and_physical_start() -> None:
    import base64

    import msgspec

    from prime_rl.inference.vllm.kv_mutations.session_manager import _encode_turn_routes, _release_turn_routes

    # A prior turn generated 13 rows, then evicted seven. The physical start
    # of this turn is six, regardless of the length of the previous journal.
    routes = np.arange(17 * 3 * 5, dtype=np.int32).reshape(17, 3, 5)[:, ::-1]
    wire = _encode_turn_routes(routes, computed_end=10, turn_rows=4, per_turn=True)
    assert wire["start"] == 6
    assert wire["shape"] == [4, 3, 5]
    assert base64.b64decode(wire["data"]) == routes[-4:].tobytes()
    raw = _encode_turn_routes(routes, computed_end=10, turn_rows=4, per_turn=True, binary=True)
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(raw))
    assert decoded == {**wire, "data": routes[-4:].tobytes(), "encoding": "raw"}
    full = _encode_turn_routes(routes, computed_end=17, turn_rows=4, per_turn=False)
    assert full["start"] == 0 and base64.b64decode(full["data"]) == routes.tobytes()
    empty = _encode_turn_routes(routes, computed_end=10, turn_rows=0, per_turn=True)
    assert not empty["data"] and empty["shape"][0] == 0
    state = SimpleNamespace(external_req_id="owner", streaming_input=True, routed_experts_chunks=[routes])
    engine = SimpleNamespace(output_processor=SimpleNamespace(request_states={"internal": state}))
    _release_turn_routes(engine, "sibling", "internal")
    _release_turn_routes(engine, "owner", "stale")
    state.streaming_input = False
    _release_turn_routes(engine, "owner", "internal")
    assert len(state.routed_experts_chunks) == 1
    state.streaming_input = True
    _release_turn_routes(engine, "owner", "internal")
    assert not state.routed_experts_chunks
    assert base64.b64decode(wire["data"]) == routes[-4:].tobytes()


def test_inspect_counts_avoids_materializing_block_tables():
    from prime_rl.inference.vllm.kv_mutations.rpc_handler import EngineCoreKVAdapter

    adapter = object.__new__(EngineCoreKVAdapter)
    request = SimpleNamespace(status="parked", num_computed_tokens=65535, num_tokens=65536)
    adapter.scheduler = SimpleNamespace(requests={"r": request})
    adapter.editor = SimpleNamespace(
        _snapshot_reqs={}, sessions={}, get_scheduler_request=lambda rid: request, get_free_block_count=lambda: 109
    )
    result = adapter.dispatch("inspect_request", {"req_id": "r", "include_tokens": False, "include_blocks": False})
    assert result["num_computed_tokens"] == 65535 and result["free_blocks"] == 109
    assert result["computed_token_ids"] is None and result["full_attn_blocks"] is None


@pytest.mark.asyncio
async def test_session_open_and_duplicate_turn_share_a_lock():
    from prime_rl.inference.vllm.kv_mutations.session_manager import SessionClosedError

    manager = KVStreamingSessionManager(SimpleNamespace(), idle_ttl_s=None)
    blocked = asyncio.Event()
    release = asyncio.Event()

    async def stream():
        if False:
            yield

    async def first():
        async with manager._turn_guard("a", 0, "parent") as lock:
            blocked.set()
            await release.wait()
            manager.sessions["a"] = _ManagedKVSession("a", asyncio.Queue(), stream(), turn_idx=1, lock=lock)

    async def duplicate():
        async with manager._turn_guard("a", 0, None):
            raise AssertionError("duplicate request was accepted")

    creating = asyncio.create_task(first())
    await blocked.wait()
    waiting = asyncio.create_task(duplicate())
    await asyncio.sleep(0)
    assert not waiting.done()
    release.set()
    await creating
    with pytest.raises(SessionClosedError, match="current turn is 1"):
        await waiting
    assert await manager.close_all_sessions() == 1
    assert not manager.sessions


@pytest.mark.asyncio
async def test_expired_session_can_resume_while_another_is_draining():
    manager = KVStreamingSessionManager(SimpleNamespace(), idle_ttl_s=30)

    async def drain():
        await asyncio.sleep(0)
        manager.sessions["resumed"].last_active_at = 100
        replacement = _ManagedKVSession("reused", asyncio.Queue(), noop(), last_active_at=100)
        manager.sessions["reused"] = replacement
        if False:
            yield

    async def noop():
        if False:
            yield

    for sid in ("first", "resumed", "reused"):
        gen = drain() if sid == "first" else noop()
        manager.sessions[sid] = _ManagedKVSession(sid, asyncio.Queue(), gen, last_active_at=0)
    assert await manager.sweep_idle_sessions(now=100) == ["first"]
    assert set(manager.sessions) == {"resumed", "reused"}
    assert await manager.close_all_sessions() == 2


@pytest.mark.asyncio
async def test_abandoned_stream_is_aborted_and_pending_binding_removed():
    from unittest.mock import AsyncMock

    engine = SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=AsyncMock()), abort=AsyncMock())
    manager = KVStreamingSessionManager(engine, idle_ttl_s=None)

    async def stream():
        if False:
            yield

    started = asyncio.Event()

    async def task():
        async with manager._turn_guard("fork", 0, "snapshot") as lock:
            manager.sessions["fork"] = _ManagedKVSession("fork", asyncio.Queue(), stream(), lock=lock, in_flight=True)
            started.set()
            await asyncio.Event().wait()

    pending = asyncio.create_task(task())
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not manager.sessions
    engine.abort.assert_awaited_once_with("fork")
    engine.engine_core.call_utility_async.assert_awaited_once_with(
        "kv_lab_rpc", "cancel_pending_fork", {"external_req_id": "fork", "snapshot_id": "snapshot"}
    )


def test_fork_name_prefix_cannot_claim_a_sibling_request():
    from prime_rl.inference.vllm.kv_mutations.editor import KVSessionEditor
    from prime_rl.inference.vllm.kv_mutations.rpc_handler import EngineCoreKVAdapter

    editor = object.__new__(KVSessionEditor)
    editor._pending_forks = {"a": "parent-A"}
    editor._snapshot_reqs = {}
    req = SimpleNamespace(external_req_id="a-b", request_id="a-b-52a2bc67")
    assert not editor.hydrate_forked_request(req)
    assert editor._pending_forks == {"a": "parent-A"}
    assert not editor.cancel_pending_fork("a", "another-snapshot")["cancelled"]
    assert editor.cancel_pending_fork("a", "parent-A")["cancelled"]
    adapter = object.__new__(EngineCoreKVAdapter)
    adapter.editor = editor
    adapter.scheduler = SimpleNamespace(requests={req.request_id: req})
    with pytest.raises(KeyError):
        adapter._resolve_req_id("a")
    assert adapter._resolve_req_id("a-b") == req.request_id


def test_fork_generation_limit_includes_inherited_prefix():
    from prime_rl.inference.vllm.kv_mutations.session_manager import ContextLengthExceededError

    sp = SimpleNamespace(max_tokens=20)
    KVStreamingSessionManager._limit_generation(sp, 128, 100, 23)
    assert sp.max_tokens == 3
    with pytest.raises(ContextLengthExceededError, match="maximum context length"):
        KVStreamingSessionManager._limit_generation(sp, 128, 100, 26)


def test_logprobs_follow_sampled_ids_and_preserve_missing_delta_positions():
    from types import SimpleNamespace

    from prime_rl.inference.vllm.kv_mutations.session_manager import _extract_delta_logprobs

    def extract(rows):
        return _extract_delta_logprobs(SimpleNamespace(token_ids=[9, 8, 7, 6], logprobs=rows))

    assert extract(None) == [None] * 4
    assert extract([{8: -0.25, 9: SimpleNamespace(logprob=-1.0)}, {4: -1.2}, {7: -0.5}]) == [-1.0, None, -0.5, None]
    flat = SimpleNamespace(
        start_indices=[0, 2, 3, 4], end_indices=[2, 3, 4, 20],
        token_ids=[8, 9, 4, 7], logprobs=[-0.25, -1.0, -1.2, -0.5],
    )
    assert extract(flat) == [-1.0, None, -0.5, None]
    assert extract([{}, None, {7: 0.0}, {6: -0.125}]) == [None, None, 0.0, -0.125]
