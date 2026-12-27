from __future__ import annotations

import math
import pickle
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from prime_rl.inference.vllm.kv_mutations import tp_worker_ops
from prime_rl.inference.vllm.kv_mutations.editor import KVSessionEditor
from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import (
    KV_WORKER_RPC_ERROR_KEY,
    worker_probe_attention,
    worker_safe_call,
)


def _make_fake_worker(k_tensor: torch.Tensor, v_tensor: torch.Tensor, rank: int = 0) -> Any:
    """Create a minimal fake vLLM worker holding `[2, num_blocks, block_size, H, D]` KV cache."""
    raw = torch.stack([k_tensor, v_tensor], dim=0)
    layer_obj = SimpleNamespace(kv_cache=raw)
    model_runner = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"layer_0": layer_obj}),
        kv_caches_by_layer={"layer_0": raw},
    )
    return SimpleNamespace(model_runner=model_runner, rank=rank)


@pytest.mark.parametrize("metric", ["softmax", "dot", "cosine"])
@pytest.mark.parametrize("value_weighted", [False, True])
def test_worker_probe_attention_chunked_matches_unchunked_reference(
    monkeypatch: pytest.MonkeyPatch, metric: str, value_weighted: bool
) -> None:
    torch.manual_seed(42)
    num_blocks, block_size, num_heads, head_dim = 4, 8, 3, 16
    k = torch.randn(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32)
    v = torch.randn(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32)
    worker = _make_fake_worker(k, v, rank=0)

    q_blocks = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3]
    q_slots = [1, 5, 0, 3, 7, 2, 6, 0, 1, 4, 7]
    k_blocks = [0, 0, 0, 1, 2, 2, 3]
    k_slots = [0, 2, 6, 4, 1, 5, 3]

    layer_meta = {
        "layer_name": "layer_0",
        "layer_id": 0,
        "pass_idx": 0,
        "kind": "full_attn",
        "head_size": head_dim,
        "num_kv_heads": num_heads,
        "axes": (0, 1, 2, 3),
    }
    q_payload = [{"group_id": 0, "block_ids": q_blocks, "slot_ids": q_slots, "layers": [layer_meta]}]
    k_payload = [
        {
            "group_id": 0,
            "block_ids": k_blocks,
            "slot_ids": k_slots,
            "valid_indices": list(range(len(k_blocks))),
            "layers": [layer_meta],
        }
    ]

    # Unchunked reference: compute directly
    kq = k[torch.tensor(q_blocks), torch.tensor(q_slots)]  # [Tq, H, D]
    kk = k[torch.tensor(k_blocks), torch.tensor(k_slots)]  # [Tk, H, D]
    vk = v[torch.tensor(k_blocks), torch.tensor(k_slots)]  # [Tk, H, D]
    if metric == "cosine":
        aff = torch.einsum(
            "qhd,khd->hqk",
            torch.nn.functional.normalize(kq, dim=-1, eps=1e-6),
            torch.nn.functional.normalize(kk, dim=-1, eps=1e-6),
        )
    else:
        temp = 0.7
        scale = 1.0 / (math.sqrt(head_dim) * (temp if metric == "softmax" else 1.0))
        aff = torch.einsum("qhd,khd->hqk", kq, kk) * scale
        if metric == "softmax":
            aff = torch.softmax(aff, dim=-1)
    if value_weighted:
        aff = aff * vk.norm(dim=-1).transpose(0, 1).unsqueeze(1)
    ref_mean = aff.mean(dim=1)
    ref_max = aff.max(dim=1).values

    # Force very small query chunks (q_chunk = 2) to exercise multi-chunk accumulation!
    monkeypatch.setattr(tp_worker_ops, "_PROBE_ATTENTION_MAX_CHUNK_ELEMS", num_heads * len(k_blocks) * 2)
    out = worker_probe_attention(
        worker,
        q_payload,
        k_payload,
        metric=metric,
        temperature=0.7,
        value_weighted=value_weighted,
    )
    assert len(out["layers"]) == 1
    got_mean = torch.tensor(out["layers"][0]["mean_scores"])
    got_max = torch.tensor(out["layers"][0]["max_scores"])
    assert torch.allclose(got_mean, ref_mean, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_max, ref_max, atol=1e-5, rtol=1e-5)


def test_worker_safe_call_prevents_tp_queue_desync() -> None:
    """Reproduce vLLM's MultiprocExecutor.get_response early-raise bug and verify worker_safe_call prevents desync."""
    assert pickle.loads(pickle.dumps(worker_safe_call)) is worker_safe_call

    class FakeMultiprocExecutor:
        """Models vLLM's MultiprocExecutor: raises on first FAILURE without draining later rank queues."""

        def __init__(self, workers: list[Any]) -> None:
            self.workers = workers
            self.response_mqs = [deque() for _ in workers]

        def collective_rpc(self, method: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> list[Any]:
            kwargs = kwargs or {}
            # Both workers execute and push onto their respective FIFO queues
            for w, mq in zip(self.workers, self.response_mqs):
                try:
                    mq.append(("SUCCESS", method(w, *args, **kwargs)))
                except Exception as exc:
                    mq.append(("FAILURE", str(exc)))
            # Exactly mirrors vLLM MultiprocExecutor.get_response(): raises on first FAILURE
            # without dequeuing remaining response_mqs!
            results = []
            for mq in self.response_mqs:
                status, res = mq.popleft()
                if status != "SUCCESS":
                    raise RuntimeError(f"Worker failed with error '{res}'")
                results.append(res)
            return results

    def _test_boom_op(worker: Any) -> dict[str, Any]:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.17 GiB.")

    def _test_ok_dict_op(worker: Any) -> dict[str, Any]:
        return {"tp_rank": worker.rank, "layers": [{"layer_id": 0}]}

    tp_worker_ops._test_boom_op = _test_boom_op  # type: ignore[attr-defined]
    tp_worker_ops._test_ok_dict_op = _test_ok_dict_op  # type: ignore[attr-defined]
    try:
        workers = [SimpleNamespace(rank=0), SimpleNamespace(rank=1)]
        fake_exec = FakeMultiprocExecutor(workers)

        editor = KVSessionEditor.__new__(KVSessionEditor)
        editor.executor = fake_exec

        # 1. Trigger an OOM inside both TP workers via _collective_rpc_checked
        with pytest.raises(RuntimeError, match="KV worker RPC '_test_boom_op' failed.*OutOfMemoryError"):
            editor._collective_rpc_checked(_test_boom_op)

        # 2. Both TP response queues MUST be completely empty (zero leftover messages!)
        assert [len(mq) for mq in fake_exec.response_mqs] == [0, 0]

        # 3. Subsequent RPC receives fresh, aligned results from BOTH TP ranks
        res = editor._collective_rpc_checked(_test_ok_dict_op)
        assert res == [
            {"tp_rank": 0, "layers": [{"layer_id": 0}]},
            {"tp_rank": 1, "layers": [{"layer_id": 0}]},
        ]

        # Direct check of worker_safe_call error sentinel structure
        err_payload = worker_safe_call(workers[0], "_test_boom_op")
        assert KV_WORKER_RPC_ERROR_KEY in err_payload
        assert err_payload["error_type"] == "OutOfMemoryError"
        assert err_payload["tp_rank"] == 0
    finally:
        delattr(tp_worker_ops, "_test_boom_op")
        delattr(tp_worker_ops, "_test_ok_dict_op")


def test_kv_stats_and_probe_attention_reduce_modes_tp_parity_and_compact_json() -> None:
    """Verify GPU head-reduction modes ('summary', 'mean_heads', 'none', 'auto') match
    unreduced reference across 2 TP ranks and keep 18k-token JSON payloads tiny."""
    import json
    from types import SimpleNamespace


    torch.manual_seed(42)
    num_blocks = 8
    block_size = 16
    local_heads = 2
    head_dim = 8
    total_tokens = num_blocks * block_size

    # Two distinct TP ranks with different head tensors
    kv_r0 = torch.randn((2, num_blocks, block_size, local_heads, head_dim), dtype=torch.float32)
    kv_r1 = torch.randn((2, num_blocks, block_size, local_heads, head_dim), dtype=torch.float32)

    def _make_worker(rank: int, raw: torch.Tensor) -> SimpleNamespace:
        layer_obj = SimpleNamespace(num_kv_heads=local_heads, head_size=head_dim)
        return SimpleNamespace(
            rank=rank,
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            model_runner=SimpleNamespace(
                vllm_config=SimpleNamespace(
                    compilation_config=SimpleNamespace(static_forward_context={"layer0": layer_obj}),
                    parallel_config=SimpleNamespace(tensor_parallel_size=2),
                ),
                kv_caches=[raw],
                kv_cache_config=None,
            ),
            _raw_map={"layer0": (layer_obj, raw)},
        )

    workers = [_make_worker(0, kv_r0), _make_worker(1, kv_r1)]
    orig_get_raw = tp_worker_ops._get_worker_raw_tensor
    orig_get_tp = tp_worker_ops._get_tp_rank_and_size
    tp_worker_ops._get_worker_raw_tensor = lambda w, name: w._raw_map[name]  # type: ignore[assignment]
    tp_worker_ops._get_tp_rank_and_size = lambda w: (w.rank, 2)  # type: ignore[assignment]
    try:
        positions = list(range(total_tokens))
        layer_meta = {
            "layer_name": "layer0",
            "layer_id": 0,
            "pass_idx": 0,
            "kind": "full_attn",
            "num_kv_heads": local_heads,
            "head_size": head_dim,
            "axes": (0, 1, 2, 3),
        }
        # Build a minimal KVSessionEditor wired to the 2 mock TP workers
        editor = KVSessionEditor.__new__(KVSessionEditor)
        editor.anatomy = SimpleNamespace(select_layers=lambda **kw: [SimpleNamespace(**layer_meta)])
        editor.get_scheduler_request = lambda rid: SimpleNamespace(num_tokens=total_tokens)
        editor._resolve_positions = lambda req, pos: list(pos)
        editor._build_group_layer_payloads = lambda rid, pos, lyrs: [
            {
                "group_id": 0,
                "block_ids": [p // block_size for p in pos],
                "slot_ids": [p % block_size for p in pos],
                "valid_indices": list(range(len(pos))),
                "layers": [layer_meta],
            }
        ]
        editor._collective_rpc_checked = lambda fn, args=(): [fn(w, *args) for w in workers]

        # 1. kv_stats parity across 'none', 'mean_heads', 'summary'
        st_none = editor.kv_stats("req0", positions, reduce="none")
        st_mh = editor.kv_stats("req0", positions, reduce="mean_heads")
        st_sum = editor.kv_stats("req0", positions, reduce="summary")

        assert st_none["reduce"] == "none"
        assert st_mh["reduce"] == "mean_heads"
        assert st_sum["reduce"] == "summary"
        assert "k_norm" in st_none["layers"][0]
        assert "k_norm" not in st_mh["layers"][0] and "k_norm_mean_heads" in st_mh["layers"][0]
        assert "k_norm" not in st_sum["layers"][0] and "k_norm_mean_heads" not in st_sum["layers"][0]
        assert st_sum["layers"][0]["heads"] == [0, 1, 2, 3]

        for a, b in zip(st_none["per_position_k_norm"], st_sum["per_position_k_norm"]):
            assert abs(a - b) < 1e-3
        for a, b in zip(st_none["per_position_v_norm"], st_sum["per_position_v_norm"]):
            assert abs(a - b) < 1e-3
        for a, b in zip(st_none["layers"][0]["k_norm_mean_heads"], st_mh["layers"][0]["k_norm_mean_heads"]):
            assert abs(a - b) < 1e-3

        assert len(json.dumps(st_sum)) < len(json.dumps(st_none)) // 4

        # 2. probe_attention parity across 'none', 'mean_heads', 'summary', and 'auto'
        q_pos = positions[-8:]
        k_pos = positions[:64]
        att_none = editor.probe_attention("req0", q_pos, k_pos, value_weighted=True, reduce="none")
        att_mh = editor.probe_attention("req0", q_pos, k_pos, value_weighted=True, reduce="mean_heads")
        att_sum = editor.probe_attention("req0", q_pos, k_pos, value_weighted=True, reduce="summary")
        att_auto_small = editor.probe_attention("req0", q_pos, k_pos, value_weighted=True, reduce="auto")

        assert att_auto_small["reduce"] == "none" and "scores" in att_auto_small["layers"][0]
        assert att_sum["reduce"] == "summary" and "scores" not in att_sum["layers"][0]
        assert att_mh["reduce"] == "mean_heads" and "mean_over_heads" in att_mh["layers"][0]
        for a, b in zip(att_none["mean_over_layers"], att_sum["mean_over_layers"]):
            assert abs(a - b) < 1e-4
        for a, b in zip(att_none["layers"][0]["mean_over_heads"], att_mh["layers"][0]["mean_over_heads"]):
            assert abs(a - b) < 1e-4

        # 3. Verify 'auto' switches to 'summary' when len(layers) * len(k_pos) > 32768
        #    and compact JSON stays well under 1 MB even for 18,432 positions!
        big_pos = [i % total_tokens for i in range(18432)]
        st_big = editor.kv_stats("req0", big_pos, reduce="summary")
        assert len(st_big["per_position_k_norm"]) == 18432
        assert len(json.dumps(st_big)) < 1_000_000

        # 4 layers * 10000 keys = 40000 > 32768 -> auto resolves to summary
        editor.anatomy = SimpleNamespace(
            select_layers=lambda **kw: [
                SimpleNamespace(**{**layer_meta, "layer_id": lid}) for lid in range(4)
            ]
        )
        editor._build_group_layer_payloads = lambda rid, pos, lyrs: [
            {
                "group_id": 0,
                "block_ids": [p // block_size for p in pos],
                "slot_ids": [p % block_size for p in pos],
                "valid_indices": list(range(len(pos))),
                "layers": [{**layer_meta, "layer_id": lid} for lid in range(4)],
            }
        ]
        att_auto_big = editor.probe_attention("req0", q_pos, big_pos[:10000], reduce="auto")
        assert att_auto_big["reduce"] == "summary"
        assert "scores" not in att_auto_big["layers"][0]
        assert len(json.dumps(att_auto_big)) < 1_000_000
    finally:
        tp_worker_ops._get_worker_raw_tensor = orig_get_raw
        tp_worker_ops._get_tp_rank_and_size = orig_get_tp


def test_aux_output_reanchor_handles_forward_jump_over_incomplete_tail_block():
    """Regression for Job 1432 crash: capture_start=1328 jumping over incomplete tail at block_start=1324
    while async scheduling already advanced scheduled_cursor > capture_cursor."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import reanchor_aux_worker_request_locked

    @dataclass
    class _Tail:
        slot: int
        block_start: int
        length: int = 0

    class _FakeBuf:
        def __init__(self, block_size: int):
            self.block_size = block_size
            self._rows = np.zeros((8, block_size, 2), dtype=np.int32)
            self._free_slots = list(range(7, -1, -1))
            self._requests: dict[str, _Tail] = {}

        def _tail(self, req_id: str, block_start: int) -> _Tail:
            t = self._requests.get(req_id)
            if t is not None:
                assert t.block_start == block_start, f"expected={t.block_start}, actual={block_start}"
                return t
            t = _Tail(self._free_slots.pop(), block_start)
            self._requests[req_id] = t
            return t

        def discard(self, req_id: str) -> None:
            t = self._requests.pop(req_id, None)
            if t is not None:
                self._free_slots.append(t.slot)

        def release_block(self, _rows) -> None:
            pass

        def capture(self, req_id: str, token_start: int, rows: np.ndarray) -> None:
            bs = self.block_size
            pos = token_start
            block_start = (pos // bs) * bs
            local_start = pos - block_start
            if req_id not in self._requests and local_start == 0 and len(rows) >= bs:
                return
            tail = self._tail(req_id, block_start)
            assert local_start == tail.length, f"expected={block_start + tail.length}, actual={pos}"

    for bs, tail_start, tail_len, incoming_start in [
        (4, 1324, 2, 1328),    # Exact Job 1432 failure: block_size=4, expected=1324, actual=1328
        (16, 1312, 12, 1328),  # Same failure mode at block_size=16 (aligned jump)
        (16, 1312, 12, 1331),  # Forward jump to a mid-block position in a later block
    ]:
        buf = _FakeBuf(bs)
        req_id = "kv_test_req"
        t = buf._tail(req_id, tail_start)
        t.length = tail_len
        state = SimpleNamespace(
            capture_cursor=tail_start + tail_len,
            scheduled_cursor=incoming_start + 19,  # async scheduler ahead of capture_cursor!
            emit_cursor=tail_start,
            aux_output_keys=[],
            pending_blocks=[],
        )
        aux = SimpleNamespace(_buffer=buf, _requests={req_id: state}, _generation=0, _publish_blocks=lambda *a, **k: None)

        # Simulate the exact guard added in patches.py:_commit_output
        tail = buf._requests.get(req_id)
        assert tail is not None and incoming_start != tail.block_start + tail.length
        reanchor_aux_worker_request_locked(
            aux, req_id, incoming_start, preserve_prefix=(incoming_start < tail.block_start + tail.length)
        )
        # Subsequent capture MUST succeed without AssertionError!
        buf.capture(req_id, incoming_start, np.ones((bs, 2), dtype=np.int32))
        assert state.capture_cursor == incoming_start


def test_aux_output_reanchor_updates_vllm035_buffer_start_and_head_rows():
    """Regression for Job 1433 crash: vLLM 0.35 state.buffer_start=1440 stayed stale after KV eviction
    rewound request to target=1326 (block_start=1324), causing aux_output_pd._commit_output to compute
    skip = 1440 - 1326 = 114 and call buffer.capture(req_id, 1440, ...) while tail expected 1324."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import reanchor_aux_worker_request_locked

    @dataclass
    class _Tail:
        slot: int
        block_start: int
        length: int = 0

    class _FakeBuf:
        def __init__(self, block_size: int):
            self.block_size = block_size
            self._rows = np.zeros((8, block_size, 2), dtype=np.int32)
            self._free_slots = list(range(7, -1, -1))
            self._requests: dict[str, _Tail] = {}

        def _tail(self, req_id: str, block_start: int) -> _Tail:
            t = self._requests.get(req_id)
            if t is not None:
                assert t.block_start == block_start, f"expected={t.block_start}, actual={block_start}"
                return t
            t = _Tail(self._free_slots.pop(), block_start)
            self._requests[req_id] = t
            return t

        def discard(self, req_id: str) -> None:
            t = self._requests.pop(req_id, None)
            if t is not None:
                self._free_slots.append(t.slot)

        def release_block(self, _rows) -> None:
            pass

        def capture(self, req_id: str, token_start: int, rows: np.ndarray) -> None:
            bs = self.block_size
            block_start = (token_start // bs) * bs
            local_start = token_start - block_start
            if req_id not in self._requests and local_start == 0 and len(rows) >= bs:
                return
            tail = self._tail(req_id, block_start)
            assert local_start == tail.length, f"expected={block_start + tail.length}, actual={token_start}"

    for bs, stale_buf_start, target in [(4, 1440, 1326), (16, 1440, 1324), (16, 1440, 1328)]:
        buf = _FakeBuf(bs)
        req_id = "kv_evict_req"
        state = SimpleNamespace(
            capture_cursor=1500,
            scheduled_cursor=1500,
            emit_cursor=1435,
            buffer_start=stale_buf_start,
            aux_output_keys=[],
            pending_blocks=[],
        )
        aux = SimpleNamespace(
            _buffer=buf,
            _requests={req_id: state},
            _generation=0,
            _prime_rl_head_rows={req_id: (1435, np.ones((5, 2), dtype=np.int32))},
            _publish_blocks=lambda *a, **k: None,
        )
        reanchor_aux_worker_request_locked(aux, req_id, target, preserve_prefix=True)
        # aux_output_pd._commit_output computes skip = max(state.buffer_start - capture_start, 0)
        skip = max(state.buffer_start - target, 0)
        assert skip == 0, f"stale buffer_start={state.buffer_start} caused non-zero skip={skip} for target={target}"
        assert req_id not in aux._prime_rl_head_rows
        buf.capture(req_id, target + skip, np.ones((bs * 2, 2), dtype=np.int32))


@pytest.mark.parametrize("layout", ["packed", "split", "conv"])
@pytest.mark.parametrize("dense", [True, False])
def test_block_moves_preserve_sources_and_clear_unwritten_slots(monkeypatch, layout, dense):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (0, 1))
    data = torch.arange(8 * 4 * 3 * 8, dtype=torch.float32).reshape(8, 4, 3, 8)
    worker = _make_fake_worker(data, data + 1000)
    raw = worker.model_runner.kv_caches_by_layer["layer_0"]
    axes = (0, 1, 2, 3)
    block_axis = 1
    if layout != "split":
        raw = (torch.cat(raw.unbind(), -1) if layout == "packed" else data).transpose(1, 2)
        worker.model_runner.kv_caches_by_layer["layer_0"] = raw
        axes = (0, 2, 1, 3)
        block_axis = 0
    meta = dict(layer_name="layer_0", head_size=8, axes=axes, block_axis=0)
    original = raw.clone()
    tp_worker_ops.worker_cow_copy_blocks(worker, [meta], [(0, 6), (2, 7)])
    torch.testing.assert_close(raw.select(block_axis, 6), original.select(block_axis, 0))
    torch.testing.assert_close(raw.select(block_axis, 7), original.select(block_axis, 2))
    moves = dict(
        src_block_ids=[2, 2, 0],
        src_slot_ids=[3, 1, 1],
        dst_block_ids=[4, 4, 5],
        dst_slot_ids=[0, 3, 0],
        fresh_block_ids=[4, 5],
        layers=[meta],
    )
    empty = dict(
        src_block_ids=[],
        src_slot_ids=[],
        dst_block_ids=[],
        dst_slot_ids=[],
        fresh_block_ids=[3],
        layers=[meta],
    )
    if dense:
        moves = dict(source_slots=[[11, -1, -1, 9], [1, -1, -1, -1]], fresh_block_ids=[4, 5], layers=[meta])
        empty = dict(source_slots=[[-1] * 4], fresh_block_ids=[3], layers=[meta])
    result = tp_worker_ops.worker_compact_groups(worker, [moves, empty])
    assert result["total_slots_copied"] == 3
    expected = original.clone()
    blocks = expected.movedim(block_axis, 0)
    blocks[3:6].zero_()
    slots = blocks.moveaxis(2, 1)
    slots[4, 0] = slots[2, 3]
    slots[4, 3] = slots[2, 1]
    slots[5, 0] = slots[0, 1]
    blocks[6] = blocks[0]
    blocks[7] = blocks[2]
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["cow", "compact_allocate", "compact_copy"])
def test_block_reservation_rollback(failure):
    def block(idx):
        return SimpleNamespace(block_id=idx, is_null=False)

    originals = [[block(0), block(1)], [block(2), block(3)]]
    managers = [
        SimpleNamespace(block_size=4, req_to_blocks={"r": pages.copy()}, _null_block=None) for pages in originals
    ]
    free = [block(i) for i in range(4, 6 if failure == "compact_allocate" else 8)]
    initial = free.copy()

    def allocate(n):
        if n > len(free):
            raise ValueError("out of blocks")
        return [free.pop() for _ in range(n)]

    def fail_copy(*args, **kwargs):
        raise RuntimeError("worker failure")

    editor = object.__new__(KVSessionEditor)
    editor.coordinator = SimpleNamespace(single_type_managers=managers)
    editor.block_pool = SimpleNamespace(
        is_block_writable=lambda b: False,
        get_new_blocks=allocate,
        free_blocks=free.extend,
        get_num_free_blocks=lambda: len(free),
    )
    editor.anatomy = SimpleNamespace(groups=[SimpleNamespace(layer_names=[]) for _ in managers])
    editor._assert_parked = lambda rid: SimpleNamespace(num_computed_tokens=7, num_tokens=8)
    editor.is_distributed = True
    editor._collective_rpc_checked = fail_copy
    if failure == "cow":
        with pytest.raises(RuntimeError, match="worker failure"):
            editor._cow_isolate_blocks("r", 0, [0, 1])
    else:
        error = ValueError if failure == "compact_allocate" else RuntimeError
        with pytest.raises(error, match="out of blocks|worker failure"):
            editor.evict_and_compact_tokens("r", [1])
    assert sorted(free, key=lambda b: b.block_id) == initial
    assert [m.req_to_blocks["r"] for m in managers] == originals


@pytest.mark.parametrize("layout", ["packed", "split", "interleaved", "conv"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_worker_value_edits_respect_tp_heads_and_snapshot_overlapping_sources(monkeypatch, layout, device):
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (1, 2))
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    torch.manual_seed(44)
    data = torch.randn((8, 16, 3, 128), dtype=torch.bfloat16, device=device)
    worker = _make_fake_worker(data, data + 1)
    cache = worker.model_runner.kv_caches_by_layer
    axes = (0, 1, 2, 3)
    if layout == "interleaved":
        cache["layer_0"] = cache["layer_0"].transpose(0, 1).contiguous()
    if layout in ("packed", "conv"):
        cache["layer_0"] = (
            (data if layout == "conv" else torch.cat(cache["layer_0"].unbind(), -1)).transpose(1, 2).contiguous()
        )
        axes = (0, 2, 1, 3)
    meta = dict(
        layer_name="layer_0",
        head_size=128,
        num_kv_heads=3,
        kind="sconv" if layout == "conv" else "full_attn",
        axes=axes,
    )
    targets = [1] if layout == "conv" else [1, 4]
    raw = cache["layer_0"]
    expected = raw.clone()
    key, value = tp_worker_ops.get_layer_kv_views(None, expected, 128)
    x = key.permute(axes)
    x[0, :8, 1] = x[0, :8, 1] * 1.35 + 0.52
    if value is not None:
        y = value.permute(axes)
        y[0, :8, 1] = y[0, :8, 1] * -0.8 - 0.32
    base = dict(block_ids=[0] * 8, slot_ids=list(range(8)), layers=[meta])
    tp_worker_ops.worker_apply_affine(worker, [base], 1.35, -0.8, 0.52, -0.32, targets)
    assert torch.equal(raw, expected)

    for component in (key, value):
        if component is not None:
            v = component.permute(axes)
            v[0, 1:9, 1] = 0.63 * v[0, 1:9, 1] + 0.37 * v[0, :8, 1]
            v[1, 7, 1] = 0
    move = dict(
        src_block_ids=[0] * 8,
        src_slot_ids=list(range(8)),
        dst_block_ids=[0] * 8,
        dst_slot_ids=list(range(1, 9)),
        zero_dst_block_ids=[1],
        zero_dst_slot_ids=[7],
        layers=[meta],
    )
    tp_worker_ops.worker_copy_span(worker, [move], 0.37, targets)
    assert torch.equal(raw, expected)


def _parked_editor(monkeypatch, *, distributed=False):
    # Logical page 0 has already aged out of the sliding window.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (0, 1))
    editor = object.__new__(KVSessionEditor)
    keys = torch.arange(8 * 4 * 2 * 8, dtype=torch.float32).view(8, 4, 2, 8)
    editor.worker = _make_fake_worker(keys, keys + 1000)
    editor.model_runner = editor.worker.model_runner
    editor.forward_ctx = editor.model_runner.compilation_config.static_forward_context
    editor.kv_caches_by_layer = editor.model_runner.kv_caches_by_layer
    editor.is_distributed = distributed
    editor.tp_size = 2 if distributed else 1
    editor._collective_rpc_checked = lambda fn, args: [fn(editor.worker, *args)]
    info = SimpleNamespace(
        group_id=0,
        layer_name="layer_0",
        layer_id=0,
        pass_idx=0,
        kind="swa_attn",
        head_size=8,
        block_size=4,
        num_kv_heads=2,
        block_axis=0,
        slot_axis=1,
        head_axis=2,
        dim_axis=3,
    )
    editor.anatomy = SimpleNamespace(
        groups=[SimpleNamespace(block_size=4, layer_names=["layer_0"])],
        layers={"layer_0": info},
        select_layers=lambda **kwargs: [info],
    )
    pages = [SimpleNamespace(block_id=i, is_null=(i == 0)) for i in range(3)]
    editor.coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_size=4, req_to_blocks={"r": pages}),
        ]
    )
    editor.block_pool = SimpleNamespace(is_block_writable=lambda b: True)
    editor._assert_parked = lambda rid: SimpleNamespace(num_computed_tokens=11, num_tokens=12)
    editor.get_scheduler_request = editor._assert_parked
    editor.sessions = {"r": SimpleNamespace(mutations=[])}
    editor._invalidate_prefix_hashes_from_token = lambda *a, **kw: None
    return editor, editor.model_runner.kv_caches_by_layer["layer_0"]


@pytest.mark.parametrize("distributed", [False, True])
def test_editor_missing_pages_filter_pairs_together(monkeypatch, distributed):
    editor, cache = _parked_editor(monkeypatch, distributed=distributed)
    expected = cache.clone()
    # Only (6,8) is a valid pair. Filtering sources and destinations
    # independently would also overwrite position 9 from position 4.
    editor.copy_span_kv("r", [4, 2, 6], [1, 9, 8], heads=[1])
    expected[:, 2, 0, 1] = expected[:, 1, 2, 1]
    assert torch.equal(cache, expected)
    with pytest.raises(ValueError, match="length mismatch"):
        editor.copy_span_kv("r", [1, 2], [5])
    assert torch.equal(cache, expected)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_edit_batches_are_exact_for_aliases_and_duplicate_destinations(monkeypatch, device):
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (0, 1))
    data = torch.randn((8, 4, 2, 64), dtype=torch.bfloat16, device=device)
    worker = _make_fake_worker(data, data + 1)
    cache = worker.model_runner.kv_caches_by_layer
    cache.update(layer_1=cache["layer_0"] + 10, layer_2=cache["layer_0"])
    meta = [dict(layer_name=k, kind="full_attn", head_size=64, num_kv_heads=2, axes=(0, 1, 2, 3)) for k in cache]
    expected = {k: v.clone() for k, v in cache.items()}
    for slots in ([0, 3], [0, 0, 3]):
        payload = dict(block_ids=[1] * len(slots), slot_ids=slots, layers=meta)
        tp_worker_ops.worker_apply_affine(worker, [payload], 0.72, 0.72, -2.1, -2.1, [0, 0])
        for i in (0, 1, 0):
            ref = expected[f"layer_{i}"]
            ref[:, 1, [0, 3], 0] = ref[:, 1, [0, 3], 0] * 0.72 - 2.1
        assert torch.equal(cache["layer_0"], expected["layer_0"])
        assert torch.equal(cache["layer_1"], expected["layer_1"])
    for coords in (dict(block_ids=[-1], slot_ids=[0]), dict(block_ids=[1], slot_ids=[4])):
        with pytest.raises(IndexError, match="outside"):
            tp_worker_ops.worker_apply_affine(worker, [dict(layers=meta, **coords)], 1.0, 1.0, 0.0, 0.0)


def test_failed_shared_tail_copy_cannot_drop_pages_from_any_group(monkeypatch):
    editor, _ = _parked_editor(monkeypatch, distributed=True)
    first = editor.coordinator.single_type_managers[0]
    source = [SimpleNamespace(block_id=i, is_null=False) for i in range(6)]
    first.req_to_blocks["r"] = source[:3]
    second = SimpleNamespace(block_size=4, req_to_blocks={"r": source[3:]})
    editor.coordinator.single_type_managers.append(second)
    editor.anatomy.groups.append(SimpleNamespace(layer_names=[], block_size=4))
    private = SimpleNamespace(block_id=7, is_null=False)
    freed = []
    editor.block_pool = SimpleNamespace(
        is_block_writable=lambda block: block.block_id != 5,
        get_num_free_blocks=lambda: 1,
        get_new_blocks=lambda n: [private],
        free_blocks=freed.extend,
    )

    def fail(*a, **kw):
        raise RuntimeError("failed shared tail")

    editor._collective_rpc_checked = fail
    with pytest.raises(RuntimeError, match="failed shared tail"):
        editor.evict_blocks("r", [0])
    assert first.req_to_blocks["r"] == source[:3]
    assert second.req_to_blocks["r"] == source[3:]
    assert freed == [private]


def test_compact_wire_coordinates_are_lossless_at_storage_boundaries():
    import numpy as np

    from prime_rl.inference.vllm.kv_mutations.editor import _wire_ids

    for maximum in (15, 255, 256, 65535, 65536, 2**31 + 1):
        raw = np.asarray([maximum, 0, 1] * 128, dtype=np.int64)
        wire = pickle.loads(pickle.dumps(_wire_ids(raw), protocol=5))
        assert np.array_equal(wire, raw)
    with pytest.raises(ValueError, match="null KV page"):
        _wire_ids(np.asarray([-1]))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_copy_last_writer_is_deterministic_even_when_source_changes(monkeypatch, device):
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (0, 1))
    data = torch.randn((6, 8, 4, 64), device=device, dtype=torch.bfloat16)
    worker = _make_fake_worker(data, data + 1)
    raw = worker.model_runner.kv_caches_by_layer["layer_0"]
    expected = raw.clone()
    expected[:, 0, 2] = raw[:, 0, 3]
    expected[:, 0, 3] = raw[:, 0, 2]
    gp = dict(
        src_block_ids=[0] * 3,
        src_slot_ids=[1, 2, 3],
        dst_block_ids=[0] * 3,
        dst_slot_ids=[2, 3, 2],
        layers=[dict(layer_name="layer_0", head_size=64, num_kv_heads=4, kind="full_attn", axes=(0, 1, 2, 3))],
    )
    tp_worker_ops.worker_copy_span(worker, [gp])
    assert torch.equal(raw, expected)


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("fault", ["reservation", "worker", None])
def test_append_reserves_privately_and_clears_unselected_heads(monkeypatch, distributed, fault):
    import numpy as np

    editor, cache = _parked_editor(monkeypatch, distributed=distributed)
    before = cache.clone()
    manager = editor.coordinator.single_type_managers[0]
    original = [SimpleNamespace(block_id=i, is_null=False) for i in (3, 4)]
    manager.req_to_blocks["d"] = original.copy()
    free = [SimpleNamespace(block_id=i, is_null=False) for i in (5, 6)]
    if fault == "reservation":
        editor.coordinator.single_type_managers.append(
            SimpleNamespace(block_size=4, req_to_blocks={"d": original.copy()})
        )
        editor.anatomy.groups.append(SimpleNamespace(block_size=4, layer_names=[]))

    def allocate(count):
        if count > len(free):
            raise ValueError("out of blocks")
        return [free.pop(0) for _ in range(count)]

    editor.block_pool = SimpleNamespace(
        is_block_writable=lambda page: False,
        get_new_blocks=allocate,
        free_blocks=free.extend,
    )
    calls = []
    run = editor._run_edit

    def dispatch(fn, *args):
        calls.append(fn.__name__)
        result = run(fn, *args)
        if fault == "worker" and fn == tp_worker_ops.worker_copy_span:
            raise RuntimeError("another rank failed")
        return result

    editor._run_edit = dispatch
    args = ("d", "r", np.array([1, 4, 5, 9]), np.arange(6, 10), list(editor.anatomy.layers.values()), [1])
    if fault:
        with pytest.raises((RuntimeError, ValueError), match="another rank failed|out of blocks"):
            editor._append_import(*args)
        assert all(m.req_to_blocks["d"] == original for m in editor.coordinator.single_type_managers)
        assert sorted(b.block_id for b in free) == [5, 6]
        assert torch.equal(cache[:, :5], before[:, :5])
        return

    clones, _ = editor._append_import(*args)
    assert clones == {0: 1}
    assert calls == ["worker_cow_copy_blocks", "worker_copy_span"]
    assert [b.block_id for b in manager.req_to_blocks["d"]] == [3, 5, 6]
    assert free == [original[1]]
    expected = before.clone()
    expected[:, 5] = before[:, 4]
    expected[:, 5, 2:] = 0
    expected[:, 6, :2] = 0
    expected[:, 5, 3, 1] = before[:, 1, 0, 1]
    expected[:, 6, 0, 1] = before[:, 1, 1, 1]
    expected[:, 6, 1, 1] = before[:, 2, 1, 1]
    assert torch.equal(cache, expected)


def test_import_preserves_uncomputed_token_and_handles_same_request(monkeypatch):
    token_buffer = pytest.importorskip("vllm.v1.token_buffer").TokenBuffer
    editor, cache = _parked_editor(monkeypatch)
    before = cache.clone()
    req = SimpleNamespace(
        num_tokens=12,
        num_computed_tokens=11,
        _all_token_ids=token_buffer(range(12)),
        prompt_token_ids=token_buffer(range(10)),
        _output_token_ids=[10, 11],
    )
    editor._assert_parked = lambda rid: req
    editor.block_pool.get_new_blocks = lambda n: [SimpleNamespace(block_id=3, is_null=False)]
    editor.import_span_kv("r", "r", [1, 9, 10], heads=[1])
    assert req.num_computed_tokens == req.num_prompt_tokens == 14
    assert list(req.prompt_token_ids) == [*range(11), 1, 9, 10]
    assert list(req.all_token_ids) == [*range(11), 1, 9, 10, 11]
    assert req._output_token_ids == [11]
    assert not cache[:, 2, 3].any()
    assert not cache[:, 3, :2, 0].any()
    assert torch.equal(cache[:, 3, :2, 1], before[:, 2, 1:3, 1])


def test_fork_rolls_back_every_reference_when_a_later_group_runs_out(monkeypatch):
    editor, _ = _parked_editor(monkeypatch)
    original = [SimpleNamespace(block_id=i, is_null=False, ref_cnt=1) for i in range(6)]
    first = editor.coordinator.single_type_managers[0]
    first.req_to_blocks["r"] = original[:3]
    first.num_cached_block = {"r": 2}
    second = SimpleNamespace(block_size=4, req_to_blocks={"r": original[3:]}, num_cached_block={"r": 2})
    editor.coordinator.single_type_managers.append(second)
    editor.anatomy.groups.append(SimpleNamespace(block_size=4, layer_names=[]))
    private = SimpleNamespace(block_id=7, is_null=False, ref_cnt=0)
    free = [private]

    def touch(pages):
        for page in pages:
            page.ref_cnt += 1

    def release(pages):
        for page in pages:
            page.ref_cnt -= 1
            if page.ref_cnt == 0:
                free.append(page)

    def allocate(n):
        if n > len(free):
            raise ValueError("out of pages")
        pages = [free.pop() for _ in range(n)]
        touch(pages)
        return pages

    editor.block_pool = SimpleNamespace(
        is_block_writable=lambda b: b.ref_cnt == 1,
        get_new_blocks=allocate,
        free_blocks=release,
        touch=touch,
    )
    with pytest.raises(ValueError, match="out of pages"):
        editor._share_prefix("r", "child", 10, private_tail=True)
    assert free == [private] and private.ref_cnt == 0
    assert all(page.ref_cnt == 1 for page in original)
    assert all("child" not in m.req_to_blocks and "child" not in m.num_cached_block for m in (first, second))


def test_unknown_snapshot_release_does_not_forget_an_active_session(monkeypatch):
    editor, _ = _parked_editor(monkeypatch)
    editor._snapshot_reqs = {}
    editor._pending_forks = {}
    editor.get_free_block_count = lambda: 12
    assert not editor.release_snapshot("r")["released"]
    assert "r" in editor.sessions


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_eviction_reopens_retired_pages_as_private_zeros(monkeypatch, fast, fail):
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp

    editor, cache = _parked_editor(monkeypatch, distributed=True)
    group = editor.anatomy.groups[0]
    editor._assert_parked = lambda rid: SimpleNamespace(num_computed_tokens=12, num_tokens=12)
    group.kind = "swa_attn"
    group.sliding_window = 8
    mgr = editor.coordinator.single_type_managers[0]
    pages = mgr.req_to_blocks["r"].copy()
    # The old first page is missing. Evicting page one brings it into view.
    mgr._null_block = pages[0]
    before = cache.clone()
    fresh = [SimpleNamespace(block_id=i, is_null=False) for i in (3, 4)]
    released = []
    editor.block_pool.get_num_free_blocks = lambda: 2
    editor.block_pool.free_blocks = released.extend
    editor.block_pool.get_new_blocks = lambda n: fresh[:n]
    editor._sync_request_tokens_after_eviction = lambda req, kept, first: (12, len(kept))
    op = (MutationOp("evict_blocks", scope="all", blocks=[1]) if fast
          else MutationOp("evict_and_compact_tokens", scope="all", positions=list(range(4, 8))))
    if fail:
        def broken(*args, **kwargs):
            raise RuntimeError("failed clear")

        editor._collective_rpc_checked = broken
        with pytest.raises(RuntimeError, match="failed clear"):
            editor.apply_mutation_op("r", op)
        assert mgr.req_to_blocks["r"] == pages
        assert released == fresh[:1]  # the aligned final page is retained on both paths
        assert torch.equal(cache, before)
        return

    result = editor.apply_mutation_op("r", op)
    assert result.details["swa_starts"] == [4, 4, 0]
    kept = mgr.req_to_blocks["r"]
    assert len(kept) == 2 and kept[0] is fresh[0]
    assert not cache[:, kept[0].block_id].any()
    assert torch.equal(cache[:, kept[1].block_id, :3], before[:, 2, :3])
    assert torch.equal(cache[:, 0], before[:, 0])  # never write the shared sentinel
    assert kept[1] is pages[2]
    assert {b.block_id for b in released} == {1}


@pytest.mark.parametrize("heads", [None, [1]])
def test_norm_only_reply_matches_the_merge_inputs_with_missing_pages(monkeypatch, heads):
    import json

    editor, _ = _parked_editor(monkeypatch, distributed=True)
    # Reversed positions, two retired inputs and repeated queries. Zeros for
    # missing positions participate in the same denominator as the old API.
    positions = [10, 1, 7, 7, 2, 5]
    full = editor.kv_stats("r", positions, heads=heads)
    compact = editor.kv_stats("r", positions, heads=heads, norms_only=True)
    assert set(compact) == {"layers"}
    assert compact["layers"] == [
        {key: layer[key] for key in ("layer_name", "layer_id", "pass_idx", "kind", "k_norm_mean", "v_norm_mean")}
        for layer in full["layers"]
    ]
    assert full["per_position_k_norm"][1] == full["per_position_k_norm"][4] == 0
    assert len(json.dumps(compact)) < len(json.dumps(full))


@pytest.mark.parametrize("distributed", [False, True])
def test_affine_batch_keeps_sequential_rounding_and_respects_copy_barriers(monkeypatch, distributed):
    from prime_rl.inference.vllm.kv_mutations.editor import KVSession
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp

    def run(batched):
        editor, cache = _parked_editor(monkeypatch, distributed=distributed)
        editor.anatomy.groups[0].kind = "swa_attn"
        editor.sessions["r"] = KVSession("r")
        raw = cache.bfloat16()
        editor.model_runner.kv_caches_by_layer["layer_0"] = raw
        editor.forward_ctx["layer_0"].kv_cache = raw
        invalidated = []

        def refresh(req, first):
            editor.sessions["r"].mutation_seq += 1
            invalidated.append(first)

        editor._invalidate_prefix_hashes_from_token = refresh
        positions = [0, 4, 8, 10]
        ops = [
            MutationOp("affine_kv", positions=positions, k_scale=1.312, v_bias=0.941),
            MutationOp("scale_kv", positions=positions, heads=[0], k_scale=0.126, v_scale=1.455),
            MutationOp("copy_span_kv", src_positions=[4, 8], positions=[8, 4], alpha=0.49),
            MutationOp("copy_span_kv", src_positions=[4, 9], positions=[8, 4], alpha=0.76, heads=[1]),
            MutationOp("copy_span_kv", src_positions=[2, 8], positions=[8, 4], alpha=0.15, heads=[0]),
            MutationOp("scale_kv", positions=positions, heads=[1], k_scale=0.88),
            MutationOp("affine_kv", positions=positions, k_bias=-0.733, v_scale=0.32),
        ]
        if batched:
            records = editor.apply_mutation_batch("r", ops)
            assert invalidated == [0, 4, 0]
        else:
            records = [editor.apply_mutation_op("r", op) for op in ops]
        assert editor.sessions["r"].mutation_seq == len(ops)
        assert all(op.swa_starts == [4, 4, 4] for op in ops)
        return raw, [(r.op, r.details["rank_results"]) for r in records]

    expected, info = run(False)
    actual, results = run(True)
    assert torch.equal(expected, actual)
    assert results == info


@pytest.mark.parametrize("failure", ["position", "evict", "invalidated_position", "nan", "source", "length"])
def test_bad_batch_fails_before_touching_cache(monkeypatch, failure):
    from prime_rl.inference.vllm.kv_mutations.mutation_program import MutationOp

    editor, cache = _parked_editor(monkeypatch)
    editor.anatomy.groups[0].kind = "swa_attn"
    before = cache.clone()
    ops = [MutationOp("scale_kv", positions=[6], k_scale=0)]
    ops.extend({
        "position": [MutationOp("scale_kv", positions=[11])],
        "evict": [MutationOp("evict_blocks", blocks=[1])],
        "invalidated_position": [
            MutationOp("evict_and_compact_tokens", positions=[0, 1, 2]),
            MutationOp("scale_kv", positions=[8]),
        ],
        "nan": [MutationOp("affine_kv", positions=[6], k_bias=float("nan"))],
        "source": [MutationOp("import_span_kv", src_positions=[11], append=True)],
        "length": [MutationOp("copy_span_kv", src_positions=[6, 9], positions=[9])],
    }[failure])
    with pytest.raises(ValueError):
        editor.apply_mutation_batch("r", ops)
    assert torch.equal(cache, before)
    assert not editor.sessions["r"].mutations


def test_rpc_adapter_preserves_batch_across_dispatch(monkeypatch):
    from prime_rl.inference.vllm.kv_mutations.editor import KVSession
    from prime_rl.inference.vllm.kv_mutations.rpc_handler import EngineCoreKVAdapter

    adapter = object.__new__(EngineCoreKVAdapter)
    editor, cache = _parked_editor(monkeypatch, distributed=True)
    adapter.editor = editor
    adapter.scheduler = SimpleNamespace(requests={"r": object()})
    editor.anatomy.groups[0].kind = "swa_attn"
    editor.sessions["r"] = KVSession("r")
    editor._snapshot_reqs = {}
    editor.get_free_block_count = lambda: 5
    calls = []
    send = editor._collective_rpc_checked

    def count(fn, args):
        calls.append(fn.__name__)
        return send(fn, args)

    editor._collective_rpc_checked = count
    ops = [{"op": "scale_kv", "positions": [5], "k_scale": 1.25}] * 2
    saved = cache.clone()
    with pytest.raises(ValueError):
        adapter.dispatch("apply_batch", {"req_id": "r", "mutation_ops": [*ops, {"op": "scale_kv", "positions": [11]}]})
    assert not calls and torch.equal(cache, saved)
    response = adapter.dispatch("apply_batch", {"req_id": "r", "mutation_ops": ops})
    assert calls == ["worker_apply_affines"]
    assert all(item["details"]["batch_size"] == 2 for item in response["records"])
    assert torch.equal(cache[0, 1, 1], saved[0, 1, 1] * 1.25 * 1.25)


@pytest.mark.parametrize("n", [1, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 66, 67])
def test_mutated_partial_tail_cannot_publish_under_clean_hash_even_after_resume(n):
    from prime_rl.inference.vllm.kv_mutations.editor import KVSession

    editor = object.__new__(KVSessionEditor)
    editor.scheduler = SimpleNamespace(aux_output_connector=None)
    editor.anatomy = SimpleNamespace(hash_block_size=4)
    managers = [SimpleNamespace(block_size=size, num_cached_block={}) for size in (4, 64)]
    editor.coordinator = SimpleNamespace(single_type_managers=managers)
    clean = [i.to_bytes(32, "big") for i in range((n + 1) // 4)]

    def mutate():
        editor.sessions = {"repeat": KVSession("repeat")}
        req = SimpleNamespace(
            request_id="repeat", num_computed_tokens=n, num_tokens=n + 1, block_hashes=clean.copy(), cache_salt="user"
        )
        editor._invalidate_prefix_hashes_from_token(req, n - 1)
        assert len(req.block_hashes) == len(clean)
        assert all(isinstance(key, bytes) and len(key) == 32 for key in req.block_hashes)
        assert req.cache_salt.startswith("user::kv_lab_mut::")
        assert [m.num_cached_block["repeat"] for m in managers] == [n // 4, n // 64]
        # Scheduler._update_request_as_session discards the trailing sample.
        del req.block_hashes[n // 4:]
        if n < 4:
            return req.cache_salt
        assert req.block_hashes[:-1] == clean[:n // 4 - 1]
        assert req.block_hashes[-1] != clean[n // 4 - 1]
        return req.block_hashes[-1]

    assert mutate() != mutate()


def test_compact_reuses_intact_suffix_but_rebuilds_splice_and_private_tail(monkeypatch):
    editor, cache = _parked_editor(monkeypatch, distributed=True)
    mgr = editor.coordinator.single_type_managers[0]
    mgr._null_block = mgr.req_to_blocks["r"][0]
    pages = [SimpleNamespace(block_id=i, is_null=False, ref_cnt=2) for i in range(1, 6)]
    mgr.req_to_blocks["r"] = pages.copy()
    editor._assert_parked = lambda rid: SimpleNamespace(num_computed_tokens=19, num_tokens=20)
    editor._sync_request_tokens_after_eviction = lambda req, kept, first: (19, len(kept))
    editor.block_pool.get_num_free_blocks = lambda: 2
    released = []
    editor.block_pool.free_blocks = released.extend

    def reserve(n):
        # The old method needed four new pages, risking exhaustion.
        assert n == 2
        return [SimpleNamespace(block_id=i, is_null=False) for i in (6, 7)]

    editor.block_pool.get_new_blocks = reserve
    before = cache.clone()
    result = editor.evict_and_compact_tokens("r", [5, 2, 3, 4, 4])
    kept = mgr.req_to_blocks["r"]
    assert [b.block_id for b in kept] == [6, 3, 4, 7]
    assert {b.block_id for b in released} == {1, 2, 5}
    assert torch.equal(cache[:, :6], before[:, :6])
    src = before[:, 1:6].flatten(1, 2)[:, [0, 1, *range(6, 19)]]
    dst = cache[:, [6, 3, 4, 7]].flatten(1, 2)
    assert torch.equal(dst[:, :15], src)
    assert not dst[:, 15].any()
    stats = result.details["group_stats"][0]
    assert (stats["aligned_suffix_pages"], stats["slots_copied"]) == (2, 7)

def test_private_keys_preserve_nuls_and_use_individual_page_ids(monkeypatch):
    from prime_rl.inference.vllm.kv_mutations import editor

    data = [bytes([n]) + bytes(31) for n in range(5)]
    monkeypatch.setattr(editor.os, "urandom", lambda n: b"".join(data)[:n])
    assert editor._private_block_hashes(0) == []
    assert editor._private_block_hashes(len(data)) == data

@pytest.mark.parametrize(
    "pages,sources",
    [
        ([2], [[8, 1, 3, 7]]),  # new page cannot also supply samples
        ([3, 3], [[-1] * 4, [-1] * 4]),
        ([4], [[-1] * 4]),
        ([3], [[0, 1, 2, 16]]),
        ([3], [[0, 1, 2, -2]]),
        ([3], [[0, 1]]),
        ([3], [[1, 2, 3, 4], [-1] * 4]),
    ],
)
def test_invalid_page_map_rejected_without_writing(monkeypatch, pages, sources):
    monkeypatch.setattr(tp_worker_ops, "_get_tp_rank_and_size", lambda worker: (0, 1))
    data = torch.randn(4, 4, 3, 8)
    worker = _make_fake_worker(data, data + 1000)
    raw = worker.model_runner.kv_caches_by_layer["layer_0"]
    original = raw.clone()
    meta = dict(layer_name="layer_0", head_size=8, axes=(0, 1, 2, 3))
    with pytest.raises((IndexError, ValueError)):
        tp_worker_ops.worker_compact_groups(
            worker, [dict(source_slots=sources, fresh_block_ids=pages, layers=[meta])]
        )
    assert torch.equal(raw, original)


def test_measured_batch_probes_the_merge_after_prior_edits_and_before_following_edits(monkeypatch):
    from prime_rl.inference.vllm.kv_mutations.editor import KVSession
    from prime_rl.inference.vllm.kv_mutations.rpc_handler import EngineCoreKVAdapter

    def run(measured):
        adapter = object.__new__(EngineCoreKVAdapter)
        editor, raw = _parked_editor(monkeypatch, distributed=True)
        adapter.editor = editor
        adapter.scheduler = SimpleNamespace(requests={"r": object()})
        editor.anatomy.groups[0].kind = "swa_attn"
        editor.sessions["r"] = KVSession("r")
        editor._snapshot_reqs = {}
        editor.get_free_block_count = lambda: 12
        ops = [
            dict(op="scale_kv", positions=[4, 5], k_scale=0.4),
            dict(op="copy_span_kv", positions=[7, 8], src_positions=[4, 5], alpha=0.75, heads=[0]),
            dict(op="copy_span_kv", positions=[7, 8], src_positions=[7, 9], alpha=0.2, heads=[0]),
        ]
        measure = dict(offset=1, ref_positions=[4, 5], dst_positions=[7, 8])
        if measured:
            saved = raw.clone()
            for invalid in (dict(offset=0), dict(offset=4), dict(dst_positions=[5, 6]), dict(ref_positions=[4])):
                with pytest.raises(ValueError):
                    adapter.dispatch("apply_measured_batch", dict(req_id="r", mutation_ops=ops, measure=measure | invalid))
                assert torch.equal(raw, saved)
            res = adapter.dispatch("apply_measured_batch", dict(req_id="r", mutation_ops=ops, measure=measure))
            assert len(res["records"]) == 3 and res["new_num_computed_tokens"] == 11
            return res["pre_norms"], res["post_norms"], raw
        adapter.dispatch("apply_batch", dict(req_id="r", mutation_ops=ops[:1]))
        pre = editor.kv_stats("r", [4, 5], heads=[0], norms_only=True)
        adapter.dispatch("apply_batch", dict(req_id="r", mutation_ops=ops[1:]))
        post = editor.kv_stats("r", [7, 8], heads=[0], norms_only=True)
        return pre["layers"], post["layers"], raw

    old_pre, old_post, expected = run(False)
    pre, post, actual = run(True)
    assert pre and pre == old_pre and post and post == old_post
    assert torch.equal(actual, expected)


def test_vectorized_tool_rounding_matches_python_on_both_sides_of_decimal_ties():
    import numpy as np

    from prime_rl.inference.vllm.kv_mutations.editor import _rounded_values

    for digits in (4, 5):
        halfway = (np.arange(-301, 302) + 0.5) / (10**digits)
        values = np.concatenate([
            halfway, np.nextafter(halfway, -np.inf), np.nextafter(halfway, np.inf),
            [-0.0, -1e-100, 1e-18, 1e15, -1e305, np.inf, -np.inf],
        ])
        expected = np.asarray([round(x, digits) for x in values.tolist()])
        actual = np.asarray(_rounded_values(values, digits))
        np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))


def test_batched_parking_preserves_interleaved_routes_prompt_and_sampled_logprobs(monkeypatch):
    import sys

    from prime_rl.inference.vllm.kv_mutations.editor import KVSession

    status = SimpleNamespace(WAITING_FOR_STREAMING_REQ="parked")
    monkeypatch.setitem(sys.modules, "vllm.v1.request", SimpleNamespace(RequestStatus=status))
    editor = object.__new__(KVSessionEditor)
    editor.sessions = {rid: KVSession(rid, turn_idx=idx) for idx, rid in enumerate(("a", "b"))}
    requests = {
        rid: SimpleNamespace(status="running", num_computed_tokens=4, num_tokens=5, is_finished=lambda: False)
        for rid in editor.sessions
    }
    editor.scheduler = SimpleNamespace(requests=requests)

    def output(rid, token, lp, done):
        comp = SimpleNamespace(
            token_ids=[token],
            logprobs=[{99: 0.0, token: SimpleNamespace(logprob=lp)}],
            finish_reason="stop" if done else None, stop_reason=7, text=str(token),
            routed_experts=[rid, token] if done else None,
        )
        return SimpleNamespace(
            request_id=rid, outputs=[comp], num_cached_tokens=2,
            prompt_logprobs=[None, {token: SimpleNamespace(logprob=-1.0)}] if token != 3 else None,
        )

    def steps():
        requests["a"].status = "parked"
        yield [output("b", 2, -0.2, False), output("a", 1, -0.1, True)]
        requests["b"].status = "parked"
        yield [output("b", 3, -0.3, True)]

    editor.engine = SimpleNamespace(step=steps().__next__)
    assert editor.step_many_until_parked([]) == {}
    with pytest.raises(KeyError):
        editor.step_many_until_parked(["a", "unused"])
    with pytest.raises(ValueError, match="Duplicate"):
        editor.step_many_until_parked(["a", "a"])
    pair = editor.step_many_until_parked(["a", "b"])
    assert pair["a"].generated_logprobs == [-0.1]
    assert pair["b"].generated_logprobs == [-0.2, -0.3]
    assert pair["a"].routed_experts == ["a", 1] and pair["b"].routed_experts == ["b", 3]
    assert pair["a"].prompt_logprobs == [None, {1: -1.0}]
    assert pair["b"].prompt_logprobs == [None, {2: -1.0}]
    assert pair["b"].generated_token_ids == [2, 3] and pair["b"].steps == 2
    for idx, rid in enumerate(("a", "b")):
        assert editor.sessions[rid].history_turns == [pair[rid]]
        assert pair[rid].turn_idx == idx
        assert editor.sessions[rid].turn_idx == idx + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inkling-2 convolution requires a CUDA GPU")
@pytest.mark.parametrize("prefix_len", [16, 4096])
def test_same_step_prefix_consumer_reads_published_conv_inputs(prefix_len):
    """A hit can consume a prefix written by a different request in the same forward."""
    from prime_rl.inference.vllm.models.inkling2.ops.sconv import short_conv

    device = "cuda"
    heads, width, offset = 2, 128, 64
    channels = heads * width
    page = 4
    # Schedule the reader first. Its three cached taps reside in the
    # producer's final page, well outside the reader's execution tile.
    positions = torch.arange(prefix_len + 1, device=device, dtype=torch.int64).roll(1)
    req = torch.ones_like(positions, dtype=torch.int32)
    req[0] = 0
    table = torch.arange(prefix_len // page + 1, device=device, dtype=torch.int32)
    table = torch.stack([table, table])
    cache = torch.full(
        (table.shape[1], heads, page, width + 2 * offset), -4, device=device, dtype=torch.bfloat16
    )
    x = torch.ones(prefix_len + 1, channels + 32, device=device, dtype=torch.bfloat16)[:, :channels]
    x[0].fill_(2)
    weight = torch.ones(channels, 4, device=device, dtype=torch.bfloat16)
    out = short_conv(x, weight, cache, positions, table, req, positions, req, offset, width)
    expected = torch.full_like(out[0], 7 / math.sqrt(5))
    assert torch.equal(out[0], expected)
    assert torch.all(cache[-2, :, :, offset : offset + width] == 1)
    assert torch.all(cache[-1, :, 0, offset : offset + width] == 2)
    assert torch.all(cache[:, :, :, :offset] == -4)
    assert torch.all(cache[:, :, :, offset + width :] == -4)
