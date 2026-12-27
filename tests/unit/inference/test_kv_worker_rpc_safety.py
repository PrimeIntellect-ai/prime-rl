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

    from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import (
        worker_kv_stats,
        worker_probe_attention,
    )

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
        payload = [
            {
                "group_id": 0,
                "block_ids": [p // block_size for p in positions],
                "slot_ids": [p % block_size for p in positions],
                "valid_indices": list(range(len(positions))),
                "layers": [layer_meta],
            }
        ]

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


@pytest.mark.parametrize("n", [1, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 66, 67])
def test_mutated_partial_tail_cannot_publish_under_clean_hash_even_after_resume(n):
    from types import SimpleNamespace
    from prime_rl.inference.vllm.kv_mutations.editor import KVSession, KVSessionEditor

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inkling-2 convolution requires a CUDA GPU")
@pytest.mark.parametrize("prefix_len", [16, 4096])
def test_same_step_prefix_consumer_reads_published_conv_inputs(prefix_len):
    """A hit can consume a prefix written by a different request in the same forward."""
    import math
    from prime_rl.inference.vllm.models.inkling2.ops.sconv import short_conv

    device = "cuda"
    heads, width, offset = 2, 128, 64
    channels = heads * width
    page = 4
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
