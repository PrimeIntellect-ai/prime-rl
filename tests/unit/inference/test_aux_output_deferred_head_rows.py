"""`prime_rl.inference.vllm.aux_output_pd`: a deferred routed-experts emission after a mid-block KV load.

The worker helpers follow upstream's tests/distributed/aux_output_connector/test_store.py.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from prime_rl.inference.patches import monkey_patch_aux_output_deferred_head_rows

_SHAPE = (3, 2)
_DTYPE = np.dtype("uint8")
_BLOCK_SIZE = 4
_HASHES = [bytes([index]) * 32 for index in range(4)]


@pytest.fixture(autouse=True)
def _patch(monkeypatch):
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    monkeypatch.setattr(AuxOutputWorkerConnector, "_commit_output", AuxOutputWorkerConnector._commit_output)
    monkey_patch_aux_output_deferred_head_rows()


def _make_worker(max_num_seqs: int):
    from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
    from vllm.distributed.aux_output_connector.store import BlockObjectStore
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    worker = object.__new__(AuxOutputWorkerConnector)
    worker._store = BlockObjectStore(max_bytes=1 << 20, object_nbytes=_BLOCK_SIZE * int(np.prod(_SHAPE)))
    worker._buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, max_num_seqs, max_num_seqs * _BLOCK_SIZE, 2)
    worker._requests = {}
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = 2
    return worker


def _process_output(worker, metadata, rows, request_ids, token_starts, num_tokens, num_sampled=None, rejected=None):
    import torch

    if num_sampled is None:
        num_sampled = np.ones(len(request_ids), dtype=np.int32)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    worker.begin_step(metadata)
    query_start_loc = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(num_tokens, dtype=np.int32)))
    batch = SimpleNamespace(
        req_ids=request_ids, num_computed_tokens_np=np.asarray(token_starts), query_start_loc_np=query_start_loc
    )
    pending = worker.prepare_output(batch)
    if rejected is None:
        rejected = np.zeros(len(request_ids), dtype=np.int32)
    pending.enqueue_cpu_copy(np.asarray(num_sampled, dtype=np.int32), np.asarray(rejected, dtype=np.int32))
    return worker.process_output(pending)


def test_deferred_emission_after_mid_block_load():
    """An admitted load ends mid-block at the emit start (a P/D readback), and the first compute step samples nothing
    (the chunked prefill split the tail). The deferred emission must not read the skipped partial block from the
    store, which never received it. The skipped rows are dropped once the request emits past them."""
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    worker = _make_worker(1)
    rows = np.arange(12 * 6, dtype=_DTYPE).reshape(12, *_SHAPE)
    try:
        # First chunk: token 6 only, nothing sampled, nothing emitted. The scheduler already sent both block hashes.
        first = AuxOutputConnectorMetadata(0, {"r": 6}, {"r": list(_HASHES[:2])}, ())
        assert "r" not in _process_output(worker, first, rows[6:7], ["r"], [6], [1], num_sampled=[0])
        # Second chunk: tokens 7-9, sampled: rows from the emit start on.
        second = AuxOutputConnectorMetadata(0, {"r": 6}, {}, ())
        output = _process_output(worker, second, rows[7:10], ["r"], [7], [3])["r"]
        assert output.token_start == 6
        np.testing.assert_array_equal(output.rows, rows[6:10])
        # Decode: the emit cursor is past the skipped block, so its rows are no longer kept.
        third = AuxOutputConnectorMetadata(0, {"r": 10}, {}, ())
        np.testing.assert_array_equal(
            _process_output(worker, third, rows[10:11], ["r"], [10], [1])["r"].rows, rows[10:11]
        )
        assert worker._prime_rl_head_rows == {}
    finally:
        worker.close()


@pytest.fixture
def resumable():
    from prime_rl.inference.patches import monkey_patch_aux_output_resumable_kv

    monkey_patch_aux_output_resumable_kv()
    worker = _make_worker(128)
    try:
        yield worker
    finally:
        worker.close()


def test_eviction_below_initial_prefix_hit_with_deferred_emission(resumable):
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    from prime_rl.inference.vllm.kv_mutations.tp_worker_ops import worker_reanchor_aux_output

    worker = resumable
    model = SimpleNamespace(model_runner=SimpleNamespace(aux_output_connector=worker))
    # Initial prefix hit leaves buffer_start at 1440. After compaction the
    # next prompt starts inside [1324, 1328) and ends at 1583.
    rows = np.arange(257 * 6, dtype=np.int64).astype(_DTYPE).reshape(257, *_SHAPE)
    hashes = [i.to_bytes(32, "big") for i in range(400)]
    first = AuxOutputConnectorMetadata(0, {"r": 1440}, {"r": hashes[:361]}, ())
    _process_output(worker, first, rows[:5], ["r"], [1440], [5])
    assert worker._requests["r"].buffer_start == 1440
    worker_reanchor_aux_output(model, "r", 1326, new_block_hashes=hashes[:331])
    next_hashes = [(i + 400).to_bytes(32, "big") for i in range(331, 395)]
    partial = AuxOutputConnectorMetadata(0, {"r": 0}, {"r": next_hashes}, ())
    assert "r" not in _process_output(worker, partial, rows[:130], ["r"], [1326], [130], [0])
    last = AuxOutputConnectorMetadata(0, {"r": 0}, {}, ())
    output = _process_output(worker, last, rows[130:], ["r"], [1456], [127])["r"]
    assert output.token_start == 1326
    np.testing.assert_array_equal(output.rows, rows)
    worker.begin_step(AuxOutputConnectorMetadata(0, {}, {}, ("r",)))
    assert not worker._buffer._requests and not worker._buffer._owned_slots


def test_resumable_hook_preserves_speculative_rejection(resumable):
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    worker = resumable
    rows = np.arange(12 * 6, dtype=_DTYPE).reshape(12, *_SHAPE)
    initial = AuxOutputConnectorMetadata(0, {"r": 0}, {"r": _HASHES[:2]}, ())
    _process_output(worker, initial, rows[:7], ["r"], [0], [7], [1], rejected=[2])
    # The worker was scheduled at 7, but two rejected rows must not become a gap.
    next_step = AuxOutputConnectorMetadata(0, {"r": 5}, {}, ())
    output = _process_output(worker, next_step, rows[7:], ["r"], [7], [5])["r"]
    assert output.token_start == 5
    assert worker._requests["r"].capture_cursor == 10
    np.testing.assert_array_equal(output.rows, rows[7:])


def test_resumable_hook_does_not_publish_missing_prefix(resumable):
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    worker = resumable
    rows = np.arange(5 * 6, dtype=_DTYPE).reshape(5, *_SHAPE)
    initial = AuxOutputConnectorMetadata(0, {"r": 6}, {"r": _HASHES[:2]}, ())
    _process_output(worker, initial, rows[:1], ["r"], [6], [1], [0])
    assert worker._requests["r"].buffer_start == 8
    assert "r" not in worker._buffer._requests
    next_step = AuxOutputConnectorMetadata(0, {"r": 6}, {}, ())
    output = _process_output(worker, next_step, rows[1:], ["r"], [7], [4])["r"]
    assert output.token_start == 6
    np.testing.assert_array_equal(output.rows, rows)


def test_reinstall_aux_output_hooks(monkeypatch):
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    from prime_rl.inference.patches import monkey_patch_packed_aux_outputs

    monkeypatch.setattr(AuxOutputWorkerConnector, "process_output", AuxOutputWorkerConnector.process_output)
    monkey_patch_packed_aux_outputs()
    process = AuxOutputWorkerConnector.process_output
    monkey_patch_aux_output_deferred_head_rows()
    monkey_patch_packed_aux_outputs()
    assert AuxOutputWorkerConnector.process_output is process
    assert AuxOutputWorkerConnector._commit_output._prl_resumable_kv_patched
