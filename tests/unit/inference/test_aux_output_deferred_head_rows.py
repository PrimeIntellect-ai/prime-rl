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
    from vllm.distributed.aux_output_connector.worker import InlineAuxOutputWorkerConnector

    monkeypatch.setattr(InlineAuxOutputWorkerConnector, "_commit_output", InlineAuxOutputWorkerConnector._commit_output)
    monkey_patch_aux_output_deferred_head_rows()


def _make_worker(max_num_seqs: int):
    from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
    from vllm.distributed.aux_output_connector.store import BlockObjectStore
    from vllm.distributed.aux_output_connector.worker import InlineAuxOutputWorkerConnector

    worker = object.__new__(InlineAuxOutputWorkerConnector)
    worker._store = BlockObjectStore(max_bytes=1 << 20, object_nbytes=_BLOCK_SIZE * int(np.prod(_SHAPE)))
    worker._buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, max_num_seqs, max_num_seqs * _BLOCK_SIZE, 2)
    worker._requests = {}
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = 2
    return worker


def _process_output(worker, metadata, rows, request_ids, token_starts, num_tokens, num_sampled=None):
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
    pending.enqueue_cpu_copy(np.asarray(num_sampled, dtype=np.int32), np.zeros(len(request_ids), dtype=np.int32))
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
