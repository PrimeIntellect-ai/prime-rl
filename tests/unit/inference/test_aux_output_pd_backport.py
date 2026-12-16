"""vllm-project/vllm#62056's scheduler-connector and worker tests, against the backport on vLLM 0.34.

Ported from upstream's tests/distributed/aux_output_connector/test_store.py with its helpers trimmed to what these
tests use. vLLM 0.34's connector takes the KV cache manager (row capacity = its block count) where upstream takes a
row-object count; the managers below are sized so the capacities match upstream's.
"""

import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from prime_rl.inference.patches import monkey_patch_aux_output_pd_backport

_SHAPE = (3, 2)
_DTYPE = np.dtype("uint8")
_BLOCK_SIZE = 4
_HASHES = [bytes([index]) * 32 for index in range(4)]


@pytest.fixture(autouse=True)
def _backport():
    monkey_patch_aux_output_pd_backport()


def _kv_cache_manager(cached: dict, hashes_per_block: int = 1, num_blocks: int = 0) -> SimpleNamespace:
    block_pool = SimpleNamespace(
        get_cached_block=lambda block_hash, _: cached.get(block_hash),
        hash_block_size=_BLOCK_SIZE,
    )
    manager = SimpleNamespace(block_size=hashes_per_block * _BLOCK_SIZE, block_pool=block_pool)
    return SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[manager], scheduler_block_size=manager.block_size),
        block_pool=block_pool,
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks),
    )


def _connector(cached: dict, hashes_per_block: int = 1, capacity: int = 0):
    from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector

    return AuxOutputSchedulerConnector(_kv_cache_manager(cached, hashes_per_block, capacity), num_objects=capacity)


@dataclass
class _SchedulerRequest:
    request_id: str
    block_hashes: list[bytes]
    num_tokens: int
    num_output_tokens: int = 1
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0
    finished: bool = False
    sampling_params: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(routed_experts_prompt_start=0))

    @property
    def num_prompt_tokens(self) -> int:
        return self.num_tokens - self.num_output_tokens

    def is_finished(self) -> bool:
        return self.finished


def _step_output(request_ids: list[str], token_starts: list[int], token_counts: list[int]):
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=request_ids,
        new_token_ids=[[] for _ in request_ids],
        new_block_ids=[None for _ in request_ids],
        num_computed_tokens=token_starts,
        num_output_tokens=[0 for _ in request_ids],
    )
    output.num_scheduled_tokens = dict(zip(request_ids, token_counts, strict=True))
    output.total_num_scheduled_tokens = sum(token_counts)
    return output


def _kv_cache_metadata(connector):
    metadata = connector.build_connector_meta(_step_output([], [], []), {})
    retained, released = metadata.retained_block_hashes, metadata.released_block_hashes
    return list(retained or ()), list(released or ())


def _finish_empty_request(connector):
    connector.request_finished(_SchedulerRequest("empty", [], 1))
    return _kv_cache_metadata(connector)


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


def test_worker_skips_initial_partial_block():
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    worker = _make_worker(1)
    rows = np.arange(9 * 6, dtype=_DTYPE).reshape(9, *_SHAPE)
    try:
        for start in range(5, 9):
            emit = max(6, start)
            metadata = AuxOutputConnectorMetadata(0, {"decode": emit}, {}, ())
            output = _process_output(worker, metadata, rows[start : start + 1], ["decode"], [start], [1])["decode"]
            assert output.token_start == emit
            np.testing.assert_array_equal(output.rows, rows[emit : start + 1])
    finally:
        worker.close()


@pytest.mark.parametrize(
    "num_output_tokens,prompt_start",
    [(0, 17), (1, 0)],
    ids=["prompt-start", "resumed"],
)
def test_connector_hit_needs_rows_from_emit_start(num_output_tokens, prompt_start):
    connector = _connector({})
    request = _SchedulerRequest("request", [], 17, num_output_tokens=num_output_tokens)
    request.sampling_params.routed_experts_prompt_start = prompt_start

    assert connector.max_cache_hit(request) == 16


def test_connector_forgets_loaded_blocks_once_evicted():
    cached: dict = {}
    connector = _connector(cached, 2, 1)
    decode = _SchedulerRequest("decode", list(_HASHES), 17, num_output_tokens=0)
    decode.sampling_params.routed_experts_prompt_start = 16
    request = _SchedulerRequest("request", list(_HASHES), 17, num_output_tokens=0)
    blocks = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}

    assert connector.cap_external_hit(decode, 0, 16) == 16
    connector.request_loading(decode, 16)
    _finish_empty_request(connector)
    cached.update(blocks)
    assert connector.max_cache_hit(request) == 0

    cached.clear()
    connector.request_finished(decode)
    cached.update(blocks)
    assert connector.max_cache_hit(request) == 16


def test_connector_keeps_mark_of_partly_loaded_block():
    cached = {_HASHES[0]: [Mock()], _HASHES[1]: [Mock()]}
    connector = _connector(cached)
    decode = _SchedulerRequest("decode", list(_HASHES[:3]), 13, num_output_tokens=0)
    decode.sampling_params.routed_experts_prompt_start = 9
    request = _SchedulerRequest("request", list(_HASHES[:3]), 13, num_output_tokens=0)

    assert connector.cap_external_hit(decode, 8, 1) == 1
    connector.request_loading(decode, 9)
    _finish_empty_request(connector)
    cached[_HASHES[2]] = [Mock()]
    assert connector.max_cache_hit(request) == 8


def test_connector_marks_partly_computed_block_once_its_hash_exists():
    from vllm.distributed.aux_output_connector.connector import AuxRequestOutput

    cached = {_HASHES[0]: [Mock()], _HASHES[1]: [Mock()]}
    connector = _connector(cached)
    decode = _SchedulerRequest("decode", [_HASHES[0]], 7, num_computed_tokens=5)
    request = _SchedulerRequest("request", list(_HASHES[:2]), 9, num_output_tokens=0)
    connector.build_connector_meta(_step_output(["decode"], [5], [1]), {"decode": decode})
    decode.block_hashes.append(_HASHES[1])
    decode.num_tokens = 8
    rows = np.zeros((2, *_SHAPE), dtype=_DTYPE)
    connector.take_output(decode, {"decode": AuxRequestOutput(5, rows)})

    assert connector.max_cache_hit(request) == 4


def test_deferred_emission_after_mid_block_load():
    """prime-rl addition: an admitted load ends mid-block at the emit start (a P/D readback), and the first compute
    step samples nothing (the chunked prefill split the tail). The deferred emission must not read the skipped
    partial block from the store, which never received it."""
    from vllm.distributed.aux_output_connector.connector import AuxOutputConnectorMetadata

    connector = _connector({})
    request = _SchedulerRequest("r", list(_HASHES[:2]), 12, num_output_tokens=0)
    request.sampling_params.routed_experts_prompt_start = 6
    assert connector.cap_external_hit(request, 4, 2) == 2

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
    finally:
        worker.close()
