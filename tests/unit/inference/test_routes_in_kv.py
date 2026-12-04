from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prime_rl.inference.vllm import routes_in_kv
from prime_rl.inference.vllm.routed_experts import PackedAuxOutputs
from prime_rl.inference.vllm.routes_in_kv import (
    RoutesKVSchedulerConnector,
    emit_start,
    gather_slot_index,
)

BLOCK = 4
LAYERS, TOP_K = 3, 2


def _kv_cache_config(num_blocks=16):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16)
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["l0"], spec)])


def _kv_cache_manager(block_ids=None, partial_hash_hits=False, hit_alignment=BLOCK):
    group_manager = SimpleNamespace(block_size=BLOCK, cache_hit_alignment_tokens=hit_alignment)
    return SimpleNamespace(
        kv_cache_config=_kv_cache_config(),
        get_block_ids=lambda request_id: (block_ids[request_id],),
        enable_caching=True,
        coordinator=SimpleNamespace(enable_partial_hash_hits=partial_hash_hits, single_type_managers=(group_manager,)),
    )


def _connector(block_ids, requests=None, kv_connector=None):
    manager = _kv_cache_manager(block_ids)
    return RoutesKVSchedulerConnector(manager, requests if requests is not None else {}, kv_connector, BLOCK)


def _request(request_id="r", prompt=10, num_tokens=11, start=0, stop=None, status=None):
    from vllm.v1.request import RequestStatus

    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt,
        num_tokens=num_tokens,
        status=status or RequestStatus.FINISHED_STOPPED,
        sampling_params=SimpleNamespace(routed_experts_prompt_start=start, stop=stop),
    )


def _output(request_id="r", finished=False):
    from vllm.v1.engine import EngineCoreOutput, FinishReason

    return EngineCoreOutput(
        request_id=request_id, new_token_ids=[1], finish_reason=FinishReason.STOP if finished else None
    )


def _outputs(*outputs):
    from vllm.v1.engine import EngineCoreOutputs

    return {0: EngineCoreOutputs(outputs=list(outputs))}


def _routes_table(num_blocks=16):
    """Row ``slot`` of the table holds ``slot`` in every entry (mod 256)."""
    slots = np.arange(num_blocks * BLOCK, dtype=np.int64) % 256
    return np.broadcast_to(slots[:, None, None], (num_blocks * BLOCK, LAYERS, TOP_K)).astype(np.uint8)


def _run_worker(meta, table):
    """What the worker returns for a step's gathers: the gathered rows, keyed by gather."""
    index, offsets = gather_slot_index(meta.gathers, BLOCK)
    keys = [key for key, *_ in meta.gathers]
    rows = PackedAuxOutputs({key: i for i, key in enumerate(keys)}, offsets[:-1], offsets, table[index])
    return SimpleNamespace(aux_output_connector_output=rows)


def _expected_rows(block_ids, start, end, table):
    positions = np.arange(start, end)
    return table[np.asarray(block_ids)[positions // BLOCK] * BLOCK + positions % BLOCK]


def test_gather_slot_index_maps_positions_through_block_ids():
    gathers = [(7, np.array([5, 2, 9]), 1, 10), (8, np.array([3]), 0, 2)]
    index, offsets = gather_slot_index(gathers, BLOCK)
    assert index.tolist() == [21, 22, 23, 8, 9, 10, 11, 36, 37, 12, 13]
    assert offsets.tolist() == [0, 9, 11]


@pytest.mark.parametrize("partial_hash_hits, hit_alignment", [(True, BLOCK), (False, BLOCK // 2)])
def test_prefix_hits_inside_a_block_are_refused(partial_hash_hits, hit_alignment):
    # Such hits share their last block copy-on-write, which the routes do not follow.
    manager = _kv_cache_manager(partial_hash_hits=partial_hash_hits, hit_alignment=hit_alignment)
    with pytest.raises(ValueError, match="disable routed_experts_in_kv_cache"):
        RoutesKVSchedulerConnector(manager, {}, None, BLOCK)


def test_block_aligned_prefix_hits_are_accepted():
    RoutesKVSchedulerConnector(_kv_cache_manager(hit_alignment=2 * BLOCK), {}, None, BLOCK)
    no_caching = _kv_cache_manager(partial_hash_hits=True)
    no_caching.enable_caching = False
    RoutesKVSchedulerConnector(no_caching, {}, None, BLOCK)


def test_emit_start_is_capped_at_the_prompt():
    assert emit_start(_request(prompt=10, start=4)) == 4
    assert emit_start(_request(prompt=10, start=25)) == 10
    assert emit_start(_request(prompt=10, start=0)) == 0


def test_hits_are_unbounded_without_a_kv_connector():
    connector = _connector({})
    request = _request(prompt=10, num_tokens=11, start=6)
    assert connector.max_cache_hit(request) is None
    assert connector.cap_external_hit(request, 4, 8) == 8


def test_kv_connector_caps_hits_at_the_emit_start():
    # Loaded blocks carry no routes here: every token from the emit start on is computed on this instance.
    connector = _connector({}, kv_connector=object())
    decode = _request(prompt=10, num_tokens=11, start=9)
    assert connector.max_cache_hit(decode) == 9
    # A P/D decode load ending at the emit start (the prefill's row end) is admitted whole.
    assert connector.cap_external_hit(decode, 0, 9) == 9
    # A readback past the emit start stops at the last block boundary before it.
    assert connector.cap_external_hit(decode, 4, 8) == 4
    assert connector.cap_external_hit(decode, 8, 4) == 0
    assert connector.max_cache_hit(_request(prompt=10, num_tokens=11, start=0)) == 0


def test_finished_request_output_is_held_until_its_rows_arrive():
    blocks = {"r": [3, 7, 1]}
    connector = _connector(blocks)
    table = _routes_table()
    request = _request(prompt=8, num_tokens=11, start=2)
    connector.request_finished(request)
    eco = connector.postprocess(_outputs(_output(finished=True)), None)
    assert eco[0].outputs == [] and connector.pending()

    meta = connector.build_connector_meta(None, None)
    assert [(key, start, end) for key, _, start, end in meta.gathers] == [(0, 2, 10)]
    assert connector.build_connector_meta(None, None) is None
    eco = connector.postprocess(_outputs(), _run_worker(meta, table))
    (out,) = eco[0].outputs
    np.testing.assert_array_equal(out.routed_experts, _expected_rows(blocks["r"], 2, 10, table))
    assert not connector.pending()


def test_finished_request_without_rows_to_return_is_not_held():
    connector = _connector({"r": [3]})
    connector.request_finished(_request(prompt=4, num_tokens=5, start=4))
    (out,) = connector.postprocess(_outputs(_output(finished=True)), None)[0].outputs
    assert out.routed_experts is None and not connector.pending()


def test_preempted_and_aborted_requests_gather_nothing():
    from vllm.v1.request import RequestStatus

    connector = _connector({"r": [3, 7, 1]})
    connector.request_finished(_request(status=RequestStatus.RUNNING))
    connector.request_finished(_request(status=RequestStatus.FINISHED_ABORTED))
    assert connector.build_connector_meta(None, None) is None and not connector.pending()


def test_missing_blocks_are_reported(monkeypatch):
    errors = []
    logger = SimpleNamespace(info=lambda *a: None, error=lambda *a: errors.append(a))
    monkeypatch.setattr(routes_in_kv, "_logger", lambda: logger)
    count = routes_in_kv.MISSING_ROUTES["count"]
    connector = _connector({"r": [3]})
    connector.request_finished(_request(prompt=8, num_tokens=11))
    (out,) = connector.postprocess(_outputs(_output(finished=True)), None)[0].outputs
    assert out.routed_experts is None
    assert routes_in_kv.MISSING_ROUTES["count"] == count + 1 and len(errors) == 1


def test_stop_string_requests_stream_their_rows_in_order():
    blocks = {"s": [3, 7, 1, 9]}
    table = _routes_table()
    request = _request("s", prompt=6, num_tokens=7, start=1, stop=["</answer>"])
    connector = _connector(blocks, requests={"s": request})
    connector.add_request(request)

    # Step 1: the prompt's rows [1, 6) are gathered with the next step; the output waits for them.
    assert connector.postprocess(_outputs(_output("s")), None)[0].outputs == []
    meta1 = connector.build_connector_meta(None, None)
    # Step 2's output arrives before step 1's rows: it waits behind it.
    request.num_tokens = 8
    assert connector.postprocess(_outputs(_output("s")), None)[0].outputs == []
    meta2 = connector.build_connector_meta(None, None)
    chunks = []
    for meta in (meta1, meta2):
        (out,) = connector.postprocess(_outputs(), _run_worker(meta, table))[0].outputs
        chunks.append(out.routed_experts)
    assert [len(c) for c in chunks] == [5, 1]

    # The request finishes: only its last rows are gathered.
    request.num_tokens = 10
    connector.request_finished(request)
    assert connector.postprocess(_outputs(_output("s", finished=True)), None)[0].outputs == []
    meta3 = connector.build_connector_meta(None, None)
    assert [(start, end) for _, _, start, end in meta3.gathers] == [(7, 9)]
    (out,) = connector.postprocess(_outputs(), _run_worker(meta3, table))[0].outputs
    chunks.append(out.routed_experts)
    np.testing.assert_array_equal(np.concatenate(chunks), _expected_rows(blocks["s"], 1, 9, table))
    assert not connector.pending() and not connector._last_held


def test_stream_output_without_new_rows_follows_the_held_one():
    blocks = {"s": [3, 7]}
    table = _routes_table()
    request = _request("s", prompt=4, num_tokens=5, start=0, stop=["x"])
    connector = _connector(blocks, requests={"s": request})
    connector.add_request(request)
    first, second = _output("s"), _output("s")
    connector.postprocess(_outputs(first), None)
    # No new token since the last output: nothing to gather, but it must not overtake the held output.
    assert connector.postprocess(_outputs(second), None)[0].outputs == []
    meta = connector.build_connector_meta(None, None)
    outs = connector.postprocess(_outputs(), _run_worker(meta, table))[0].outputs
    assert outs == [first, second] and second.routed_experts is None
    np.testing.assert_array_equal(first.routed_experts, _expected_rows(blocks["s"], 0, 4, table))


def test_missing_hook_target_fails_loudly():
    with pytest.raises(RuntimeError, match="no_such_method"):
        routes_in_kv._require(SimpleNamespace(__name__="x"), "no_such_method")


@pytest.mark.gpu
def test_capture_kernel_writes_through_the_slot_mapping():
    num_slots, sink = 32, 32
    routes = torch.zeros((num_slots + 1, LAYERS, TOP_K), dtype=torch.uint8, device="cuda")
    slots = torch.tensor([5, 17, sink, 2], dtype=torch.int64, device="cuda")
    for dtype in (torch.int16, torch.int32, torch.int64):
        routes.zero_()
        topk = torch.tensor([[1, 2], [3, 4], [5, 6], [255, 0]], dtype=dtype, device="cuda")
        routes_in_kv._launch_write(topk[:3], slots, routes, 1)
        expected = torch.zeros_like(routes)
        expected[[5, 17, sink], 1] = topk[:3].to(torch.uint8)
        assert torch.equal(routes, expected)
