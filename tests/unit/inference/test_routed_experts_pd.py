from types import SimpleNamespace

import numpy as np
import pybase64
import pytest

from prime_rl.inference import patches
from prime_rl.inference.patches import (
    monkey_patch_aux_output_pd_backport,
    monkey_patch_nixl_sliding_window_backoff,
    monkey_patch_routed_experts_with_pd_connectors,
    skip_remote_prefill_partial_block,
)


def _kv_cache_manager(block_size=4):
    import torch
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    group = KVCacheGroup.from_layers({"l0": FullAttentionManager.layer_config(spec)})
    config = KVCacheConfig(num_blocks=12, kv_cache_tensors=[], kv_cache_groups=[group])
    return KVCacheManager(config, max_model_len=1024, scheduler_block_size=block_size, hash_block_size=block_size)


def test_pd_decode_load_ending_at_emit_start_needs_no_rows():
    from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector

    monkey_patch_aux_output_pd_backport()
    monkey_patch_routed_experts_with_pd_connectors()
    connector = AuxOutputSchedulerConnector(_kv_cache_manager(), num_objects=24)
    refused = patches._PD_DECODE_LOADS_REFUSED

    def decode(prompt_start):
        return SimpleNamespace(
            request_id="r",
            block_hashes=[],
            num_tokens=10,
            num_prompt_tokens=10,
            num_output_tokens=0,
            kv_transfer_params={"do_remote_prefill": True, "remote_engine_id": "p0"},
            sampling_params=SimpleNamespace(routed_experts_prompt_start=prompt_start),
        )

    # The P/D router starts the decode request where the prefill rows end (prompt minus the prefill backoff):
    # the NIXL load of those 9 tokens needs no rows here, so it is admitted, and a local hit may reach it too.
    refused.update(count=0, last_warning=float("inf"))
    assert connector.cap_external_hit(decode(9), 0, 9) == 9
    assert connector.max_cache_hit(decode(9)) == 9
    assert refused["count"] == 0
    # A decode request that wants rows from earlier on (a router that does not set its start) cannot take an
    # unaligned load without retained rows: it recomputes the prompt to produce them, which is counted and logged.
    assert connector.cap_external_hit(decode(0), 0, 9) == 0
    assert refused["count"] == 1


def test_remote_prefill_partial_first_block_is_not_buffered():
    from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
    from vllm.distributed.aux_output_connector.worker import _WorkerRequestState

    rows = np.arange(12 * 3 * 2, dtype=np.uint8).reshape(12, 3, 2)
    buffer = RoutedExpertsBuffer(np.dtype("uint8"), (3, 2), 4, 1, 8, 2)
    state = _WorkerRequestState(emit_cursor=6)
    worker = SimpleNamespace(_buffer=buffer, _requests={"r": state})
    skip_remote_prefill_partial_block(worker)

    # The first forward starts mid-block at token 6; without the skip the buffer asserts.
    assert buffer.capture("r", 6, rows[6:7]) == []
    state.capture_cursor = 7
    assert buffer.capture("r", 7, rows[7:9]) == []
    state.capture_cursor = 9
    [(start, block)] = buffer.capture("r", 9, rows[9:12])
    assert start == 8
    np.testing.assert_array_equal(block, rows[8:12])


def _generate_routed_experts(prompt_ids, output_ids, rows, prompt_start):
    """The ``routed_experts`` payload ``/generate`` returns for one finished engine output."""
    import asyncio

    from vllm import SamplingParams
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
    from vllm.outputs import CompletionOutput, RequestOutput

    from prime_rl.inference.vllm.serving_tokens import _PackedOutputs

    output = RequestOutput(
        "r",
        None,
        prompt_ids,
        None,
        [CompletionOutput(0, "", output_ids, None, None, routed_experts=rows, finish_reason="length")],
        True,
    )

    async def outputs():
        yield output

    request = GenerateRequest(
        model="m", token_ids=prompt_ids, sampling_params=SamplingParams(routed_experts_prompt_start=prompt_start)
    )
    packed = _PackedOutputs(outputs(), request)

    async def drain():
        async for _ in packed:
            pass

    asyncio.run(drain())
    return packed.fields[0]["routed_experts"]


def _decode_rows(payload) -> np.ndarray:
    data = pybase64.b64decode(payload["data"])
    return np.frombuffer(data, dtype=payload["dtype"]).reshape(payload["shape"])


def _router_merge(prefill, decode) -> tuple[int, np.ndarray]:
    """vllm-router's P/D merge: the prefill rows, then the decode rows from where the prefill rows end (rows of an
    older decode engine that start earlier overlap the prefill rows and are dropped)."""
    prefill_rows, decode_rows = _decode_rows(prefill), _decode_rows(decode)
    prefill_end = prefill["start"] + len(prefill_rows)
    skip = max(prefill_end - decode["start"], 0)
    assert decode["start"] + skip == prefill_end, "the router rejects a gap between prefill and decode rows"
    return prefill["start"], np.concatenate([prefill_rows, decode_rows[skip:]])


@pytest.mark.parametrize("backoff", [0, 1])
@pytest.mark.parametrize("prompt_start", [0, 5])
def test_pd_routed_experts_cover_every_token_once(monkeypatch, backoff, prompt_start):
    from vllm import SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import NixlBaseConnectorScheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.request import Request

    monkeypatch.setattr(NixlBaseConnectorScheduler, "_prefill_backoff", NixlBaseConnectorScheduler._prefill_backoff)
    monkey_patch_nixl_sliding_window_backoff()

    # Prefill side: the NIXL scheduler truncates the prompt when a KV group is sliding-window (DeepSeek V4).
    managers = [FullAttentionManager] + ([SlidingWindowManager] if backoff else [])
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._has_mamba = scheduler._bounded_replay = False
    scheduler._mamba_checkpoint_backoff = 0
    scheduler.vllm_config = SimpleNamespace(
        num_reprefillable_tokens=0, num_prefill_lookahead_tokens=1, num_hash_lookahead_tokens=0
    )
    scheduler.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(manager_cls=m) for m in managers], hash_block_size=4
    )
    assert scheduler._prefill_backoff() == backoff

    prompt_ids, completion_ids = list(range(100, 112)), [7, 8, 9, 10]
    prefill = Request("r", list(prompt_ids), SamplingParams(max_tokens=1), None, None)
    prefill.kv_transfer_params = {"do_remote_decode": True}
    scheduler.on_new_request(prefill)
    assert prefill.num_prompt_tokens == len(prompt_ids) - backoff
    prefill.append_output_token_ids(completion_ids[0])

    # The engine's rows cover [emit start, last forwarded token); each row holds its token's position.
    def rows(start, end):
        return np.arange(start, end, dtype=np.uint8).reshape(-1, 1, 1)

    prefill_payload = _generate_routed_experts(
        prompt_ids, completion_ids[:1], rows(prompt_start, prefill.num_tokens - 1), prompt_start
    )
    assert prefill_payload["start"] == prompt_start
    prefill_end = prefill_payload["start"] + prefill_payload["shape"][0]
    assert prefill_end == len(prompt_ids) - backoff

    # Decode side: the router asks for rows from the prefill rows' end; the decode instance loads the truncated
    # prompt and emits rows from there.
    num_tokens = len(prompt_ids) + len(completion_ids)
    decode_payload = _generate_routed_experts(
        prompt_ids, completion_ids, rows(prefill_end, num_tokens - 1), prefill_end
    )
    assert decode_payload["start"] == prefill_end

    start, merged = _router_merge(prefill_payload, decode_payload)
    assert start == prompt_start
    np.testing.assert_array_equal(merged.ravel(), np.arange(prompt_start, num_tokens - 1))
