from types import SimpleNamespace

import pytest

from prime_rl.inference.patches import _routed_experts_load_limit


def _request(prompt_start, kv_transfer_params=None, num_output_tokens=0):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(routed_experts_prompt_start=prompt_start),
        kv_transfer_params=kv_transfer_params,
        num_output_tokens=num_output_tokens,
    )


@pytest.mark.parametrize(
    ("prompt_start", "num_computed_tokens", "kv_transfer_params", "num_output_tokens", "limit"),
    [
        (0, 0, None, 0, 0),  # first turn: no external load
        (100, 0, None, 0, 64),  # multi-turn: load up to the block before prompt_start
        (100, 64, None, 0, 0),  # local prefix hit already covers it
        (200, 64, None, 0, 128),
        (200, 0, {"do_remote_decode": True, "remote_engine_id": None}, 0, 192),  # P/D prefill
        (200, 64, {"do_remote_prefill": False, "remote_engine_id": "p0"}, 0, 128),  # P/D decode
        (0, 0, None, 5, None),  # resumed after preemption
    ],
)
def test_routed_experts_load_limit(prompt_start, num_computed_tokens, kv_transfer_params, num_output_tokens, limit):
    request = _request(prompt_start, kv_transfer_params, num_output_tokens)
    assert _routed_experts_load_limit(request, num_computed_tokens, block_size=64) == limit


def test_offload_loads_below_prompt_start_need_no_retained_rows():
    import torch
    from vllm.distributed.aux_output_connector.connector import InlineAuxOutputSchedulerConnector
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from prime_rl.inference.patches import monkey_patch_clamp_kv_offload_loads_for_routed_experts

    monkey_patch_clamp_kv_offload_loads_for_routed_experts()
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    group = KVCacheGroup.from_layers({"l0": FullAttentionManager.layer_config(spec)})
    config = KVCacheConfig(num_blocks=12, kv_cache_tensors=[], kv_cache_groups=[group])
    manager = KVCacheManager(config, max_model_len=1024, scheduler_block_size=16, hash_block_size=16)
    connector = InlineAuxOutputSchedulerConnector(manager, num_objects=24)
    request = SimpleNamespace(
        request_id="r",
        block_hashes=[],
        num_tokens=100,
        num_prompt_tokens=100,
        num_output_tokens=0,
        kv_transfer_params=None,
        sampling_params=SimpleNamespace(routed_experts_prompt_start=70),
    )
    # The next turn needs rows from token 70 on, so a load of the first 64 tokens needs none: admitted
    # although this instance retains no rows for those blocks.
    assert connector.cap_external_hit(request, 0, 64) == 64
    assert connector.cap_external_hit(request, 16, 48) == 48
    # Past the emit start, the retained-rows check still decides (no rows -> no hit).
    assert connector.cap_external_hit(request, 0, 80) == 0
