import base64
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from prime_rl.configs.components.engine import EngineConfig
from prime_rl.inference.vllm.prefix_routing_forcing import (
    KEY_BASE_HASH,
    KEY_DATA,
    KEY_DTYPE,
    KEY_HASH,
    KEY_N,
    KEY_SID,
    KEY_START,
    PrefixRoutingForcingController,
    _slice_forcing_rows,
)


def _make_sp(
    arr: np.ndarray, *, start: int, sid: str, base_hash: str | None = None, cur_hash: str | None = None
) -> SimpleNamespace:
    extra = {
        KEY_DATA: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii"),
        KEY_N: arr.shape[0],
        KEY_START: start,
        KEY_SID: sid,
        KEY_DTYPE: arr.dtype.name,
    }
    if base_hash is not None:
        extra[KEY_BASE_HASH] = base_hash
    if cur_hash is not None:
        extra[KEY_HASH] = cur_hash
    return SimpleNamespace(extra_args=extra)


def test_config_validation():
    with pytest.raises(ValidationError, match="routed_experts_in_kv_cache"):
        EngineConfig(enforce_prefix_routing=True, routed_experts_in_kv_cache=True)
    with pytest.raises(ValidationError, match="enable_return_routed_experts"):
        EngineConfig(enforce_prefix_routing=True, vllm={"enable_return_routed_experts": False})


def test_session_buf_branch_and_out_of_order_lineage_guard():
    ctrl = PrefixRoutingForcingController(num_layers=4, top_k=2, max_tokens=128, device=torch.device("cpu"))
    r0 = np.full((1088, 4, 2), 1, dtype=np.uint8)
    r_a = np.full((1912, 4, 2), 2, dtype=np.uint8)
    r_b = np.full((1000, 4, 2), 3, dtype=np.uint8)
    r_a_next = np.full((500, 4, 2), 4, dtype=np.uint8)

    ctrl.add_request("req-0", _make_sp(r0, start=0, sid="s1", cur_hash="h0"))
    ctrl.add_request("req-a", _make_sp(r_a, start=1088, sid="s1", base_hash="h0", cur_hash="hA"))
    ctrl.add_request("req-b", _make_sp(r_b, start=1088, sid="s1", base_hash="h0", cur_hash="hB"))

    bo_a, arr_a = ctrl.req_routes["req-a"]
    bo_b, arr_b = ctrl.req_routes["req-b"]
    assert bo_a == 0 and arr_a.shape[0] == 3000 and (arr_a[:1088] == 1).all() and (arr_a[1088:] == 2).all()
    assert bo_b == 0 and arr_b.shape[0] == 2088 and (arr_b[:1088] == 1).all() and (arr_b[1088:] == 3).all()

    ctrl.add_request("req-a-stale", _make_sp(r_a_next, start=3000, sid="s1", base_hash="hA", cur_hash="hA2"))
    bo_stale, arr_stale = ctrl.req_routes["req-a-stale"]
    assert bo_stale == 3000 and arr_stale.shape[0] == 500 and (arr_stale == 4).all()


def test_session_store_lru_eviction(monkeypatch):
    monkeypatch.setenv("PRIME_PREFIX_ROUTING_STORE_BYTES", str(20_000))
    ctrl = PrefixRoutingForcingController(num_layers=4, top_k=2, max_tokens=128, device=torch.device("cpu"))
    for i in range(4):
        arr = np.full((2048, 4, 2), i, dtype=np.uint8)
        ctrl.add_request(f"req-{i}", _make_sp(arr, start=0, sid=f"s-{i}"))
    assert len(ctrl._sessions) == 1
    assert "s-3" in ctrl._sessions


def test_tp2_sp_shard_slicing_and_padding():
    # 5 local tokens split across TP=2 -> shard_n=3: rank 0 gets [0,1,2], rank 1 gets [3,4,-1(pad)].
    f_buf = torch.arange(16, dtype=torch.int16).unsqueeze(1).repeat(1, 2)
    r0 = _slice_forcing_rows(f_buf, off=0, n=3, num_local_tokens=5, tp_rank=0, tp_size=2, has_dp_metadata=True)
    r1 = _slice_forcing_rows(f_buf, off=0, n=3, num_local_tokens=5, tp_rank=1, tp_size=2, has_dp_metadata=True)
    assert r0 is not None and r0[:, 0].tolist() == [0, 1, 2]
    assert r1 is not None and r1[:, 0].tolist() == [3, 4, -1]
    # Cross-DP gathered batch (unexpected n != num_local and n != shard_n) safely returns None.
    assert (
        _slice_forcing_rows(f_buf, off=0, n=12, num_local_tokens=5, tp_rank=0, tp_size=2, has_dp_metadata=True) is None
    )
