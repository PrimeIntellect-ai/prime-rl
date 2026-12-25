import queue
import time
from collections import defaultdict
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import MooncakeStoreWorker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import NixlBaseConnectorScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import NixlBaseConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import RemoteMeta, ReqMeta
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import NixlPullConnectorScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import NixlPullConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import NixlKVConnectorStats
from vllm.v1.kv_cache_interface import KVCacheGroup

from prime_rl.inference import kv_spill


def _worker(ratio=1):
    return SimpleNamespace(
        engine_id="e",
        tp_rank=0,
        kv_caches_base_addr={"e": {0: [1000, 50_000]}},
        block_stride_per_layer=[100, 10],
        block_len_per_layer=[90, 8],
        region_num_blocks=[40, 40],
        region_group_ids=[0, 1],
        _physical_blocks_per_group=[1, ratio],
        _reqs_to_send={},
    )


def _done(result) -> Future:
    future: Future = Future()
    future.set_result(result)
    return future


class _Pool:
    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args):
        self.submitted.append((fn.__name__, args))
        return Future()


def _state():
    state = kv_spill._State(store=None, replicate_config=None, lead_s=10.0, wait_s=0.0)
    state.pool.shutdown()
    state.pool = _Pool()
    return state


def test_block_buffers_cover_every_kernel_block_of_the_group_regions():
    worker = _worker()
    assert kv_spill.block_buffers(kv_spill.group_runs(worker, 0), 1, 3) == ([1300], [90])
    assert kv_spill.block_buffers(kv_spill.group_runs(worker, 1), 2, 3) == ([50_060, 50_070], [8, 8])


def test_layers_packed_into_one_block_row_are_copied_and_registered_as_one():
    """NIXL lists a packed layout's layers as separate regions over the same rows: two 40-byte pages and a padded
    16-byte one per 100-byte row. Overlapping registrations fail, so the rows are registered once."""
    worker = _worker()
    worker.kv_caches_base_addr = {"e": {0: [1000, 1040, 1080]}}
    worker.block_stride_per_layer, worker.block_len_per_layer = [100, 100, 100], [40, 40, 16]
    worker.region_num_blocks, worker.region_group_ids = [10, 10, 10], [0, 0, 1]
    assert kv_spill.group_runs(worker, 0) == [(1000, 80, 100)]
    assert kv_spill.group_runs(worker, 1) == [(1080, 16, 100)]
    assert kv_spill.buffers_to_register(worker) == [(1000, 996)]
    # Separate allocations stay separate.
    assert kv_spill.buffers_to_register(_worker()) == [(1000, 3990), (50_000, 398)]


def _scheduler(sliding=(0, 4)):
    groups = [KVCacheGroup(kv_cache_specs={}, manager_config=None, block_size=size) for size in (256, 64)]
    return SimpleNamespace(
        kv_cache_config=SimpleNamespace(hash_block_size=64, transfer_groups=groups), blocks_per_sw=list(sliding)
    )


def test_full_blocks_of_a_whole_group_are_keyed_by_content_and_the_rest_by_request():
    """600 tokens: two full 256-token blocks and a partial one in the full-attention group; the windowed group
    exports only its last blocks, so their positions say nothing about their content."""
    hashes = [bytes([i]) for i in range(9)]  # one per 64 tokens
    keys = kv_spill.handle_keys(_scheduler(), "turn-1", hashes, 600, [3, 4])
    assert keys[0] == ["spill-kv@g0@03", "spill-kv@g0@07", "spill-req@turn-1@g0@2"]
    assert keys[1] == [f"spill-req@turn-1@g1@{i}" for i in range(4)]


def test_group_whose_list_does_not_start_at_the_first_token_gets_no_content_keys():
    keys = kv_spill.handle_keys(_scheduler(), "turn-1", [bytes([i]) for i in range(9)], 600, [2, 4])
    assert keys[0] == ["spill-req@turn-1@g0@0", "spill-req@turn-1@g0@1"]


def test_spill_writes_every_exported_block_under_its_key():
    held = ([[4, 5, 6], [9]], (["a", "b", "c"], ["d"]))
    keys, addrs, sizes = kv_spill.spill_plan(_worker(), held)
    assert keys == ["a", "b", "c", "d"]
    assert addrs == [[1400], [1500], [1600], [50_090]] and sizes == [[90], [90], [90], [8]]


def test_fetch_pairs_local_blocks_with_the_end_of_decodes_list():
    """Prefill holds the first block already: its two missing blocks are decode's last two."""
    meta = SimpleNamespace(local_block_ids=[[20, 21], [30]], remote=SimpleNamespace(block_ids=[[4, 5, 6], [9]]))
    keys, addrs, _ = kv_spill.fetch_plan(_worker(), meta, (["a", "b", "c"], ["d"]))
    assert keys == ["b", "c", "d"] and addrs == [[3000], [3100], [50_300]]


def test_fetch_is_refused_when_prefill_needs_more_blocks_than_decode_exported():
    meta = SimpleNamespace(local_block_ids=[[20, 21]], remote=SimpleNamespace(block_ids=[[4]]))
    assert kv_spill.fetch_plan(_worker(), meta, (["a"],)) is None


class _Store:
    def __init__(self, existing):
        self.existing, self.put = set(existing), []

    def batch_is_exist(self, keys):
        return [1 if key in self.existing else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        self.put.append((keys, addrs, sizes))
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        return [sum(size) for size in sizes]

    def batch_remove(self, keys, force):
        self.existing.difference_update(keys)
        return [0] * len(keys)


def test_put_writes_only_the_blocks_the_store_does_not_hold():
    state = _state()
    state.store = _Store({"a", "b"})
    assert kv_spill._put(state, "turn-2", (["a", "b", "c"], [[1], [2], [3]], [[9], [9], [9]]))
    assert state.store.put == [(["c"], [[3]], [[9]])]


def test_lease_about_to_end_is_spilled_and_held_until_the_put_is_done():
    worker, state = _worker(), _state()
    worker._reqs_to_send = {"near": 100.0, "far": 500.0}
    state.held = {"near": ([[4], [9]], (["a"], ["b"])), "far": ([[5], [10]], (["c"], ["d"]))}

    kv_spill.start_due_spills(worker, state, now=89.0)
    assert not state.pool.submitted  # 11 s before the deadline: not due yet
    kv_spill.start_due_spills(worker, state, now=90.0)
    assert [name for name, _ in state.pool.submitted] == ["_put"]
    assert worker._reqs_to_send == {"near": float("inf"), "far": 500.0}

    state.putting["near"] = (_done(True), 100.0)
    kv_spill.start_due_spills(worker, state, now=95.0)
    # The lease is back on its deadline, and the turn is not spilled twice.
    assert worker._reqs_to_send["near"] == 100.0 and not state.putting
    assert [name for name, _ in state.pool.submitted] == ["_put"]


def test_turn_read_back_during_its_put_has_its_objects_removed():
    worker, state = _worker(), _state()
    state.held = {"turn-1": ([[4], [9]], (["spill-kv@g0@00"], ["spill-req@turn-1@g1@0"]))}
    state.putting["turn-1"] = (_done(True), 100.0)
    kv_spill.start_due_spills(worker, state, now=95.0)
    ((name, args),) = state.pool.submitted
    # Only objects keyed by this request can be stale; content-keyed blocks are filtered out by the removal.
    assert name == "_remove" and args[1] == ["spill-kv@g0@00", "spill-req@turn-1@g1@0"]


def test_fetch_deletes_the_objects_keyed_by_the_request_and_keeps_shared_blocks():
    state = _state()
    state.store = _Store({"spill-kv@g0@00", "spill-req@turn-1@g0@1", "spill-req@turn-1@g1@0"})
    plan = (["spill-kv@g0@00", "spill-req@turn-1@g0@1", "spill-req@turn-1@g1@0"], [[1], [2], [3]], [[9], [9], [9]])
    assert kv_spill._fetch(state, "turn-2", plan, 0.0)
    assert state.store.existing == {"spill-kv@g0@00"}


def test_fetch_whose_objects_are_not_in_the_store_fails_so_the_turn_is_recomputed():
    state = _state()
    state.store = _Store({"spill-kv@g0@00"})
    plan = (["spill-kv@g0@00", "spill-req@turn-1@g0@1"], [[1], [2]], [[9], [9]])
    assert not kv_spill._fetch(state, "turn-2", plan, 0.0)
    assert state.store.existing == {"spill-kv@g0@00"}


def _connector(extra):
    config = SimpleNamespace(get_from_extra_config=lambda key, default: extra.get(key, default))
    return SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=config))


def test_spill_is_off_unless_the_nixl_connector_config_asks_for_it():
    assert kv_spill.spill_settings(_connector({"bidirectional_kv_xfer": True})) is None
    settings = kv_spill.spill_settings(_connector({"prime_rl_spill_lead_s": 10, "prime_rl_spill_fetch_wait_s": 3}))
    assert settings == (10.0, 3.0)


def test_request_read_back_during_its_put_keeps_its_blocks_until_the_put_is_done():
    """Reporting it as done sending would free its blocks under the put, which writes content-keyed objects that later
    turns with the same prefix read."""
    state = _state()
    state.putting["turn-1"] = (Future(), 100.0)
    done_sending = {"turn-1", "other"}
    kv_spill.hold_back_while_spilling(state, done_sending)
    assert done_sending == {"other"} and state.read_back == {"turn-1"}

    kv_spill.hold_back_while_spilling(state, done_sending)
    assert done_sending == {"other"}

    del state.putting["turn-1"]  # the put has finished
    kv_spill.hold_back_while_spilling(state, done_sending)
    assert done_sending == {"other", "turn-1"} and not state.read_back


def _engine(**overrides):
    worker = SimpleNamespace(
        _has_mamba=False,
        region_mem_types=["VRAM"],
        use_host_buffer=False,
        world_size=1,
        dcp_size=1,
        pp_size=1,
        _layer_views={"l0": ({}, True)},
    )
    worker.__dict__.update(overrides)
    return worker


def test_spill_is_off_on_engines_whose_ranks_would_share_store_keys():
    """Keys name a block by content or request, not by parallel rank."""
    assert kv_spill.unsupported(_engine()) is None
    for parallelism in ("world_size", "dcp_size", "pp_size"):
        assert "parallelism" in kv_spill.unsupported(_engine(**{parallelism: 2}))
    assert kv_spill.unsupported(_engine(_has_mamba=True)) == "unsupported KV layout"
    assert "heads apart" in kv_spill.unsupported(_engine(_layer_views={"l0": ({}, True), "l1": ({}, False)}))


def test_read_that_cannot_happen_gets_one_store_fetch():
    """Decode restarted or unreachable: a spilled turn does not need it. The fetch is started once, so a turn the
    store does not have fails over to the recompute instead of looping."""
    state = _state()
    worker = _worker()
    worker._prime_rl_spill_fetch_keys = {"turn-2": (["a", "b", "c"], ["d"])}
    meta = SimpleNamespace(local_block_ids=[[20, 21], [30]], remote=SimpleNamespace(block_ids=[[4, 5, 6], [9]]))

    assert kv_spill.start_fetch(worker, state, "turn-2", meta, 0.0)
    ((name, args),) = state.pool.submitted
    assert name == "_fetch" and args[2][0] == ["b", "c", "d"] and args[3] == 0.0
    assert not kv_spill.start_fetch(worker, state, "turn-2", meta, 0.0)
    # A request the scheduler sent no keys for (no handle, or the spill is off for it) is left to NIXL.
    assert not kv_spill.start_fetch(worker, state, "turn-3", meta, 0.0)


def test_request_being_fetched_from_the_store_is_left_alone_by_a_repeated_read():
    """A second read attempt for the same request would fail it, or write into the blocks the fetch is filling."""
    state = _state()
    worker = _worker()
    assert not kv_spill.fetch_in_flight(worker, "turn-2")  # the spill was never used on this worker
    worker._prime_rl_spill = state
    assert not kv_spill.fetch_in_flight(worker, "turn-2")
    state.fetches["turn-2"] = Future()
    assert kv_spill.fetch_in_flight(worker, "turn-2") and not kv_spill.fetch_in_flight(worker, "turn-3")


def test_spill_uses_the_store_of_the_mooncake_connector_and_registers_the_regions_it_lacks(monkeypatch):
    registered = []
    store = SimpleNamespace(register_buffer=lambda base, length: registered.append((base, length)) or 0)
    store_worker = object.__new__(MooncakeStoreWorker)
    store_worker.__dict__.update(store=store, store_replicate_config="replicate", _device_regions={1000: 990})
    group = SimpleNamespace(
        sub_connectors=[SimpleNamespace(connector_worker=object()), SimpleNamespace(connector_worker=store_worker)]
    )
    monkeypatch.setattr("vllm.distributed.kv_transfer.has_kv_transfer_group", lambda: True)
    monkeypatch.setattr("vllm.distributed.kv_transfer.get_kv_transfer_group", lambda: group)

    worker = _engine(**_worker().__dict__)
    state = kv_spill._make_state(worker, 10.0, 6.0)
    assert state.store is store and state.replicate_config == "replicate"
    assert registered == [(50_000, 398)]


@pytest.fixture
def nixl_worker(monkeypatch):
    """A vLLM NIXL pull worker with the spill installed, its transport stubbed."""
    for cls, names in {
        NixlPullConnectorScheduler: ("request_finished", "update_state_after_alloc"),
        NixlBaseConnectorScheduler: ("build_connector_meta",),
        NixlPullConnectorWorker: ("start_load_kv", "_read_blocks_for_req"),
        NixlBaseConnectorWorker: ("_reap_expired_send_leases", "get_transfer_results", "_handle_failed_transfer"),
    }.items():
        for name in names:
            monkeypatch.setattr(cls, name, getattr(cls, name))
    monkeypatch.delattr(NixlPullConnectorWorker.start_load_kv, "_prime_rl_spills_kv", raising=False)
    kv_spill.monkey_patch_nixl_spill_expiring_kv_to_store()

    notifs: list[bytes] = []
    worker = object.__new__(NixlPullConnectorWorker)
    worker.__dict__.update(
        notifs=notifs,
        nixl_wrapper=SimpleNamespace(get_new_notifs=lambda: {"peer": [notifs.pop()]} if notifs else {}),
        transfer_topo=SimpleNamespace(
            get_engine_info=lambda engine_id: SimpleNamespace(
                remote_block_size=256, remote_physical_blocks_per_logical=1
            ),
            block_size_ratio=lambda remote_block_size: 1,
        ),
        xfer_stats=NixlKVConnectorStats(),
        tp_rank=0,
        use_mla=False,
        use_host_buffer=False,
        enable_permute_local_kv=False,
        enable_heterogeneous_attn_post_process=False,
        _has_mamba=False,
        _physical_blocks_per_logical_kv_block=1,
        _report_invalid_block_ids=False,
        _reqs_to_send={},
        _reqs_to_process=set(),
        _expired_send_reqs=set(),
        _replicated_pcp_done_sending=set(),
        consumer_notification_counts_by_req=defaultdict(int),
        expected_consumer_notifications_by_req={},
        _recving_metadata={},
        _recving_transfers=defaultdict(list),
        _recv_failures=set(),
        _failed_recv_reqs=queue.Queue(),
        _pending_recv_notifs={},
        _engine_clock_offset={"decode-0": 0.0},
        _remote_leases={},
        _lease_safety_margin=5.0,
        _prime_rl_spill=_state(),
    )
    return worker


@pytest.mark.parametrize("in_store", [True, False])
def test_turn_fetched_after_its_lease_is_loaded_and_a_miss_fails(nixl_worker, in_store):
    """vLLM fails a read that completes past the lease: decode may have reused the blocks. The store's copy does not
    depend on the lease."""
    remote = RemoteMeta([[4, 5]], "host", 1, "decode-0", "turn-1", blocks_expiry_time=time.perf_counter() - 60)
    nixl_worker._recving_metadata["turn-2"] = ReqMeta([[20, 21]], [[20, 21]], tp_size=1, remote=remote)
    nixl_worker._prime_rl_spill.fetches["turn-2"] = _done(in_store)
    results = nixl_worker.get_transfer_results()
    assert results.finished_recving == {"turn-2"}
    assert results.failed_recving == (set() if in_store else {"turn-2"})


def test_readback_that_completes_during_a_put_is_reported_after_the_put(nixl_worker):
    state, put = nixl_worker._prime_rl_spill, Future()
    nixl_worker._reqs_to_process.add("turn-1")
    nixl_worker._reqs_to_send["turn-1"] = float("inf")
    state.putting["turn-1"] = (put, time.perf_counter() + 5)

    nixl_worker.notifs.append(b"turn-1:1")
    assert nixl_worker.get_transfer_results().finished_sending == set()

    put.set_result(True)
    nixl_worker._reap_expired_send_leases(nixl_worker._expired_send_reqs)
    assert nixl_worker.get_transfer_results().finished_sending == {"turn-1"}
