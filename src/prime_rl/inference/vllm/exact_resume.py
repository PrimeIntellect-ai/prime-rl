"""Exact resume for hybrid recurrent models (Gated DeltaNet / Mamba + attention) under vLLM's aligned prefix caching.

vLLM keeps a recurrent layer's state only at block boundaries, so a multi-turn conversation re-prefills everything past
the last boundary on every turn, although the finished turn's engine held the exact state. Here a finished request
keeps, under one exact key for its token prefix, the blocks that hold its state at the position its last scheduled step
leaves canonical: the running Mamba state block of every recurrent group, the partial attention block of every
attention group, and its ring block (uncacheable groups that hold the open tail of a compressed window). A later
request with that prefix hits it: each group's shared tail block is copied on write by vLLM's existing CoW copy (one
batched kernel per step), and the ring is copied the same way.

Scheduler-side only: one hash and a dict insert per finished request, a dict lookup per new request.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from prime_rl.utils.logger import get_logger

_TAG = b"prime-rl/exact-resume/v1"
_MAX_ENTRIES_PER_PARENT = 4


@dataclass(slots=True)
class _Entry:
    num_tokens: int
    tail: tuple[int, ...]
    key: bytes


class ExactResumeIndex:
    """Exact-prefix entries keyed by the hash of their last full hash unit (the parent)."""

    def __init__(self, max_parents: int) -> None:
        self.by_parent: OrderedDict[bytes, list[_Entry]] = OrderedDict()
        self.max_parents = max_parents
        self.stats = {"registered": 0, "hits": 0, "hit_tokens_gained": 0, "lookups": 0, "stale": 0}

    def add(self, parent: bytes, entry: _Entry) -> None:
        entries = self.by_parent.pop(parent, [])
        entries = [e for e in entries if e.key != entry.key]
        entries.append(entry)
        self.by_parent[parent] = entries[-_MAX_ENTRIES_PER_PARENT:]
        while len(self.by_parent) > self.max_parents:
            self.by_parent.popitem(last=False)


def _entry_block_ids(pool) -> set[int]:
    """Ids of the blocks that hold an exact-resume entry (KVCacheBlock has __slots__, so no marker attribute)."""
    ids = getattr(pool, "_prl_er_block_ids", None)
    if ids is None:
        ids = pool._prl_er_block_ids = set()
    return ids


def _exact_key(parent: bytes, tail: tuple[int, ...]) -> bytes:
    return hashlib.sha256(_TAG + parent + np.asarray(tail, dtype=np.int64).tobytes()).digest()


def _final_state_position(request) -> int | None:
    """Tokens covered by the recurrent state the request's running block holds at bias 0 once its steps have run.

    With a step in flight (async scheduling), that step's first input is the last token the request emitted, so the
    state covers every token: the stop-truncation kernel below makes the finishing token the last one emitted.
    Without one, the last step's first token (its input from the step before) is the last canonical state."""
    processed = request.num_computed_tokens - request.num_in_flight_tokens
    if request.num_in_flight_tokens > 0:
        return processed + 1 if processed + 1 == len(request.all_token_ids) else None
    emitted = getattr(request, "_prl_er_emitted", None)
    if not emitted:
        return None
    return processed - emitted + 1


ENV_VAR = "PRIME_EXACT_RESUME"


def exact_resume_enabled() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def install() -> None:
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, KVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import get_reusable_prefix_length
    from vllm.v1.request import RequestStatus

    if getattr(KVCacheCoordinator, "_prl_exact_resume", False):
        return
    KVCacheCoordinator._prl_exact_resume = True
    logger = get_logger()
    finished_ok = (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)

    # --- record the tokens each request's last processed step emitted ------------------------------------------
    original_update_with_output = Scheduler._update_request_with_output

    def _update_request_with_output(self, request, new_token_ids, *args, **kwargs):
        request._prl_er_emitted = len(new_token_ids)
        return original_update_with_output(self, request, new_token_ids, *args, **kwargs)

    Scheduler._update_request_with_output = _update_request_with_output

    # --- one step for a prompt's last chunk -------------------------------------------------------------------
    # Without internal checkpoints (Gated DeltaNet cannot export one mid-chunk), the scheduler ends a chunk at the
    # next block boundary when it starts mid-block, and at the last cacheable boundary, to cache the state there.
    # With exact resume the turn's exact end state is cached instead, so a prompt's last chunk runs to its end in
    # one step rather than two; the manager keeps a mid-block start's block out of the full-block hash.
    original_split = Scheduler._mamba_block_aligned_split

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        split = original_split(
            self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
        if split >= num_new_tokens or self.mamba_has_prefill_checkpoint_blocks:
            return split
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start + num_new_tokens < prefill_end:
            return split
        block_size = self.cache_config.block_size
        stop = start + split
        next_block_boundary = (start // block_size + 1) * block_size
        last_cache_position = get_reusable_prefix_length(
            request.num_tokens, num_hash_lookahead_tokens=self.num_hash_lookahead_tokens, alignment_tokens=block_size
        )
        if stop in (next_block_boundary, last_cache_position):
            return num_new_tokens
        return split

    if os.environ.get("PRIME_EXACT_RESUME_ONE_STEP", "1") == "1":
        Scheduler._mamba_block_aligned_split = _mamba_block_aligned_split

    # --- register on free ----------------------------------------------------------------------------------------
    def _index(coordinator) -> ExactResumeIndex:
        index = getattr(coordinator, "_prl_er_index", None)
        if index is None:
            pool = coordinator.single_type_managers[0].block_pool
            index = coordinator._prl_er_index = ExactResumeIndex(max_parents=pool.num_gpu_blocks)
        return index

    debug = os.environ.get("PRIME_EXACT_RESUME_DEBUG") == "1"

    def _register(coordinator, request) -> None:
        reason = _register_inner(coordinator, request)
        if debug:
            logger.info(
                f"ER register {request.request_id}: {reason} emitted={getattr(request, '_prl_er_emitted', None)} "
                f"computed={request.num_computed_tokens} in_flight={request.num_in_flight_tokens} "
                f"tokens={len(request.all_token_ids)} prompt={request.num_prompt_tokens}"
            )

    def _register_inner(coordinator, request) -> str:
        if not isinstance(coordinator, HybridKVCacheCoordinator) or request.status not in finished_ok:
            return "not eligible"
        if request.lora_request is not None or getattr(request, "mm_features", None):
            return "lora/mm"
        num_tokens = _final_state_position(request)
        pool = coordinator.single_type_managers[0].block_pool
        unit = pool.hash_block_size
        if num_tokens is None or num_tokens <= unit or num_tokens > len(request.all_token_ids):
            return "no/short position"
        num_units = num_tokens // unit
        if num_units > len(request.block_hashes):
            return "not enough hashes"
        tail = tuple(request.all_token_ids[num_units * unit : num_tokens])
        if not tail:
            return "empty tail"
        targets = []
        for manager in coordinator.single_type_managers:
            blocks = manager.req_to_blocks.get(request.request_id)
            if not blocks:
                return "no blocks for a group"
            if isinstance(manager, CircularBufferManager):
                block = blocks[0]
            elif isinstance(manager, MambaManager):
                idx = (num_tokens - 1) // manager.block_size
                block = blocks[idx] if idx < len(blocks) else None
            elif isinstance(manager, (FullAttentionManager, SlidingWindowManager)):
                if num_tokens % manager.block_size == 0:
                    return "attention block-aligned"
                idx = num_tokens // manager.block_size
                block = blocks[idx] if idx < len(blocks) else None
            else:
                return "unknown manager"
            if block is None or block.is_null:
                return "null block"
            targets.append((manager.kv_cache_group_id, block))
        parent = bytes(request.block_hashes[num_units - 1])
        key = _exact_key(parent, tail)
        for group_id, block in targets:
            pool._insert_block_hash(make_block_hash_with_group_id(key, group_id), block, num_tokens)
            _entry_block_ids(pool).add(block.block_id)
        index = _index(coordinator)
        index.add(parent, _Entry(num_tokens, tail, key))
        index.stats["registered"] += 1
        return f"registered L={num_tokens}"

    for name in ("free", "pop_blocks_for_free"):
        original = getattr(KVCacheCoordinator, name)

        def wrapper(self, request, _original=original):
            _register(self, request)
            return _original(self, request)

        setattr(KVCacheCoordinator, name, wrapper)

    # --- lookup --------------------------------------------------------------------------------------------------
    original_get_computed_blocks = KVCacheManager.get_computed_blocks

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        blocks, hit, shared = original_get_computed_blocks(self, request, max_cache_hit_length)
        coordinator = self.coordinator
        index = getattr(coordinator, "_prl_er_index", None)
        if index is None or not index.by_parent or not self.prefix_cache_lookup_enabled(request):
            return blocks, hit, shared
        index.stats["lookups"] += 1
        if index.stats["lookups"] % 2000 == 0:
            logger.info(f"Exact resume: {index.stats}, parents {len(index.by_parent)}")
        limit = request.get_max_cache_hit_length(max_cache_hit_length)
        pool = self.block_pool
        unit = pool.hash_block_size
        tokens = request.all_token_ids
        hashes = request.block_hashes
        best: _Entry | None = None
        best_units = 0
        top = min(len(hashes), limit // unit)
        max_block = max(m.block_size for m in coordinator.single_type_managers)
        bottom = max(1, (hit - max_block) // unit)
        for units in range(top, bottom - 1, -1):
            entries = index.by_parent.get(bytes(hashes[units - 1]))
            if not entries:
                continue
            start = units * unit
            for entry in entries:
                if hit < entry.num_tokens <= limit and (best is None or entry.num_tokens > best.num_tokens):
                    if tuple(tokens[start : entry.num_tokens]) == entry.tail:
                        best, best_units = entry, units
            if best is not None:
                break
        if best is None:
            if debug:
                logger.info(
                    f"ER lookup {request.request_id}: no entry (hit {hit}, limit {limit}, units {bottom}..{top})"
                )
            return blocks, hit, shared
        resumed = _resume_blocks(self, coordinator, request, best)
        if resumed is None:
            index.stats["stale"] += 1
            parent = bytes(hashes[best_units - 1])
            index.by_parent[parent] = [e for e in index.by_parent.get(parent, []) if e.key != best.key]
            if debug:
                logger.info(f"ER lookup {request.request_id}: entry L={best.num_tokens} not resumable (hit {hit})")
            return blocks, hit, shared
        if debug:
            logger.info(f"ER lookup {request.request_id}: hit L={best.num_tokens} (normal hit {hit})")
        index.stats["hits"] += 1
        index.stats["hit_tokens_gained"] += best.num_tokens - hit
        return self.create_kv_cache_blocks(resumed), best.num_tokens, 0

    def _resume_blocks(kv_manager, coordinator, request, entry: _Entry):
        pool = kv_manager.block_pool
        num_tokens = entry.num_tokens
        per_group: list[list | None] = [None] * len(coordinator.single_type_managers)
        for manager_config, block_size, group_ids in coordinator.attention_groups:
            manager_cls = manager_config.manager_cls
            if issubclass(manager_cls, CircularBufferManager):
                continue
            cached = pool.get_cached_block(entry.key, group_ids)
            if cached is None:
                if debug:
                    logger.info(f"ER resume: group {group_ids} ({manager_cls.__name__}) entry block evicted")
                return None
            if issubclass(manager_cls, MambaManager):
                lead = [pool.null_block] * ((num_tokens - 1) // block_size)
                for group_id, block in zip(group_ids, cached):
                    per_group[group_id] = lead + [block]
                continue
            full = (num_tokens // block_size) * block_size
            if full:
                hit_blocks, hit_len = manager_cls.find_longest_cache_hit(
                    block_hashes=request.block_hashes,
                    max_length=full,
                    kv_cache_group_ids=group_ids,
                    block_pool=pool,
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=block_size,
                    dcp_world_size=coordinator.single_type_managers[group_ids[0]].dcp_world_size,
                    num_request_tokens=request.num_tokens,
                )
                if hit_len != full:
                    if debug:
                        logger.info(
                            f"ER resume: group {group_ids} ({manager_cls.__name__}) full blocks {hit_len} < {full}"
                        )
                    return None
            else:
                hit_blocks = tuple([] for _ in group_ids)
            for group_id, blocks, block in zip(group_ids, hit_blocks, cached):
                per_group[group_id] = list(blocks) + [block]
        for group_id, manager in enumerate(coordinator.single_type_managers):
            if isinstance(manager, CircularBufferManager):
                cached = pool.get_cached_block(entry.key, [group_id])
                if cached is None:
                    return None
                per_group[group_id] = [cached[0]]
        if any(blocks is None for blocks in per_group):
            return None
        return tuple(per_group)

    KVCacheManager.get_computed_blocks = get_computed_blocks

    original_reset = KVCacheCoordinator.reset_prefix_cache

    def reset_prefix_cache(self):
        reset = original_reset(self)
        index = getattr(self, "_prl_er_index", None)
        if reset and index is not None:
            index.by_parent.clear()
        return reset

    KVCacheCoordinator.reset_prefix_cache = reset_prefix_cache

    # --- eviction order: an entry saves a block tail, a block boundary a whole context ----------------------
    from vllm.v1.core.block_pool import BlockPool

    original_free_blocks = BlockPool.free_blocks
    original_get_new_blocks = BlockPool.get_new_blocks

    def free_blocks(self, ordered_blocks, *args, **kwargs):
        ordered_blocks = list(ordered_blocks)
        result = original_free_blocks(self, ordered_blocks, *args, **kwargs)
        entry_ids = getattr(self, "_prl_er_block_ids", None)
        if entry_ids:
            entry_blocks = [b for b in ordered_blocks if b.block_id in entry_ids and b.ref_cnt == 0]
            if entry_blocks:
                # Evicted after uncached blocks but before every normally cached block.
                self.deprioritize_blocks(entry_blocks)
        return result

    def get_new_blocks(self, *args, **kwargs):
        blocks = original_get_new_blocks(self, *args, **kwargs)
        entry_ids = getattr(self, "_prl_er_block_ids", None)
        if entry_ids:
            entry_ids.difference_update(block.block_id for block in blocks)
        return blocks

    BlockPool.free_blocks = free_blocks
    BlockPool.get_new_blocks = get_new_blocks

    # --- ring: keep the hit ring block as the copy source of the request's own ring ----------------------------
    original_ring_add = CircularBufferManager.add_local_computed_blocks
    original_ring_count = CircularBufferManager.get_num_blocks_to_allocate
    original_ring_claim = CircularBufferManager._claim_ring_block

    def ring_add_local_computed_blocks(
        self, request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens
    ):
        if new_computed_blocks:
            source = new_computed_blocks[-1]
            self.block_pool.touch([source])
            self._prl_er_ring_sources = getattr(self, "_prl_er_ring_sources", {})
            self._prl_er_ring_sources[request_id] = source
            return None
        return original_ring_add(
            self, request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens
        )

    def ring_get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, *args, **kwargs):
        count = original_ring_count(self, request_id, num_tokens, new_computed_blocks, *args, **kwargs)
        # A hit ring block leaves the free queue when touched: count it like any evictable hit block.
        if new_computed_blocks and new_computed_blocks[-1].ref_cnt == 0:
            count += 1
        return count

    def ring_claim(self, request_id, record_for_zeroing=True):
        new_blocks = original_ring_claim(self, request_id, record_for_zeroing)
        source = getattr(self, "_prl_er_ring_sources", {}).pop(request_id, None)
        if source is not None and new_blocks:
            # Same retention contract as `_apply_cow`: the source keeps its hit ref, the copy an extra ref, both
            # released after the step that runs the copy.
            self._pending_cow_copies.append((source, new_blocks[0]))
            new_blocks[0].ref_cnt += 1
        elif source is not None:
            self.block_pool.free_blocks([source])
        return new_blocks

    CircularBufferManager.add_local_computed_blocks = ring_add_local_computed_blocks
    CircularBufferManager.get_num_blocks_to_allocate = ring_get_num_blocks_to_allocate
    CircularBufferManager._claim_ring_block = ring_claim

    original_ring_free = CircularBufferManager.free

    def ring_free(self, request_id):
        source = getattr(self, "_prl_er_ring_sources", {}).pop(request_id, None)
        if source is not None:
            self.block_pool.free_blocks([source])
        return original_ring_free(self, request_id)

    CircularBufferManager.free = ring_free
    _install_spec_stop_truncation()
    logger.info("Exact resume for hybrid recurrent prefix caching installed")


MAX_STOP_TOKENS = 16


def _install_spec_stop_truncation() -> None:
    """End a speculative step's accepted tokens at the token that finishes the request (a stop token past
    `min_tokens`, or the `max_tokens` limit), on the GPU right after verification. The tokens past it are discarded by
    the scheduler anyway; cutting them here makes the finishing token the last one emitted, so the step in flight
    consumes it and leaves the request's exact final recurrent state in its running block."""
    import torch
    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    @triton.jit
    def _truncate_at_finish_kernel(
        sampled_ptr,
        sampled_stride,
        num_sampled_ptr,
        num_rejected_ptr,
        idx_mapping_ptr,
        total_len_ptr,
        min_len_ptr,
        max_len_ptr,
        num_stop_ptr,
        stop_ids_ptr,
        MAX_STOP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        req = tl.load(idx_mapping_ptr + batch_idx)
        if req < 0:
            return
        n = tl.load(num_sampled_ptr + batch_idx)
        if n <= 1:
            return
        total = tl.load(total_len_ptr + req)
        cut = tl.minimum(n, tl.maximum(tl.load(max_len_ptr + req) - total, 1))
        offs = tl.arange(0, BLOCK)
        valid = offs < n
        tokens = tl.load(sampled_ptr + batch_idx * sampled_stride + offs, mask=valid, other=-1)
        num_stop = tl.load(num_stop_ptr + req)
        is_stop = offs < 0
        for j in tl.static_range(MAX_STOP):
            stop_id = tl.load(stop_ids_ptr + req * MAX_STOP + j)
            is_stop = is_stop | ((tokens == stop_id) & (j < num_stop))
        # A stop token finishes the request only once the output has min_tokens tokens.
        is_stop = is_stop & valid & (total + offs + 1 >= tl.load(min_len_ptr + req))
        first = tl.min(tl.where(is_stop, offs, BLOCK))
        cut = tl.minimum(cut, first + 1)
        if cut < n:
            tl.store(num_sampled_ptr + batch_idx, cut)
            tl.store(num_rejected_ptr + batch_idx, tl.load(num_rejected_ptr + batch_idx) + n - cut)

    original_init = Sampler.__init__

    def __init__(self, vllm_config, max_num_reqs, *args, **kwargs):
        original_init(self, vllm_config, max_num_reqs, *args, **kwargs)
        self._prl_stop_ids = UvaBackedTensor(max_num_reqs * MAX_STOP_TOKENS, dtype=torch.int32)
        self._prl_num_stop = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self._prl_min_len = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self._prl_max_len = UvaBackedTensor(max_num_reqs, dtype=torch.int32)

    original_add_request = Sampler.add_request

    def add_request(self, req_idx, sampling_params):
        original_add_request(self, req_idx, sampling_params)
        prompt_len = int(self.req_states.prompt_len.np[req_idx])
        # The scheduler's stop check: explicit stop token ids, plus EOS unless ignore_eos (eos_token_id is None).
        stops = set(sampling_params.stop_token_ids or ())
        if sampling_params.eos_token_id is not None:
            stops.add(sampling_params.eos_token_id)
        num_stop = len(stops) if len(stops) <= MAX_STOP_TOKENS else 0
        self._prl_num_stop.np[req_idx] = num_stop
        if num_stop:
            base = req_idx * MAX_STOP_TOKENS
            self._prl_stop_ids.np[base : base + num_stop] = sorted(stops)
        self._prl_min_len.np[req_idx] = prompt_len + sampling_params.min_tokens
        self._prl_max_len.np[req_idx] = int(self.req_states.max_seq_len[req_idx])

    original_apply = Sampler.apply_staged_writes

    def apply_staged_writes(self):
        original_apply(self)
        for tensor in (self._prl_stop_ids, self._prl_num_stop, self._prl_min_len, self._prl_max_len):
            tensor.copy_to_uva()

    original_call = RejectionSampler.__call__

    def __call__(self, logits, input_batch, draft_logits=None):
        out = original_call(self, logits, input_batch, draft_logits)
        sampler = self.sampler
        sampled = out.sampled_token_ids
        _truncate_at_finish_kernel[(input_batch.idx_mapping.shape[0],)](
            sampled,
            sampled.stride(0),
            out.num_sampled,
            out.num_rejected,
            input_batch.idx_mapping,
            sampler.req_states.total_len.gpu,
            sampler._prl_min_len.gpu,
            sampler._prl_max_len.gpu,
            sampler._prl_num_stop.gpu,
            sampler._prl_stop_ids.gpu,
            MAX_STOP=MAX_STOP_TOKENS,
            BLOCK=triton.next_power_of_2(sampled.shape[1]),
        )
        return out

    Sampler.__init__ = __init__
    Sampler.add_request = add_request
    Sampler.apply_staged_writes = apply_staged_writes
    RejectionSampler.__call__ = __call__
