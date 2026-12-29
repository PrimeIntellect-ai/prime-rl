import math
import os
from dataclasses import dataclass, replace

import numpy as np
import torch


def apply_shared_vllm_patches():
    """vLLM general plugin and the single place prime-rl applies its vLLM patches; vLLM runs it once in every process.

    vLLM swallows plugin load failures (``load_plugins_by_group`` logs and continues), so a broken
    entry-point target silently skips ALL of these patches.
    """
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    from prime_rl.inference.vllm.gpt_oss_weight_loading import patch_gpt_oss_weight_loading
    from prime_rl.inference.vllm.qwen4_compat import patch_qwen4_moe
    from prime_rl.inference.vllm.qwen38_weight_loading import patch_qwen38_weight_loading, patch_shared_ple_capture
    from prime_rl.inference.vllm.routes_in_kv import monkey_patch_routed_experts_in_kv_cache, routes_in_kv_enabled
    from prime_rl.utils.nixl import allow_transfers_without_network

    TokenizerRegistry.register("intellect4", "vllm.tokenizers.hf", "CachedHfTokenizer")
    RENDERER_REGISTRY.register("intellect4", "prime_rl.inference.vllm.intellect4", "Intellect4ServingRenderer")
    # Before the KV connector of a P/D engine opens its NIXL agent
    allow_transfers_without_network()
    patch_gpt_oss_weight_loading()
    patch_qwen38_weight_loading()
    patch_shared_ple_capture()
    patch_qwen4_moe()
    _patch_fi1s_cutedsl()
    _patch_qwen4_mtp_aux_output()
    _patch_lora_key_prefix()
    monkey_patch_lora_on_latent_moe_projections()
    _patch_qwen35_moe_lora_format()
    monkey_patch_minimax_m2_think_end_passthrough()
    monkey_patch_aux_output_deferred_head_rows()
    monkey_patch_warn_pd_decode_load_refused()
    monkey_patch_clamp_kv_offload_loads_for_routed_experts()
    monkey_patch_kv_xfer_finished_tolerate_freed()
    monkey_patch_strip_routed_experts_from_chat()
    monkey_patch_skip_prompt_routing_for_chat()
    monkey_patch_minimax_m2_for_lora()
    monkey_patch_minimax_m2_named_norm_loaders()
    monkey_patch_moe_runner_loads_score_correction_bias()
    monkey_patch_attention_sink_padding()
    monkey_patch_packed_sampling_masks()
    monkey_patch_engine_gc()
    monkey_patch_packed_aux_outputs()
    monkey_patch_aux_output_store()
    if routes_in_kv_enabled():
        # Replaces vLLM's routed-experts connectors, which the patches above modify.
        monkey_patch_routed_experts_in_kv_cache()

    from prime_rl.inference.vllm.engine_dp_sync_shm import (
        engine_dp_sync_shm_enabled,
        monkey_patch_engine_dp_sync_shared_memory,
    )

    if engine_dp_sync_shm_enabled():
        monkey_patch_engine_dp_sync_shared_memory()
    from prime_rl.inference.vllm.frontend_block_hashes import (
        frontend_block_hashes_enabled,
        monkey_patch_frontend_block_hashes,
    )

    if frontend_block_hashes_enabled():
        monkey_patch_frontend_block_hashes()
    from prime_rl.inference.vllm.fast_prefix_lookup import (
        fast_prefix_lookup_enabled,
        monkey_patch_fast_prefix_lookup,
    )

    if fast_prefix_lookup_enabled():
        monkey_patch_fast_prefix_lookup()
    from prime_rl.inference.vllm.fast_block_ids import fast_block_ids_enabled, monkey_patch_fast_block_ids

    # Before the NIXL spill patch below, which wraps update_state_after_alloc again.
    if fast_block_ids_enabled():
        monkey_patch_fast_block_ids()
    from prime_rl.inference.vllm.request_replay import patch_request_replay

    patch_request_replay()
    monkey_patch_keep_prefix_cache_across_lora_updates()
    monkey_patch_block_outermost_mla_stride()
    monkey_patch_fit_sliding_window_pages()
    monkey_patch_flashinfer_fp8_ds_mla_draft()
    monkey_patch_flashinfer_autotune_cache_per_environment()
    monkey_patch_fast_network_safetensors_loader()
    monkey_patch_flashinfer_autotune_cache_hash_stable()
    monkey_patch_flashinfer_allreduce_trtllm_fallback()
    monkey_patch_trtllm_bf16_swiglu_clamp()
    monkey_patch_dspark_dp_compile_cache()
    monkey_patch_dspark_draft_quantization_config()
    monkey_patch_nixl_bidirectional_single_pull()
    monkey_patch_nixl_sliding_window_backoff()
    monkey_patch_nixl_bidirectional_spec_decode_coverage()
    monkey_patch_nixl_bidirectional_turn_start_state()
    monkey_patch_keep_pause_ignores_held_kv()
    monkey_patch_freeze_nixl_leases_during_keep_pause()
    monkey_patch_dp_resume_scheduler_idempotent()
    monkey_patch_drop_reservation_of_failed_kv_load()
    monkey_patch_skip_store_lookup_after_match()
    monkey_patch_release_failed_kv_loads()
    from prime_rl.inference.kv_spill import monkey_patch_nixl_spill_expiring_kv_to_store

    # After the spec-decode coverage patch: the spill stores the blocks that patch exports.
    monkey_patch_nixl_spill_expiring_kv_to_store()
    # Set by `server()` when the LoRA target modules include no expert layers.
    if os.environ.get("PRIME_NO_MOE_LORA") == "1":
        monkey_patch_no_moe_lora()


def monkey_patch_nixl_bidirectional_single_pull():
    """Bidirectional NIXL: a prefill request that comes back through the connector lookup after its D->P pull
    prefills locally instead of waiting for a second read.

    With ``bidirectional_kv_xfer``, the next turn's prefill request carries decode's block ids, and the first lookup
    registers the D->P read and marks them ``_remote_blocks_processed``. If the read fails under the ``recompute``
    load-failure policy (e.g. prefill declines it because decode's blocks are close to their TTL), or the request is
    preempted after the pull and its blocks are evicted, the request goes through the lookup again. That lookup
    still offered decode's tokens, so the request waited in ``WAITING_FOR_REMOTE_KVS`` for a read that is never
    issued, holding its blocks: under load the prefill instance stalls. Backport of vllm-project/vllm#64860.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_scheduler

    cls = pull_scheduler.NixlPullConnectorScheduler
    original = cls.get_num_new_matched_tokens
    if getattr(original, "_prime_rl_single_pull", False):
        return

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params
        if (
            params is not None
            and params.get("do_remote_decode")
            and params.get("_remote_blocks_processed")
            and not params.get("do_remote_prefill")
        ):
            return 0, False
        return original(self, request, num_computed_tokens)

    get_num_new_matched_tokens._prime_rl_single_pull = True
    cls.get_num_new_matched_tokens = get_num_new_matched_tokens


def monkey_patch_nixl_sliding_window_backoff():
    """P/D with sliding-window layers: leave the last prompt token to decode, as for Mamba.

    Decode recomputes the last prompt token to sample the first output token. If prefill transfers the whole prompt,
    the sliding-window group is laid out for the next position, which drops the oldest block of the window whenever
    ``N - W + 1`` is a multiple of the block size: the recomputed token then attends to the null block. Prefill
    therefore stops one token short and decode recomputes it with its window intact (DeepSeek V4's compressor
    caches are sliding-window specs). Backport of vllm-project/vllm#65584 (NIXL side).
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_scheduler
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    cls = base_scheduler.NixlBaseConnectorScheduler
    original = cls._prefill_backoff
    if getattr(original, "_prime_rl_sliding_window", False):
        return

    def _prefill_backoff(self) -> int:
        has_sliding_window = getattr(self, "_prime_rl_has_sliding_window", None)
        if has_sliding_window is None:
            has_sliding_window = any(
                issubclass(group.manager_cls, SlidingWindowManager) for group in self.kv_cache_config.kv_cache_groups
            )
            self._prime_rl_has_sliding_window = has_sliding_window
        return max(original(self), 1 if has_sliding_window else 0)

    _prefill_backoff._prime_rl_sliding_window = True
    cls._prefill_backoff = _prefill_backoff


def trim_block_ids_to_tokens(block_ids, kv_cache_groups, num_tokens: int):
    """Keep, per KV cache group, only the blocks that hold positions ``[0, num_tokens)``.

    Block lists are positional from token 0 for every attention group (sliding-window groups pad out-of-window
    positions with null blocks), so the blocks to keep are the first ``cdiv(num_tokens, block_size)``. SSM groups hold
    one running state, not positions, and stay as they are.
    """
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    trimmed = []
    for group, blocks in zip(kv_cache_groups, block_ids, strict=True):
        if issubclass(group.manager_cls, MambaManager):
            trimmed.append(blocks)
            continue
        keep = -(-num_tokens // group.block_size)
        trimmed.append(list(blocks)[:keep])
    return tuple(trimmed)


def monkey_patch_nixl_bidirectional_spec_decode_coverage():
    """Bidirectional NIXL: decode's handle covers only tokens with valid KV, and recurrent state that matches them.

    When a request finishes, decode exports its retained blocks for the next turn's prefill with
    ``remote_num_tokens = request.num_computed_tokens``. With speculative decoding, the last step also computed the
    drafted positions after the final token; the request ends before a rejection rolls them back, so the count
    includes positions holding rejected drafts' KV (e.g. 42 for 23 prompt + 16 output tokens with 3 drafts). Only
    ``num_tokens - 1`` positions hold KV of the actual sequence: every token but the last was an input. Prefill would
    load the stale draft KV, and a router that checks coverage against the tokens it has seen drops every such
    handle, so the readback never happens. The extra positions can also add a trailing block, and prefill pairs block
    lists from their ends, which would shift every block.

    Report ``num_tokens - 1`` and drop the blocks past it, per KV cache group, before vLLM clips sliding-window
    groups to their in-window tail (clipping a list with an extra trailing block would cut a block the window needs).

    Async scheduling computes past ``num_tokens - 1`` too: a turn that ends on a stop token has a step in flight that
    feeds the stop token in. Attention KV is cut back as above, but a recurrent (Mamba) state is one running value that
    has already absorbed the extra tokens, so prefill would continue from it and process them twice. Hybrid models
    therefore hand back the copy of the state from the start of the turn (see
    ``monkey_patch_nixl_bidirectional_turn_start_state``) and the KV up to it, and prefill recomputes the turn's
    output. Without a copy, they hand back nothing. Reporting ``num_tokens`` instead does not help when routed experts
    are returned, because vLLM refuses a load that covers the final token, whose routing rows the caller still needs.

    With Mamba prefix caching and drafts, a turn without a step in flight can lack its final state too. vLLM hands back
    the state block at a fixed distance from the end of the block table, but the table has a block too many when an
    earlier step allocated for drafts that were then rejected. And when the accepted drafts end on a block boundary,
    the state there overwrites the one at the turn's end. Such turns near a boundary also use the copy.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.request import RequestStatus

    cls = pull_scheduler.NixlPullConnectorScheduler
    original = cls.request_finished
    if getattr(original, "_prime_rl_spec_decode_coverage", False):
        return

    def state_slot_uncertain(self, block_ids, valid: int) -> bool:
        """Whether the last step's drafts may have moved or overwritten the state after ``valid`` tokens."""
        for group, blocks in zip(self.kv_cache_config.kv_cache_groups, block_ids):
            if not issubclass(group.manager_cls, MambaManager):
                continue
            drafts, size = group.manager_config.params.num_speculative_blocks, group.block_size
            if drafts and (len(blocks) - drafts != -(-valid // size) or (valid + drafts) // size * size >= valid):
                return True
        return False

    def request_finished(self, request, block_ids):
        params = request.kv_transfer_params
        valid = request.num_tokens - 1
        if (
            getattr(self, "is_bidirectional_kv_xfer_enabled", False)
            and params
            and not params.get("do_remote_decode")
            and request.status in (RequestStatus.FINISHED_LENGTH_CAPPED, RequestStatus.FINISHED_STOPPED)
            and 0 < valid
            and (valid < request.num_computed_tokens or state_slot_uncertain(self, block_ids, valid))
        ):
            if any(issubclass(group.manager_cls, MambaManager) for group in self.kv_cache_config.kv_cache_groups):
                state = turn_start_state(self, request.request_id)
                if state is None:
                    self._stop_heartbeat(request.request_id)
                    # Clear the tracking of a possible send on the workers, as vLLM does when a turn offers nothing.
                    self._reqs_not_processed.add(request.request_id)
                    self._reqs_need_save.pop(request.request_id, None)
                    return False, None
                valid, state_block_ids = state
                block_ids = tuple(state_block_ids.get(i, blocks) for i, blocks in enumerate(block_ids))
            block_ids = trim_block_ids_to_tokens(block_ids, self.kv_cache_config.kv_cache_groups, valid)
            computed = request.num_computed_tokens
            request.num_computed_tokens = valid
            try:
                return original(self, request, block_ids)
            finally:
                request.num_computed_tokens = computed
        return original(self, request, block_ids)

    request_finished._prime_rl_spec_decode_coverage = True
    cls.request_finished = request_finished


def turn_start_state(nixl_scheduler, request_id: str) -> tuple[int, dict[int, list[int]]] | None:
    """The number of tokens a request's turn-start copy covers, and the copy's block ids per KV cache group."""
    copies = {
        i: manager._prime_rl_turn_start[request_id]
        for i, manager in enumerate(getattr(nixl_scheduler, "_prime_rl_state_managers", ()))
        if request_id in getattr(manager, "_prime_rl_turn_start", ())
    }
    if not copies:
        return None
    num_tokens = next(iter(copies.values()))[0]
    return num_tokens, {i: [block.block_id] for i, (_, block) in copies.items()}


def monkey_patch_nixl_bidirectional_turn_start_state():
    """Bidirectional NIXL with hybrid models: decode keeps a copy of each turn's starting recurrent state to hand back.

    The recurrent (Mamba) state is updated in place, so when a turn finishes with a step in flight, decode no longer
    has a state that matches the turn's tokens. The state that prefill sent does: it covers the prompt but its last
    token. Copy it, and any ring buffer that is overwritten the same way, in the step that finishes the prompt, with
    vLLM's own copy-on-write block copies, which run before that step's forward. A copy takes one block per such
    group for as long as decode keeps the request's other blocks. When the KV cache has no free block, the next step
    tries again if the first output is still in flight, but not with drafts, whose tokens the state does not hold yet.
    Models with other kinds of cache groups get no copy (a sliding window has dropped the blocks an earlier position
    needs).
    """
    from vllm.distributed.kv_transfer.kv_connector.utils import clip_ssm_state_blocks
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_scheduler
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SingleTypeKVCacheManager,
    )

    cls = pull_scheduler.NixlPullConnectorScheduler
    original_bind = cls.bind_kv_cache_manager
    if getattr(original_bind, "_prime_rl_turn_start_state", False):
        return

    def state_blocks(managers, request, num_new_tokens: int, num_new_computed_tokens: int) -> list:
        """The (manager, block) pairs that hold a decode request's running state, if this step finishes its prompt."""
        params = request.kv_transfer_params or {}
        if (
            params.get("do_remote_decode")
            or not params.get("_remote_blocks_processed")
            or num_new_computed_tokens
            or request.num_output_tokens
            # Drafts in flight count as computed before they are verified, and the state does not hold them.
            or request.num_output_placeholders > 1
            or not request.num_computed_tokens
            or request.num_computed_tokens + num_new_tokens < request.num_prompt_tokens
        ):
            return []
        found = []
        for manager in managers:
            if isinstance(manager, FullAttentionManager):
                continue
            if request.request_id in getattr(manager, "_prime_rl_turn_start", ()):
                return []
            blocks = manager.req_to_blocks.get(request.request_id) or []
            blocks = clip_ssm_state_blocks(blocks, getattr(manager, "num_speculative_blocks", 0))
            if not blocks or blocks[0].is_null:
                return []
            found.append((manager, blocks[0]))
        return found

    def bind_kv_cache_manager(self, kv_cache_manager):
        original_bind(self, kv_cache_manager)
        managers = kv_cache_manager.coordinator.single_type_managers
        kinds = {type(manager) for manager in managers}
        if (
            not self.is_bidirectional_kv_xfer_enabled
            or MambaManager not in kinds
            or not kinds <= {FullAttentionManager, MambaManager, CircularBufferManager}
        ):
            return
        self._prime_rl_state_managers = managers
        original_allocate = kv_cache_manager.allocate_slots

        def allocate_slots(request, num_new_tokens, num_new_computed_tokens=0, *args, **kwargs):
            sources = state_blocks(managers, request, num_new_tokens, num_new_computed_tokens)
            num_tokens = request.num_computed_tokens
            new_blocks = original_allocate(request, num_new_tokens, num_new_computed_tokens, *args, **kwargs)
            pool = kv_cache_manager.block_pool
            if new_blocks is None or not sources or pool.get_num_free_blocks() < len(sources):
                return new_blocks
            for (manager, source), copy in zip(sources, pool.get_new_blocks(len(sources)), strict=True):
                # The scheduler drops one reference to both blocks once the step that copies them has run.
                manager._pending_cow_copies.append((source, copy))
                source.ref_cnt += 1
                copy.ref_cnt += 1
                manager.__dict__.setdefault("_prime_rl_turn_start", {})[request.request_id] = (num_tokens, copy)
            return new_blocks

        kv_cache_manager.allocate_slots = allocate_slots

    bind_kv_cache_manager._prime_rl_turn_start_state = True
    cls.bind_kv_cache_manager = bind_kv_cache_manager

    original_pop = SingleTypeKVCacheManager.pop_blocks_for_free

    def pop_blocks_for_free(self, request_id: str) -> list:
        blocks = original_pop(self, request_id)
        _, copy = getattr(self, "_prime_rl_turn_start", {}).pop(request_id, (0, None))
        return blocks if copy is None else [*blocks, copy]

    SingleTypeKVCacheManager.pop_blocks_for_free = pop_blocks_for_free


def monkey_patch_keep_pause_ignores_held_kv():
    """A ``keep`` pause completes without waiting for KV blocks held for another instance.

    A paused engine reports itself idle, which completes a ``keep`` pause, once the scheduler has no requests. Under
    P/D, the scheduler also counts finished requests whose blocks it holds for a remote reader: prefill holds each
    finished prefill until decode pulls it, and decode's lease heartbeats keep that hold alive while the request waits
    in decode's queue; with bidirectional transfer, decode holds each finished turn for up to its TTL so the next
    turn's prefill can read it. Pausing for a weight update therefore waits for decode to admit its whole queue and
    for every held turn to be read or expire, which takes many minutes under load.

    While the scheduler is paused with ``PAUSED_ALL``, count only requests the next step must still report as
    finished. The held blocks stay allocated, a weight update does not touch them, remote reads of them proceed without
    this engine stepping, and the engine processes their completion or expiry once it resumes. The paused peer sends no
    lease heartbeats, so ``monkey_patch_freeze_nixl_leases_during_keep_pause`` keeps those leases from expiring meanwhile.
    """
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler.has_finished_requests
    if getattr(original, "_prime_rl_keep_pause", False):
        return

    def has_finished_requests(self) -> bool:
        if self.pause_state == PauseState.PAUSED_ALL:
            return bool(self.finished_req_ids)
        return original(self)

    has_finished_requests._prime_rl_keep_pause = True
    Scheduler.has_finished_requests = has_finished_requests


def freeze_send_leases(nixl_worker) -> None:
    """Record the time each unexpired NIXL send lease has left; expired leases are not recorded, so not revived."""
    import time

    now = time.perf_counter()
    nixl_worker._prime_rl_frozen_leases = {
        req_id: expires - now for req_id, expires in nixl_worker._reqs_to_send.items() if expires > now
    }


def thaw_send_leases(nixl_worker) -> None:
    """Give each lease recorded by ``freeze_send_leases`` that is still outstanding its recorded remaining time from
    now, keeping a later deadline set by a heartbeat. Leases granted since the freeze stay as they are."""
    import time

    now = time.perf_counter()
    frozen = getattr(nixl_worker, "_prime_rl_frozen_leases", None) or {}
    for req_id, remaining in frozen.items():
        if req_id in nixl_worker._reqs_to_send:
            nixl_worker._reqs_to_send[req_id] = max(nixl_worker._reqs_to_send[req_id], now + remaining)
    nixl_worker._prime_rl_frozen_leases = None


def _nixl_workers() -> list:
    """The NIXL connector workers in this worker process, also inside a MultiConnector."""
    from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import NixlBaseConnectorWorker

    if not has_kv_transfer_group():
        return []
    group = get_kv_transfer_group()
    connectors = getattr(group, "sub_connectors", None) or [group]
    workers = [getattr(connector, "connector_worker", None) for connector in connectors]
    return [worker for worker in workers if isinstance(worker, NixlBaseConnectorWorker)]


def _freeze_nixl_send_leases(_worker) -> None:
    for nixl_worker in _nixl_workers():
        freeze_send_leases(nixl_worker)


def _thaw_nixl_send_leases(_worker) -> None:
    for nixl_worker in _nixl_workers():
        thaw_send_leases(nixl_worker)


def monkey_patch_freeze_nixl_leases_during_keep_pause():
    """NIXL send leases keep their remaining time across a ``keep`` pause.

    A worker holds a finished request's blocks for a remote reader until the reader reports the read or the lease
    expires; the reader extends the lease with heartbeats it sends as it steps. While both engines are paused for a
    weight update, no heartbeats are sent or processed, and a lease that runs on wall-clock time would expire: on
    resume the holder would release and reuse blocks the reader still reads.

    A ``keep`` pause records each unexpired lease's remaining time in the engine's workers, and resume restores it from
    the resume time before the next step reaps expired leases. Outside of a ``keep`` pause, vLLM's wall-clock lease
    reaper is unchanged, so leases run down during slow steps as they do without this patch.
    """
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    for cls in (EngineCore, EngineCoreProc):
        original_pause = cls.__dict__["pause_scheduler"]
        if getattr(original_pause, "_prime_rl_freeze_leases", False):
            continue

        def pause_scheduler(self, mode="abort", clear_cache=True, *args, _original=original_pause, **kwargs):
            result = _original(self, mode, clear_cache, *args, **kwargs)
            if mode == "keep" and self.vllm_config.kv_transfer_config is not None:
                self.collective_rpc(_freeze_nixl_send_leases)
                self._prime_rl_leases_frozen = True
            return result

        pause_scheduler._prime_rl_freeze_leases = True
        cls.pause_scheduler = pause_scheduler

    original_resume = EngineCore.resume_scheduler
    if getattr(original_resume, "_prime_rl_freeze_leases", False):
        return

    def resume_scheduler(self) -> None:
        original_resume(self)
        if getattr(self, "_prime_rl_leases_frozen", False):
            self.collective_rpc(_thaw_nixl_send_leases)
            self._prime_rl_leases_frozen = False

    resume_scheduler._prime_rl_freeze_leases = True
    EngineCore.resume_scheduler = resume_scheduler


def monkey_patch_dp_resume_scheduler_idempotent():
    """Keep vLLM's DP pause consensus guard and apply the configured CPU timeout to the resume barrier."""
    import vllm.distributed.utils as vllm_dist_utils
    from vllm.logger import init_logger
    from vllm.v1.engine.core import DPEngineCoreProc

    original = DPEngineCoreProc.resume_scheduler
    if getattr(original, "_prime_rl_idempotent_dp_resume", False):
        return

    logger = init_logger("vllm.v1.engine.core")

    def resume_scheduler(self) -> None:
        if self.pending_pause or (self.engines_running and self.ignore_start_dp_wave):
            raise RuntimeError(
                "resume_scheduler called while pause is still in "
                "flight. Wait for the pause future to resolve before "
                "resuming."
            )
        # Only pause consensus sets this flag. A local pause must never enter the collective alone.
        if not self.ignore_start_dp_wave:
            logger.debug("Resume called while engines are not paused, ignoring.")
            return

        super(DPEngineCoreProc, self).resume_scheduler()
        self.ignore_start_dp_wave = False

        tensor = torch.tensor([int(self.scheduler.has_unfinished_requests())], dtype=torch.int32, device="cpu")
        timeout = self.vllm_config.parallel_config.effective_cpu_distributed_timeout
        vllm_dist_utils.cpu_all_reduce_(tensor, self.dp_group, timeout=timeout)
        has_global_unfinished = bool(tensor.item())

        if has_global_unfinished or (self.enable_fault_tolerance and self.ft_sentinel.coordinator_disabled):
            self.engines_running = True

    resume_scheduler._prime_rl_idempotent_dp_resume = True
    DPEngineCoreProc.resume_scheduler = resume_scheduler


def monkey_patch_release_failed_kv_loads():
    """A request whose asynchronous KV load failed outright gives its blocks back as soon as the failure is known.

    The scheduler only acts on a finished load when its waiting loop reaches the request, and the loop stops at the
    first request it cannot allocate blocks for. A request whose load failed (a declined or expired read, a store
    miss) still holds the blocks it allocated for that load, and needs its whole sequence recomputed. With enough
    of them, the request at the head cannot allocate, the loop never reaches the ones behind it, and their blocks
    are never released: the engine idles with a full KV cache, nothing running and no error.

    When the failure arrives, release the request's blocks right away and move it from the queue of block-holding
    requests to the front of the ordinary waiting queue. Requests whose loads succeeded then stay first in line,
    and they only need the few blocks they reserved.
    """
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    original = Scheduler._update_from_kv_xfer_finished
    if getattr(original, "_prime_rl_releases_failed_loads", False):
        return

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        original(self, kv_connector_output)
        failed = self.failed_recving_kv_req_ids & self.finished_recving_kv_req_ids
        if not failed:
            return
        released = []
        for request in list(self.kv_holding_waiting):
            # A load that failed outright has no computed tokens: `_handle_failed_recving` zeroed them earlier in
            # this update. One that kept part of its prefix keeps those blocks, and is left to the waiting loop.
            if (
                request.request_id not in failed
                or request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                or request.num_computed_tokens
            ):
                continue
            # Frees the blocks, drops the reservation, and makes the request WAITING (or PREEMPTED) again.
            self._handle_blocked_waiting_request(request)
            # The load is over: it no longer counts toward --max-num-inflight-kv-loads.
            self._set_kv_fetch_stage(request, None)
            released.append(request)
        if released:
            self.kv_holding_waiting.remove_requests(released)
            self.deferred_waiting.difference_update(released)
            # `prepend_requests` reverses its argument; this keeps the requests in their queue order.
            self.waiting.prepend_requests(reversed(released))

    _update_from_kv_xfer_finished._prime_rl_releases_failed_loads = True
    # Carry the marker of the patch underneath, if it is there, so that one is neither applied twice nor skipped.
    _update_from_kv_xfer_finished._prime_rl_tolerates_freed = getattr(original, "_prime_rl_tolerates_freed", False)
    Scheduler._update_from_kv_xfer_finished = _update_from_kv_xfer_finished


def monkey_patch_drop_reservation_of_failed_kv_load():
    """Stop requests whose KV load failed from reserving the whole KV pool.

    The scheduler reserves, for every request parked on an asynchronous KV load, the blocks it still needs to hold
    its full sequence, and admits a new load only if it fits beside those reservations. The reservation is refreshed
    when the load finishes. A load that failed outright has freed its blocks by then, so the refresh reserves the
    request's whole sequence, and it is only released when the request runs. Enough such requests (for example
    turns whose decode blocks expired while they queued) reserve more than the pool holds: no load is admitted any
    more, nothing runs, and the engine idles with an empty KV cache and a full queue.

    A request that holds no blocks has nothing in flight to protect, so it keeps no reservation.
    """
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._reserve_parked
    if getattr(original, "_prime_rl_drops_failed_load", False):
        return

    def _reserve_parked(self, request) -> None:
        # Both callers set the computed count first: the load's hit when it is parked, what survived when it ends.
        if request.num_computed_tokens == 0:
            self._unreserve_parked(request)
            return
        original(self, request)

    _reserve_parked._prime_rl_drops_failed_load = True
    Scheduler._reserve_parked = _reserve_parked


def has_remote_kv_handle(request) -> bool:
    """Whether the request carries another instance's KV blocks to read (a bidirectional decode handle)."""
    params = request.kv_transfer_params
    return bool(params and params.get("remote_block_ids"))


def monkey_patch_skip_store_lookup_after_match():
    """A request whose KV another connector already supplies does not also look it up in the Mooncake store.

    ``MultiConnector`` asks every connector how many tokens it can supply and uses the first that has any, but it
    keeps asking the rest. Under bidirectional P/D, a prefill request whose missing KV comes back from decode over
    NIXL still pays a store lookup (one key per KV block and group, so thousands for a long prompt) whose answer is
    discarded. A synchronous lookup blocks ``Scheduler.schedule()`` for its whole duration, and the data-parallel
    ranks of a node step together, so one rank waiting on the store stalls them all: under a backlog a prefill engine
    spent two thirds of its time there. An asynchronous lookup that is still pending makes ``MultiConnector`` report
    the request as not ready, which delays it by a step.

    After a connector has matched, the remaining store connectors are not asked, and a request that arrives with a
    remote KV handle does not start the store's lookup prefetch. Other connectors are still asked, since they may
    track requests through this call. A request without a match is looked up in the store as before.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1 import multi_connector
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import MooncakeStoreConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import MooncakeStoreScheduler

    cls = multi_connector.MultiConnector
    if getattr(cls.get_num_new_matched_tokens, "_prime_rl_skip_store_lookup", False):
        return

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        to_return = (0, False)
        for i, connector in enumerate(self._connectors):
            if to_return[0] > 0 and isinstance(connector, MooncakeStoreConnector):
                continue
            tokens, load_async = connector.get_num_new_matched_tokens(request, num_computed_tokens)
            if tokens is None:
                return (None, False)
            if to_return[0] == 0 and tokens > 0:
                self._requests_to_connector[request.request_id] = i
                to_return = (tokens, load_async)
        return to_return

    get_num_new_matched_tokens._prime_rl_skip_store_lookup = True
    cls.get_num_new_matched_tokens = get_num_new_matched_tokens

    original_prefetch = MooncakeStoreScheduler.start_lookup_prefetch

    def start_lookup_prefetch(self, request) -> None:
        if has_remote_kv_handle(request):
            return
        original_prefetch(self, request)

    MooncakeStoreScheduler.start_lookup_prefetch = start_lookup_prefetch


def monkey_patch_block_outermost_mla_stride():
    """Align the shared block stride of packed KV caches to DeepSeek V4's MLA pages.

    Block-outermost groups share one block stride: the widest group's bytes per block, rounded to
    each layer's ``block_stride_alignment``. DeepSeek V4's MLA specs declare their 576 B FlashMLA
    alignment only as page padding (``alignment``), so a wider group of another kind, such as a
    draft's KV cache, leaves the stride unaligned and FlashMLA rejects it.

    The page padding never overrides a declared ``block_stride_alignment``. DeepSeek V4.1 declares
    its FlashMLA row size (528 B) there and pads pages to 512 B; rounding vLLM's stride up to 512 B
    breaks the 528 B alignment, so FlashMLA rejects the cache at startup. When the padding conflicts
    with a declared alignment, vLLM's own stride, which meets every declared alignment, is kept.
    """
    from vllm.logger import init_logger
    from vllm.utils.math_utils import round_up
    from vllm.v1.core import kv_cache_planning

    original = kv_cache_planning._get_kv_cache_bytes_per_block
    if getattr(original, "_prime_rl_aligns_mla_stride", False):
        return
    logger = init_logger("vllm.prime_rl.kv_cache_planning")

    def _get_kv_cache_bytes_per_block(kv_cache_groups, layout):
        bytes_per_block = original(kv_cache_groups, layout)
        if not layout.is_block_outermost:
            return bytes_per_block
        specs = [spec for group in kv_cache_groups for spec in group.kv_cache_specs.values()]
        alignments = {alignment for spec in specs if (alignment := getattr(spec, "alignment", None))}
        if not alignments:
            return bytes_per_block
        aligned = round_up(bytes_per_block, math.lcm(*alignments))
        declared = math.lcm(*(spec.get_block_stride_alignment() for spec in specs))
        if aligned % declared == 0:
            return aligned
        logger.warning_once(
            "Keeping vLLM's KV block stride of %d B: rounding it to the page padding (%d B) would break the "
            "declared block stride alignment of %d B.",
            bytes_per_block,
            math.lcm(*alignments),
            declared,
        )
        return bytes_per_block

    _get_kv_cache_bytes_per_block._prime_rl_aligns_mla_stride = True
    kv_cache_planning._get_kv_cache_bytes_per_block = _get_kv_cache_bytes_per_block


def monkey_patch_fit_sliding_window_pages():
    """Keep a sliding-window KV group, such as a draft's, from widening block-outermost KV blocks.

    The packed layout sizes every physical block by the widest group's bytes per block, and every
    group draws blocks from that one pool. A sliding-window layer takes the largest kernel block its
    backend runs (64 tokens on FlashInfer) regardless of the packing, so a dense GQA draft next to
    DeepSeek V4's compressed MLA widens every block of the pool, although the draft only needs its
    window's blocks. Halving the group's block size until it fits under the widest other group
    restores the target's capacity at the cost of more window blocks per request.
    """
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    original = kv_cache_planning._get_packed_kv_cache_groups
    if getattr(original, "_prime_rl_fits_sliding_window_pages", False):
        return

    def group_bytes(group):
        return sum(spec.page_size_bytes for spec in group.kv_cache_specs.values())

    def _get_packed_kv_cache_groups(*args, **kwargs):
        groups = original(*args, **kwargs)
        if not groups or len(groups) == 1:
            return groups
        fitted = []
        for i, group in enumerate(groups):
            specs = dict(group.kv_cache_specs)
            widest_other = max(group_bytes(other) for j, other in enumerate(groups) if j != i)
            plain_swa = issubclass(group.manager_cls, SlidingWindowManager) and all(
                type(s) is AttentionSpec and s.page_size_padded is None for s in specs.values()
            )
            block_size = group.block_size
            if plain_swa and group_bytes(group) > widest_other:
                # An unpadded sliding-window page is linear in the block size.
                bytes_per_token = group_bytes(group) // block_size
                while block_size > 16 and bytes_per_token * block_size > widest_other:
                    block_size //= 2
                specs = {name: replace(s, block_size=block_size) for name, s in specs.items()}
                group = replace(group, kv_cache_specs=specs, block_size=block_size)
            fitted.append(group)
        return fitted

    _get_packed_kv_cache_groups._prime_rl_fits_sliding_window_pages = True
    kv_cache_planning._get_packed_kv_cache_groups = _get_packed_kv_cache_groups


def monkey_patch_flashinfer_fp8_ds_mla_draft():
    """Let a draft's fp8 KV cache on FlashInfer coexist with DeepSeek V4's ``fp8_ds_mla`` cache.

    DeepSeek V4's attention writes its packed format onto the shared ``cache_config.cache_dtype``,
    and FlashInfer reads that global for a draft with its own fp8 KV cache
    (``speculative_config.kv_cache_dtype = "fp8"``). FlashInfer never serves DeepSeek V4's layers,
    so for it the format can only mean the draft's per-tensor fp8 e4m3 rows.
    """
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    original = FlashInferBackend.get_dtype_for_flashinfer
    if getattr(original, "_prime_rl_maps_fp8_ds_mla", False):
        return

    def get_dtype_for_flashinfer(kv_cache_dtype: str) -> torch.dtype:
        return original("fp8" if kv_cache_dtype == "fp8_ds_mla" else kv_cache_dtype)

    get_dtype_for_flashinfer._prime_rl_maps_fp8_ds_mla = True
    FlashInferBackend.get_dtype_for_flashinfer = staticmethod(get_dtype_for_flashinfer)


def monkey_patch_flashinfer_autotune_cache_per_environment():
    """Give each environment its own FlashInfer autotune files.

    vLLM keeps one autotune file per rank at ``<root>/<config hash>/autotune_configs_dp<d>_rank<r>.json``. FlashInfer
    stamps each file with its environment (library versions, GPU, and a fingerprint of the CuTe DSL stack that changes
    with the venv's location), ignores a file from another environment, and refuses to overwrite it. So the first
    environment to write a path owns it, and every other environment re-tunes on every boot. Appending a hash of the
    environment to the root gives each environment its own directory.
    """
    import hashlib
    import json
    from functools import wraps

    from vllm.model_executor.warmup import flashinfer_autotune_cache

    original = flashinfer_autotune_cache.flashinfer_autotune_root
    if getattr(original, "_prime_rl_keyed_by_environment", False):
        return

    @wraps(original)
    def flashinfer_autotune_root():
        from flashinfer.autotuner.autotuner import _collect_metadata

        environment = json.dumps(_collect_metadata(), sort_keys=True).encode()
        return original() / f"env-{hashlib.sha256(environment).hexdigest()[:16]}"

    flashinfer_autotune_root._prime_rl_keyed_by_environment = True
    flashinfer_autotune_cache.flashinfer_autotune_root = flashinfer_autotune_root


def monkey_patch_fast_network_safetensors_loader():
    """Avoid Lustre/NFS mmap page-fault traps and lockstep shard contention during safetensors weight loading.

    vLLM's ``safetensors_weights_iterator`` yields ``safetensors.safe_open`` mmap views in identical shard order on
    every rank. On Lustre, calling ``param.copy_(mmap_tensor)`` from 8 concurrent EP ranks triggers 4 KB Lustre client
    page-fault traps on every tensor even after OS page-cache prefetch finishes, collapsing throughput to ~0.15 GB/s
    per rank (~250-300 s for a 530 GB BF16 MoE checkpoint).

    Replacing the default lazy/prefetch path on network filesystems (``lustre``, ``nfs``, ``nfs4``) with a 2-thread
    pipelined ``fp.readinto`` into a reusable pinned host ring buffer + per-rank shard shuffle cuts weight loading by
    ~3.5-4x (~72 s for the same checkpoint) while preserving ``local_expert_ids`` EP filtering.

    Set ``PRIME_FAST_SAFETENSORS=0`` to disable, or ``PRIME_FAST_SAFETENSORS=force`` to enable on any filesystem.
    """
    import json
    import queue
    import random
    import struct
    import threading
    from functools import wraps

    from vllm.model_executor.model_loader import default_loader, weight_utils
    from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight

    mode = os.environ.get("PRIME_FAST_SAFETENSORS", "1").lower()
    if mode in ("0", "false", "off"):
        return

    original = weight_utils.safetensors_weights_iterator
    if getattr(original, "_prime_rl_fast_network_loader", False):
        return

    _DTYPE_MAP = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }
    _NETWORK_FS = frozenset({"lustre", "nfs", "nfs4"})

    @wraps(original)
    def fast_safetensors_weights_iterator(
        hf_weights_files,
        use_tqdm_on_load,
        safetensors_load_strategy=None,
        local_expert_ids=None,
        *,
        safetensors_prefetch_num_threads=weight_utils.DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
        safetensors_prefetch_block_size=weight_utils.DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
        shuffle_safetensors_files=False,
    ):
        sorted_files = sorted(hf_weights_files, key=weight_utils._natural_sort_key)
        fs_type = weight_utils._get_fs_type(sorted_files) if sorted_files else None
        use_fast = (
            bool(sorted_files)
            and safetensors_load_strategy not in ("eager", "torchao")
            and (mode == "force" or fs_type in _NETWORK_FS)
        )
        if not use_fast:
            yield from original(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids,
                safetensors_prefetch_num_threads=safetensors_prefetch_num_threads,
                safetensors_prefetch_block_size=safetensors_prefetch_block_size,
                shuffle_safetensors_files=shuffle_safetensors_files,
            )
            return

        if safetensors_load_strategy in (None, "prefetch"):
            weight_utils._prefetch_all_checkpoints(
                sorted_files,
                num_prefetch_threads=safetensors_prefetch_num_threads,
                block_size=safetensors_prefetch_block_size,
            )

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        shuffled = list(sorted_files)
        random.Random(rank + 1337).shuffle(shuffled)

        pin_memory = torch.cuda.is_available()
        n_readers = min(2, len(shuffled))
        n_slots = 6
        slot_size = 128 * 1024 * 1024
        free_q: queue.Queue = queue.Queue()
        ready_q: queue.Queue = queue.Queue()
        for _ in range(n_slots):
            buf = torch.empty(slot_size, dtype=torch.uint8, pin_memory=pin_memory)
            free_q.put((buf, memoryview(buf.numpy()), slot_size))

        file_q: queue.Queue = queue.Queue()
        for st_file in shuffled:
            file_q.put(st_file)

        err_box: list[BaseException | None] = [None]

        def _reader() -> None:
            try:
                while True:
                    try:
                        st_file = file_q.get_nowait()
                    except queue.Empty:
                        return
                    with open(st_file, "rb", buffering=0) as fp:
                        hdr_len = struct.unpack("<Q", fp.read(8))[0]
                        hdr = json.loads(fp.read(hdr_len))
                        base = 8 + hdr_len
                        items = []
                        for name, meta in hdr.items():
                            if name == "__metadata__":
                                continue
                            if should_skip_weight(name, local_expert_ids):
                                continue
                            a, b = meta["data_offsets"]
                            items.append((a, b, name, meta["dtype"], meta["shape"]))
                        items.sort(key=lambda x: x[0])

                        for a, b, name, dtype_str, shape in items:
                            if err_box[0] is not None:
                                return
                            nb = b - a
                            dtype = _DTYPE_MAP[dtype_str]
                            if nb == 0:
                                ready_q.put((name, torch.empty(shape, dtype=dtype), None))
                                continue
                            buf, mv, cap = free_q.get()
                            if nb > cap:
                                cap = ((nb + 64 * 1024 * 1024 - 1) // (64 * 1024 * 1024)) * (64 * 1024 * 1024)
                                buf = torch.empty(cap, dtype=torch.uint8, pin_memory=pin_memory)
                                mv = memoryview(buf.numpy())
                            fp.seek(base + a)
                            view = mv[:nb]
                            got = 0
                            while got < nb:
                                n = fp.readinto(view[got:])
                                if not n:
                                    break
                                got += n
                            t = buf[:nb].view(dtype).reshape(shape)
                            ready_q.put((name, t, (buf, mv, cap)))
            except BaseException as exc:
                err_box[0] = exc

        def _coordinator() -> None:
            threads = [threading.Thread(target=_reader, daemon=True) for _ in range(n_readers)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            ready_q.put(None)

        coord = threading.Thread(target=_coordinator, daemon=True)
        coord.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                name, t, slot = item
                try:
                    yield name, t
                finally:
                    if slot is not None:
                        free_q.put(slot)
        finally:
            if err_box[0] is None:
                while not file_q.empty():
                    try:
                        file_q.get_nowait()
                    except queue.Empty:
                        break
            coord.join()
        if err_box[0] is not None:
            raise err_box[0]

    fast_safetensors_weights_iterator._prime_rl_fast_network_loader = True
    weight_utils.safetensors_weights_iterator = fast_safetensors_weights_iterator
    default_loader.safetensors_weights_iterator = fast_safetensors_weights_iterator


def monkey_patch_flashinfer_autotune_cache_hash_stable():
    """Keep FlashInfer autotune cache keys stable across checkpoints and CUDA graph capture schedules.

    vLLM hashes ``vllm_config.compile_factors(include_version=False)`` for the autotune directory name. That dict
    includes ``model.model`` (the checkpoint path) and the CUDA graph capture schedule (``cudagraph_mode``,
    ``cudagraph_capture_sizes``, ``prefill_cudagraph_capture_token_sizes``, ``decode_cudagraph_capture_request_sizes``,
    ``max_cudagraph_capture_size``, etc.). None of those change FlashInfer's GEMM or MoE tactic selections — the
    model architecture, dtype, quantization, EP/TP/DP sizes, and ``max_num_batched_tokens`` remain in the hash — so
    stripping them lets every RL/SFT checkpoint and capture schedule reuse the same tuned tactics instead of spending
    ~13+ min re-tuning on every boot.

    Set ``PRIME_FLASHINFER_STABLE_AUTOTUNE_HASH=0`` to opt out.
    """
    from functools import wraps

    from vllm.config import replace as vllm_replace
    from vllm.config.utils import hash_factors
    from vllm.model_executor.warmup import flashinfer_autotune_cache

    if os.environ.get("PRIME_FLASHINFER_STABLE_AUTOTUNE_HASH", "1") == "0":
        return

    original = flashinfer_autotune_cache.flashinfer_autotune_cache_hash
    if getattr(original, "_prime_rl_stable_hash", False):
        return

    _MODEL_IGNORED = frozenset({"model", "model_weights", "revision", "code_revision", "original_arch"})
    _COMPILATION_IGNORED = frozenset(
        {
            "cudagraph_mode",
            "cudagraph_capture_sizes",
            "max_cudagraph_capture_size",
            "prefill_cudagraph_capture_token_sizes",
            "max_prefill_cudagraph_capture_tokens",
            "decode_cudagraph_capture_request_sizes",
            "max_decode_cudagraph_capture_requests",
            "max_decode_cudagraph_capture_tokens",
            "decoder_replay_cudagraph_capture_sizes",
        }
    )

    def _strip_name_or_path(val):
        import json

        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except Exception:
                return val
            if isinstance(parsed, dict) and "_name_or_path" in parsed:
                parsed.pop("_name_or_path", None)
                return json.dumps(parsed, sort_keys=True)
            return val
        if isinstance(val, dict) and "_name_or_path" in val:
            return {k: v for k, v in val.items() if k != "_name_or_path"}
        return val

    def _sanitize_model_factors(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            if k in _MODEL_IGNORED:
                continue
            if k in ("hf_config", "hf_text_config"):
                v = _strip_name_or_path(v)
            out[k] = v
        return out

    @wraps(original)
    def flashinfer_autotune_cache_hash(runner):
        vllm_config = runner.vllm_config
        cache_config = flashinfer_autotune_cache._normalize_cache_config_for_hash(vllm_config.cache_config)
        if cache_config is not vllm_config.cache_config:
            # VllmConfig has Pydantic init=False fields that dataclasses.replace passes back to __init__.
            vllm_config = vllm_replace(vllm_config, cache_config=cache_config)
        factors = dict(vllm_config.compile_factors(include_version=False))
        model_factors = factors.get("model")
        if isinstance(model_factors, dict):
            factors["model"] = _sanitize_model_factors(model_factors)
        spec_factors = factors.get("speculative")
        if isinstance(spec_factors, dict):
            factors["speculative"] = _sanitize_model_factors(spec_factors)
        comp_factors = factors.get("compilation")
        if isinstance(comp_factors, dict):
            factors["compilation"] = {k: v for k, v in comp_factors.items() if k not in _COMPILATION_IGNORED}
        return hash_factors(factors)

    flashinfer_autotune_cache_hash._prime_rl_stable_hash = True
    flashinfer_autotune_cache.flashinfer_autotune_cache_hash = flashinfer_autotune_cache_hash


def monkey_patch_dspark_dp_compile_cache():
    """Keep independent DP replicas in distinct draft compilation caches."""
    from functools import wraps

    from vllm.v1.worker.gpu.spec_decode.dspark import utils

    original = utils._get_dspark_parallel_config
    if getattr(original, "_prime_rl_preserves_dp_cache_index", False):
        return

    @wraps(original)
    def _get_dspark_parallel_config(parallel_config, *args, **kwargs):
        draft = original(parallel_config, *args, **kwargs)
        # Config replacement reconstructs this init=False field from the local rank.
        draft.data_parallel_index = parallel_config.data_parallel_index
        return draft

    _get_dspark_parallel_config._prime_rl_preserves_dp_cache_index = True
    utils._get_dspark_parallel_config = _get_dspark_parallel_config


def monkey_patch_dspark_draft_quantization_config():
    """Give a DeepSeek-V4 DSpark draft the target's online-quantization arguments, not only its method.

    vLLM sets such a draft's `quantization` to the target's but leaves its `quantization_config` unset, so the
    target's ignore list (e.g. MXFP8's `*.wo_a`, which V4's grouped o_proj needs in bf16) does not reach the draft:
    its `wo_a` gets quantized and the o_proj kernel rejects it at the first forward.
    """
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    original = DSparkSpeculatorConfig.adapt_draft_model_config.__func__
    if getattr(original, "_prime_rl_copies_quantization_config", False):
        return

    def adapt_draft_model_config(cls, spec) -> None:
        original(cls, spec)
        draft, target = spec.draft_model_config, spec.target_model_config
        if draft.speculator_config_class is None and draft.quantization == target.quantization:
            draft.quantization_config = target.quantization_config

    adapt_draft_model_config._prime_rl_copies_quantization_config = True
    DSparkSpeculatorConfig.adapt_draft_model_config = classmethod(adapt_draft_model_config)


@dataclass
class PackedSamplingMask:
    """A finished request's sampling masks in CSR form: ``ids[sum(counts[:i]):][:counts[i]]``
    are the kept token ids of completion token ``i``."""

    ids: np.ndarray
    counts: np.ndarray


def monkey_patch_packed_sampling_masks():
    """Keep sampling masks as numpy arrays in the API server's output processor.

    vLLM keeps one ``SamplingMaskLists`` tuple per generated token while a request
    runs and turns a finished request's masks into ``list[list[int]]``: GC-tracked
    objects per token that every gen-2 pass walks. Store only the (untracked) id
    arrays, one per position, and hand ``PrimeRlServingTokens`` a ``PackedSamplingMask``
    instead. A speculative step appends one chunk covering all its accepted positions.
    Only non-streaming (``FINAL_ONLY``) outputs are packed, the form
    ``PrimeRlServingTokens.serve_tokens_full_generator`` reads. Replay requests, the only ones that keep their
    masks, are non-streaming tokens requests.
    """
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.output_processor import RequestState

    original_init = RequestState.__init__
    original_new_completion_output = RequestState._new_completion_output

    class _MaskIds(list):
        def append(self, chunk):
            if chunk.offsets is None:
                super().append(chunk.token_ids)
            else:
                self.extend(chunk.token_ids[a:b] for a, b in zip(chunk.offsets[:-1], chunk.offsets[1:]))

    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.output_kind == RequestOutputKind.FINAL_ONLY:
            self.sampling_mask_chunks = _MaskIds()

    def _new_completion_output(self, token_ids, finish_reason, stop_reason):
        chunks = self.sampling_mask_chunks
        if not isinstance(chunks, _MaskIds) or finish_reason is None or not chunks:
            return original_new_completion_output(self, token_ids, finish_reason, stop_reason)
        self.sampling_mask_chunks = _MaskIds()
        output = original_new_completion_output(self, token_ids, finish_reason, stop_reason)
        output.sampling_mask = PackedSamplingMask(
            ids=np.concatenate(chunks),
            counts=np.fromiter(map(len, chunks), dtype=np.int32, count=len(chunks)),
        )
        return output

    RequestState.__init__ = _init
    RequestState._new_completion_output = _new_completion_output


ENGINE_GC_THRESHOLDS = (50_000, 20, 100)


def monkey_patch_engine_gc():
    """Raise GC thresholds wherever vLLM freezes the startup heap: EngineCore and the GPU workers (vLLM only freezes)."""
    import gc

    from vllm.utils import gc_utils
    from vllm.v1.engine import core
    from vllm.v1.worker import gpu_worker

    def freeze_gc_heap():
        gc_utils.freeze_gc_heap()
        gc.set_threshold(*ENGINE_GC_THRESHOLDS)

    core.freeze_gc_heap = freeze_gc_heap
    gpu_worker.freeze_gc_heap = freeze_gc_heap


def monkey_patch_packed_aux_outputs():
    """Send each step's routed experts from the output worker to EngineCore as one ``PackedAuxOutputs``."""
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    from prime_rl.inference.vllm.routed_experts import PackedAuxOutputs

    original_process_output = AuxOutputWorkerConnector.process_output

    def process_output(self, pending):
        outputs = original_process_output(self, pending)
        return PackedAuxOutputs.pack(outputs) if outputs else outputs

    AuxOutputWorkerConnector.process_output = process_output


AUX_OUTPUT_STORE_HEADROOM = 3


def monkey_patch_aux_output_store():
    """Size the routed-experts store above the KV cache.

    Referenced rows are never evicted. With a KV connector the scheduler retains rows for up to twice the KV
    cache's blocks (vllm-project/vllm#62591), and running requests reference up to one more KV cache of blocks
    they have not finished, so a smaller store grows by copying its whole arena on the engine path. The worker
    builds it at ``AUX_OUTPUT_STORE_HEADROOM`` times vLLM's size instead (anonymous mmap: unused slots cost no
    memory).
    """
    from vllm.distributed.aux_output_connector import worker as aux_worker
    from vllm.distributed.aux_output_connector.store import BlockObjectStore

    class _RoomyBlockObjectStore(BlockObjectStore):
        def __init__(self, *, max_bytes: int, object_nbytes: int):
            super().__init__(max_bytes=AUX_OUTPUT_STORE_HEADROOM * max_bytes, object_nbytes=object_nbytes)

    aux_worker.BlockObjectStore = _RoomyBlockObjectStore


def monkey_patch_kv_xfer_finished_tolerate_freed():
    """Tolerate KV-transfer finish notifications for already-freed requests.

    In disaggregated P/D (NIXL, optionally + a KV store connector) a request can
    be finished — most often ``FINISHED_ABORTED`` from a cancelled rollout, a
    client disconnect, or a request timeout — while it still has in-flight KV
    transfers. When such a request's ``finished_recving`` and ``finished_sending``
    both land in the same ``Scheduler.update_from_output`` step, the stock
    ``_update_from_kv_xfer_finished`` frees it in the recving branch
    (``_free_blocks`` -> ``del self.requests[req_id]``) and then the sending
    branch hits ``assert req_id in self.requests`` and kills the EngineCore. On a
    DP deployment that one death cascades to every rank via the gloo finish-state
    all-reduce, taking down the whole inference pool.

    The trigger is the abort itself, not weight-update pause/resume: it reproduces
    during normal stepping whenever an aborted request's recv and send complete in
    the same step (observed with zero orchestrator cancellations, driven only by
    incidental client-side aborts). Skip already-freed request ids instead of
    asserting — their blocks are freed either way, so dropping the stale
    notification is safe.

    Upstream issue: https://github.com/vllm-project/vllm/issues/46240
    """
    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.metrics.stats import KV_FETCH_COMPLETED_WAITING
    from vllm.v1.request import RequestStatus

    logger = init_logger("vllm.v1.core.sched.scheduler")

    if getattr(Scheduler._update_from_kv_xfer_finished, "_prime_rl_tolerates_freed", False):
        return

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            # Stale notification for a request freed earlier this step (e.g. an
            # aborted request whose send completion freed it): only its load slot is left.
            if req_id not in self.requests:
                self._kv_transfer_req_ids.discard(req_id)
                self._aborted_kv_loads.discard(req_id)
                continue
            self._kv_transfer_req_ids.discard(req_id)
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
                self._aborted_kv_loads.discard(req_id)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            # See above: the recving branch may have already freed an aborted
            # request whose send also completed this step.
            if req_id not in self.requests:
                continue
            self._free_blocks(self.requests[req_id])

    _update_from_kv_xfer_finished._prime_rl_tolerates_freed = True
    Scheduler._update_from_kv_xfer_finished = _update_from_kv_xfer_finished
    logger.warning("Patched Scheduler._update_from_kv_xfer_finished to tolerate freed (aborted) KV-transfer reqs.")


def monkey_patch_minimax_m2_think_end_passthrough():
    """Keep the literal ``</think>`` in MiniMax-M2 content on tool-calling turns.

    prime-rl serves MiniMax-M2 with ``reasoning=minimax_m2_append_think``, which
    returns content as ``<think>`` + the full completion so think tags round-trip
    through multi-turn re-serialization. vLLM 0.24's minimax_m2 parser engine
    added a ``(CONTENT, THINK_END) -> no-events`` transition that silently
    swallows the ``</think>`` (0.23's regex tool parser passed it through
    untouched), and it also ``.strip()``s content whenever tool calls are
    present. Drop the transition — the engine emits unmatched terminals as plain
    state content — and disable the content strip.
    """
    import dataclasses
    import functools

    from vllm.parser import minimax_m2
    from vllm.parser.engine.parser_engine_config import ParserState

    original_config = minimax_m2.minimax_m2_config

    @functools.cache
    def _patched_config():
        config = original_config()
        transitions = dict(config.transitions)
        del transitions[(ParserState.CONTENT, "THINK_END")]
        return dataclasses.replace(
            config,
            transitions=transitions,
            strip_content_whitespace_with_tools=False,
        )

    minimax_m2.minimax_m2_config = _patched_config


def monkey_patch_aux_output_deferred_head_rows():
    """Serve a deferred routed-experts emission after a mid-block KV load (`prime_rl.inference.vllm.aux_output_pd`)."""
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector

    from prime_rl.inference.vllm import aux_output_pd

    AuxOutputWorkerConnector._commit_output = aux_output_pd._commit_output


def monkey_patch_warn_pd_decode_load_refused():
    """Warn when a P/D decode instance refuses a KV load because the request asks for rows from before its end.

    The prefill instance returns rows ``[start, R)``, where ``R`` stops short of the prompt by the connector's
    prefill backoff, and the decode request asks for rows from ``R`` on (``routed_experts_prompt_start``, set by the
    P/D router), so the decode instance's KV load ends at its emit start and is admitted without rows.
    """
    from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector

    original_cap_external_hit = AuxOutputSchedulerConnector.cap_external_hit
    if getattr(original_cap_external_hit, "_prime_rl_warns_pd_decode", False):
        return

    def cap_external_hit(self, request, num_local, num_external):
        num_admitted = original_cap_external_hit(self, request, num_local, num_external)
        if num_external and not num_admitted and _is_pd_decode_request(request):
            _warn_pd_decode_load_refused(request, num_local + num_external)
        return num_admitted

    cap_external_hit._prime_rl_warns_pd_decode = True
    AuxOutputSchedulerConnector.cap_external_hit = cap_external_hit


_PD_DECODE_LOADS_REFUSED = {"count": 0, "last_warning": -math.inf}


def _warn_pd_decode_load_refused(request, load_end: int) -> None:
    """Warn, at most once a minute, that P/D decode requests recompute their prompt to produce routing rows.

    A decode request's KV load ends where the prefill rows end, and the P/D router starts the decode request's
    routed experts there. A request that asks for rows from an earlier position needs rows this instance does
    not have, so its load is refused and the prompt is recomputed here: the rows stay correct, but the transfer
    is wasted. The likely cause is a router that does not set the decode request's start.
    """
    import time

    from vllm.logger import init_logger

    _PD_DECODE_LOADS_REFUSED["count"] += 1
    now = time.monotonic()
    if now - _PD_DECODE_LOADS_REFUSED["last_warning"] < 60:
        return
    init_logger("vllm.prime_rl.routed_experts").warning(
        f"Refused {_PD_DECODE_LOADS_REFUSED['count']} P/D decode KV load(s) since the last warning (e.g. "
        f"routed_experts_prompt_start {request.sampling_params.routed_experts_prompt_start} before the loaded prompt "
        f"end {load_end}), so this decode instance recomputes the prompt for its routing rows. The router is not "
        "sending routed_experts_prompt_start = prefill start + prefill rows."
    )
    _PD_DECODE_LOADS_REFUSED.update(count=0, last_warning=now)


def _is_pd_decode_request(request) -> bool:
    """A request on a P/D decode instance (NIXL clears ``do_remote_prefill`` once scheduled, not ``remote_engine_id``)."""
    params = request.kv_transfer_params or {}
    return bool(params.get("remote_engine_id")) and not params.get("do_remote_decode")


def _routed_experts_load_limit(request, num_computed_tokens: int, block_size: int) -> int | None:
    """How many tokens past ``num_computed_tokens`` an external KV load may cover under routed-expert capture.

    vLLM keeps routing rows in a local store keyed by block hash, and no connector moves them with
    the KV. vLLM returns rows only from ``routed_experts_prompt_start`` on (the client already holds the
    rows before it, and a P/D decode request starts where the prefill rows end), so a load that stops
    at that block boundary needs none of its rows. Requests resumed after preemption are not bounded:
    they emit rows only from their last token.
    """
    if request.num_output_tokens:
        return None
    prompt_start = request.sampling_params.routed_experts_prompt_start
    return max(0, prompt_start // block_size * block_size - num_computed_tokens)


def monkey_patch_clamp_kv_offload_loads_for_routed_experts():
    """Clamp native (``OffloadingConnector``) and Mooncake KV offload loads with `_routed_experts_load_limit`.

    Multi-turn reloads stay below the next turn's ``routed_experts_prompt_start`` and keep their
    hits; offloaded prefixes past it (first turns, shared prompts) are recomputed.

    The scheduler admits an external hit past the emit start only when this instance retains the routing rows
    of every block in it, and it retains rows for at most twice the GPU KV cache's blocks. A CPU offload tier
    holds far more than that, so without the clamp nearly every multi-turn reload of an evicted prefix would be
    refused and recomputed. A clamped load ends at or before the emit start, so the scheduler admits it whole
    and marks its blocks as having no rows.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import MooncakeStoreConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

    if getattr(OffloadingConnector._max_loadable_tokens, "_prime_rl_routed_experts_clamp", False):
        return

    original_max_loadable_tokens = OffloadingConnector._max_loadable_tokens
    original_get_num_new_matched_tokens = MooncakeStoreConnector.get_num_new_matched_tokens

    def _max_loadable_tokens(self, request, num_computed_tokens):
        bound = original_max_loadable_tokens(self, request, num_computed_tokens)
        if not self._vllm_config.aux_output_config.enable_return_routed_experts:
            return bound
        limit = _routed_experts_load_limit(request, num_computed_tokens, self._vllm_config.cache_config.block_size)
        if limit is None:
            return bound
        return limit if bound is None else min(bound, limit)

    def _get_num_new_matched_tokens(self, request, num_computed_tokens):
        num_tokens, load_async = original_get_num_new_matched_tokens(self, request, num_computed_tokens)
        if not num_tokens or not self._vllm_config.aux_output_config.enable_return_routed_experts:
            return num_tokens, load_async
        scheduler = self.connector_scheduler
        limit = _routed_experts_load_limit(request, num_computed_tokens, scheduler._block_size)
        if limit is None or num_tokens <= limit:
            return num_tokens, load_async
        if limit == 0:
            del scheduler.load_specs[request.request_id]
            return 0, False
        # The new end is a full block inside the hit, stored under its own hash, so the tail-key
        # overrides for the old (possibly partial) end no longer apply.
        load_spec = scheduler.load_specs[request.request_id]
        load_spec.kvpool_cached_tokens = num_computed_tokens + limit
        load_spec.tail_key_boundaries = ()
        return limit, load_async

    _max_loadable_tokens._prime_rl_routed_experts_clamp = True
    OffloadingConnector._max_loadable_tokens = _max_loadable_tokens
    MooncakeStoreConnector.get_num_new_matched_tokens = _get_num_new_matched_tokens


def monkey_patch_strip_routed_experts_from_chat():
    """Drop routed_experts from chat-completions responses.

    routed_experts are only consumed via the serialized ``/generate``
    (serving_tokens) path used for router-replay training, which encodes them as a
    ``{data, shape, start}`` object the PD router can merge. The stock
    chat-completions path instead encodes them as a base64 ``np.save`` *string*,
    which the PD router rejects ("prefill routed_experts must be an object with
    base64 data and shape") and fails every eval rollout (evals go through chat
    completions). ``enable_return_routed_experts`` is a server-wide model-config
    flag with no per-request toggle, so strip the field on the chat path here.
    """
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.logger import init_logger

    logger = init_logger(__name__)

    if getattr(OpenAIServingChat.chat_completion_full_generator, "_prime_rl_strips_routed_experts", False):
        return

    _original = OpenAIServingChat.chat_completion_full_generator

    async def _strip(result_generator):
        async for res in result_generator:
            for output in res.outputs:
                output.routed_experts = None
            yield res

    async def _patched(self, request, result_generator, *args, **kwargs):
        return await _original(self, request, _strip(result_generator), *args, **kwargs)

    _patched._prime_rl_strips_routed_experts = True
    OpenAIServingChat.chat_completion_full_generator = _patched
    logger.info(
        "Stripped routed_experts from chat-completions responses (PD router merges only the /generate object form)."
    )


def monkey_patch_skip_prompt_routing_for_chat():
    """Start chat requests' routed experts at the end of the prompt.

    Chat responses drop routed_experts (``monkey_patch_strip_routed_experts_from_chat``), but with
    ``enable_return_routed_experts`` the engine still materializes every prompt's routing rows and
    ships them to the API server each turn: about 258 B per token, so tens of MB for a long eval
    prompt that is thrown away. Setting ``routed_experts_prompt_start`` to the prompt length keeps
    only the completion's rows. A request that sets its own start keeps it.
    """
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.logger import init_logger
    from vllm.sampling_params import SamplingParams

    if getattr(OpenAIServingChat._log_inputs, "_prime_rl_skips_prompt_routing", False):
        return
    original_log_inputs = OpenAIServingChat._log_inputs

    # The chat route calls _log_inputs right after it builds each prompt's SamplingParams, with the rendered prompt.
    def _log_inputs(self, request_id, inputs, params, lora_request):
        if isinstance(params, SamplingParams) and params.routed_experts_prompt_start == 0:
            prompt_ids = self._extract_prompt_components(inputs).token_ids
            if prompt_ids is not None:
                params.routed_experts_prompt_start = len(prompt_ids)
        return original_log_inputs(self, request_id, inputs, params, lora_request)

    _log_inputs._prime_rl_skips_prompt_routing = True
    OpenAIServingChat._log_inputs = _log_inputs
    init_logger("vllm.prime_rl.routed_experts").info("Chat requests return routed experts only for their completions.")


def monkey_patch_keep_prefix_cache_across_lora_updates():
    """A running rollout keeps its prefix cache when the policy's LoRA adapter is updated, as with full weights.

    vLLM hashes the adapter's path into every block, so that re-pointing a name at another adapter does not reuse the
    old one's KV. Each policy version is a new path, so an update would drop the cache of every running rollout. The
    orchestrator's ``cache_salt`` already separates the versions: a rollout keeps the salt of the version it started
    with. Requests with a salt therefore hash without the path; those without one keep vLLM's behaviour.
    """
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._gen_lora_extra_hash_keys
    if getattr(original, "_prime_rl_salted", False):
        return

    def _gen_lora_extra_hash_keys(request):
        if request.lora_request and request.cache_salt:
            return [("lora", request.lora_request.lora_name, "")]
        return original(request)

    _gen_lora_extra_hash_keys._prime_rl_salted = True
    kv_cache_utils._gen_lora_extra_hash_keys = _gen_lora_extra_hash_keys


def _patch_qwen35_moe_lora_format():
    """Force Qwen3.5-MoE onto vLLM's 2D per-expert LoRA format.

    vLLM 0.24.0 still defaults ``Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = True``,
    which makes the LoRA loader expect 3D stacked-expert adapters
    (``base_layer.lora_{A,B}.weight`` / ``lora_{A,B}.weight``, experts folded into the
    rank dim; see ``_stack_moe_lora_weights``). Our trainer instead emits the 2D
    per-expert layout (``{expert_id}.gate_proj.lora_A.weight`` ...) from
    ``LoRAGroupedExperts.adapter_state_dict`` -- vLLM only consults that layout
    when ``is_3d_moe_weight`` is False (or ``enable_mixed_moe_lora_format=True``).
    Without this override the adapters fail to load with key/shape mismatches.

    The rest of the old Qwen3.5 LoRA shim (the in_proj_qkvz packed-mapping fix and the
    N-slice ``can_replace_layer`` / ``slice_lora_a`` generalizations for vllm#36372) is
    handled natively by 0.23.0 and was dropped. Remove this too once we either adopt the
    3D stacked save format (like gpt-oss) or start the engine with
    ``enable_mixed_moe_lora_format=True``.
    """
    from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

    Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = False


def _patch_lora_key_prefix():
    """Accept both bare-suffix and fully-qualified expert module names in LoRA adapters.

    vLLM's ``LoRAModel._validate_lora_modules`` accepts an expert module only by its qualified per-expert name
    (``experts.N.down_proj``). Our trainer's 2D per-expert adapters (Qwen3.5-MoE) carry names whose qualified form is
    not in the expected set while the bare suffix (``down_proj``) is; Qwen3-30B-A3B adapters go the other way. Expert
    modules whose bare suffix is expected are accepted here; vLLM checks the rest. Upstream fix
    vllm-project/vllm#38522 was closed unmerged, so this stays.
    """
    from vllm.lora.lora_model import LoRAModel, is_base_embedding_weights, parse_fine_tuned_lora_name

    original = LoRAModel._validate_lora_modules.__func__
    if getattr(original, "_prime_rl_bare_expert_names", False):
        return

    def _validate_lora_modules(cls, module_names, expected_lora_modules, peft_helper, weights_mapper, *args):
        def bare_expert(lora_module: str) -> bool:
            if is_base_embedding_weights(lora_module) or "base_layer" in lora_module:
                return False
            module_name, _ = parse_fine_tuned_lora_name(lora_module, weights_mapper)
            return ".experts" in module_name and module_name.rsplit(".", 1)[-1] in expected_lora_modules

        rest = [name for name in module_names if not bare_expert(name)]
        return original(cls, rest, expected_lora_modules, peft_helper, weights_mapper, *args)

    _validate_lora_modules._prime_rl_bare_expert_names = True
    LoRAModel._validate_lora_modules = classmethod(_validate_lora_modules)


def monkey_patch_lora_on_latent_moe_projections():
    """Apply LoRA on the projections into and out of a latent MoE (Nemotron-H's ``fc1_latent_proj``/``fc2_latent_proj``).

    The MoE runner calls these projections through its own ``routed_input_transform``/``routed_output_transform``. vLLM
    0.35 wraps the runner for LoRA first and then points those names at the wrapped projections on the runner's wrapper,
    not on the runner, whose forward keeps calling the plain projections: an adapter loads, but has no effect on them.
    """
    from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
    from vllm.lora.model_manager import LoRAModelManager

    original = LoRAModelManager._create_lora_modules
    if getattr(original, "_prime_rl_latent_projections", False):
        return

    def _create_lora_modules(self):
        original(self)
        for module in self.model.modules():
            if not isinstance(module, FusedMoEWithLoRA):
                continue
            for name in ("routed_input_transform", "routed_output_transform"):
                if (projection := module._modules.get(name)) is not None:
                    setattr(module.base_layer, name, projection)

    _create_lora_modules._prime_rl_latent_projections = True
    LoRAModelManager._create_lora_modules = _create_lora_modules


def monkey_patch_minimax_m2_for_lora():
    """Patch vLLM's MiniMaxM2 model for LoRA compatibility.

    These patches are only needed when using LoRA with MiniMax M2 but are safe
    to apply unconditionally (verified with non-LoRA runs). We apply them
    unconditionally because the vLLM plugin runs before the vLLM config is
    available, so we can't check if LoRA is enabled.

    Problem 1 — Gate dtype mismatch:
        vLLM's MiniMaxM2MoE creates the gate (router) with params_dtype=float32
        and casts inputs to float32. When LoRA is enabled, vLLM wraps ALL
        ReplicatedLinear layers (including the gate) with LoRA support. Even
        though our adapter has no gate LoRA weights, the LoRA Triton kernel
        still runs for all wrapped layers when any adapter is active — and it
        asserts inputs are float16/bfloat16. Qwen3 MoE doesn't have this
        problem because its gate uses the model dtype.
        Fix: rebuild the gate as GateLinear with a bf16 weight (out_dtype=float32
        keeps fp32 router logits). vLLM 0.24.0's own forward already drops the
        float32 input cast. FusedMoE also has router_logits_dtype=float32, so
        routing precision is preserved inside the expert dispatch.

    Problem 2 — Adapter key naming mismatch:
        PrimeRL saves adapter keys using its internal naming convention
        (mlp.experts.{j}.gate_proj/down_proj/up_proj), which matches Qwen3 MoE
        but not MiniMax M2. vLLM's MiniMax M2 model expects HF-style keys
        (block_sparse_moe.experts.{j}.w1/w2/w3). For full model weights this
        is handled by vLLM's load_weights(), but LoRA adapters are loaded
        through a separate path (LoRAModel.from_local_checkpoint) that doesn't
        have model-specific key translation.
        Fix: set hf_to_vllm_mapper on the model class so vLLM remaps adapter
        keys during LoRA loading. This attribute is only read by _load_adapter
        in the LoRA worker manager — it has no effect without LoRA.
    """
    from vllm.model_executor.models.minimax_m2 import MiniMaxM2ForCausalLM, MiniMaxM2MoE
    from vllm.model_executor.models.utils import WeightsMapper

    # --- Gate dtype fix (only matters with LoRA, safe without) ---
    _original_init = MiniMaxM2MoE.__init__

    def _patched_init(self, config, quant_config=None, prefix=""):
        _original_init(self, config, quant_config, prefix)
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

        # vLLM 0.24.0 builds the gate as GateLinear with a float32 weight; rebuild it
        # with a bf16 weight (model dtype) so the LoRA Triton kernel's float16/bfloat16
        # assertion passes, keeping out_dtype=float32 so router logits stay fp32 (the
        # GateLinear bf16xbf16->fp32 path).
        self.gate = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

    MiniMaxM2MoE.__init__ = _patched_init

    # --- Adapter key remapping (only read by vLLM's LoRA adapter loader) ---
    MiniMaxM2ForCausalLM.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            ".mlp.experts.": ".block_sparse_moe.experts.",
            ".gate_proj.": ".w1.",
            ".down_proj.": ".w2.",
            ".up_proj.": ".w3.",
        },
    )


def monkey_patch_no_moe_lora():
    """This disables LoRA for MoE layers and makes them pick better kernels.

    Otherwise, the oracle will always try to pick TritonExperts.
    For blackwells, we want TRTLLMFlashInfer.
    """
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    original_post_init = FusedMoEConfig.__post_init__

    def _patched__post_init__(self: FusedMoEConfig):
        original_post_init(self)
        # Disable LoRA for MoE layers. `is_lora_enabled` is only read later during
        # kernel selection (modular_kernel / unquantized oracle), never inside
        # `__post_init__`, so flipping it after the original runs is sufficient.
        self.is_lora_enabled = False

    FusedMoEConfig.__post_init__ = _patched__post_init__


def monkey_patch_minimax_m2_named_norm_loaders():
    """INTERIM workaround for a vLLM bug; remove once vLLM's layerwise reload tolerates unnamed weight loaders.

    vLLM's layerwise reload (``reload/layerwise.py``: ``_wrap_parameters_weight_loader`` and
    ``_get_original_loader``) reads ``weight_loader.__name__``, but ``MiniMaxText01RMSNormTP`` installs a
    ``functools.partial``, which has none. Every in-place weight update of MiniMax-M2 (filesystem and
    ModelExpress alike) then fails with ``AttributeError`` before loading anything. Naming the partial after the
    method it binds keeps its call signature unchanged.
    """
    from vllm.model_executor.layers.minimax_rms_norm.rms_norm_tp import MiniMaxText01RMSNormTP

    if getattr(MiniMaxText01RMSNormTP.__init__, "_prime_named_loader", False):
        return
    original_init = MiniMaxText01RMSNormTP.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        loader = getattr(self.weight, "weight_loader", None)
        if loader is not None and not hasattr(loader, "__name__"):
            loader.__name__ = getattr(getattr(loader, "func", None), "__name__", "weight_loader")

    __init__._prime_named_loader = True
    MiniMaxText01RMSNormTP.__init__ = __init__


def monkey_patch_attention_sink_padding():
    """INTERIM workaround for ModelExpress; remove once its capture replays constant writes.

    vLLM pads a rank's attention sinks to the head count its kernel takes and fills the padding with -inf.
    ModelExpress replays the copies a loader makes onto zeros and drops the fill, so a padded sink (DeepSeek-V4 with
    tensor parallelism) would hold 0 there after an update. The kernel's output for the padded heads is unused. One
    rewrite of the whole tensor, computed from the tensor, is part of the replay.
    """
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.model_executor.model_loader import weight_utils

    def load_attention_sink(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        heads, tp_size = loaded_weight.numel(), get_tensor_model_parallel_world_size()
        if heads % tp_size:
            raise ValueError(f"Attention sink heads ({heads}) must be divisible by tp_size ({tp_size})")
        local_heads = heads // tp_size
        start = get_tensor_model_parallel_rank() * local_heads
        weight_utils.default_weight_loader(param[:local_heads], loaded_weight.narrow(0, start, local_heads))
        padding = param.shape[0] - local_heads
        if padding:
            local = param.data.clone()[:local_heads]
            param.data.copy_(torch.nn.functional.pad(local, (0, padding), value=float("-inf")))

    weight_utils.load_attention_sink = load_attention_sink


def monkey_patch_moe_runner_loads_score_correction_bias():
    """INTERIM workaround for a vLLM bug; remove once vLLM's MoE runner loads ``e_score_correction_bias`` itself.

    ``MoERunner.load_weights`` hands every checkpoint name under the runner to ``RoutedExperts.load_weights``,
    which maps expert projections only. A model whose router bias lives solely on the routed experts and whose
    checkpoint stores it under the runner (Laguna: ``mlp.experts.e_score_correction_bias``) therefore never loads
    it, neither at startup nor on a weight update: the engine routes with the bias it was constructed with.
    """
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    if getattr(MoERunner.load_weights, "_prime_loads_bias", False):
        return
    original_load_weights = MoERunner.load_weights
    name = "e_score_correction_bias"

    def load_weights(self, weights):
        bias = self.routed_experts._parameters.get(name)
        if bias is None:
            yield from original_load_weights(self, weights)
            return
        loaded = []

        def experts(weights):
            for weight_name, weight in weights:
                if weight_name == name:
                    getattr(bias, "weight_loader", default_weight_loader)(bias, weight)
                    loaded.append(weight_name)
                else:
                    yield weight_name, weight

        yield from original_load_weights(self, experts(weights))
        if loaded:
            # The router holds the same parameter, and vLLM's startup check knows it by the first name it finds.
            yield from (alias for alias, param in self.named_parameters(remove_duplicate=False) if param is bias)

    load_weights._prime_loads_bias = True
    MoERunner.load_weights = load_weights


def monkey_patch_flashinfer_allreduce_trtllm_fallback():
    """INTERIM workaround for a vLLM bug; remove once upstream fixes FlashInfer TRT-LLM all-reduce on SM100.

    When NVSwitch multicast is unavailable on a single-node B200 host (e.g. ``cuMulticastBindMem`` returns
    ``CUDA_ERROR_ILLEGAL_STATE`` after a fabric-manager desync), vLLM's ``get_fi_ar_workspace`` falls back from
    ``mnnvl`` to ``trtllm``. Two defects in that path corrupt TP=8 generations into NaN logits:

    1. ``FlashInferAllReduce.all_reduce`` passes ``trigger_completion_at_end=num_tokens > PDL_ADVANCE_LAUNCH_TOKENS``
       unconditionally, omitting the one-shot Lamport PDL guard that ``allreduce_rms_fusion.py`` applies so the next
       PDL-launched kernel does not read an uncommitted Lamport buffer.
    2. On SM100+ at TP>=8, the ``trtllm`` fallback still corrupts activations across both CUDA-graph and eager decode
       (and reserves ~4.8 GiB more workspace per GPU). Disallowing the ``trtllm`` fallback on SM100+ at TP>=8 lets
       ``CudaCommunicator`` fall through cleanly to ``CUSTOM``/``PYNCCL`` while keeping healthy hosts on ``mnnvl``.
    """
    import torch.distributed as dist
    from vllm.distributed.device_communicators import flashinfer_all_reduce
    from vllm.platforms import current_platform

    original_resolve = flashinfer_all_reduce._resolve_fi_ar_backend
    if not getattr(original_resolve, "_prime_rl_trtllm_guard", False):

        def _resolve_fi_ar_backend(group):
            backend, allow_trtllm_fallback = original_resolve(group)
            if (
                allow_trtllm_fallback
                and current_platform.has_device_capability(100)
                and dist.get_world_size(group) >= 8
            ):
                allow_trtllm_fallback = False
            return backend, allow_trtllm_fallback

        _resolve_fi_ar_backend._prime_rl_trtllm_guard = True
        flashinfer_all_reduce._resolve_fi_ar_backend = _resolve_fi_ar_backend

    cls = flashinfer_all_reduce.FlashInferAllReduce
    original_all_reduce = cls.all_reduce
    if not getattr(original_all_reduce, "_prime_rl_trtllm_guard", False):

        def all_reduce(self, input_tensor: torch.Tensor) -> torch.Tensor:
            num_tokens, hidden_dim = input_tensor.shape
            workspace = flashinfer_all_reduce.get_fi_ar_workspace(
                world_size=self.world_size,
                rank=self.rank,
                max_token_num=self.max_num_tokens,
                hidden_dim=hidden_dim,
                dtype=input_tensor.dtype,
                group=self.group,
            )
            return flashinfer_all_reduce.flashinfer_comm.allreduce_fusion(
                input=input_tensor,
                workspace=workspace,
                pattern=flashinfer_all_reduce.flashinfer_comm.AllReduceFusionPattern.kAllReduce,
                launch_with_pdl=True,
                trigger_completion_at_end=(getattr(workspace, "backend", None) == "trtllm")
                or num_tokens > flashinfer_all_reduce.PDL_ADVANCE_LAUNCH_TOKENS,
            )

        all_reduce._prime_rl_trtllm_guard = True
        cls.all_reduce = all_reduce


def _patch_fi1s_cutedsl() -> None:
    """Allow FlashInfer CuteDSL SM90 MoE experts with the flashinfer_nvlink_one_sided all2all backend."""
    try:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
            FlashInferCuteDSLSm90Experts,
        )
    except ImportError:
        return

    orig = FlashInferCuteDSLSm90Experts._supports_parallel_config

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return orig(moe_parallel_config) or moe_parallel_config.use_fi_nvl_one_sided_kernels

    FlashInferCuteDSLSm90Experts._supports_parallel_config = _supports_parallel_config


def _patch_qwen4_mtp_aux_output() -> None:
    """Clear aux_output_config on Qwen4 MTP draft VllmConfig so MTP works with enable_return_routed_experts (R3)."""
    try:
        import vllm.models.qwen4_exp.nvidia.mtp as q4_mtp
        from vllm.config import AuxOutputConfig
        from vllm.config.utils import replace as vllm_replace
    except ImportError:
        return

    orig = q4_mtp._make_draft_vllm_config
    if getattr(orig, "_prime_rl_aux_patched", False):
        return

    def _patched(vllm_config, *args, **kwargs):
        if (
            getattr(vllm_config, "aux_output_config", None) is not None
            and vllm_config.aux_output_config.enable_return_routed_experts
        ):
            vllm_config = vllm_replace(vllm_config, aux_output_config=AuxOutputConfig())
        return orig(vllm_config, *args, **kwargs)

    _patched._prime_rl_aux_patched = True
    q4_mtp._make_draft_vllm_config = _patched


def monkey_patch_trtllm_bf16_swiglu_clamp():
    """INTERIM workaround for a vLLM bug; remove once vLLM's BF16 TRTLLM experts forward ``swiglu_limit`` for SiLU.

    ``TrtLlmBf16ExpertsBase`` passes the SwiGLU clamp to FlashInfer only for ``SWIGLUSTEP``. The unquantized experts of
    GLM-5.3 and DeepSeek-V4 are ``SILU`` with a ``swiglu_limit``, so on SM100, where vLLM picks this backend by
    default, they silently run without the clamp. vLLM's other backends apply it.

    ``TrtLlmBf16LoRAExperts``, which vLLM picks for MoE LoRA on SM100, drops the clamp too. It raises for such
    experts instead of running without it.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import TrtLlmBf16ExpertsBase
    from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import TrtLlmBf16LoRAExperts

    original_init = TrtLlmBf16ExpertsBase.__init__
    if getattr(original_init, "_prime_rl_swiglu_clamp", False):
        return

    def __init__(self, moe_config, quant_config):
        original_init(self, moe_config, quant_config)
        if moe_config.activation == MoEActivation.SILU and moe_config.swiglu_limit is not None:
            self.gemm1_activation_params["gemm1_clamp_limit"] = torch.full(
                (self.local_num_experts,),
                float(moe_config.swiglu_limit),
                dtype=torch.float32,
                device=moe_config.device,
            )

    __init__._prime_rl_swiglu_clamp = True
    TrtLlmBf16ExpertsBase.__init__ = __init__

    original_lora_init = TrtLlmBf16LoRAExperts.__init__

    def lora_init(self, moe_config, quant_config):
        if moe_config.activation == MoEActivation.SILU and moe_config.swiglu_limit is not None:
            raise NotImplementedError(
                "vLLM's BF16 TRTLLM MoE LoRA experts drop swiglu_limit; set lora_target_modules without expert modules"
            )
        original_lora_init(self, moe_config, quant_config)

    TrtLlmBf16LoRAExperts.__init__ = lora_init
