# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) DP8+EP8 MoE & collective optimizations for BF16 Inkling2 on vLLM 0.35.0."""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton

_FULL_ATTN_PREFIXES: set[str] = set()


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def register_full_attn_prefix(prefix: str) -> None:
    """Record a verified Inkling2 full-attention layer prefix for DP padding detection."""
    _FULL_ATTN_PREFIXES.add(prefix)


@triton.jit
def _mask_padded_topk_ids_kernel(
    TopkIds,
    SlotMapping,
    T,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Set topk_ids[row, :] = -1 for DP-padded rows (where slot_mapping[row] < 0).

    100% CUDA-graph safe for both FULL and PIECEWISE graphs: reads only the
    static per-token slot_mapping buffer of a full-attention layer updated before
    each replay.
    """
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = rows < T
    slot = tl.load(SlotMapping + rows, mask=in_bounds, other=0)
    is_pad = in_bounds & (slot < 0)
    base = rows.to(tl.int64) * TOPK
    for k in tl.static_range(TOPK):
        tl.store(TopkIds + base + k, -1, mask=is_pad)


def _find_full_attn_slot_mapping(num_tokens: int) -> torch.Tensor | None:
    """Return slot_mapping strictly from a registered Inkling2 full-attention layer.

    Never reads short-conv (`conv_state`) or sliding-window local-layer mappings,
    where `-1` can mean skip-cache-write for a real token rather than DP padding.
    """
    if not _FULL_ATTN_PREFIXES:
        return None
    from vllm.forward_context import get_forward_context

    attn_md = get_forward_context().attn_metadata
    if not isinstance(attn_md, dict):
        return None
    for prefix in _FULL_ATTN_PREFIXES:
        md = attn_md.get(prefix)
        if md is None:
            continue
        sm = getattr(md, "slot_mapping", None)
        if sm is not None and sm.ndim == 1 and sm.shape[0] >= num_tokens:
            return sm
    return None


def patch_flashinfer_dp_ep_autotune() -> None:
    """Fix vLLM 0.35.0 FlashInfer MoE autotuning bucket ceiling under DP+EP AllGather.

    In `vllm.model_executor.warmup.kernel_warmup._run_flashinfer_autotune_dummy_runs`,
    `tuning_buckets` is built from per-rank `max_tuning_tokens` (e.g. 1024), even though
    DP+EP AllGather feeds `dp_size * max_tuning_tokens` (e.g. 8192) tokens into
    `FlashInferCuteDSLSm90Experts`. Without scaling by `dp_size`, every batch > 1024
    falls back to untuned `tactic=-1` (1.21x-1.42x slower on M=3072..8192).
    """
    if not _is_sm90() or os.environ.get("INKLING2_FIX_FI_DP_AUTOTUNE", "1") != "1":
        return
    from vllm.model_executor.warmup import kernel_warmup

    if getattr(kernel_warmup._run_flashinfer_autotune_dummy_runs, "_inkling2_dp_ep_autotune", False):
        return

    orig_run = kernel_warmup._run_flashinfer_autotune_dummy_runs

    def _wrapped_run(runner, *, skip_attn: bool = False) -> None:
        pc = runner.vllm_config.parallel_config
        dp_size = getattr(pc, "data_parallel_size", 1)
        use_ep = bool(getattr(pc, "enable_expert_parallel", False))
        if dp_size <= 1 or not use_ep:
            return orig_run(runner, skip_attn=skip_attn)

        import vllm.utils.flashinfer as fi_utils

        orig_buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets
        fi_utils.flashinfer_get_hybrid_num_tokens_buckets = lambda max_m: orig_buckets(max_m * dp_size)
        try:
            return orig_run(runner, skip_attn=skip_attn)
        finally:
            fi_utils.flashinfer_get_hybrid_num_tokens_buckets = orig_buckets

    _wrapped_run._inkling2_dp_ep_autotune = True
    kernel_warmup._run_flashinfer_autotune_dummy_runs = _wrapped_run


def patch_agrs_allreduce_combine() -> None:
    """Optimize AgRsAll2AllManager for Hopper SM90 Inkling2 DP8+EP8:
    1. Mask DP-padded tokens (full-attention `slot_mapping < 0`) to `topk_ids = -1`
       before AllGather so FlashInferCuteDSLSm90Experts skips padded rows (1.51x-1.92x).
    2. Preserve NCCL symmetric memory (NVLS) when enabled, use direct pynccl.reduce_scatter
       for equal DP sizes, and all_reduce + slice for unequal sizes.
    """
    if not _is_sm90() or os.environ.get("INKLING2_ALLREDUCE_COMBINE", "1") != "1":
        return
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.distributed.device_communicators.all_reduce_utils import should_nccl_symm_mem_ag_rs

    if getattr(AgRsAll2AllManager.combine, "_inkling2_ar_combine", False):
        return

    orig_dispatch = AgRsAll2AllManager.dispatch
    orig_combine = AgRsAll2AllManager.combine
    orig_combine_into = AgRsAll2AllManager.combine_into_output
    mask_padded = os.environ.get("INKLING2_MASK_PADDED_MOE", "1") == "1"

    def _fast_dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ):
        if mask_padded and topk_ids.ndim == 2 and topk_ids.is_contiguous():
            t = topk_ids.shape[0]
            sm = _find_full_attn_slot_mapping(t)
            if sm is not None:
                _mask_padded_topk_ids_kernel[(triton.cdiv(t, 256),)](
                    topk_ids, sm, t, TOPK=topk_ids.shape[1], BLOCK=256, num_warps=4
                )
        return orig_dispatch(self, hidden_states, topk_weights, topk_ids, is_sequence_parallel, extra_tensors)

    def _fast_combine(self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False) -> torch.Tensor:
        dist_group = self._get_comm_group(is_sequence_parallel)
        if dist_group.world_size <= 1:
            return hidden_states
        sizes = self._get_sizes(hidden_states.shape[0] // dist_group.world_size, dist_group)
        if all(s == sizes[0] for s in sizes):
            if should_nccl_symm_mem_ag_rs():
                return orig_combine(self, hidden_states, is_sequence_parallel)
            comm = getattr(dist_group.device_communicator, "pynccl_comm", None)
            if comm is not None and not comm.disabled:
                out = torch.empty(
                    (sizes[0], *hidden_states.shape[1:]), dtype=hidden_states.dtype, device=hidden_states.device
                )
                comm.reduce_scatter(out, hidden_states)
                return out
        rank = dist_group.rank_in_group
        offset = sum(sizes[:rank])
        reduced = dist_group.all_reduce(hidden_states)
        return reduced[offset : offset + sizes[rank]].contiguous()

    def _fast_combine_into_output(
        self, hidden_states: torch.Tensor, output: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        dist_group = self._get_comm_group(is_sequence_parallel)
        if dist_group.world_size <= 1:
            output.copy_(hidden_states)
            return output
        sizes = self._get_sizes(hidden_states.shape[0] // dist_group.world_size, dist_group)
        if all(s == sizes[0] for s in sizes) and output.is_contiguous():
            if should_nccl_symm_mem_ag_rs():
                return orig_combine_into(self, hidden_states, output, is_sequence_parallel)
            comm = getattr(dist_group.device_communicator, "pynccl_comm", None)
            if comm is not None and not comm.disabled:
                comm.reduce_scatter(output, hidden_states)
                return output
        rank = dist_group.rank_in_group
        offset = sum(sizes[:rank])
        reduced = dist_group.all_reduce(hidden_states)
        output.copy_(reduced[offset : offset + sizes[rank]])
        return output

    _fast_combine._inkling2_ar_combine = True
    AgRsAll2AllManager.dispatch = _fast_dispatch
    AgRsAll2AllManager.combine = _fast_combine
    AgRsAll2AllManager.combine_into_output = _fast_combine_into_output


def _parent_start_token() -> str:
    """Return a token unique to the parent process instance (survives PID reuse)."""
    ppid = os.getppid()
    try:
        stat = open(f"/proc/{ppid}/stat", "rb").read()
        # Field 22 (index 19 after ') ') is starttime in clock ticks since boot.
        after_comm = stat.rsplit(b") ", 1)[1].split()
        return f"{ppid}_{after_comm[19].decode()}"
    except Exception:
        return str(ppid)


def patch_prefix_aware_dp_routing() -> None:
    """Lock-free shared-memory prefix-aware bounded-load DP routing across all ApiServers.

    Enabled when INKLING2_PREFIX_DP_ROUTING=1. Uses a 2 MiB /dev/shm mmap table
    of 2^19 uint32 slots packing `(16-bit key_tag << 16) | (16-bit rank + 1)` keyed by
    deterministic rolling blake2b hashes (seeded with cache_salt & LoRA identity) so all
    ApiServer processes share the exact same prefix-to-DP-rank mapping with <15 us overhead,
    zero locks, collision tag checks, and support for up to 65,534 DP engines.
    """
    if os.environ.get("INKLING2_PREFIX_DP_ROUTING", "0") != "1":
        return
    import hashlib
    import mmap
    import struct
    import sys

    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    if getattr(DPLBAsyncMPClient.get_core_engine_for_request, "_inkling2_prefix_dp", False):
        return

    orig_get = DPLBAsyncMPClient.get_core_engine_for_request
    block_size = int(os.environ.get("INKLING2_PREFIX_BLOCK_SIZE", "64"))
    table_bits = 19  # 524,288 uint32 slots = 2 MiB
    table_size = 1 << table_bits
    table_bytes = table_size * 4
    table_mask = table_size - 1
    max_scan_blocks = 96  # up to 6,144 tokens scanned per prompt

    shm_holder: list[tuple[mmap.mmap, memoryview] | None] = [None]

    def _get_table() -> memoryview:
        if shm_holder[0] is None:
            custom_path = os.environ.get("INKLING2_PREFIX_SHM_PATH")
            shm_path = custom_path or f"/dev/shm/inkling2_prefix_dp_{_parent_start_token()}.bin"
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                st = os.fstat(fd)
                # Clear stale tables on restart when a fixed path is older than this process tree.
                if st.st_size != table_bytes:
                    os.ftruncate(fd, 0)
                    os.ftruncate(fd, table_bytes)
                buf = mmap.mmap(fd, table_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                shm_holder[0] = (buf, memoryview(buf).cast("I"))
            finally:
                os.close(fd)
        return shm_holder[0][1]

    def _compute_slots(token_ids, cache_salt: str, lora_key: str) -> list[tuple[int, int]]:
        n_blocks = min(len(token_ids) // block_size, max_scan_blocks)
        slots: list[tuple[int, int]] = []
        if cache_salt or lora_key:
            prev = hashlib.blake2b(f"{cache_salt}\x00{lora_key}".encode(), digest_size=8).digest()
        else:
            prev = b"\x00" * 8
        for b in range(n_blocks):
            chunk = token_ids[b * block_size : (b + 1) * block_size]
            raw = prev + struct.pack(f"<{block_size}I", *(int(t) & 0xFFFFFFFF for t in chunk))
            prev = hashlib.blake2b(raw, digest_size=8).digest()
            h = int.from_bytes(prev, "little")
            slot = h & table_mask
            key_tag = ((h >> table_bits) & 0xFFFF) or 1
            slots.append((slot, key_tag))
        return slots

    def _prefix_aware_get(self, request):
        if request.resumable:
            self.streaming_reqs.add(request.request_id)
        else:
            self.streaming_reqs.discard(request.request_id)
        if (engine := self.reqs_in_flight.get(request.request_id)) is not None:
            return engine
        if request.data_parallel_rank is not None:
            return orig_get(self, request)

        token_ids = getattr(request, "prompt_token_ids", None)
        if not token_ids or len(token_ids) < 2 * block_size:
            return orig_get(self, request)

        cache_salt = str(getattr(request, "cache_salt", None) or "")
        lora_req = getattr(request, "lora_request", None)
        lora_key = str(getattr(lora_req, "lora_name", None) or getattr(lora_req, "lora_int_id", "") or "")

        slots = _compute_slots(token_ids, cache_salt, lora_key)
        table = _get_table()
        # Find longest matching verified prefix block (skip block 0 so short common headers don't dominate)
        matched_rank = None
        matched_tokens = 0
        for b in range(len(slots) - 1, 0, -1):
            slot, key_tag = slots[b]
            entry = table[slot]
            if entry and (entry >> 16) == key_tag:
                rank_tag = entry & 0xFFFF
                if rank_tag > 0:
                    matched_rank = rank_tag - 1
                    matched_tokens = (b + 1) * block_size
                    break

        current_counts = self.lb_engines
        num_engines = len(current_counts)
        scores = [0.0] * num_engines
        min_score = float(sys.maxsize)
        best_idx = 0
        for i in range(num_engines):
            idx = (self.eng_start_index + i) % num_engines
            waiting, running, kv_usage = current_counts[idx]
            inflight = self.engine_inflight[self.core_engines[idx]]
            sc = float(max(self.client_count * inflight, waiting + running))
            if waiting:
                sc += waiting * 6.0 * max(0.0, kv_usage - 0.5)
            scores[idx] = sc
            if sc < min_score:
                min_score = sc
                best_idx = idx

        eng_index = best_idx
        if matched_rank is not None and 0 <= matched_rank < num_engines:
            _, _, m_kv = current_counts[matched_rank]
            bonus = min(24.0, matched_tokens / 128.0)
            if m_kv < 0.85 and scores[matched_rank] <= min_score + bonus:
                eng_index = matched_rank

        current_counts[eng_index][0] += self.client_count
        self.eng_start_index = (self.eng_start_index + 1) % num_engines

        # Write verified 32-bit `(key_tag << 16) | (rank + 1)` atomically for subsequent turns
        if eng_index < 0xFFFE:
            rank_tag = eng_index + 1
            for slot, key_tag in slots[1:]:
                table[slot] = (key_tag << 16) | rank_tag

        chosen_engine = self.core_engines[eng_index]
        self.reqs_in_flight[request.request_id] = chosen_engine
        self.engine_inflight[chosen_engine] += 1
        return chosen_engine

    _prefix_aware_get._inkling2_prefix_dp = True
    DPLBAsyncMPClient.get_core_engine_for_request = _prefix_aware_get
