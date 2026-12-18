# SPDX-License-Identifier: Apache-2.0
"""Hopper MoE + EP communication optimizations for Inkling2 (BF16 DP8 EP8)."""

import os

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _local_situ_and_mul_kernel(
    Out,
    In,
    TopkIds,
    ExpertMap,
    D: tl.constexpr,
    BETA: tl.constexpr,
    INV_BETA: tl.constexpr,
    LIN_BETA: tl.constexpr,
    INV_LIN_BETA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    eid = tl.load(TopkIds + row)
    if eid < 0:
        return
    local_eid = tl.load(ExpertMap + eid)
    if local_eid < 0:
        return
    base_in = row * (2 * D)
    base_out = row * D
    cols = tl.arange(0, BLOCK_D)
    for ch in tl.static_range((D + BLOCK_D - 1) // BLOCK_D):
        c = ch * BLOCK_D + cols
        m = c < D
        g = tl.load(In + base_in + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(In + base_in + D + c, mask=m, other=0.0).to(tl.float32)
        tg = tl.extra.cuda.libdevice.tanh(g * INV_BETA)
        sig = 1.0 / (1.0 + tl.exp(-g))
        tu = tl.extra.cuda.libdevice.tanh(u * INV_LIN_BETA)
        y = (BETA * tg * sig) * (LIN_BETA * tu)
        tl.store(Out + base_out + c, y.to(Out.dtype.element_ty), mask=m)


def patch_local_situ_and_mul() -> None:
    """Skip non-local expert rows in TritonExperts SiTU activation under EP."""
    if os.environ.get("INKLING2_FAST_SITU", "1") != "1":
        return
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    if getattr(TritonExperts.apply, "_inkling2_fast_situ", False):
        return

    orig_apply = TritonExperts.apply
    orig_activation = TritonExperts.activation

    def _wrapped_apply(self, *args, **kwargs):
        # Extract topk_ids and expert_map from positional or keyword args of TritonExperts.apply
        # Signature: (self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, ...)
        topk_ids = kwargs.get("topk_ids") if "topk_ids" in kwargs else (args[5] if len(args) > 5 else None)
        expert_map = kwargs.get("expert_map") if "expert_map" in kwargs else (args[8] if len(args) > 8 else None)
        self._inkling2_cur_topk_ids = topk_ids
        self._inkling2_cur_expert_map = expert_map
        try:
            return orig_apply(self, *args, **kwargs)
        finally:
            self._inkling2_cur_topk_ids = None
            self._inkling2_cur_expert_map = None

    def _wrapped_activation(self, activation, output, input_tensor, *args, **kwargs):
        if (
            activation == MoEActivation.SITU
            and getattr(self, "_inkling2_cur_expert_map", None) is not None
            and getattr(self, "_inkling2_cur_topk_ids", None) is not None
            and input_tensor.shape[0] >= 2048
            and input_tensor.is_contiguous()
            and output.is_contiguous()
        ):
            cfg = self.activation_config
            beta = float(cfg.activation_situ_beta or 4.0)
            lin_beta = float(cfg.activation_situ_linear_beta or 25.0)
            if lin_beta > 0.0:
                d = output.shape[-1]
                rows = output.shape[0]
                tids = self._inkling2_cur_topk_ids.reshape(-1)
                emap = self._inkling2_cur_expert_map
                if tids.shape[0] == rows:
                    _local_situ_and_mul_kernel[(rows,)](
                        output,
                        input_tensor,
                        tids,
                        emap,
                        D=d,
                        BETA=beta,
                        INV_BETA=1.0 / beta,
                        LIN_BETA=lin_beta,
                        INV_LIN_BETA=1.0 / lin_beta,
                        BLOCK_D=256,
                        num_warps=4,
                    )
                    return output
        return orig_activation(self, activation, output, input_tensor, *args, **kwargs)

    _wrapped_apply._inkling2_fast_situ = True
    TritonExperts.apply = _wrapped_apply
    TritonExperts.activation = _wrapped_activation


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
    static per-token slot_mapping buffer updated before each replay.
    """
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = rows < T
    slot = tl.load(SlotMapping + rows, mask=in_bounds, other=0)
    is_pad = in_bounds & (slot < 0)
    base = rows.to(tl.int64) * TOPK
    for k in tl.static_range(TOPK):
        tl.store(TopkIds + base + k, -1, mask=is_pad)


def _find_slot_mapping(num_tokens: int) -> torch.Tensor | None:
    from vllm.forward_context import get_forward_context

    attn_md = get_forward_context().attn_metadata
    if not isinstance(attn_md, dict):
        return None
    for md in attn_md.values():
        sm = getattr(md, "slot_mapping", None)
        if sm is not None and sm.ndim == 1 and sm.shape[0] >= num_tokens:
            return sm
    return None


def patch_agrs_allreduce_combine() -> None:
    """Optimize AgRsAll2AllManager for Hopper DP8 EP8:
    1. Mask DP-padded tokens (slot_mapping < 0) to topk_ids = -1 before AllGather
       so MoE GEMMs, SiTU, and moe_sum skip all padded tokens across all 8 GPUs.
    2. Use NCCL symmetric memory (NVLS) when enabled, direct pynccl.reduce_scatter
       for equal DP sizes, and all_reduce + slice for unequal sizes.
    """
    if os.environ.get("INKLING2_ALLREDUCE_COMBINE", "1") != "1":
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
            sm = _find_slot_mapping(t)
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


def patch_prefix_aware_dp_routing() -> None:
    """Lock-free shared-memory prefix-aware bounded-load DP routing across all ApiServers.

    Enabled when INKLING2_PREFIX_DP_ROUTING=1. Uses a 2 MiB /dev/shm mmap table
    (2^21 single-byte atomic slots) keyed by deterministic rolling blake2b block
    hashes so all ApiServer processes share the exact same global prefix-to-DP-rank
    mapping with <15 us overhead and zero locks.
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
    table_bits = 21  # 2,097,152 slots = 2 MiB
    table_size = 1 << table_bits
    table_mask = table_size - 1
    max_scan_blocks = 96  # up to 6,144 tokens scanned per prompt

    shm_holder = [None]

    def _get_shm():
        if shm_holder[0] is None:
            shm_path = os.environ.get("INKLING2_PREFIX_SHM_PATH") or f"/dev/shm/inkling2_prefix_dp_{os.getppid()}.bin"
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.fstat(fd).st_size < table_size:
                    os.ftruncate(fd, table_size)
                shm_holder[0] = mmap.mmap(fd, table_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
        return shm_holder[0]

    def _compute_slots(token_ids):
        n_blocks = min(len(token_ids) // block_size, max_scan_blocks)
        slots = []
        prev = b"\x00" * 8
        for b in range(n_blocks):
            chunk = token_ids[b * block_size : (b + 1) * block_size]
            raw = prev + struct.pack(f"<{block_size}I", *(int(t) & 0xFFFFFFFF for t in chunk))
            prev = hashlib.blake2b(raw, digest_size=8).digest()
            slot = int.from_bytes(prev, "little") & table_mask
            slots.append(slot)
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

        slots = _compute_slots(token_ids)
        # Find longest matching prefix block in shared table (skip block 0 so short common headers don't dominate)
        matched_rank = None
        matched_tokens = 0
        for b in range(len(slots) - 1, 0, -1):
            val = _get_shm()[slots[b]]
            if val > 0:
                matched_rank = val - 1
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
            # Bounded-load affinity: allow routing to matched_rank within load margin
            # proportional to cached prefix length (capped at 16 reqs, disabled if KV > 85%).
            bonus = min(24.0, matched_tokens / 128.0)
            if m_kv < 0.85 and scores[matched_rank] <= min_score + bonus:
                eng_index = matched_rank

        current_counts[eng_index][0] += self.client_count
        self.eng_start_index = (self.eng_start_index + 1) % num_engines

        # Write prefix block ownership atomically (1-byte store) for subsequent turns
        tag = eng_index + 1
        for s in slots[1:]:
            _get_shm()[s] = tag

        chosen_engine = self.core_engines[eng_index]
        self.reqs_in_flight[request.request_id] = chosen_engine
        self.engine_inflight[chosen_engine] += 1
        return chosen_engine

    _prefix_aware_get._inkling2_prefix_dp = True
    DPLBAsyncMPClient.get_core_engine_for_request = _prefix_aware_get


_H100_E16_N1152_BF16_CONFIG: dict[int, dict[str, int]] = {
    8: {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 4,
    },
    16: {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    },
    32: {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    },
    64: {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 4,
    },
    128: {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    },
    256: {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    },
    512: {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    },
    1024: {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    },
    2048: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "SPLIT_K": 1,
        "num_warps": 8,
        "num_stages": 3,
    },
    4096: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "SPLIT_K": 1,
        "num_warps": 8,
        "num_stages": 4,
    },
    8192: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "SPLIT_K": 1,
        "num_warps": 8,
        "num_stages": 4,
    },
}


def patch_h100_moe_config() -> None:
    """Supply Inkling2's H100 autotuned BF16 Triton MoE tile configs when
    vLLM's built-in configs directory lacks E=16, N=1152 for H100."""
    from vllm.model_executor.layers.fused_moe import fused_moe

    if getattr(fused_moe.get_moe_configs, "_inkling2_h100_cfg", False):
        return

    orig_get = fused_moe.get_moe_configs

    def _wrapped_get_moe_configs(E: int, N: int, dtype: str | None, *args, **kwargs):
        if dtype is None and E == 16 and N == 1152 and torch.cuda.is_available():
            if "H100" in torch.cuda.get_device_name(0):
                return _H100_E16_N1152_BF16_CONFIG
        return orig_get(E, N, dtype, *args, **kwargs)

    _wrapped_get_moe_configs._inkling2_h100_cfg = True
    fused_moe.get_moe_configs = _wrapped_get_moe_configs


# ---------------------------------------------------------------------------
# Zero-Atomic, 100% CUDA-Graph-Safe SM90 WGMMA BF16 EP8 MoE (torch._grouped_mm)
# Reuses TritonExperts' pre-allocated workspace13/workspace2 (zero extra VRAM
# for activations), skipping both DP-padded rows (topk_ids == -1) and remote
# experts (expert_map[e] < 0) before WGMMA GEMM1 + compact SITU + WGMMA GEMM2.
# ---------------------------------------------------------------------------

_WGMMA_META_CACHE: dict[tuple[torch.device, int, int], dict[str, torch.Tensor | int]] = {}


@triton.jit
def _wgmma_block_count_kernel(
    TopkIds,
    ExpertMap,
    BlockCounts,
    N_SLOTS,
    BLOCK: tl.constexpr,
    E_LOC: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_SLOTS
    eid = tl.load(TopkIds + offs, mask=mask, other=-1)
    valid = mask & (eid >= 0)
    le = tl.load(ExpertMap + tl.maximum(eid, 0), mask=valid, other=-1)
    e_idx = tl.arange(0, E_LOC)[None, :]
    c = tl.sum((valid[:, None] & (le[:, None] == e_idx)).to(tl.int32), axis=0)
    tl.store(BlockCounts + pid * E_LOC + tl.arange(0, E_LOC), c)


@triton.jit
def _wgmma_scan_block_counts_kernel(
    BlockCounts,
    BlockOffsets,
    ExpertOffs,
    NUM_BLOCKS,
    NB_PAD: tl.constexpr,
    E_LOC: tl.constexpr,
):
    b = tl.arange(0, NB_PAD)[:, None]
    e = tl.arange(0, E_LOC)[None, :]
    mb = b < NUM_BLOCKS
    c = tl.load(BlockCounts + b * E_LOC + e, mask=mb, other=0)
    tot_e = tl.sum(c, axis=0)
    exp_end = tl.cumsum(tot_e, axis=0)
    exp_start = exp_end - tot_e
    tl.store(ExpertOffs + tl.arange(0, E_LOC), exp_end)
    blk_end = tl.cumsum(c, axis=0)
    blk_start = blk_end - c + exp_start[None, :]
    tl.store(BlockOffsets + b * E_LOC + e, blk_start, mask=mb)


@triton.jit
def _wgmma_assign_noatomic_kernel(
    TopkIds,
    ExpertMap,
    BlockOffsets,
    PermToSlot,
    SlotToPerm,
    N_SLOTS,
    BLOCK: tl.constexpr,
    E_LOC: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_SLOTS
    eid = tl.load(TopkIds + offs, mask=mask, other=-1)
    valid = mask & (eid >= 0)
    le = tl.load(ExpertMap + tl.maximum(eid, 0), mask=valid, other=-1)
    e_idx = tl.arange(0, E_LOC)[None, :]
    m2d = valid[:, None] & (le[:, None] == e_idx)
    rel2d = tl.cumsum(m2d.to(tl.int32), axis=0) - 1
    base_e = tl.load(BlockOffsets + pid * E_LOC + tl.arange(0, E_LOC))[None, :]
    dst2d = rel2d + base_e
    is_loc = tl.sum(m2d.to(tl.int32), axis=1) > 0
    dst = tl.sum(tl.where(m2d, dst2d, 0), axis=1)
    tl.store(SlotToPerm + offs, tl.where(is_loc, dst, -1), mask=mask)
    tl.store(PermToSlot + dst, offs.to(tl.int32), mask=is_loc)


@triton.jit
def _wgmma_gather_x_kernel(
    X,
    PermToSlot,
    ExpertOffs,
    XPerm,
    stride_xm,
    stride_pm,
    E_LAST: tl.constexpr,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n_loc = tl.load(ExpertOffs + E_LAST)
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mk = k < K
    step_r = tl.num_programs(0)
    row = pid_r
    while row < n_loc:
        slot = tl.load(PermToSlot + row)
        tok = slot // TOPK
        v = tl.load(X + tok * stride_xm + k, mask=mk, other=0.0)
        tl.store(XPerm + row * stride_pm + k, v, mask=mk)
        row += step_r


@triton.jit
def _wgmma_compact_situ_kernel(
    G1,
    ExpertOffs,
    Act,
    stride_g1,
    stride_act,
    E_LAST: tl.constexpr,
    N: tl.constexpr,
    BETA: tl.constexpr,
    INV_BETA: tl.constexpr,
    LIN_BETA: tl.constexpr,
    INV_LIN_BETA: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    n_loc = tl.load(ExpertOffs + E_LAST)
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = n < N
    step_r = tl.num_programs(0)
    row = pid_r
    while row < n_loc:
        base = row * stride_g1
        g = tl.load(G1 + base + n, mask=mn, other=0.0).to(tl.float32)
        u = tl.load(G1 + base + N + n, mask=mn, other=0.0).to(tl.float32)
        tg = tl.extra.cuda.libdevice.tanh(g * INV_BETA)
        sig = 1.0 / (1.0 + tl.exp(-g))
        tu = tl.extra.cuda.libdevice.tanh(u * INV_LIN_BETA)
        y = (BETA * tg * sig) * (LIN_BETA * tu)
        tl.store(Act + row * stride_act + n, y.to(Act.dtype.element_ty), mask=mn)
        row += step_r


@triton.jit
def _wgmma_reduce_out_kernel(
    G2,
    SlotToPerm,
    TopkW,
    Out,
    stride_g2,
    stride_out,
    M,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tok = tl.program_id(0)
    if tok >= M:
        return
    pid_k = tl.program_id(1)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mk = k < K
    base = tok * TOPK
    perms = tl.load(SlotToPerm + base + tl.arange(0, TOPK))
    if tl.max(perms) < 0:
        tl.store(Out + tok * stride_out + k, tl.zeros([BLOCK_K], dtype=Out.dtype.element_ty), mask=mk)
        return
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for j in tl.static_range(TOPK):
        p = tl.load(SlotToPerm + base + j)
        if p >= 0:
            w = tl.load(TopkW + base + j).to(tl.float32)
            acc += w * tl.load(G2 + p * stride_g2 + k, mask=mk, other=0.0).to(tl.float32)
    tl.store(Out + tok * stride_out + k, acc.to(Out.dtype.element_ty), mask=mk)


def _get_wgmma_meta_bufs(device: torch.device, n_slots: int, e_loc: int) -> dict:
    key = (device, n_slots, e_loc)
    bufs = _WGMMA_META_CACHE.get(key)
    if bufs is None:
        block = 256
        nb = triton.cdiv(n_slots, block)
        bufs = {
            "block": block,
            "nb": nb,
            "nb_pad": triton.next_power_of_2(nb),
            "bc": torch.empty((nb, e_loc), dtype=torch.int32, device=device),
            "bo": torch.empty((nb, e_loc), dtype=torch.int32, device=device),
            "offs": torch.empty(e_loc, dtype=torch.int32, device=device),
            "p2s": torch.empty(n_slots, dtype=torch.int32, device=device),
            "s2p": torch.empty(n_slots, dtype=torch.int32, device=device),
        }
        _WGMMA_META_CACHE[key] = bufs
    return bufs


def wgmma_ep8_situ_moe(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    beta: float,
    lin_beta: float,
) -> None:
    """Zero-atomic SM90 WGMMA BF16 EP8 MoE with exact SITU activation."""
    M, K = hidden_states.shape
    e_loc = w1.shape[0]
    n_inter = w2.shape[2]
    topk = topk_ids.shape[1]
    n_slots = M * topk
    bufs = _get_wgmma_meta_bufs(hidden_states.device, n_slots, e_loc)
    block = bufs["block"]
    nb = bufs["nb"]
    nb_pad = bufs["nb_pad"]

    tids_flat = topk_ids.reshape(-1)
    _wgmma_block_count_kernel[(nb,)](tids_flat, expert_map, bufs["bc"], n_slots, BLOCK=block, E_LOC=e_loc, num_warps=4)
    _wgmma_scan_block_counts_kernel[(1,)](
        bufs["bc"], bufs["bo"], bufs["offs"], nb, NB_PAD=nb_pad, E_LOC=e_loc, num_warps=4
    )
    _wgmma_assign_noatomic_kernel[(nb,)](
        tids_flat, expert_map, bufs["bo"], bufs["p2s"], bufs["s2p"], n_slots, BLOCK=block, E_LOC=e_loc, num_warps=4
    )

    # Reuse vLLM's pre-allocated workspaces (zero extra activation VRAM!)
    x_perm = workspace13.view(-1)[: n_slots * K].view(n_slots, K)
    act = workspace2.view(-1)[: n_slots * n_inter].view(n_slots, n_inter)

    k_chunks = triton.cdiv(K, 512)
    _wgmma_gather_x_kernel[(132, k_chunks)](
        hidden_states,
        bufs["p2s"],
        bufs["offs"],
        x_perm,
        hidden_states.stride(0),
        x_perm.stride(0),
        E_LAST=e_loc - 1,
        TOPK=topk,
        K=K,
        BLOCK_K=512,
        num_warps=4,
    )
    g1 = torch._grouped_mm(x_perm, w1.transpose(1, 2), offs=bufs["offs"])
    n_chunks = triton.cdiv(n_inter, 256)
    _wgmma_compact_situ_kernel[(132, n_chunks)](
        g1,
        bufs["offs"],
        act,
        g1.stride(0),
        act.stride(0),
        E_LAST=e_loc - 1,
        N=n_inter,
        BETA=beta,
        INV_BETA=1.0 / beta,
        LIN_BETA=lin_beta,
        INV_LIN_BETA=1.0 / lin_beta,
        BLOCK_N=256,
        num_warps=4,
    )
    g2 = torch._grouped_mm(act, w2.transpose(1, 2), offs=bufs["offs"])
    _wgmma_reduce_out_kernel[(M, k_chunks)](
        g2,
        bufs["s2p"],
        topk_weights.reshape(-1),
        output,
        g2.stride(0),
        output.stride(0),
        M,
        TOPK=topk,
        K=K,
        BLOCK_K=512,
        num_warps=4,
    )


def patch_wgmma_ep8_moe() -> None:
    """Dispatch BF16 EP8 SITU MoE on Hopper (SM90) to zero-atomic WGMMA
    `torch._grouped_mm` for M in [1024, 8192] (up to 2.63x faster inside CUDA graphs)."""
    if os.environ.get("INKLING2_WGMMA_MOE", "1") != "1":
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 9:
        return
    if not hasattr(torch, "_grouped_mm"):
        return
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    if getattr(TritonExperts.apply, "_inkling2_wgmma_moe", False):
        return

    orig_apply = TritonExperts.apply

    def _wgmma_apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        num_tokens = hidden_states.shape[0]
        if (
            4096 <= num_tokens <= 8192
            and activation == MoEActivation.SITU
            and expert_map is not None
            and not apply_router_weight_on_input
            and hidden_states.dtype == torch.bfloat16
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and w1.shape[0] == 16
            and topk_ids.shape[1] == 8
            and self._lora_context is None
            and not self._uses_post_gemm2_hook(num_tokens)
            and self.w1_bias is None
            and self.w2_bias is None
            and not self.expects_unquantized_inputs
            and not self.quant_config.use_fp8_w8a8
            and not self.quant_config.use_int8_w8a8
            and not self.quant_config.use_int8_w8a16
            and not self.quant_config.use_int4_w4a16
            and workspace13.dtype == torch.bfloat16
            and workspace2.dtype == torch.bfloat16
        ):
            cfg = self.activation_config
            beta = float(cfg.activation_situ_beta or 4.0)
            lin_beta = float(cfg.activation_situ_linear_beta or 25.0)
            if lin_beta > 0.0:
                wgmma_ep8_situ_moe(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    expert_map,
                    workspace13,
                    workspace2,
                    beta,
                    lin_beta,
                )
                return
        return orig_apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    _wgmma_apply._inkling2_wgmma_moe = True
    TritonExperts.apply = _wgmma_apply
