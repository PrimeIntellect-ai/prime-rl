# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) MoE & collective optimizations for Inkling2 on vLLM 0.35.0."""

from __future__ import annotations

import os
from types import MethodType

import torch
from vllm.triton_utils import tl, triton


def install_moe_opt(layers) -> None:
    if not _is_sm90():
        return
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    patch_flashinfer_dp_ep_autotune()
    manager = getattr(get_ep_group().device_communicator, "all2all_manager", None)
    if not isinstance(manager, AgRsAll2AllManager):
        return

    # Only the padding mask relies on the expert kernel skipping -1 IDs.
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import FlashInferCuteDSLSm90Experts

    prefixes = ()
    if all(
        getattr(layer.mlp.experts.routed_experts.quant_method, "experts_cls", None) is FlashInferCuteDSLSm90Experts
        for layer in layers
    ):
        prefixes = tuple(layer.attn.prefix for layer in layers if not layer.is_local)
    patch_agrs_allreduce_combine(manager, prefixes)


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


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


def _find_full_attn_slot_mapping(num_tokens: int, prefixes: tuple[str, ...]) -> torch.Tensor | None:
    """Return slot_mapping strictly from a registered Inkling2 full-attention layer.

    Never reads short-conv (`conv_state`) or sliding-window local-layer mappings,
    where `-1` can mean skip-cache-write for a real token rather than DP padding.
    """
    if not prefixes:
        return None
    from vllm.forward_context import get_forward_context

    attn_md = get_forward_context().attn_metadata
    if not isinstance(attn_md, dict):
        return None
    for prefix in prefixes:
        md = attn_md.get(prefix)
        if md is None:
            continue
        sm = getattr(md, "slot_mapping", None)
        if sm is not None and sm.ndim == 1 and sm.is_contiguous() and sm.shape[0] >= num_tokens:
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
    if os.environ.get("INKLING2_FIX_FI_DP_AUTOTUNE", "1") != "1":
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


def _combine_sizes(manager, group, hidden_states: torch.Tensor) -> list[int]:
    rows = hidden_states.shape[0]
    sizes = manager._get_sizes(rows // group.world_size, group)
    if len(sizes) != group.world_size or sum(sizes) != rows or any(size < 0 for size in sizes):
        raise ValueError(f"Invalid reduce-scatter sizes {sizes} for {rows} rows across {group.world_size} ranks")
    return sizes


def patch_agrs_allreduce_combine(manager, prefixes: tuple[str, ...]) -> None:
    """Optimize AgRsAll2AllManager for Hopper SM90 Inkling2:
    1. Mask DP-padded tokens (full-attention `slot_mapping < 0`) to `topk_ids = -1`
       before AllGather so FlashInferCuteDSLSm90Experts skips padded rows (1.51x-1.92x).
    2. Preserve NCCL symmetric memory (NVLS) when enabled, use direct pynccl.reduce_scatter
       for equal DP sizes, and all_reduce + slice for unequal sizes.
    """
    if os.environ.get("INKLING2_ALLREDUCE_COMBINE", "1") != "1":
        return
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.distributed.device_communicators.all_reduce_utils import should_nccl_symm_mem_ag_rs

    if getattr(manager.combine, "_inkling2_ar_combine", False):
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
        if mask_padded and not is_sequence_parallel and topk_ids.ndim == 2 and topk_ids.is_contiguous():
            t = topk_ids.shape[0]
            sm = _find_full_attn_slot_mapping(t, prefixes)
            if sm is not None:
                _mask_padded_topk_ids_kernel[(triton.cdiv(t, 256),)](
                    topk_ids, sm, t, TOPK=topk_ids.shape[1], BLOCK=256, num_warps=4
                )
        return orig_dispatch(self, hidden_states, topk_weights, topk_ids, is_sequence_parallel, extra_tensors)

    def _fast_combine(self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False) -> torch.Tensor:
        dist_group = self._get_comm_group(is_sequence_parallel)
        if dist_group.world_size <= 1:
            return hidden_states
        sizes = _combine_sizes(self, dist_group, hidden_states)
        hidden_states = hidden_states.contiguous()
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
        sizes = _combine_sizes(self, dist_group, hidden_states)
        hidden_states = hidden_states.contiguous()
        expected = (sizes[dist_group.rank_in_group], *hidden_states.shape[1:])
        if output.shape != expected or output.dtype != hidden_states.dtype or output.device != hidden_states.device:
            raise ValueError(
                f"Expected reduce-scatter output {expected} on {hidden_states.device} with {hidden_states.dtype}"
            )
        if all(s == sizes[0] for s in sizes):
            if not output.is_contiguous():
                return output.copy_(orig_combine(self, hidden_states, is_sequence_parallel))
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
    manager.dispatch = MethodType(_fast_dispatch, manager)
    manager.combine = MethodType(_fast_combine, manager)
    manager.combine_into_output = MethodType(_fast_combine_into_output, manager)
