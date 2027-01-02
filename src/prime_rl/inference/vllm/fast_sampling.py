"""Faster sampling in vLLM's V2 model runner with bitwise the same tokens, logprobs and sampling supports.

Per decode step of Qwen4-35B-A3B (TP2, 455 fp32 logits rows of 248k: 91 requests x 5 with DFlash2 k=4) on a B200,
vLLM spends ~4 ms of GPU time from the logits GEMM to the next forward (~1.8 ms with these). Behind ``PRIME_FAST_SAMPLING=1``:

- Logprobs (``compute_topk_scores``, 1.75 ms -> 0.1 ms): ``torch.topk`` for the top-1 id (a 4-pass radix select even
  for k=1), a log-softmax kernel with one program per row sweeping the vocab twice and a rank kernel sweeping it again
  become one vocab-split pass (per-block maxes, per-chunk first argmax, rank counts) and one program per row that sums
  ``exp(logit - max)`` in vLLM's own 1024-block loop, skipping all-(-inf) blocks (exact zeros). Processed logits keep
  only the top-k/top-p support finite, so this reads a few blocks per row. For fp32 logits, at most one top logprob and
  no ``logprob_token_ids``; other calls run vLLM's.
- Top-k/top-p masking (0.91 -> 0.70 ms): vLLM's ``_topk_topp_kernel`` uses 241 registers per thread, so one 8-warp
  program runs per SM and each sweeps its rows serially. Compiled with at most 128 registers, two programs share an SM.
  Same kernel code and arithmetic; twice the programs, each with its vocab-sized buffer (+147 MB for a 248k vocab).
- Processed logits in place (-0.14 ms): ``apply_sampling_params`` copies the logits before processing them. Under the
  processed logprobs modes nothing reads the raw fp32 logits afterwards, so they are processed in place.
- Logits gather (-0.15 ms): the TP all-gather along the vocab interleaves the ranks' slices with a strided copy at half
  the copy bandwidth; gathering along rows and concatenating gives the same tensor with a vectorized copy.

Patches of vLLM methods apply only to the source they were written against (checked by hash), else they are skipped
with a warning.
"""

import hashlib
import inspect
import os

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger("vllm.prime_rl.fast_sampling")

ENV = "PRIME_FAST_SAMPLING"
# vLLM's _topk_log_softmax_kernel sums exp over blocks of this width; the per-block sums must match it bit for bit.
BLOCK = 1024
# vLLM's _ranks_kernel sweeps 8192-wide blocks; its count of padding entries for a -inf sampled logit depends on it.
BLOCKS_PER_CHUNK = 8
TOPK_TOPP_MAX_REGISTERS = 128
TOPK_TOPP_PROGRAMS_PER_SM = 2
_TOPK_TOPP_SRC = "511dd0c7317431ab"
_APPLY_SAMPLING_PARAMS_SRC = "59d1e0620023a691"
_GATHER_LOGITS_SRC = "47ef39d6bea681fe"


def fast_sampling_enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _src_hash(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


@triton.jit
def _chunk_stats_kernel(
    logits_ptr,
    logits_stride,
    sampled_ptr,
    block_max_ptr,
    chunk_max_ptr,
    chunk_argmax_ptr,
    chunk_count_ptr,
    vocab_size,
    num_blocks,
    num_chunks,
    BLOCK: tl.constexpr,
    BLOCKS_PER_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    row_ptr = logits_ptr + row * logits_stride
    x = tl.load(row_ptr + tl.load(sampled_ptr + row))

    offsets = chunk * (BLOCK * BLOCKS_PER_CHUNK) + tl.arange(0, BLOCK * BLOCKS_PER_CHUNK)
    logits = tl.load(row_ptr + offsets, mask=offsets < vocab_size, other=float("-inf"))

    blocks = chunk * BLOCKS_PER_CHUNK + tl.arange(0, BLOCKS_PER_CHUNK)
    block_max = tl.max(tl.reshape(logits, (BLOCKS_PER_CHUNK, BLOCK)), axis=1)
    tl.store(block_max_ptr + row * num_blocks + blocks, block_max, mask=blocks < num_blocks)

    chunk_max, chunk_argmax = tl.max(logits, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(chunk_max_ptr + row * num_chunks + chunk, chunk_max)
    tl.store(chunk_argmax_ptr + row * num_chunks + chunk, chunk * (BLOCK * BLOCKS_PER_CHUNK) + chunk_argmax)
    tl.store(chunk_count_ptr + row * num_chunks + chunk, tl.sum((logits >= x).to(tl.int32)))


@triton.jit
def _finish_kernel(
    token_ids_ptr,
    token_ids_stride,
    logprobs_ptr,
    ranks_ptr,
    logits_ptr,
    logits_stride,
    sampled_ptr,
    block_max_ptr,
    live_blocks_ptr,
    chunk_max_ptr,
    chunk_argmax_ptr,
    chunk_count_ptr,
    vocab_size,
    num_blocks,
    num_chunks,
    NUM_TOPK: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    PADDED_CHUNKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    chunks = tl.arange(0, PADDED_CHUNKS)
    chunk_mask = chunks < num_chunks
    chunk_max = tl.load(chunk_max_ptr + req_idx * num_chunks + chunks, mask=chunk_mask, other=float("-inf"))
    max_val, first_chunk = tl.max(chunk_max, axis=0, return_indices=True, return_indices_tie_break_left=True)
    counts = tl.load(chunk_count_ptr + req_idx * num_chunks + chunks, mask=chunk_mask, other=0)
    tl.store(ranks_ptr + req_idx, tl.sum(counts).to(tl.int64))

    # vLLM's _topk_log_softmax_kernel loop over the blocks in order, skipping the all-(-inf) ones: they add exact zeros.
    blocks = tl.arange(0, PADDED_BLOCKS)
    block_max = tl.load(block_max_ptr + req_idx * num_blocks + blocks, mask=blocks < num_blocks, other=float("-inf"))
    live = block_max != float("-inf")
    slots = tl.cumsum(live.to(tl.int32), axis=0) - 1
    tl.store(live_blocks_ptr + req_idx * PADDED_BLOCKS + slots, blocks, mask=live)
    tl.debug_barrier()
    se = 0.0
    for j in range(0, tl.sum(live.to(tl.int32))):
        i = tl.multiple_of(tl.load(live_blocks_ptr + req_idx * PADDED_BLOCKS + j) * BLOCK_SIZE, BLOCK_SIZE)
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=0.0)
        logits = logits.to(tl.float32)
        e = tl.exp(logits - max_val)
        e = tl.where(block < vocab_size, e, 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    sampled = tl.load(sampled_ptr + req_idx)
    o = tl.load(row_ptr + sampled).to(tl.float32) - max_val - lse
    tl.store(logprobs_ptr + req_idx * (1 + NUM_TOPK), o)
    if NUM_TOPK == 1:
        tl.store(token_ids_ptr + req_idx * token_ids_stride, sampled)
        top = tl.load(chunk_argmax_ptr + req_idx * num_chunks + first_chunk)
        tl.store(token_ids_ptr + req_idx * token_ids_stride + 1, top)
        o = tl.load(row_ptr + top).to(tl.float32) - max_val - lse
        tl.store(logprobs_ptr + req_idx * (1 + NUM_TOPK) + 1, o)


def fused_topk_scores(
    logits: torch.Tensor, num_logprobs: int, sampled_token_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(logprob_token_ids, logprobs, selected_token_ranks)`` as vLLM's ``compute_topk_scores`` returns them."""
    batch_size, vocab_size = logits.shape
    num_blocks = triton.cdiv(vocab_size, BLOCK)
    num_chunks = triton.cdiv(vocab_size, BLOCK * BLOCKS_PER_CHUNK)
    block_max = logits.new_empty((batch_size, num_blocks))
    chunk_max = logits.new_empty((batch_size, num_chunks))
    chunk_argmax = torch.empty((batch_size, num_chunks), dtype=torch.int64, device=logits.device)
    chunk_count = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=logits.device)
    _chunk_stats_kernel[(batch_size, num_chunks)](
        logits,
        logits.stride(0),
        sampled_token_ids,
        block_max,
        chunk_max,
        chunk_argmax,
        chunk_count,
        vocab_size,
        num_blocks,
        num_chunks,
        BLOCK=BLOCK,
        BLOCKS_PER_CHUNK=BLOCKS_PER_CHUNK,
        num_warps=4,
    )
    if num_logprobs == 0:
        token_ids = sampled_token_ids.unsqueeze(-1)
    else:
        dtype = torch.promote_types(sampled_token_ids.dtype, torch.int64)
        token_ids = torch.empty((batch_size, 1 + num_logprobs), dtype=dtype, device=logits.device)
    scores = torch.empty((batch_size, 1 + num_logprobs), dtype=torch.float32, device=logits.device)
    ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    padded_blocks = triton.next_power_of_2(num_blocks)
    live_blocks = torch.empty((batch_size, padded_blocks), dtype=torch.int32, device=logits.device)
    _finish_kernel[(batch_size,)](
        token_ids,
        token_ids.stride(0),
        scores,
        ranks,
        logits,
        logits.stride(0),
        sampled_token_ids,
        block_max,
        live_blocks,
        chunk_max,
        chunk_argmax,
        chunk_count,
        vocab_size,
        num_blocks,
        num_chunks,
        NUM_TOPK=num_logprobs,
        PADDED_BLOCKS=padded_blocks,
        PADDED_CHUNKS=triton.next_power_of_2(num_chunks),
        BLOCK_SIZE=BLOCK,
        num_warps=4,
    )
    return token_ids, scores, ranks


def _patch_compute_topk_scores():
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample import logprob, sampler
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    original = logprob.compute_topk_scores
    if getattr(original, "_prime_fast_sampling", False):
        return

    def compute_topk_scores(
        logits,
        num_logprobs,
        sampled_token_ids,
        cu_num_logits=None,
        logprob_token_ids_state=None,
        expanded_idx_mapping=None,
        max_per_req_token_ids=0,
        logits_mode=False,
    ):
        if (
            num_logprobs > 1
            or max_per_req_token_ids
            or logits_mode
            or logits.dtype != torch.float32
            or logits.stride(-1) != 1
            or logits.shape[0] == 0
        ):
            return original(
                logits,
                num_logprobs,
                sampled_token_ids,
                cu_num_logits,
                logprob_token_ids_state,
                expanded_idx_mapping,
                max_per_req_token_ids,
                logits_mode,
            )
        token_ids, scores, ranks = fused_topk_scores(logits, num_logprobs, sampled_token_ids)
        is_tensor = isinstance(cu_num_logits, torch.Tensor)
        return LogprobsTensors(
            logprob_token_ids=token_ids,
            logprobs=scores,
            selected_token_ranks=ranks,
            cu_num_generated_tokens=None if is_tensor else cu_num_logits,
            cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
        )

    compute_topk_scores._prime_fast_sampling = True
    for module in (logprob, sampler, rejection_sampler):
        module.compute_topk_scores = compute_topk_scores


def _patch_topk_topp():
    from vllm.platforms import current_platform
    from vllm.v1.sample.ops import topk_topp_triton

    original = topk_topp_triton._topk_topp
    if getattr(original, "_prime_fast_sampling", False):
        return
    if _src_hash(original.__wrapped__) != _TOPK_TOPP_SRC:
        logger.warning("Fast sampling: vLLM's _topk_topp launcher differs from the expected source; not patched")
        return

    def _topk_topp(logits, buffer, percentile_to_std_table, normal_cdf_to_sigma_table, k, p, mask_value, num_sm):
        batch_size, vocab_size = logits.shape
        num_programs = min(TOPK_TOPP_PROGRAMS_PER_SM * num_sm, batch_size)
        # vLLM sizes its cached per-program buffer for one program per SM; grow the cached one in place of it.
        key = (logits.device, logits.dtype, vocab_size)
        cached = topk_topp_triton._TRITON_BUFFER_CACHE.get(key, buffer)
        if cached.shape[0] < num_programs:
            cached = logits.new_empty((TOPK_TOPP_PROGRAMS_PER_SM * num_sm, vocab_size))
            topk_topp_triton._TRITON_BUFFER_CACHE[key] = cached
        topk_enabled, topp_enabled = k is not None, p is not None
        topk_topp_triton._topk_topp_kernel[(num_programs,)](
            logits,
            logits.stride(0),
            cached,
            percentile_to_std_table,
            normal_cdf_to_sigma_table,
            k if topk_enabled else logits,
            p if topp_enabled else logits,
            batch_size,
            VOCAB_SIZE=vocab_size,
            MASK_VALUE=mask_value,
            TOPK_ENABLED=topk_enabled,
            TOPP_ENABLED=topp_enabled,
            SPLIT_COVERS_PONLY=(
                current_platform.is_cuda_alike() and topp_enabled and batch_size <= topk_topp_triton._SPLIT_MAX_BATCH
            ),
            maxnreg=TOPK_TOPP_MAX_REGISTERS,
        )

    _topk_topp._prime_fast_sampling = True
    _topk_topp.register_warmup = original.register_warmup
    topk_topp_triton._topk_topp = _topk_topp


def _patch_apply_sampling_params():
    from vllm.config.model import PROCESSED_LOGPROBS_MODES
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    original = Sampler.apply_sampling_params
    if getattr(original, "_prime_fast_sampling", False):
        return
    if _src_hash(original) != _APPLY_SAMPLING_PARAMS_SRC:
        logger.warning("Fast sampling: Sampler.apply_sampling_params differs from the expected source; not patched")
        return

    def apply_sampling_params(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        skip_top_k_top_p=False,
    ):
        if not np.any(self.needs_logits_processing[idx_mapping_np]):
            return logits

        # vLLM copies here; only the raw logprobs modes read the raw logits after processing.
        if logits.dtype != torch.float32 or self.logprobs_mode not in PROCESSED_LOGPROBS_MODES:
            logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)

        ctx = LogitsContext(
            expanded_idx_mapping=expanded_idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_local_pos=expanded_local_pos,
            input_ids=input_ids,
            pos=pos,
            seq_lens_upper_bound_np=seq_lens_upper_bound_np,
        )
        for processor in self.logits_processors:
            logits = processor.apply(logits, ctx)
        self.thinking_budget_state.apply(logits, ctx)
        self.sampling_states.apply_temperature(logits, expanded_idx_mapping, idx_mapping_np)
        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)
        if skip_top_k_top_p:
            return logits
        return self.sampling_states.apply_top_k_top_p(logits, expanded_idx_mapping, idx_mapping_np)

    apply_sampling_params._prime_fast_sampling = True
    Sampler.apply_sampling_params = apply_sampling_params


def _patch_gather_logits():
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    original = LogitsProcessor._gather_logits
    if getattr(original, "_prime_fast_sampling", False):
        return
    if _src_hash(original) != _GATHER_LOGITS_SRC:
        logger.warning("Fast sampling: LogitsProcessor._gather_logits differs from the expected source; not patched")
        return

    def _gather_logits(self, logits):
        world_size = get_tensor_model_parallel_world_size()
        if not self.use_all_gather or world_size == 1 or logits.dim() != 2:
            return original(self, logits)
        return torch.cat(tensor_model_parallel_all_gather(logits, dim=0).chunk(world_size), dim=-1)

    _gather_logits._prime_fast_sampling = True
    LogitsProcessor._gather_logits = _gather_logits


def monkey_patch_fast_sampling():
    _patch_compute_topk_scores()
    _patch_topk_topp()
    _patch_apply_sampling_params()
    _patch_gather_logits()
