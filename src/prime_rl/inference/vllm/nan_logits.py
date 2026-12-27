"""Fail a request at its first NaN logit, and keep its NaNs away from other requests.

With ``VLLM_COMPUTE_NANS_IN_LOGITS`` (set in ``setup_vllm_env``) vLLM counts the NaNs in every request's logits, but only
reports them as a metric. The request keeps sampling, usually the same token until it reaches its length limit, and
writes NaNs into every KV block it fills. Attention also reads the unwritten positions of a block, so a request that gets
one of these blocks next produces NaNs too.
"""

from functools import wraps

import torch


def sum_rows_per_request(rows: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
    """Sum a value per logits row over each request's rows ``cu_num_logits[i]:cu_num_logits[i + 1]``."""
    totals = torch.cat([rows.new_zeros(1, dtype=torch.int64), rows.cumsum(0)])
    return totals[cu_num_logits[1:].long()] - totals[cu_num_logits[:-1].long()]


def patch_fail_requests_with_nan_logits():
    from vllm.logger import init_logger
    from vllm.outputs import RequestError
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.request import RequestStatus
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(Scheduler, "_prime_fails_nan_logits", False):
        return

    logger = init_logger("vllm.prime_rl.nan_logits")
    model_runner_sample = GPUModelRunner.sample

    @wraps(model_runner_sample)
    def sample(self, hidden_states, input_batch, grammar_output):
        sampler_output, num_sampled, num_rejected = model_runner_sample(
            self, hidden_states, input_batch, grammar_output
        )
        num_nans = sampler_output.num_nans
        # Speculative verification counts per logits row, but vLLM reads the counts per request. Counts gathered from
        # several sampling ranks are already per request.
        if num_nans is not None and num_nans.shape[0] != input_batch.num_reqs:
            sampler_output.num_nans = sum_rows_per_request(num_nans, input_batch.cu_num_logits)
        return sampler_output, num_sampled, num_rejected

    update = Scheduler.update_from_output

    @wraps(update)
    def update_from_output(self, scheduler_output, model_runner_output):
        num_nans = model_runner_output.num_nans_in_logits or {}
        corrupted = [req_id for req_id, count in num_nans.items() if count > 0 and req_id in self.requests]
        # A retry must not hit the KV that produced the NaNs. Block ids are only unique within a group's pool.
        managers = self.kv_cache_manager.coordinator.single_type_managers
        for req_id in corrupted:
            for manager, block_ids in zip(managers, self.kv_cache_manager.get_block_ids(req_id), strict=True):
                manager.block_pool.evict_blocks(set(block_ids))
        # Finished before the update, which then skips them like requests aborted while the step ran.
        failed = self.finish_requests(corrupted, RequestStatus.FINISHED_ERROR)
        outputs = update(self, scheduler_output, model_runner_output)
        for request in failed:
            logger.error(
                "Request %s failed after %d output tokens: its logits contain NaNs",
                request.request_id,
                request.num_output_tokens,
            )
            outputs.setdefault(request.client_index, EngineCoreOutputs()).outputs.append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    error=RequestError(code="nan_logits", message="The model produced NaN logits", retryable=True),
                )
            )
        return outputs

    GPUModelRunner.sample = sample
    Scheduler.update_from_output = update_from_output
    Scheduler._prime_fails_nan_logits = True


def patch_zero_new_kv_blocks():
    """Zero every KV block before a request uses it. vLLM does this only for Mamba and mixed-precision caches, and never
    for the blocks of a draft model."""
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.utils import KVBlockZeroer

    if getattr(KVCacheConfig, "_prime_zeroes_new_blocks", False):
        return

    def _init_kv_zero_meta(self):
        attn_groups = [*self.attn_groups, *getattr(self.speculator, "attn_groups", [])]
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(group for groups in attn_groups for group in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    # vLLM reads this property only to decide whether new blocks need zeroing.
    KVCacheConfig.has_mixed_precision_kv_cache = property(lambda self: True)
    GPUModelRunner._init_kv_zero_meta = _init_kv_zero_meta
    KVCacheConfig._prime_zeroes_new_blocks = True
