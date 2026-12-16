"""Deferred-emission fix for vLLM's AuxOutputWorkerConnector after a mid-block KV load.

vLLM 0.35 includes vllm-project/vllm#62056 (routed experts with P/D disaggregation, scheduler
rowless-block tracking, and worker `buffer_start`). Upstream still reads a deferred emission
(a first compute step that samples nothing, e.g. a chunked prefill) from the block store, which
lacks the skipped partial first block's rows; this keeps those skipped rows per request until
the request finishes or resets.
"""

from __future__ import annotations

import numpy as np
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput
from vllm.distributed.aux_output_connector.routed_experts import materialize_routed_experts
from vllm.utils.math_utils import round_up


def _head_cache(worker) -> dict[str, tuple[int, np.ndarray]]:
    cache = worker.__dict__.get("_prime_rl_head_rows")
    if cache is None:
        cache = {}
        worker.__dict__["_prime_rl_head_rows"] = cache
    return cache


def _commit_output(self, pending) -> dict[str, AuxRequestOutput]:
    """`AuxOutputWorkerConnector._commit_output` with head-row retention for deferred emissions."""
    buffer = self._buffer
    store = self._store
    assert buffer is not None and store is not None
    block_size = buffer.block_size
    head_cache = _head_cache(self)

    routed_experts = pending.routed_experts
    num_sampled = pending.num_sampled
    num_rejected = pending.num_rejected
    assert routed_experts is not None and num_sampled is not None and num_rejected is not None, (
        "auxiliary output CPU copy was not enqueued"
    )

    assert (
        len(num_sampled) == len(num_rejected) == len(pending.request_ids) == len(pending.token_starts)
        and len(pending.query_start_loc) == len(pending.request_ids) + 1
    ), (
        f"auxiliary output batch metadata mismatch: {len(num_sampled)} sampled, "
        f"{len(num_rejected)} rejected, {len(pending.request_ids)} requests"
    )

    materialize_outputs: list[tuple[str, int, int]] = []
    block_batches = []
    outputs: dict[str, AuxRequestOutput] = {}

    for request_id, token_start, start, end, sampled, rejected in zip(
        pending.request_ids,
        pending.token_starts,
        pending.query_start_loc[:-1],
        pending.query_start_loc[1:],
        num_sampled,
        num_rejected,
        strict=True,
    ):
        request_num_tokens = end - start
        assert request_num_tokens > 0, "auxiliary output request token count must be positive"
        state = self._requests[request_id]

        rejected = int(rejected)
        assert 0 <= rejected <= request_num_tokens, "auxiliary output rejected-token count is invalid"
        rows = routed_experts[start : end - rejected]

        capture_start = token_start
        capture_cursor = state.capture_cursor
        if capture_cursor is None:
            capture_cursor = capture_start
            state.buffer_start = round_up(capture_start, block_size)
            head_cache[request_id] = (capture_start, rows[:0].copy())

        assert capture_start >= capture_cursor, "auxiliary output capture moved backwards"
        if capture_start > capture_cursor:
            assert capture_cursor < state.scheduled_cursor, "auxiliary output capture has an unbacked token gap"
            capture_start = capture_cursor

        skip = max(state.buffer_start - capture_start, 0)
        if skip:
            head_start, head_rows = head_cache.get(request_id, (capture_start, rows[:0].copy()))
            head_cache[request_id] = (
                head_start,
                np.concatenate((head_rows[: capture_start - head_start], rows[:skip])),
            )

        emit_start = state.emit_cursor
        completed = buffer.capture(request_id, capture_start + skip, rows[skip:])
        token_end = capture_start + len(rows)
        state.capture_cursor = token_end
        state.scheduled_cursor = token_start + request_num_tokens
        block_batches.append((state, completed))

        if sampled > 0 and emit_start <= token_end:
            if emit_start >= capture_start:
                outputs[request_id] = AuxRequestOutput(emit_start, rows[emit_start - capture_start :])
                state.emit_cursor = token_end
            else:
                materialize_outputs.append((request_id, emit_start, token_end))

    self._publish_blocks(block_batches)

    for request_id, emit_start, token_end in materialize_outputs:
        state = self._requests[request_id]
        head = None
        read_start = emit_start
        head_entry = head_cache.get(request_id)
        if head_entry is not None:
            head_start, head_rows = head_entry
            if head_start <= emit_start < state.buffer_start:
                read_start = min(state.buffer_start, token_end)
                head = head_rows[emit_start - head_start : read_start - head_start]
        stored_end = min(token_end // block_size, len(state.aux_output_keys)) * block_size
        if read_start == token_end:
            rows = head
        elif read_start < stored_end:
            first_block = read_start // block_size
            stored = materialize_routed_experts(
                store,
                state.aux_output_keys[first_block : stored_end // block_size],
                shape_per_token=buffer.shape_per_token,
                dtype=buffer.dtype,
            )
            local_start = read_start % block_size
            rows = stored[local_start : local_start + stored_end - read_start]
            if stored_end < token_end:
                suffix = buffer.read(request_id, stored_end, token_end, state.pending_blocks)
                rows = np.concatenate((rows, suffix))
        else:
            rows = buffer.read(request_id, read_start, token_end, state.pending_blocks)
        if head is not None and rows is not head:
            rows = np.concatenate((head, rows))
        outputs[request_id] = AuxRequestOutput(emit_start, rows)
        state.emit_cursor = token_end
    return outputs
