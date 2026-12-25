"""`AuxOutputWorkerConnector._commit_output` that keeps the rows of a skipped partial first block.

A request whose KV was loaded up to mid-block captures its first rows mid-block, and vLLM does not buffer the rows
before the next block boundary (`buffer_start`), since that block is never published. A deferred emission (a first
compute step that samples nothing, e.g. a chunked prefill) then reads from the emit start on out of the store, which
lacks that block, and the engine step fails (`BlockObjectStoreError`). Under P/D a bidirectional readback ends
mid-block at the next turn's emit start, so on a prefill instance this happens whenever the computed tail is split.

The method below is vLLM 0.35's, plus the lines marked "prime-rl": the skipped rows are kept per worker until the
request emits past them. Delete this module once vLLM keeps them itself.
"""

from __future__ import annotations

import numpy as np
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput
from vllm.distributed.aux_output_connector.routed_experts import materialize_routed_experts
from vllm.utils.math_utils import round_up


def _commit_output(self, pending) -> dict[str, AuxRequestOutput]:
    buffer = self._buffer
    store = self._store
    assert buffer is not None and store is not None
    block_size = buffer.block_size
    # prime-rl: (first captured token, rows up to `buffer_start`) per request. vLLM drops a request's state on
    # teardown and on a generation reset; its head rows go with it, or once it emits past them.
    heads: dict[str, tuple[int, np.ndarray]] = self.__dict__.setdefault("_prime_rl_head_rows", {})
    for request_id in list(heads):
        state = self._requests.get(request_id)
        if state is None or state.emit_cursor >= state.buffer_start:
            del heads[request_id]

    routed_experts = pending.routed_experts
    num_sampled = pending.num_sampled
    num_rejected = pending.num_rejected
    assert routed_experts is not None and num_sampled is not None and num_rejected is not None, (
        "auxiliary output CPU copy was not enqueued"
    )

    # Publish the whole batch before materializing any consumer output.
    materialize_outputs: list[tuple[str, int, int]] = []
    block_batches = []
    outputs: dict[str, AuxRequestOutput] = {}

    # Use the ModelRunner's actual batch boundaries rather than rebuilding them.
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

        # Capture precedes speculative acceptance, so discard the rejected
        # suffix. Batch boundaries still span the full executed range.
        rejected = int(rejected)
        assert 0 <= rejected <= request_num_tokens, "auxiliary output rejected-token count is invalid"
        rows = routed_experts[start : end - rejected]

        capture_start = token_start
        capture_cursor = state.capture_cursor
        if capture_cursor is None:
            capture_cursor = capture_start
            # KV loaded up to mid-block has no rows here for that block.
            state.buffer_start = round_up(capture_start, block_size)

        assert capture_start >= capture_cursor, "auxiliary output capture moved backwards"
        if capture_start > capture_cursor:
            # Reattach after an optimistically scheduled suffix was rejected.
            assert capture_cursor < state.scheduled_cursor, "auxiliary output capture has an unbacked token gap"
            capture_start = capture_cursor

        skip = max(state.buffer_start - capture_start, 0)
        if skip:
            # prime-rl: keep the skipped rows (overwriting a rejected suffix).
            head_start, head_rows = heads.get(request_id, (capture_start, rows[:0]))
            heads[request_id] = (head_start, np.concatenate((head_rows[: capture_start - head_start], rows[:skip])))

        emit_start = state.emit_cursor
        # Complete blocks without keys remain pending until a hash update.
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

    # A consumer may reuse a block produced earlier in the same batch.
    self._publish_blocks(block_batches)

    for request_id, emit_start, token_end in materialize_outputs:
        state = self._requests[request_id]
        # prime-rl: rows of a skipped partial first block come from `heads`, not the store.
        head = None
        read_start = emit_start
        if request_id in heads:
            head_start, head_rows = heads[request_id]
            if head_start <= emit_start < state.buffer_start:
                read_start = min(state.buffer_start, token_end)
                head = head_rows[emit_start - head_start : read_start - head_start]
        stored_end = min(token_end // block_size, len(state.aux_output_keys)) * block_size
        if read_start == token_end:
            assert head is not None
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
