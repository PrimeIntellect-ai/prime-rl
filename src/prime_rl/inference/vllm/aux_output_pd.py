"""Backport of vllm-project/vllm#62056 (routed experts with P/D disaggregation) onto vLLM 0.34.

The method bodies below are upstream's (merge commit b6ed9b6b), unchanged apart from being module-level functions
that `prime_rl.inference.patches.monkey_patch_aux_output_pd_backport` installs on vLLM 0.34's classes, whose other
code matches upstream's base. Delete this module and that patch once vLLM includes #62056.

Scheduler side (`AuxOutputSchedulerConnector`):
- A hit needs rows only from the emit start on: `max_cache_hit` is
  `min(max(rows-backed tokens, emit start), num_tokens - 1)`, and an external hit that ends at or before the emit
  start is admitted whatever its alignment; one past it must still be block aligned and rows-backed.
- KV blocks without rows on this instance are tracked by hash (`_rowless`): the blocks of such an external load,
  including the block it ends inside, and the block holding a request's first computed token when that token is
  mid-block. Neither counts as rows-backed for later hits or retention. A request clears the marks of the blocks it
  computed in full when it finishes; the marks are pruned to GPU-cached or loading blocks past the row capacity.
Worker side (`AuxOutputWorkerConnector._commit_output`): a request's first capture may start mid-block; the rows
before the next block boundary are not buffered.

One prime-rl addition to upstream (marked below): the skipped rows of that first partial block are kept in the
request's worker state. Upstream reads a deferred emission (a first compute step that samples nothing, e.g. a chunked
prefill) from the store from the emit start on, which needs the never-published partial block and fails the engine
step (`BlockObjectStoreError`); #62056 lists this as a known limitation for decode. Under P/D a bidirectional readback
ends mid-block at the next turn's emit start, so on a prefill instance it happens whenever the computed tail is split.
"""

from __future__ import annotations

from itertools import chain, islice
from typing import TYPE_CHECKING

import numpy as np
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
    PackedBlockHashes,
)
from vllm.distributed.aux_output_connector.routed_experts import materialize_routed_experts
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
    from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector, PendingAuxOutput
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


def init_rowless_state(self: AuxOutputSchedulerConnector) -> None:
    # KV blocks whose rows are not all here: loaded without rows, or
    # computed from mid-block on. Any other cached GPU block has rows.
    self._rowless = {}
    # First token each active request computes here.
    self._computed_from = {}


def build_connector_meta(
    self: AuxOutputSchedulerConnector,
    scheduler_output: SchedulerOutput,
    requests: dict[str, Request],
) -> AuxOutputConnectorMetadata:
    """Build one step's incremental worker metadata."""
    scheduled_requests: dict[str, int] = {}
    block_hashes_by_request: dict[str, PackedBlockHashes] = {}
    for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
        self._sent_hash_counts.setdefault(request_id, 0)
        request = requests[request_id]
        self._computed_from.setdefault(request_id, request.num_computed_tokens)
        packed = self._take_new_hashes(request, request.num_computed_tokens + num_tokens)
        if packed is not None:
            block_hashes_by_request[request_id] = packed
        self._loading.pop(request_id, None)
        scheduled_requests[request_id] = self._emit_start(request)
    # A settled token can complete a hash block after the next async schedule
    # was built. Send a hash-only update if the request was not rescheduled.
    if len(self._sent_hash_counts) != len(scheduled_requests):
        for request_id in self._sent_hash_counts:
            if request_id in scheduled_requests:
                continue
            request = requests[request_id]
            packed = self._take_new_hashes(request, request.num_computed_tokens)
            if packed is not None:
                block_hashes_by_request[request_id] = packed
    # Sending transfers ownership of these one-shot events.
    finished_requests = tuple(self._finished_requests)
    block_hashes_by_request.update(
        (request_id, block_hashes)
        for request_id, block_hashes in self._finished_requests.items()
        if block_hashes is not None
    )
    self._finished_requests = {}
    metadata = AuxOutputConnectorMetadata(
        self._generation,
        scheduled_requests,
        block_hashes_by_request,
        finished_requests,
        self._pack_hashes(self._retained_hashes),
        self._pack_hashes(self._released_hashes),
    )
    self._retained_hashes, self._released_hashes = [], []
    return metadata


def _emit_start(request: Request) -> int:
    if request.num_output_tokens:
        return request.num_tokens - 1
    assert request.sampling_params is not None
    # A P/D prefiller may cut the prompt short of the requested start.
    return min(
        request.sampling_params.routed_experts_prompt_start,
        request.num_prompt_tokens,
    )


def max_cache_hit(self: AuxOutputSchedulerConnector, request: Request) -> int:
    num_blocks = 0
    for block, keys in self._kv_blocks(request.block_hashes):
        if block in self._kv_cached:
            self._kv_cached.move_to_end(block)
        elif block in self._rowless or not self._gpu_cached(keys[-1]):
            break
        num_blocks += 1
    # A hit needs rows only from the first returned position on.
    num_hit = max(num_blocks * self._block_size, self._emit_start(request))
    return min(num_hit, request.num_tokens - 1)


def cap_external_hit(self: AuxOutputSchedulerConnector, request: Request, num_local: int, num_external: int) -> int:
    num_hit = num_local + num_external
    if num_hit <= self._emit_start(request):
        for block, keys in islice(
            self._kv_blocks(request.block_hashes),
            num_local // self._block_size,
            cdiv(num_hit, self._block_size),
        ):
            if block not in self._kv_cached:
                self._rowless[block] = keys[-1]
    elif num_hit % self._block_size or num_hit > self.max_cache_hit(request):
        return 0
    return num_external


def request_loading(self: AuxOutputSchedulerConnector, request: Request, num_tokens: int) -> None:
    blocks = islice(self._kv_blocks(request.block_hashes), cdiv(num_tokens, self._block_size))
    self._loading[request.request_id] = {block for block, _ in blocks}


def _release_unheld(self: AuxOutputSchedulerConnector) -> None:
    loading = set().union(*self._loading.values())
    if len(self._rowless) > self._capacity:
        self._rowless = {
            block: block_hash
            for block, block_hash in self._rowless.items()
            if block in loading or self._gpu_cached(block_hash)
        }
    excess = len(self._kv_cached) - self._capacity
    if excess <= 0:
        return
    victims = []
    for block, keys in self._kv_cached.items():
        if block not in loading and not self._gpu_cached(keys[-1]):
            victims.append(block)
            if len(victims) == excess:
                break
    for block in victims:
        self._released_hashes.extend(self._kv_cached.pop(block))


def take_output(
    self: AuxOutputSchedulerConnector,
    request: Request,
    output: dict[str, AuxRequestOutput] | None,
) -> np.ndarray | None:
    """Return the accepted R3 rows for one scheduled request."""
    request_id = request.request_id
    # The block this request started mid-block has no rows here. Its hash
    # exists only once its last token is known; record the block before
    # the scheduler can cache it.
    computed_from = self._computed_from.get(request_id, 0)
    index, offset = divmod(computed_from, self._block_size)
    last = (index + 1) * (self._block_size // self._hash_block_size) - 1
    if offset and self._sent_hash_counts[request_id] <= last < len(request.block_hashes):
        block_hash = request.block_hashes[last]
        block = maybe_convert_block_hash(block_hash)
        if block not in self._kv_cached:
            self._rowless[block] = block_hash
    assert output is not None and request_id in output, f"auxiliary output worker output is missing {request_id}"
    request_output = output[request_id]
    token_end = request.num_tokens - 1
    local_end = token_end - request_output.token_start
    if local_end < 0:
        assert not request.is_finished(), (
            "finished auxiliary output output has no accepted token range: "
            f"request={request_id}, token_end={token_end}, "
            f"output_start={request_output.token_start}, "
            "output_end="
            f"{request_output.token_start + len(request_output.rows)}"
        )
        return None
    assert local_end <= len(request_output.rows), (
        "auxiliary output worker output has an invalid token range: "
        f"request={request_id}, token_end={token_end}, "
        f"output_start={request_output.token_start}, "
        f"output_end={request_output.token_start + len(request_output.rows)}"
    )
    return request_output.rows[:local_end]


def request_finished(self: AuxOutputSchedulerConnector, request: Request) -> None:
    """Queue a request's terminal event and final block hashes."""
    request_id = request.request_id
    self._loading.pop(request_id, None)
    if request_id in self._sent_hash_counts:
        # The next metadata delivers this terminal event to the worker.
        self._finished_requests[request_id] = self._take_new_hashes(request, request.num_computed_tokens)
        del self._sent_hash_counts[request_id]
    computed_from = self._computed_from.pop(request_id, request.num_tokens)
    num_blocks = request.num_computed_tokens // self._block_size
    blocks = islice(self._kv_blocks(request.block_hashes), num_blocks)
    for index, (block, keys) in enumerate(blocks):
        if index * self._block_size >= computed_from:
            self._rowless.pop(block, None)
        if block not in self._kv_cached and block not in self._rowless and self._gpu_cached(keys[-1]):
            self._kv_cached[block] = keys
            self._retained_hashes.extend(keys)
    self._release_unheld()


def reset(self: AuxOutputSchedulerConnector) -> None:
    """Start a new auxiliary output namespace after a prefix-cache reset."""
    # The worker drops temporary state on generation changes; resend hashes.
    self._sent_hash_counts.clear()
    self._computed_from.clear()
    self._finished_requests.clear()
    self._generation += 1
    self._released_hashes.extend(chain.from_iterable(self._kv_cached.values()))
    self._kv_cached.clear()
    self._rowless.clear()


def _commit_output(self: AuxOutputWorkerConnector, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
    buffer = self._buffer
    store = self._store
    assert buffer is not None and store is not None
    block_size = buffer.block_size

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
            # prime-rl: the skipped rows, for a deferred emission.
            state.head_start = capture_start
            state.head_rows = rows[:0].copy()

        assert capture_start >= capture_cursor, "auxiliary output capture moved backwards"
        if capture_start > capture_cursor:
            # Reattach after an optimistically scheduled suffix was rejected.
            assert capture_cursor < state.scheduled_cursor, "auxiliary output capture has an unbacked token gap"
            capture_start = capture_cursor

        skip = max(state.buffer_start - capture_start, 0)
        if skip:
            # prime-rl: keep the rows before the first block boundary (overwriting a rejected suffix).
            state.head_rows = np.concatenate((state.head_rows[: capture_start - state.head_start], rows[:skip]))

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
        # prime-rl: rows of a skipped partial first block come from the request's state, not the store.
        head = None
        read_start = emit_start
        if state.head_start <= emit_start < state.buffer_start:
            read_start = min(state.buffer_start, token_end)
            head = state.head_rows[emit_start - state.head_start : read_start - state.head_start]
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
