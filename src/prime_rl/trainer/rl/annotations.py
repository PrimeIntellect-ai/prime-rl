import asyncio
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from prime_rl import monitors
from prime_rl.monitors.file.traces.update import make_update
from prime_rl.utils.distributed import all_gather_bytes


class AnnotationWriter:
    """Collects the trainer's per-token streams (recomputed logprobs, entropies) during
    a step and logs them as trace updates — one record per trained sequence, keyed by
    ``(trace_id, branch_index)``. Streams are full-length over the sample's token prefix
    so readers can fold them onto trace nodes without knowing the trainer's loss mask;
    positions outside that mask hold null, since a fold keeps sampled tokens only and a
    run of nulls costs nothing once the stream is sealed. Streams are float32 arrays with
    NaN for null.

    ``export`` accumulates locally per micro batch; ``flush`` gathers every rank's
    records to rank 0, the only rank running monitors. CP ranks past the first
    accumulate nothing since they share their micro batches."""

    def __init__(self, parallel_dims: Any, world: Any, float_decimals: int | None) -> None:
        self.world = world
        self.float_decimals = float_decimals
        self.is_duplicate_rank = parallel_dims.cp_enabled and parallel_dims.world_mesh["cp"].get_local_rank() != 0
        self._pending: list[dict[str, Any]] = []

    def export(self, micro_batch: Mapping[str, Any], model_output: Mapping[str, Tensor]) -> None:
        if self.is_duplicate_rank:
            return
        trace_ids = micro_batch["trace_ids"]
        branch_indices = micro_batch["branch_indices"]
        if not trace_ids or not branch_indices:
            return
        sequence_lengths = micro_batch["sequence_lengths"]
        loss_mask = micro_batch["loss_mask"].detach().cpu().reshape(-1).numpy()
        trainer_logprobs = _masked_floats(model_output["logprobs"], loss_mask, self.float_decimals)
        entropies = _masked_floats(model_output["entropy"], loss_mask, self.float_decimals)

        start = 0
        for index, (trace_id, branch_index, length) in enumerate(zip(trace_ids, branch_indices, sequence_lengths)):
            span_start, end = start, start + length
            start = end
            if not trace_id or branch_index < 0:
                continue
            # Trailing padding is appended to the last sample and folded into its length.
            if index == len(sequence_lengths) - 1:
                end -= micro_batch["padding"]
            if end <= span_start or not loss_mask[span_start:end].any():
                continue
            logprob_span = trainer_logprobs[span_start:end]
            entropy_span = entropies[span_start:end]
            # After the right shift, a sample's first value crosses the packing boundary.
            logprob_span[0] = np.nan
            entropy_span[0] = np.nan
            self._pending.append(
                make_update(
                    trace_id,
                    branches={branch_index: {"trainer_logprobs": logprob_span, "entropies": entropy_span}},
                )
            )

    def flush(self) -> None:
        """Gather the step's records to rank 0 and log them; collective, so every rank
        must call it once per step."""
        records, self._pending = self._pending, []
        if dist.is_initialized() and self.world.world_size > 1:
            gathered = all_gather_bytes(_encode_records(records))
            if self.world.rank != 0:
                return
            records = [record for payload in gathered for record in _decode_records(payload)]
        asyncio.run(monitors.log_annotations(records))


def _encode_records(records: list[dict[str, Any]]) -> bytes:
    """A JSON header of ``(trace_id, branch_index, length)`` per branch, then every branch's logprobs and entropies
    as raw float32."""
    keys, streams = [], []
    for record in records:
        for branch in record["branches"]:
            keys.append((record["trace_id"], branch["index"], len(branch["trainer_logprobs"])))
            streams += [branch["trainer_logprobs"], branch["entropies"]]
    header = json.dumps(keys, separators=(",", ":")).encode()
    body = np.concatenate(streams).astype(np.float32).tobytes() if streams else b""
    return len(header).to_bytes(8, "little") + header + body


def _decode_records(payload: bytes) -> list[dict[str, Any]]:
    if not payload:
        return []
    header_size = int.from_bytes(payload[:8], "little")
    keys = json.loads(payload[8 : 8 + header_size])
    floats = np.frombuffer(payload[8 + header_size :], dtype=np.float32)
    records, start = [], 0
    for trace_id, branch_index, length in keys:
        logprobs, entropies = floats[start : start + length], floats[start + length : start + 2 * length]
        start += 2 * length
        records.append(
            make_update(trace_id, branches={branch_index: {"trainer_logprobs": logprobs, "entropies": entropies}})
        )
    return records


def _masked_floats(tensor: Tensor, mask: np.ndarray, decimals: int | None) -> np.ndarray:
    """Rounded like the record's own logprobs: the streams only ever colour an overlay,
    and full-precision digits are the least compressible bytes a run writes. Masked and
    non-finite positions become NaN, which serializes as null."""
    values = tensor.detach().to(dtype=torch.float32, device="cpu").reshape(-1).numpy()
    if decimals is not None:
        values = values.round(decimals)
    return np.where(mask & np.isfinite(values), values, np.float32(np.nan))
