"""Paired support evidence carried through vLLM's sampling-mask transport as CSR rows."""

import time

import numpy as np
import pybase64
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import SamplingMaskLists

NEG_INF_BITS = -8388608  # IEEE float32 -inf; plain IDs decode to missing evidence.
LOG_INTERVAL_S = 60.0

logger = init_logger("vllm.prime_rl.sampling_support")


@triton.jit
def _live_blocks_kernel(
    logits_ptr, row_stride, cu_num_logits_ptr, committed_ptr, live_ptr, num_blocks, vocab_size, BLOCK: tl.constexpr
):
    req = tl.program_id(0)
    block = tl.program_id(1)
    if tl.load(committed_ptr + req) == 0:
        return
    row = logits_ptr + tl.load(cu_num_logits_ptr + req).to(tl.int64) * row_stride
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(row + offsets, mask=offsets < vocab_size, other=-float("inf")).to(tl.float32)
    keep = (x > -float("inf")) & (x < float("inf"))
    tl.store(live_ptr + req * num_blocks + block, tl.max(keep.to(tl.int32)))


# The stats and compact kernels visit only blocks with a finite logit (processed logits keep just the sampling
# support finite); every other block leaves their state bitwise unchanged.
@triton.jit
def _support_stats_kernel(
    logits_ptr,
    row_stride,
    cu_num_logits_ptr,
    committed_ptr,
    live_ptr,
    counts_ptr,
    lse_ptr,
    num_blocks,
    vocab_size,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if tl.load(committed_ptr + req) == 0:
        tl.store(counts_ptr + req, 0)
        return
    row = logits_ptr + tl.load(cu_num_logits_ptr + req).to(tl.int64) * row_stride
    count = tl.zeros((), dtype=tl.int64)
    m = tl.full((), -float("inf"), dtype=tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, vocab_size, BLOCK):
        if tl.load(live_ptr + req * num_blocks + start // BLOCK) != 0:
            offsets = start + tl.arange(0, BLOCK)
            x = tl.load(row + offsets, mask=offsets < vocab_size, other=-float("inf")).to(tl.float32)
            keep = (x > -float("inf")) & (x < float("inf"))
            count += tl.sum(keep.to(tl.int64))
            m_new = tl.maximum(m, tl.max(tl.where(keep, x, -float("inf"))))
            shift = tl.where(m_new > -float("inf"), m_new, 0.0)
            s = s * tl.exp(m - shift) + tl.sum(tl.where(keep, tl.exp(x - shift), 0.0))
            m = m_new
    tl.store(counts_ptr + req, count)
    tl.store(lse_ptr + req, m + tl.log(s))


@triton.jit
def _support_compact_kernel(
    logits_ptr,
    row_stride,
    cu_num_logits_ptr,
    committed_ptr,
    live_ptr,
    starts_ptr,
    counts_ptr,
    lse_ptr,
    out_ptr,
    num_blocks,
    vocab_size,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if (tl.load(committed_ptr + req) == 0) | (tl.load(counts_ptr + req) <= 0):
        return
    row = logits_ptr + tl.load(cu_num_logits_ptr + req).to(tl.int64) * row_stride
    pos = tl.load(starts_ptr + req)
    lse = tl.load(lse_ptr + req)
    for start in range(0, vocab_size, BLOCK):
        if tl.load(live_ptr + req * num_blocks + start // BLOCK) != 0:
            offsets = start + tl.arange(0, BLOCK)
            x = tl.load(row + offsets, mask=offsets < vocab_size, other=-float("inf")).to(tl.float32)
            keep = (x > -float("inf")) & (x < float("inf"))
            keep_i64 = keep.to(tl.int64)
            slot = pos + tl.cumsum(keep_i64, axis=0) - keep_i64
            bits = ((x - lse).to(tl.int32, bitcast=True) ^ -8388608).to(tl.int64)
            tl.store(out_ptr + slot, (bits << 32) | offsets.to(tl.int64), mask=keep)
            pos += tl.sum(keep_i64)


class CsrSupports:
    """Per-request supports packed as ``(logprob bits << 32) | id`` in one flat device buffer.

    The device buffer has a fixed capacity, so capture never syncs; requests whose rows do not fit get
    count -1 and no entries. The host copy is two-phase: counts ride on vLLM's async copy, then exactly
    the step's total entries are copied once vLLM consumes the step."""

    max_total = 0
    overflows = 0
    last_log = time.monotonic()

    def __init__(self, flat: torch.Tensor, counts: torch.Tensor):
        self.flat = flat
        self.counts = counts

    def to_cpu_nonblocking(self) -> "CsrSupports":
        self.counts_cpu = self.counts.to("cpu", non_blocking=True)
        self.ready = torch.cuda.Event()
        self.ready.record()
        return self

    def tolists(self, num_sampled_tokens: np.ndarray | None = None) -> SamplingMaskLists:
        counts = self.counts_cpu.numpy()
        kept = np.maximum(counts, 0)
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(kept, out=offsets[1:])
        total = int(offsets[-1])
        host = torch.empty(total, dtype=torch.int64, pin_memory=True)
        if total:
            stream = _copy_stream(self.flat.device)
            with torch.cuda.stream(stream):
                stream.wait_event(self.ready)
                host.copy_(self.flat[:total], non_blocking=True)
            stream.synchronize()
        self._log(total, int((counts < 0).sum()))
        return SamplingMaskLists(host.numpy(), offsets)

    def _log(self, total: int, overflows: int) -> None:
        cls = CsrSupports
        cls.max_total = max(cls.max_total, total)
        cls.overflows += overflows
        if overflows:
            logger.warning(
                "Sampling-support capture overflow: %d requests did not fit in %d entries "
                "(inference.sampling_support_capacity) and fail",
                overflows,
                self.flat.numel() - 1,
            )
        now = time.monotonic()
        if now - cls.last_log >= LOG_INTERVAL_S:
            logger.info(
                "Sampling-support capture: max %d entries per step over the last %.0fs (capacity %d, %d overflows)",
                cls.max_total,
                now - cls.last_log,
                self.flat.numel() - 1,
                cls.overflows,
            )
            cls.max_total, cls.overflows, cls.last_log = 0, 0, now


_COPY_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    if device not in _COPY_STREAMS:
        _COPY_STREAMS[device] = torch.cuda.Stream(device)
    return _COPY_STREAMS[device]


def capture_supports(logits, cu_num_logits, committed, capacity, sampler_rows=None) -> CsrSupports:
    """CSR supports for one sampling step: each replay request's finite processed logits (its exact
    kept set) with logprobs normalized over that set, and each sampler-rows request's packed rows."""
    num_reqs, vocab_size = committed.shape[0], logits.shape[1]
    counts = torch.empty(num_reqs, dtype=torch.int64, device=logits.device)
    lse = torch.empty(num_reqs, dtype=torch.float32, device=logits.device)
    num_blocks = triton.cdiv(vocab_size, 8192)
    live = torch.empty((num_reqs, num_blocks), dtype=torch.int32, device=logits.device)
    _live_blocks_kernel[(num_reqs, num_blocks)](
        logits, logits.stride(0), cu_num_logits, committed, live, num_blocks, vocab_size, BLOCK=8192
    )
    _support_stats_kernel[(num_reqs,)](
        logits, logits.stride(0), cu_num_logits, committed, live, counts, lse, num_blocks, vocab_size, BLOCK=8192
    )
    if sampler_rows is not None:
        index, packed, row_counts = sampler_rows
        counts.index_put_((index,), row_counts)
    ends = counts.cumsum(0)
    counts = torch.where(ends <= capacity, counts, -1)
    starts = ends - counts.clamp_min(0)
    flat = torch.empty(capacity + 1, dtype=torch.int64, device=logits.device)
    _support_compact_kernel[(num_reqs,)](
        logits,
        logits.stride(0),
        cu_num_logits,
        committed,
        live,
        starts,
        counts,
        lse,
        flat,
        num_blocks,
        vocab_size,
        BLOCK=8192,
    )
    if sampler_rows is not None:
        columns = torch.arange(packed.shape[1], device=packed.device)
        slots = starts[index].unsqueeze(-1) + columns
        valid = columns < counts[index].unsqueeze(-1)
        flat[torch.where(valid, slots, capacity)] = packed
    return CsrSupports(flat, counts)


class VerifiedSupports:
    """Supports of one speculative verification step: one row per verified position, row ``r`` holding
    position ``r % R`` of request ``r // R``, in vLLM's request-contiguous verification chunks."""

    def __init__(self, chunks: list[CsrSupports], rows_per_request: int):
        self.chunks = chunks
        self.rows_per_request = rows_per_request

    @classmethod
    def cat(cls, parts: list["VerifiedSupports"]) -> "VerifiedSupports":
        return cls([chunk for part in parts for chunk in part.chunks], parts[0].rows_per_request)

    def to_cpu_nonblocking(self) -> "VerifiedSupports":
        for chunk in self.chunks:
            chunk.to_cpu_nonblocking()
        return self

    def tolists(self, num_sampled_tokens: np.ndarray) -> SamplingMaskLists:
        """The accepted positions' supports, indexed per request like vLLM's multi-position masks."""
        rows = [chunk.tolists() for chunk in self.chunks]
        entries = np.concatenate([row.token_ids for row in rows])
        lengths = np.concatenate([np.diff(row.offsets) for row in rows])
        accepted = (np.arange(self.rows_per_request)[None, :] < num_sampled_tokens[:, None]).ravel()
        offsets = np.zeros(int(accepted.sum()) + 1, dtype=np.int64)
        np.cumsum(lengths[accepted], out=offsets[1:])
        cu_num_generated_tokens = np.concatenate(([0], np.cumsum(num_sampled_tokens))).tolist()
        return SamplingMaskLists(entries[np.repeat(accepted, lengths)], offsets, cu_num_generated_tokens)


def capture_verified_supports(logits, cu_num_logits, num_sampled, replay, rows_per_request, capacity):
    """``capture_supports`` over every verified position of the replayed requests in one chunk."""
    slots = torch.arange(rows_per_request, device=logits.device)
    row_starts = (cu_num_logits[:-1].long().unsqueeze(-1) + slots).flatten().clamp(max=logits.shape[0] - 1)
    keep = torch.from_numpy(replay).pin_memory().to(logits.device, non_blocking=True)
    committed = ((slots < num_sampled.unsqueeze(-1)) & keep.unsqueeze(-1)).flatten().to(torch.int32)
    return VerifiedSupports([capture_supports(logits, row_starts, committed, capacity)], rows_per_request)


def pack_sampler_rows(logits, cu_num_logits, num_sampled, sampled, num_rows):
    """Per selected request: the sampled token, then the ``num_rows`` top ids of the processed distribution q,
    each packed with its full-vocabulary processed logprob. The rows copy vLLM's ``[sampled, top...]`` logprob
    layout, where the sampled id can repeat among the top ids; the client parses each row as vLLM's (repeated
    ids collapse into one head entry). Returns the selected request indices, packed rows and row sizes."""
    selected = np.flatnonzero(num_rows)
    width = int(num_rows.max())
    index = torch.from_numpy(selected).pin_memory().to(logits.device, non_blocking=True)
    x = logits[cu_num_logits[:-1].long()[index]].float()
    ids = torch.cat([sampled[index].view(-1, 1).long(), x.topk(width).indices], dim=1)
    values = (x.gather(1, ids) - x.logsumexp(-1, keepdim=True)).clamp_min(-9999.0)
    packed = ((values.contiguous().view(torch.int32) ^ NEG_INF_BITS).long() << 32) | ids
    row_counts = (
        torch.from_numpy((num_rows[selected] + 1).astype(np.int64)).pin_memory().to(x.device, non_blocking=True)
    )
    return index, packed, torch.where(num_sampled[index] > 0, row_counts, 0)


def serialize_paired_support(packed, counts):
    """Return aligned mask IDs and existing compact-logprob wire data."""
    bits = np.asarray(packed, dtype=np.uint64)
    ids = (bits & np.uint64(0xFFFFFFFF)).astype("<u4")
    values = ((bits >> np.uint64(32)).astype(np.uint32).view(np.int32) ^ NEG_INF_BITS).view("<f4")
    counts = np.asarray(counts, dtype=np.int32)
    if int(counts.sum()) != len(ids) or not np.isfinite(values).all():
        raise ValueError("Incomplete paired sampling-support evidence")
    return ids.astype(np.int32, copy=False), {
        "data": pybase64.b64encode(ids.tobytes() + values.tobytes()).decode("ascii"),
        "format": "u32-f32-le-v1",
        "offsets": [0, *np.cumsum(counts).tolist()],
        "num_top_logprobs": int(counts.max(initial=0)),
    }
